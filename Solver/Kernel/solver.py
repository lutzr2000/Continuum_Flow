import pyopencl as cl
import math
import numpy as np
from numpy.typing import NDArray
from typing import Any
from pathlib import Path
from ..General.main import emit_message
from ..General import forces
from . import preview
from . import output
from . import kernel_config
from . import voxelise_mesh
from . import multigrid
from . import particles
from . import update_masks
from . import time_step
from . import helper
from . import sparse_managment
from . import domain_bc
from . import pressure_solve

FIELD_DTYPE = kernel_config.FIELD_DTYPE


def get_source_values(
    simulation: dict[str, Any],
    t: float,
    live_source_values: dict[str, Any] | None = None,
) -> dict[str, NDArray]:
    """Resolve all source properties at the animation sample nearest to ``t``."""
    source_entries = simulation.get("sources") or []
    animation_times = (simulation.get("animation_timeline") or {}).get("times") or ()
    property_map = {
        "temperature": ("temperature", "value", None, FIELD_DTYPE, 1.0),
        "smoke": ("smoke", "value", None, FIELD_DTYPE, 1.0),
        "fuel": ("fuel", "value", None, FIELD_DTYPE, 1.0),
        "randomness_scale": ("noise", "scale", None, FIELD_DTYPE, 1.0),
        "randomness_seed": ("noise", "seed", None, np.int32, 1.0),
        "temperature_randomness": (
            "temperature",
            "randomness",
            None,
            FIELD_DTYPE,
            0.01,
        ),
        "smoke_randomness": ("smoke", "randomness", None, FIELD_DTYPE, 0.01),
        "fuel_randomness": ("fuel", "randomness", None, FIELD_DTYPE, 0.01),
        "velocity_randomness": ("velocity", "randomness", None, FIELD_DTYPE, 0.01),
        "extra_pressure_randomness": (
            "extra_pressure",
            "randomness",
            None,
            FIELD_DTYPE,
            0.01,
        ),
        "velocity_x": ("velocity", "value", 0, FIELD_DTYPE, 1.0),
        "velocity_y": ("velocity", "value", 1, FIELD_DTYPE, 1.0),
        "velocity_z": ("velocity", "value", 2, FIELD_DTYPE, 1.0),
        "extra_pressure": ("extra_pressure", "value", None, FIELD_DTYPE, 1.0),
    }
    values = {
        name: np.zeros(len(source_entries), dtype=dtype)
        for name, (_, _, _, dtype, _) in property_map.items()
    }
    nearest_indices: dict[int, int] = {}

    for value_name, (
        section_name,
        property_name,
        component,
        dtype,
        scale,
    ) in property_map.items():
        for source_idx, source_entry in enumerate(source_entries):
            live_source = (live_source_values or {}).get(
                source_entry.get("node_name"), {}
            )
            live_section = live_source.get(section_name) or {}
            has_live_value = property_name in live_section
            value = live_section.get(
                property_name,
                (source_entry.get(section_name) or {}).get(property_name, 0.0),
            )
            animation_values = ()
            if property_name == "value" and not has_live_value:
                animation_values = (
                    (source_entry.get("animations") or {}).get(section_name) or {}
                ).get("values") or ()
            sample_count = min(len(animation_times), len(animation_values))
            if sample_count > 0:
                if sample_count not in nearest_indices:
                    nearest_indices[sample_count] = helper.nearest_sample_index(
                        animation_times, t, sample_count
                    )
                nearest_time_idx = nearest_indices[sample_count]
                value = animation_values[nearest_time_idx]
            if component is not None:
                value = value[component] if value is not None else 0.0
            values[value_name][source_idx] = np.asarray(value, dtype=dtype) * scale

    values["velocity_local"] = np.asarray(
        [
            str(
                (
                    ((live_source_values or {}).get(source.get("node_name"), {})).get(
                        "velocity"
                    )
                    or source.get("velocity")
                    or {}
                ).get("space", "WORLD")
            ).upper()
            == "LOCAL"
            for source in source_entries
        ],
        dtype=np.bool_,
    )
    return values


def get_simulation_values(
    simulation: dict[str, Any],
    t: float,
    live_physics_values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve all physics values at the animation sample nearest to ``t``."""
    physics = simulation.get("physics") or {}
    animation_times = (simulation.get("animation_timeline") or {}).get("times") or ()
    animations = physics.get("animations") or {}
    property_map = {
        "fluid": {"density": "fluid_density", "viscosity": "fluid_viscosity"},
        "temperature": {
            "dissipation": "temperature_dissipation",
            "production_rate": "temperature_production_rate",
            "reference_temperature": "reference_temperature",
            "buoyancy": "buoyancy",
            "expansion_rate": "expansion_rate",
        },
        "smoke": {
            "dissipation": "smoke_dissipation",
            "production_rate": "smoke_production_rate",
        },
        "fuel": {
            "dissipation": "fuel_dissipation",
            "burn_rate": "fuel_burn_rate",
            "ignition_temperature": "fuel_ignition_temperature",
            "ignition_temperature_width": "fuel_ignition_temperature_width",
        },
        "extras": {"vorticity": "vorticity"},
    }

    values = {}
    nearest_indices: dict[int, int] = {}
    for section_name, section_properties in property_map.items():
        static_section = physics.get(section_name) or {}
        values[section_name] = {}
        for value_name, animation_name in section_properties.items():
            live_section = (live_physics_values or {}).get(section_name) or {}
            has_live_value = value_name in live_section
            value = live_section.get(value_name, static_section.get(value_name, 0.0))
            animation_values = (animations.get(animation_name) or {}).get(
                "values"
            ) or ()
            sample_count = min(len(animation_times), len(animation_values))
            if sample_count > 0 and not has_live_value:
                if sample_count not in nearest_indices:
                    nearest_indices[sample_count] = helper.nearest_sample_index(
                        animation_times, t, sample_count
                    )
                nearest_time_idx = nearest_indices[sample_count]
                value = animation_values[nearest_time_idx]
            values[section_name][value_name] = float(value)

    return values


def is_animated(base_masks: list[dict[str, Any]]) -> bool:
    """
    Determine whether any mesh represented by the base masks is animated.

    A mesh is considered animated when its transform animation contains
    multiple world matrices and at least one matrix differs from the first
    sample. Repeated samples of an identical transform are therefore treated
    as static.
    """
    for entry in base_masks:
        if entry["mesh_object"].get("deforming", False):
            return True
        matrices = np.asarray(entry.get("matrix_matrices", ()))
        if matrices.size == 0:
            mesh_object = entry["mesh_object"]
            animation = mesh_object.get("transform_animation") or {}
            matrices = np.asarray(animation.get("matrices_world", ()))
        if matrices.size == 0:
            continue
        matrices = matrices.reshape(-1, 4, 4)

        # Repeated samples of the same transform are static.
        if len(matrices) > 1 and np.any(matrices[1:] != matrices[0]):
            return True

    return False


def compute_inital_velocity(
    simulation_cfg: dict[str, Any],
) -> tuple[float, float, float]:
    """
    Compute the initial velocity from the configured domain inflows.

    The velocity vectors of all domain faces configured as inflows are
    averaged component-wise. Both the string value ``"INFLOW"`` and the
    numeric boundary-condition value ``1`` are recognized as inflows.
    """
    total_u = 0.0
    total_v = 0.0
    total_w = 0.0
    inlet_count = 0

    for face_cfg in (
        (simulation_cfg.get("domain") or {}).get("boundary_conditions", {}).values()
    ):
        bc_type = face_cfg.get("type", 0)
        if isinstance(bc_type, str):
            if bc_type.strip().upper() != "INFLOW":
                continue
        elif int(bc_type) != 1:
            continue

        velocity = face_cfg.get("velocity") or (0.0, 0.0, 0.0)
        total_u += float(velocity[0]) if len(velocity) > 0 else 0.0
        total_v += float(velocity[1]) if len(velocity) > 1 else 0.0
        total_w += float(velocity[2]) if len(velocity) > 2 else 0.0
        inlet_count += 1

    if inlet_count == 0:
        return 0.0, 0.0, 0.0

    inv_count = 1.0 / float(inlet_count)
    return total_u * inv_count, total_v * inv_count, total_w * inv_count


def select_opencl_device(settings: dict[str, Any]):
    """Resolve the first UI-selected OpenCL device from exported indices."""
    backend = str(settings.get("solver_backend", "GPU")).upper()
    device_type = {
        "CPU": cl.device_type.CPU,
        "GPU": cl.device_type.GPU,
    }.get(backend)

    selected_devices = settings.get("compute_devices") or ()
    selected = selected_devices[0]
    platform_index = int(selected["platform_index"])
    device_index = int(selected["device_index"])
    platforms = cl.get_platforms()
    platform = platforms[platform_index]
    device = platform.get_devices(device_type=device_type)[device_index]

    return device


def solver(config: dict):
    preview.configure(config)
    simulation = config.get("simulation") or {}
    settings = simulation.get("settings") or {}

    # ------------device-------------------
    device = select_opencl_device(settings)
    kernel_config.configure_for_device(
        device,
        settings.get("solver_backend", "GPU"),
    )

    # ------------context-------------------
    context = cl.Context([device])
    queue = cl.CommandQueue(context, device=device)

    kernel_path = Path(__file__).parent / "OpenCL"

    voxelise_mesh_kernels = helper.load_program(
        context,
        kernel_path / "voxelise_mesh.cl",
    )

    update_masks_kernels = helper.load_program(
        context,
        kernel_path / "update_masks.cl",
    )

    particles_kernels = helper.load_program(
        context,
        kernel_path / "particles.cl",
    )

    sparse_managment_kernels = helper.load_program(
        context,
        kernel_path / "sparse_managment.cl",
    )

    time_step_kernels = helper.load_program(
        context,
        kernel_path / "time_step.cl",
    )

    reference_frame_kernels = helper.load_program(
        context,
        kernel_path / "reference_frame.cl",
    )

    domain_bc_kernels = helper.load_program(
        context,
        kernel_path / "domain_bc.cl",
    )

    source_bc_kernels = helper.load_program(
        context,
        kernel_path / "source_bc.cl",
    )

    obstacle_bc_kernels = helper.load_program(
        context,
        kernel_path / "obstacle_bc.cl",
    )

    vorticity_kernels = helper.load_program(
        context,
        kernel_path / "vorticity.cl",
    )

    velocity_update_kernels = helper.load_program(
        context,
        kernel_path / "velocity_update.cl",
    )

    scalar_update_kernels = helper.load_program(
        context,
        kernel_path / "scalar_update.cl",
    )

    pressure_solve_kernels = helper.load_program(
        context,
        kernel_path / "pressure_solve.cl",
    )

    multigrid_kernels = helper.load_program(
        context,
        kernel_path / "multigrid.cl",
    )

    preview_kernels = helper.load_program(
        context,
        kernel_path / "preview.cl",
    )

    kernel_sets = (
        voxelise_mesh_kernels,
        update_masks_kernels,
        particles_kernels,
        sparse_managment_kernels,
        time_step_kernels,
        reference_frame_kernels,
        domain_bc_kernels,
        source_bc_kernels,
        obstacle_bc_kernels,
        vorticity_kernels,
        velocity_update_kernels,
        scalar_update_kernels,
        pressure_solve_kernels,
        multigrid_kernels,
        preview_kernels,
    )

    kernel_config.constrain_to_compiled_kernels(
        (kernel for kernel_set in kernel_sets for kernel in kernel_set.values()),
        device,
    )
    preview_transfer_queue = cl.CommandQueue(context, device=device)

    print("################################################################")

    # ------------config-------------------
    cancel_flag_path = (
        (config.get("meta") or {}).get("cancel_flag_path") or ""
    ).strip()
    cancel_event = (config.get("meta") or {}).get("cancel_event")
    preview_update_channel = (config.get("meta") or {}).get("preview_update_channel")
    continuous_preview = bool(settings.get("continuous_preview", False))
    loop_preview = bool(settings.get("loop_preview", False))
    cancel_requested = False

    bake_path = simulation["outputs"][0]["output_path"]

    # ------------time-------------------
    t = 0.0
    cfl = float(simulation.get("settings", {}).get("cfl", 10.0))
    tile_dilate = math.ceil(cfl / kernel_config.TILE_SIZE)
    advection_substeps = max(
        1, int(simulation.get("settings", {}).get("advection_substeps", 1))
    )
    t_max = simulation.get("settings").get("simulation_length")

    # ------------dimensions------------------
    delta = simulation.get("domain").get("resolution")
    nx = simulation["domain"]["grid"]["nx"]
    ny = simulation["domain"]["grid"]["ny"]
    nz = simulation["domain"]["grid"]["nz"]
    shape = (nx, ny, nz)

    origin_x = -0.5 * nx * delta
    origin_y = -0.5 * ny * delta
    origin_z = 0.0
    origin = (origin_x, origin_y, origin_z)

    simulate_sparsely = bool(simulation.get("settings").get("simulate_sparsely"))
    sparse_threshold = simulation.get("settings").get("adaptive_domain_threshold")

    # ------------physics------------------
    reference_temperature = (
        simulation.get("physics").get("temperature").get("reference_temperature")
    )

    # ------------tiles------------------
    tile_size_i = (nx + kernel_config.TILE_SIZE - 1) // kernel_config.TILE_SIZE
    tile_size_j = (ny + kernel_config.TILE_SIZE - 1) // kernel_config.TILE_SIZE
    tile_size_k = (nz + kernel_config.TILE_SIZE - 1) // kernel_config.TILE_SIZE
    tile_shape = (tile_size_i, tile_size_j, tile_size_k)
    total_tile_count = int(tile_size_i * tile_size_j * tile_size_k)

    # ------------sparse layout------------------
    if simulate_sparsely:
        index_tile_map_start_values = np.full(
            tile_shape,
            -1,
            dtype=np.int32,
        )

        activity_tile_map_start_values = np.zeros(
            tile_shape,
            dtype=np.uint8,
        )  # if sparse everything is inactive

        initial_next_pool_slot = 0
        initial_active_tile_count = 0

    else:
        index_tile_map_start_values = np.arange(
            total_tile_count,
            dtype=np.int32,
        ).reshape(
            tile_shape
        )  # if active simply list from 0 to total_tile_count

        activity_tile_map_start_values = np.ones(
            tile_shape,
            dtype=np.uint8,
        )  # if dense everything is active

        initial_next_pool_slot = total_tile_count
        initial_active_tile_count = total_tile_count

    active_tile_count_value = initial_active_tile_count
    next_pool_slot_value = initial_next_pool_slot

    # controls the indexing in which slot a tile is
    index_tile_map = helper.to_device(context, index_tile_map_start_values)
    # controls which tile is active
    activity_tile_map = helper.to_device(context, activity_tile_map_start_values)

    # these are needed for dilating the tile map
    activity_tile_map_dilate_a = helper.device_array(context, tile_shape, np.uint8)
    activity_tile_map_dilate_b = helper.device_array(context, tile_shape, np.uint8)

    # list of freed up slots in the sparse pool, -1 indicates no free slot
    free_slot_list = helper.to_device(
        context, np.full(total_tile_count, -1, dtype=np.int32)
    )
    # how many slots got free
    free_slot_count = helper.to_device(context, np.zeros(1, dtype=np.int32))

    # list of reused slots in this time step, -1 indicates no reused slot
    reused_slot_list = helper.to_device(
        context, np.full(total_tile_count, -1, dtype=np.int32)
    )
    # how many slots got reused
    reused_slot_count = helper.to_device(context, np.zeros(1, dtype=np.int32))

    # next never used index
    next_pool_slot_counter = helper.to_device(
        context, np.asarray([initial_next_pool_slot], dtype=np.int32)
    )
    # how many tiles are active in this time step
    active_tile_counter = helper.to_device(
        context, np.asarray([initial_active_tile_count], dtype=np.int32)
    )

    # cpu arrays for reading back gpu counters
    reused_slot_count_readback_buffer = np.empty(1, dtype=np.int32)
    next_pool_slot_readback_buffer = np.empty(1, dtype=np.int32)
    active_tile_count_readback_buffer = np.empty(1, dtype=np.int32)

    # block size by which to grow the pool
    growth_size_pool = max(
        1,
        math.ceil(
            total_tile_count * (float(kernel_config.SPARSE_TILE_GROWTH_PERCENT) / 100.0)
        ),
    )

    # ------------work sizes------------------
    local_work_size = kernel_config.THREADS_PER_BLOCK_3D

    global_work_size = (
        tile_shape[0] * local_work_size[0],
        tile_shape[1] * local_work_size[1],
        tile_shape[2] * local_work_size[2],
    )

    print("Initialise")
    print("Total tiles: ", total_tile_count)
    print("Maximum number of cells: ", total_tile_count * kernel_config.TILE_SIZE**3)

    # ------------fields------------------
    sparse_tile_capacity = (
        total_tile_count if not simulate_sparsely else max(1, growth_size_pool)
    )  # current number of tile slots allocated in the sparse pool
    sparse_pool_shape = (
        sparse_tile_capacity,
        kernel_config.TILE_SIZE,
        kernel_config.TILE_SIZE,
        kernel_config.TILE_SIZE,
    )  # shape of the sparse pool

    # velocity
    u_initial, v_initial, w_initial = compute_inital_velocity(simulation)

    u = helper.full_device(context, sparse_pool_shape, u_initial, queue=queue)
    v = helper.full_device(context, sparse_pool_shape, v_initial, queue=queue)
    w = helper.full_device(context, sparse_pool_shape, w_initial, queue=queue)

    velocity_maxima = helper.full_device(context, 3, 0, queue=queue)
    velocity_maxima_host = np.empty(3, dtype=FIELD_DTYPE)

    partial_velocity_maxima = helper.device_array(
        context, (kernel_config.MAX_REDUCTION_BLOCKS, 3), FIELD_DTYPE
    )

    # scalars
    temperature = helper.full_device(
        context, sparse_pool_shape, reference_temperature, queue=queue
    )
    smoke = helper.full_device(context, sparse_pool_shape, 0, queue=queue)
    fuel = helper.full_device(context, sparse_pool_shape, 0, queue=queue)
    oxygen = helper.full_device(context, sparse_pool_shape, 100.0, queue=queue)

    # Velocity and scalar corrections run in sequence. Each swap returns the
    # old input buffers for reuse by the next correction.
    work_A = helper.full_device(
        context, sparse_pool_shape, reference_temperature, queue=queue
    )
    work_B = helper.full_device(context, sparse_pool_shape, 0, queue=queue)
    work_C = helper.full_device(context, sparse_pool_shape, 0, queue=queue)
    work_D = helper.full_device(context, sparse_pool_shape, 100.0, queue=queue)

    # flame
    flame = helper.full_device(context, sparse_pool_shape, 0, queue=queue)

    # scratch
    scratch_A = helper.full_device(
        context, sparse_pool_shape, reference_temperature, queue=queue
    )
    scratch_B = helper.full_device(context, sparse_pool_shape, 0, queue=queue)
    scratch_C = helper.full_device(context, sparse_pool_shape, 0, queue=queue)
    scratch_D = helper.full_device(context, sparse_pool_shape, 100.0, queue=queue)

    # Scratch-buffer lifecycle within each time-loop iteration:
    #   A-C: source/obstacle velocities -> velocity predictor -> scalar predictor
    #   A:   pressure RHS between the velocity and scalar predictor phases
    #   D:   vorticity magnitude during velocity update -> scalar predictor
    # Each arrow marks the point after which the previous contents are dead.

    # pressure
    p = helper.full_device(context, sparse_pool_shape, 0, queue=queue)

    pressure_rhs = scratch_A
    vorticity_magnitude = scratch_D

    rhs_partial_sums = helper.full_device(
        context, kernel_config.MAX_REDUCTION_BLOCKS, 0, queue=queue
    )
    rhs_partial_counts = helper.full_device(
        context, kernel_config.MAX_REDUCTION_BLOCKS, 0, queue=queue
    )
    rhs_mean_buffer = helper.full_device(context, 1, 0, queue=queue)

    # ------------reference frame------------------
    reference_frame = simulation.get("reference_frame") or {}

    has_reference_frame = bool(reference_frame.get("object_name"))

    reference_frame["animation_timeline"] = simulation["animation_timeline"]
    reference_matrix_data = helper.prepare_matrix_data(reference_frame)
    reference_velocity_transfer = float(reference_frame.get("velocity_transfer", 0.0))

    reference_frame_animated = bool(
        has_reference_frame
        and len(reference_matrix_data[1]) > 1
        and np.any(reference_matrix_data[1][1:] != reference_matrix_data[1][0])
    )
    previous_reference_velocity_transform = np.zeros((3, 4), dtype=FIELD_DTYPE)

    # ------------source meshes------------------
    sources = simulation.get("sources") or []
    obstacles = simulation.get("obstacles") or []

    for entry in sources + obstacles:
        for obj in entry.get("geometry_inputs") or []:
            obj["animation_timeline"] = simulation["animation_timeline"]

    source_base_masks = []
    geometry_source_masks = []

    for source in sources:
        # voxelise source meshes
        base_masks = voxelise_mesh.voxelise_all_meshes(
            context,
            queue,
            voxelise_mesh_kernels["voxelise_static"],
            voxelise_mesh_kernels["voxelise_crossings_x"],
            voxelise_mesh_kernels["fill_volume_x"],
            delta,
            source.get("geometry_inputs"),
            bake_path,
        )

        # prepare source transforms
        for entry in base_masks:
            times, matrices, rates = helper.prepare_matrix_data(entry["mesh_object"])

            if has_reference_frame:
                times, matrices, rates = helper.make_matrix_data_relative(
                    times,
                    matrices,
                    *reference_matrix_data,
                )

            entry["matrix_times"] = times
            entry["matrix_matrices"] = matrices
            entry["matrix_rates"] = rates

        source_base_masks.append(base_masks)

        # geometry source mask
        geometry_source_masks.append(
            helper.full_device(
                context, sparse_pool_shape, False, dtype=np.bool_, queue=queue
            )
        )

    animated_sources = [is_animated(base_masks) for base_masks in source_base_masks]
    has_animated_sources = any(animated_sources)

    source_tile_mask = helper.full_device(
        context, tile_shape, False, dtype=np.bool_, queue=queue
    )  # determines which tiles are active due to source activity

    # ------------source particles------------------
    particle_source_masks = [
        helper.full_device(
            context, sparse_pool_shape, False, dtype=np.bool_, queue=queue
        )
        for _ in sources
    ]

    has_particle_sources = any(
        source.get("particle_system_inputs") for source in sources
    )

    particle_sources = (
        particles.load_particle_sources(
            context,
            sources,
            bake_path,
            reference_matrix_data if has_reference_frame else None,
        )
        if has_particle_sources
        else [[] for _ in sources]
    )

    particle_source_flags = [bool(entries) for entries in particle_sources]

    # ------------obstacle meshes------------------
    obstacle_base_masks = []

    for obstacle in obstacles:
        base_masks = voxelise_mesh.voxelise_all_meshes(
            context,
            queue,
            voxelise_mesh_kernels["voxelise_static"],
            voxelise_mesh_kernels["voxelise_crossings_x"],
            voxelise_mesh_kernels["fill_volume_x"],
            delta,
            obstacle.get("geometry_inputs"),
            bake_path,
        )

        for entry in base_masks:
            times, matrices, rates = helper.prepare_matrix_data(entry["mesh_object"])

            if has_reference_frame:
                times, matrices, rates = helper.make_matrix_data_relative(
                    times,
                    matrices,
                    *reference_matrix_data,
                )

            entry["matrix_times"] = times
            entry["matrix_matrices"] = matrices
            entry["matrix_rates"] = rates

        obstacle_base_masks.extend(base_masks)

    obstacle_mask = helper.full_device(
        context, sparse_pool_shape, False, dtype=np.bool_, queue=queue
    )

    # ------------multigrid------------------
    (
        p_levels,
        b_levels,
        delta_levels,
        multigrid_tile_maps,
        multigrid_active_tiles,
        multigrid_active_tile_counts,
        multigrid_level_shapes,
    ) = multigrid.create_multigrid_levels(
        context,
        shape,
        delta,
        sparse_tile_capacity,
        min_size=8,
    )

    # ------------output------------------
    output_cfg = ((simulation.get("outputs") or [None])[0]) or {}
    output_time_step = 1.0 / int(output_cfg.get("fps", 24))
    simulation_start_frame = int(
        (simulation.get("settings") or {}).get("start_frame", 1)
    )
    output_frame_delay = max(0, int(output_cfg.get("frame_delay", 0)))
    output_manager = output.create_output(
        context=context,
        output_config=output_cfg,
        grid_shape=shape,
        tile_shape=tile_shape,
        voxel_size=delta,
        origin=origin,
    )

    force_nodes = simulation.get("forces") or ()
    swirl_capacity = sum(
        node.get("node_type") == "CONTINUUM_FLOW_FORCE_SWIRL_NODE"
        for node in force_nodes
    )
    turbulence_capacity = sum(
        node.get("node_type") == "CONTINUUM_FLOW_FORCE_TURBULENCE_NODE"
        for node in force_nodes
    )
    swirl_config_device = helper.device_array(
        context, (max(1, swirl_capacity), 8), FIELD_DTYPE
    )
    turbulence_config_device = helper.device_array(
        context, (max(1, turbulence_capacity), 4), FIELD_DTYPE
    )

    # ------------time loop------------------
    print("Start time iteration")
    next_output_time = 0.0
    output_index = 0
    time_step_count = 0

    while continuous_preview or t < t_max:
        if cancel_event is not None and cancel_event.is_set():
            cancel_requested = True
            print("Preview stop requested. Stopping the simulation cleanly...")
            break
        if cancel_flag_path and Path(cancel_flag_path).exists():
            cancel_requested = True
            print("Bake cancellation requested. Stopping the simulation cleanly...")
            break

        live_values = (
            preview_update_channel.values()
            if preview_update_channel is not None
            else None
        )
        physics_values = get_simulation_values(
            simulation, t, (live_values or {}).get("physics")
        )
        reference_temperature = physics_values["temperature"]["reference_temperature"]
        live_source_values = (live_values or {}).get("sources")
        source_values = get_source_values(simulation, t, live_source_values)

        for source_entries in particle_sources:
            for particle_entry in source_entries:
                live_particle = ((live_values or {}).get("particles") or {}).get(
                    particle_entry.get("node_name")
                )
                if live_particle is not None:
                    particle_entry["radius"] = np.float32(live_particle["radius"])
                    particle_entry["velocity_transfer"] = np.float32(
                        live_particle["velocity_transfer"]
                    )

        # ------------reference frame-------------------
        if has_reference_frame:
            reference_matrix, _ = helper.get_matrix_data(
                *reference_matrix_data,
                t,
            )

            inverse_reference_linear = np.linalg.inv(reference_matrix)[:3, :3].astype(
                FIELD_DTYPE
            )

            helper.transform_source_velocities(
                source_values,
                inverse_reference_linear,
            )
        else:
            inverse_reference_linear = np.eye(3, dtype=FIELD_DTYPE)

        gravity = inverse_reference_linear @ np.asarray(
            (0.0, 0.0, 9.81), dtype=FIELD_DTYPE
        )

        # ------------Clear scratch-------------------
        sparse_managment.reset_pools(
            queue,
            (scratch_A, scratch_B, scratch_C, scratch_D),
        )

        # ------------sparse managmentk-------------------
        if simulate_sparsely:
            # ------------Update tile mask geometry sources-------------------
            update_masks.update_source_tile_mask(
                queue,
                update_masks_kernels["mark_source_tiles"],
                source_tile_mask,
                source_base_masks,
                tile_shape,
                t,
                delta,
                origin,
            )

            # ------------Update tile mask particle sources-------------------
            if has_particle_sources:
                particles.update_source_tile_mask(
                    queue,
                    particles_kernels["mark_particle_tiles"],
                    particles_kernels["sample_interpolated_vectors"],
                    source_tile_mask,
                    particle_sources,
                    tile_shape,
                    t,
                    delta,
                    origin,
                )

            # ------------Active tiles based on fields------------------
            sparse_managment_kernels["build_activity_mask"](
                queue,
                tile_shape,
                None,
                smoke,
                fuel,
                flame,
                index_tile_map,
                source_tile_mask,
                activity_tile_map,
                np.float32(sparse_threshold),
                np.int32(nx),
                np.int32(ny),
                np.int32(nz),
                np.int32(tile_shape[0]),
                np.int32(tile_shape[1]),
                np.int32(tile_shape[2]),
            )

            # ------------dilate tile map------------------
            for kernel_name, src_map, dst_map in (
                (
                    "dilate_activity_x",
                    activity_tile_map,
                    activity_tile_map_dilate_a,
                ),
                (
                    "dilate_activity_y",
                    activity_tile_map_dilate_a,
                    activity_tile_map_dilate_b,
                ),
                (
                    "dilate_activity_z",
                    activity_tile_map_dilate_b,
                    activity_tile_map_dilate_a,
                ),
            ):
                sparse_managment_kernels[kernel_name](
                    queue,
                    tile_shape,
                    None,
                    src_map,
                    dst_map,
                    np.int32(tile_dilate),
                    np.int32(tile_shape[0]),
                    np.int32(tile_shape[1]),
                    np.int32(tile_shape[2]),
                )

            helper.fill_device(queue, active_tile_counter, 0, dtype=np.int32)
            helper.fill_device(queue, free_slot_count, 0, dtype=np.int32)
            helper.fill_device(queue, reused_slot_count, 0, dtype=np.int32)

            # ------------manage resusable slots------------------
            sparse_managment_kernels["release_inactive_tile_slots"](
                queue,
                tile_shape,
                None,
                activity_tile_map_dilate_a,
                index_tile_map,
                free_slot_list,
                free_slot_count,
                np.int32(tile_shape[0]),
                np.int32(tile_shape[1]),
                np.int32(tile_shape[2]),
            )

            sparse_managment_kernels["activate_tiles_with_reuse"](
                queue,
                tile_shape,
                None,
                activity_tile_map_dilate_a,
                index_tile_map,
                free_slot_list,
                free_slot_count,
                reused_slot_list,
                reused_slot_count,
                next_pool_slot_counter,
                active_tile_counter,
                np.int32(tile_shape[0]),
                np.int32(tile_shape[1]),
                np.int32(tile_shape[2]),
            )

            counter_read_events = (
                cl.enqueue_copy(
                    queue,
                    reused_slot_count_readback_buffer,
                    reused_slot_count,
                    is_blocking=False,
                ),
                cl.enqueue_copy(
                    queue,
                    next_pool_slot_readback_buffer,
                    next_pool_slot_counter,
                    is_blocking=False,
                ),
                cl.enqueue_copy(
                    queue,
                    active_tile_count_readback_buffer,
                    active_tile_counter,
                    is_blocking=False,
                ),
            )
            cl.wait_for_events(counter_read_events)

            reused_slot_count_value = int(reused_slot_count_readback_buffer[0])
            previous_pool_end = next_pool_slot_value
            next_pool_slot_value = int(next_pool_slot_readback_buffer[0])
            active_tile_count_value = int(active_tile_count_readback_buffer[0])

            # Swaps also rotate unused capacity, where scalar defaults can become
            # velocities. Restore newly assigned slots within the old allocation.
            # Growth below initializes the rest with the current field defaults.
            assigned_end = min(next_pool_slot_value, sparse_tile_capacity)

            if assigned_end > previous_pool_end:
                tile_bytes = kernel_config.TILE_SIZE**3 * np.dtype(FIELD_DTYPE).itemsize

                for field, initial in (
                    (u, u_initial),
                    (v, v_initial),
                    (w, w_initial),
                    (temperature, reference_temperature),
                    (smoke, 0.0),
                    (fuel, 0.0),
                ):
                    cl.enqueue_fill_buffer(
                        queue,
                        field,
                        FIELD_DTYPE(initial),
                        previous_pool_end * tile_bytes,
                        (assigned_end - previous_pool_end) * tile_bytes,
                    )

            # ------------empty pools marked for reuse------------------
            if reused_slot_count_value > 0:
                sparse_managment.reset_reused_pool_slots(
                    queue,
                    sparse_managment_kernels,
                    [
                        (u, u_initial, FIELD_DTYPE),
                        (v, v_initial, FIELD_DTYPE),
                        (w, w_initial, FIELD_DTYPE),
                        (scratch_A, reference_temperature, FIELD_DTYPE),
                        (scratch_B, 0.0, FIELD_DTYPE),
                        (scratch_C, 0.0, FIELD_DTYPE),
                        (scratch_D, 100.0, FIELD_DTYPE),
                        (p, 0.0, FIELD_DTYPE),
                        (temperature, reference_temperature, FIELD_DTYPE),
                        (smoke, 0.0, FIELD_DTYPE),
                        (fuel, 0.0, FIELD_DTYPE),
                        (oxygen, 100.0, FIELD_DTYPE),
                        (work_A, reference_temperature, FIELD_DTYPE),
                        (work_B, 0.0, FIELD_DTYPE),
                        (work_C, 0.0, FIELD_DTYPE),
                        (work_D, 100.0, FIELD_DTYPE),
                        (flame, 0.0, FIELD_DTYPE),
                        (obstacle_mask, False, np.bool_),
                        *[(mask, False, np.bool_) for mask in geometry_source_masks],
                        *[(mask, False, np.bool_) for mask in particle_source_masks],
                    ],
                    reused_slot_list,
                    reused_slot_count_value,
                )

            # ------------compute required pool capacity------------------
            if next_pool_slot_value > sparse_tile_capacity:
                next_sparse_tile_capacity = sparse_managment.required_pool_capacity(
                    sparse_tile_capacity,
                    next_pool_slot_value,
                    growth_size_pool,
                )

                # ------------grow pool------------------
                (
                    u,
                    v,
                    w,
                    scratch_A,
                    scratch_B,
                    scratch_C,
                    scratch_D,
                    p,
                    temperature,
                    smoke,
                    fuel,
                    oxygen,
                    work_A,
                    work_B,
                    work_C,
                    work_D,
                    flame,
                    obstacle_mask,
                    *resized_source_masks,
                ) = sparse_managment.ensure_pool_capacities(
                    context,
                    queue,
                    [
                        (u, u_initial, FIELD_DTYPE),
                        (v, v_initial, FIELD_DTYPE),
                        (w, w_initial, FIELD_DTYPE),
                        (scratch_A, reference_temperature, FIELD_DTYPE),
                        (scratch_B, 0.0, FIELD_DTYPE),
                        (scratch_C, 0.0, FIELD_DTYPE),
                        (scratch_D, 100.0, FIELD_DTYPE),
                        (p, 0.0, FIELD_DTYPE),
                        (temperature, reference_temperature, FIELD_DTYPE),
                        (smoke, 0.0, FIELD_DTYPE),
                        (fuel, 0.0, FIELD_DTYPE),
                        (oxygen, 100.0, FIELD_DTYPE),
                        (work_A, reference_temperature, FIELD_DTYPE),
                        (work_B, 0.0, FIELD_DTYPE),
                        (work_C, 0.0, FIELD_DTYPE),
                        (work_D, 100.0, FIELD_DTYPE),
                        (flame, 0.0, FIELD_DTYPE),
                        (obstacle_mask, False, np.bool_),
                        *[(mask, False, np.bool_) for mask in geometry_source_masks],
                        *[(mask, False, np.bool_) for mask in particle_source_masks],
                    ],
                    sparse_tile_capacity,
                    next_sparse_tile_capacity,
                )

                pressure_rhs = scratch_A
                vorticity_magnitude = scratch_D

                source_count = len(sources)
                geometry_source_masks = resized_source_masks[:source_count]
                particle_source_masks = resized_source_masks[source_count:]

                sparse_tile_capacity = next_sparse_tile_capacity

                # release the old multigrid levels to avoid (V)RAM spike
                multigrid.release_multigrid_levels(
                    p_levels,
                    b_levels,
                    multigrid_tile_maps,
                    multigrid_active_tiles,
                    multigrid_active_tile_counts,
                )

                # Grow the coarse capacities by recreating the hierarchy.
                (
                    p_levels,
                    b_levels,
                    delta_levels,
                    multigrid_tile_maps,
                    multigrid_active_tiles,
                    multigrid_active_tile_counts,
                    multigrid_level_shapes,
                ) = multigrid.create_multigrid_levels(
                    context,
                    shape,
                    delta,
                    sparse_tile_capacity,
                    min_size=8,
                )

        else:
            active_tile_count_value = total_tile_count
            next_pool_slot_value = total_tile_count

        # ------------Update geometry source masks-------------------
        update_geometry_sources = time_step_count == 0 or has_animated_sources

        if update_geometry_sources:
            update_masks.update_source_masks(
                queue,
                update_masks_kernels,
                voxelise_mesh_kernels,
                geometry_source_masks,
                source_base_masks,
                animated_sources,
                time_step_count == 0,
                t,
                delta,
                origin_x,
                origin_y,
                origin_z,
                index_tile_map,
                tile_shape,
            )

        # ------------Update particle source masks-------------------
        if has_particle_sources:
            particles.update_particle_source_masks(
                queue,
                particles_kernels["rasterize_particle_spheres"],
                particles_kernels["sample_interpolated_vectors"],
                particle_source_masks,
                particle_sources,
                t,
                delta,
                origin,
                index_tile_map,
                tile_shape,
            )

        # ------------time step-------------------
        dt = time_step.compute_new_timestep(
            queue,
            time_step_kernels,
            u,
            v,
            w,
            index_tile_map,
            tile_shape,
            active_tile_count_value,
            velocity_maxima,
            partial_velocity_maxima,
            delta,
            cfl,
            output_time_step,
            maxima_host=velocity_maxima_host,
        )
        # ------------Reference Frame Velocity Transfer-------------------
        if reference_velocity_transfer != 0.0 and reference_frame_animated:
            reference_matrix, reference_rate = helper.get_matrix_data(
                *reference_matrix_data, t
            )

            current_reference_velocity_transform = (
                np.linalg.inv(reference_matrix) @ reference_rate
            )[:3, :].astype(FIELD_DTYPE)

            reference_velocity_delta = (
                current_reference_velocity_transform
                - previous_reference_velocity_transform
            ) * np.asarray(reference_velocity_transfer, dtype=FIELD_DTYPE)

            if np.any(reference_velocity_delta != 0.0):
                local_work_size = (
                    kernel_config.TILE_SIZE,
                    kernel_config.TILE_SIZE,
                    kernel_config.TILE_SIZE,
                )

                global_work_size = (
                    tile_shape[0] * kernel_config.TILE_SIZE,
                    tile_shape[1] * kernel_config.TILE_SIZE,
                    tile_shape[2] * kernel_config.TILE_SIZE,
                )

                reference_frame_kernels["transfer_velocity"](
                    queue,
                    global_work_size,
                    local_work_size,
                    u,
                    v,
                    w,
                    index_tile_map,
                    *[np.float32(value) for value in reference_velocity_delta.ravel()],
                    np.float32(origin_x),
                    np.float32(origin_y),
                    np.float32(origin_z),
                    np.float32(delta),
                    np.int32(nx),
                    np.int32(ny),
                    np.int32(nz),
                    np.int32(tile_shape[1]),
                    np.int32(tile_shape[2]),
                )

            previous_reference_velocity_transform = current_reference_velocity_transform

        # ------------BCs-------------------
        # ------------Domain BC-------------------
        bc_config = simulation.get("domain", {}).get("boundary_conditions", {})

        u, v, w, p, temperature, smoke, fuel, oxygen = domain_bc.domain_bc(
            queue,
            domain_bc_kernels,
            u,
            v,
            w,
            p,
            temperature,
            smoke,
            fuel,
            oxygen,
            bc_config,
            index_tile_map,
            tile_shape,
            reference_temperature,
            u_initial,
            v_initial,
            w_initial,
            nx,
            ny,
            nz,
        )

        # ------------Source BC-------------------
        for source_idx, source_mask in enumerate(geometry_source_masks):
            velocity_local = bool(source_values["velocity_local"][source_idx])
            has_mesh_velocity_transfer = any(
                float(entry["mesh_object"].get("velocity_transfer", 0.0)) != 0.0
                for entry in source_base_masks[source_idx]
            )
            use_velocity_field = velocity_local or has_mesh_velocity_transfer
            if use_velocity_field:
                sparse_managment.reset_pools(
                    queue,
                    (scratch_A, scratch_B, scratch_C),
                )

                update_masks.update_source_velocity(
                    queue,
                    update_masks_kernels,
                    voxelise_mesh_kernels,
                    source_mask,
                    source_base_masks[source_idx],
                    t,
                    delta,
                    origin_x,
                    origin_y,
                    origin_z,
                    index_tile_map,
                    tile_shape,
                    scratch_A,
                    scratch_B,
                    scratch_C,
                    source_values["velocity_x"][source_idx],
                    source_values["velocity_y"][source_idx],
                    source_values["velocity_z"][source_idx],
                    velocity_local,
                )

            source_bc_kernels["source_bc"](
                queue,
                global_work_size,
                local_work_size,
                u,
                v,
                w,
                temperature,
                smoke,
                fuel,
                index_tile_map,
                source_mask,
                np.float32(source_values["temperature"][source_idx]),
                np.float32(source_values["smoke"][source_idx]),
                np.float32(source_values["fuel"][source_idx]),
                np.float32(source_values["velocity_x"][source_idx]),
                np.float32(source_values["velocity_y"][source_idx]),
                np.float32(source_values["velocity_z"][source_idx]),
                np.int32(use_velocity_field),
                scratch_A,
                scratch_B,
                scratch_C,
                np.float32(source_values["randomness_scale"][source_idx]),
                np.int32(source_values["randomness_seed"][source_idx]),
                np.float32(source_values["temperature_randomness"][source_idx]),
                np.float32(source_values["smoke_randomness"][source_idx]),
                np.float32(source_values["fuel_randomness"][source_idx]),
                np.float32(source_values["velocity_randomness"][source_idx]),
                np.float32(delta),
                np.float32(origin_x),
                np.float32(origin_y),
                np.float32(origin_z),
                np.float32(dt),
                np.int32(tile_shape[0]),
                np.int32(tile_shape[1]),
                np.int32(tile_shape[2]),
            )

        # ------------Particle Source BC-------------------
        if has_particle_sources:
            for source_idx, particle_source_mask in enumerate(particle_source_masks):
                if not particle_source_flags[source_idx]:
                    continue

                source_bc_kernels["source_bc"](
                    queue,
                    global_work_size,
                    local_work_size,
                    u,
                    v,
                    w,
                    temperature,
                    smoke,
                    fuel,
                    index_tile_map,
                    particle_source_mask,
                    np.float32(source_values["temperature"][source_idx]),
                    np.float32(source_values["smoke"][source_idx]),
                    np.float32(source_values["fuel"][source_idx]),
                    np.float32(source_values["velocity_x"][source_idx]),
                    np.float32(source_values["velocity_y"][source_idx]),
                    np.float32(source_values["velocity_z"][source_idx]),
                    np.int32(0),
                    scratch_A,
                    scratch_B,
                    scratch_C,
                    np.float32(source_values["randomness_scale"][source_idx]),
                    np.int32(source_values["randomness_seed"][source_idx]),
                    np.float32(source_values["temperature_randomness"][source_idx]),
                    np.float32(source_values["smoke_randomness"][source_idx]),
                    np.float32(source_values["fuel_randomness"][source_idx]),
                    np.float32(source_values["velocity_randomness"][source_idx]),
                    np.float32(delta),
                    np.float32(origin_x),
                    np.float32(origin_y),
                    np.float32(origin_z),
                    np.float32(dt),
                    np.int32(tile_shape[0]),
                    np.int32(tile_shape[1]),
                    np.int32(tile_shape[2]),
                )

                if (
                    source_values["velocity_x"][source_idx] == 0.0
                    and source_values["velocity_y"][source_idx] == 0.0
                    and source_values["velocity_z"][source_idx] == 0.0
                ):
                    particles.reset_particle_velocity(
                        queue,
                        particles_kernels["reset_particle_velocity_kernel"],
                        u,
                        v,
                        w,
                        particle_sources[source_idx],
                        t,
                        delta,
                        origin,
                        index_tile_map,
                        tile_shape,
                    )

            particles.transfer_particle_velocities(
                queue,
                particles_kernels["transfer_particle_velocities"],
                u,
                v,
                w,
                particle_sources,
                t,
                delta,
                origin,
                index_tile_map,
                tile_shape,
            )

        # ------------Update obstacle masks-------------------
        if obstacle_base_masks:
            update_masks.update_obstacle_mask(
                queue,
                update_masks_kernels,
                voxelise_mesh_kernels,
                obstacle_mask,
                obstacle_base_masks,
                t,
                delta,
                origin_x,
                origin_y,
                origin_z,
                index_tile_map,
                tile_shape,
                scratch_A,
                scratch_B,
                scratch_C,
            )

        # ------------Obstacle BC-------------------
        obstacle_bc_kernels["obstacle_bc"](
            queue,
            global_work_size,
            local_work_size,
            u,
            v,
            w,
            smoke,
            fuel,
            oxygen,
            flame,
            obstacle_mask,
            scratch_A,
            scratch_B,
            scratch_C,
            index_tile_map,
            np.int32(tile_shape[0]),
            np.int32(tile_shape[1]),
            np.int32(tile_shape[2]),
        )

        # ------------Clear scratch-------------------
        sparse_managment.reset_pools(
            queue,
            (scratch_A, scratch_B, scratch_C, scratch_D),
        )

        # ------------Vorticity-------------------
        if physics_values["extras"]["vorticity"] > 0.0:
            vorticity_kernels["compute_vorticity"](
                queue,
                global_work_size,
                local_work_size,
                u,
                v,
                w,
                np.float32(u_initial),
                np.float32(v_initial),
                np.float32(w_initial),
                obstacle_mask,
                vorticity_magnitude,
                np.float32(delta),
                index_tile_map,
                np.int32(nx),
                np.int32(ny),
                np.int32(nz),
                np.int32(tile_shape[0]),
                np.int32(tile_shape[1]),
                np.int32(tile_shape[2]),
            )

        # ------------force params-------------------
        fx_const, fy_const, fz_const = forces.constant_force(simulation, t)
        swirl_config, has_swirl_nodes = forces.swirl_force(simulation, t)
        turbulence_config, has_turbulence_nodes = forces.turbulence_force(simulation, t)

        swirl_config_host = np.ascontiguousarray(
            np.asarray(swirl_config, dtype=FIELD_DTYPE).reshape((-1, 8))
        )
        turbulence_config_host = np.ascontiguousarray(
            np.asarray(turbulence_config, dtype=FIELD_DTYPE).reshape((-1, 4))
        )

        if swirl_config_host.size:
            cl.enqueue_copy(
                queue, swirl_config_device, swirl_config_host, is_blocking=False
            )
        if turbulence_config_host.size:
            cl.enqueue_copy(
                queue,
                turbulence_config_device,
                turbulence_config_host,
                is_blocking=False,
            )

        swirl_count = len(swirl_config)
        turbulence_count = len(turbulence_config)
        # ------------Velocity update-------------------
        sparse_managment.copy_pools(
            queue,
            (
                (work_A, u),
                (work_B, v),
                (work_C, w),
            ),
            next_pool_slot_value,
        )

        velocity_update_kernels["advect_velocity_semi_lagrangian"](
            queue,
            global_work_size,
            local_work_size,
            u,
            v,
            w,
            scratch_A,
            scratch_B,
            scratch_C,
            np.float32(dt),
            np.float32(delta),
            np.int32(advection_substeps),
            index_tile_map,
            np.float32(u_initial),
            np.float32(v_initial),
            np.float32(w_initial),
            np.int32(nx),
            np.int32(ny),
            np.int32(nz),
            np.int32(tile_shape[0]),
            np.int32(tile_shape[1]),
            np.int32(tile_shape[2]),
        )

        velocity_update_kernels["update_velocity_maccormack"](
            queue,
            global_work_size,
            local_work_size,
            u,
            v,
            w,
            obstacle_mask,
            scratch_A,
            scratch_B,
            scratch_C,
            np.float32(dt),
            work_A,
            work_B,
            work_C,
            np.float32(delta),
            np.float32(physics_values["fluid"]["density"]),
            np.int32(advection_substeps),
            np.float32(physics_values["fluid"]["viscosity"]),
            vorticity_magnitude,
            np.float32(physics_values["extras"]["vorticity"]),
            temperature,
            np.float32(physics_values["temperature"]["buoyancy"]),
            np.float32(reference_temperature),
            np.float32(gravity[0]),
            np.float32(gravity[1]),
            np.float32(gravity[2]),
            index_tile_map,
            np.float32(fx_const),
            np.float32(fy_const),
            np.float32(fz_const),
            np.int32(has_swirl_nodes),
            swirl_config_device,
            np.int32(swirl_count),
            np.float32(origin_x),
            np.float32(origin_y),
            np.float32(origin_z),
            np.int32(has_turbulence_nodes),
            turbulence_config_device,
            np.int32(turbulence_count),
            np.float32(u_initial),
            np.float32(v_initial),
            np.float32(w_initial),
            np.int32(nx),
            np.int32(ny),
            np.int32(nz),
            np.int32(tile_shape[0]),
            np.int32(tile_shape[1]),
            np.int32(tile_shape[2]),
        )

        # ------------Velocity swap-------------------
        u, work_A = work_A, u
        v, work_B = work_B, v
        w, work_C = work_C, w

        # ------------Pressure solve-------------------
        p = pressure_solve.pressure_poisson_multigrid(
            pressure_solve_kernels,
            multigrid_kernels,
            queue,
            global_work_size,
            local_work_size,
            u,
            v,
            w,
            p,
            temperature,
            pressure_rhs,
            dt,
            geometry_source_masks,
            particle_source_masks,
            source_values["extra_pressure"],
            source_values["randomness_scale"],
            source_values["randomness_seed"],
            source_values["extra_pressure_randomness"],
            origin,
            delta,
            physics_values["fluid"]["density"],
            physics_values["temperature"]["expansion_rate"],
            reference_temperature,
            index_tile_map,
            tile_shape,
            u_initial,
            v_initial,
            w_initial,
            p_levels,
            b_levels,
            delta_levels,
            multigrid_tile_maps,
            multigrid_active_tiles,
            multigrid_active_tile_counts,
            multigrid_level_shapes,
            simulation.get("settings").get("iterations"),
            rhs_partial_sums,
            rhs_partial_counts,
            rhs_mean_buffer,
            nx,
            ny,
            nz,
        )
        # ------------Velocity projection-------------------
        pressure_solve_kernels["project_velocity_kernel"](
            queue,
            global_work_size,
            local_work_size,
            u,
            v,
            w,
            p,
            obstacle_mask,
            np.float32(dt),
            np.float32(delta),
            np.float32(physics_values["fluid"]["density"]),
            index_tile_map,
            np.int32(nx),
            np.int32(ny),
            np.int32(nz),
            np.int32(tile_shape[0]),
            np.int32(tile_shape[1]),
            np.int32(tile_shape[2]),
        )

        # ------------Scalar update-------------------
        scalar_update_kernels["predict_scalar_fields_semi_lagrangian"](
            queue,
            global_work_size,
            local_work_size,
            temperature,
            smoke,
            fuel,
            oxygen,
            u,
            v,
            w,
            np.float32(dt),
            scratch_A,
            scratch_B,
            scratch_C,
            scratch_D,
            np.float32(delta),
            np.int32(advection_substeps),
            np.float32(reference_temperature),
            index_tile_map,
            np.float32(u_initial),
            np.float32(v_initial),
            np.float32(w_initial),
            np.int32(nx),
            np.int32(ny),
            np.int32(nz),
            np.int32(tile_shape[0]),
            np.int32(tile_shape[1]),
            np.int32(tile_shape[2]),
        )

        scalar_update_kernels["update_scalar_fields_maccormack"](
            queue,
            global_work_size,
            local_work_size,
            temperature,
            smoke,
            fuel,
            oxygen,
            scratch_A,
            scratch_B,
            scratch_C,
            scratch_D,
            u,
            v,
            w,
            np.float32(dt),
            work_A,
            work_B,
            work_C,
            work_D,
            flame,
            np.float32(delta),
            np.int32(advection_substeps),
            np.float32(physics_values["temperature"]["dissipation"]),
            np.float32(physics_values["temperature"]["production_rate"]),
            np.float32(physics_values["smoke"]["dissipation"]),
            np.float32(physics_values["smoke"]["production_rate"]),
            np.float32(physics_values["fuel"]["dissipation"]),
            np.float32(physics_values["fuel"]["burn_rate"]),
            np.float32(physics_values["fuel"]["ignition_temperature"]),
            np.float32(physics_values["fuel"]["ignition_temperature_width"]),
            np.float32(reference_temperature),
            index_tile_map,
            np.float32(u_initial),
            np.float32(v_initial),
            np.float32(w_initial),
            np.int32(nx),
            np.int32(ny),
            np.int32(nz),
            np.int32(tile_shape[0]),
            np.int32(tile_shape[1]),
            np.int32(tile_shape[2]),
        )

        # ------------Swap-------------------
        temperature, work_A = work_A, temperature
        smoke, work_B = work_B, smoke
        fuel, work_C = work_C, fuel
        oxygen, work_D = work_D, oxygen

        # ------------time update-------------------
        t = t + dt
        time_step_count += 1

        # ------------Output-------------------
        while t >= next_output_time:
            output_index += 1
            next_output_time += output_time_step

            if output_manager["enabled"] and output_index > output_frame_delay:
                output.submit_output(
                    output_manager,
                    queue=queue,
                    frame=simulation_start_frame + output_index - 1,
                    index_tile_map=index_tile_map,
                    used_pool_slots=next_pool_slot_value,
                    u=u,
                    v=v,
                    w=w,
                    pressure=p,
                    temperature=temperature,
                    smoke=smoke,
                    fuel=fuel,
                    flame=flame,
                )

            preview.try_publish(
                context=context,
                queue=queue,
                transfer_queue=preview_transfer_queue,
                kernel=preview_kernels["pack_preview"],
                index_tile_map=index_tile_map,
                smoke=smoke,
                flame=flame,
                active_tile_count=active_tile_count_value,
                tile_shape=tile_shape,
                tile_size=kernel_config.TILE_SIZE,
            )

            emit_message(
                {
                    "type": "stats",
                    "frame": output_index,
                    "active_tiles": active_tile_count_value,
                    "total_tiles": total_tile_count,
                    "active_cells": active_tile_count_value
                    * kernel_config.TILE_SIZE**3,
                    "total_cells": total_tile_count * kernel_config.TILE_SIZE**3,
                }
            )

        if loop_preview and t_max > 0.0 and t >= t_max:
            t = t % t_max
            next_output_time = 0.0
            output_index = 0

    output.close_output(output_manager)

    # ------------Conclusion-------------------
    if cancel_requested:
        print("Simulation cancelled after clean shutdown.")
    else:
        print("Simulation finished!")
