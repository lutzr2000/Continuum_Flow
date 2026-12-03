import os
import sys
import warnings
import numpy as np
import pyopencl as cl
from pathlib import Path
from typing import Any
from numpy.typing import NDArray

from . import kernel_config

mf = cl.mem_flags

FIELD_DTYPE = kernel_config.FIELD_DTYPE
IDENTITY_4 = np.eye(4)
ZERO_4 = np.zeros((4, 4))

OPENCL_CACHE_DIR = (
    Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    / "ContinuumFlow"
    / "OpenCL"
)

PROGRAM_CACHE: dict[tuple[int, Path], dict[str, cl.Kernel]] = {}


def nearest_sample_index(times: Any, t: float, sample_count: int) -> int:
    """Return the nearest index in a sorted timeline, preferring ties left."""
    insertion = int(np.searchsorted(times[:sample_count], t, side="left"))
    if insertion <= 0:
        return 0
    if insertion >= sample_count:
        return sample_count - 1

    before = insertion - 1
    if float(t) - float(times[before]) <= float(times[insertion]) - float(t):
        return before
    return insertion


def load_program(
    context: cl.Context,
    path: Path,
) -> dict[str, cl.Kernel]:
    path = path.resolve()
    cache_key = (int(context.int_ptr), path)

    cached_kernels = PROGRAM_CACHE.get(cache_key)
    if cached_kernels is not None:
        return cached_kernels

    OPENCL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    include_path = str(path.parent)
    if sys.platform == "darwin":
        # Apple's OpenCL compiler does not reliably accept quoted paths.
        include_option = "-I" + include_path.replace(" ", "\\ ")
    else:
        include_option = f'-I"{include_path}"'

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cl.CompilerWarning)
        program = cl.Program(
            context,
            path.read_text(encoding="utf-8"),
        ).build(
            options=[
                f"-DTILE_SIZE={kernel_config.TILE_SIZE}",
                f"-DREDUCTION_THREADS_PER_BLOCK={kernel_config.REDUCTION_THREADS_PER_BLOCK}",
                include_option,
            ],
            cache_dir=str(OPENCL_CACHE_DIR),
        )

    kernels = {kernel.function_name: kernel for kernel in program.all_kernels()}
    PROGRAM_CACHE[cache_key] = kernels
    return kernels


def to_device(context, array):
    array = np.ascontiguousarray(array)

    if array.nbytes == 0:
        return cl.Buffer(
            context,
            mf.READ_WRITE,
            size=max(1, array.dtype.itemsize),
        )

    return cl.Buffer(
        context,
        mf.READ_WRITE | mf.COPY_HOST_PTR,
        hostbuf=array,
    )


def device_array(context, shape, dtype):
    """Allocate uninitialized OpenCL buffer."""
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize

    return cl.Buffer(
        context,
        mf.READ_WRITE,
        size=size,
    )


def fill_device(queue, buffer, value, dtype=FIELD_DTYPE):
    cl.enqueue_fill_buffer(
        queue,
        buffer,
        np.asarray(value, dtype=dtype),
        0,
        buffer.size,
    )


def full_device(context, shape, value, dtype=FIELD_DTYPE, *, queue=None):
    """Allocate and fill a device buffer without a full-sized host staging array."""
    if queue is None:
        return to_device(context, np.full(shape, value, dtype=dtype))

    buffer = device_array(context, shape, dtype)
    fill_device(queue, buffer, value, dtype=dtype)
    return buffer


def transform_source_velocities(
    source_values: dict[str, NDArray], inverse_linear: NDArray
) -> None:
    """Convert only World Space source velocities into the solver frame."""
    if source_values["velocity_x"].size == 0:
        return
    vectors = np.column_stack(
        (
            source_values["velocity_x"],
            source_values["velocity_y"],
            source_values["velocity_z"],
        )
    )
    world_mask = ~source_values["velocity_local"]
    vectors[world_mask] = vectors[world_mask] @ inverse_linear.T
    source_values["velocity_x"][:] = vectors[:, 0]
    source_values["velocity_y"][:] = vectors[:, 1]
    source_values["velocity_z"][:] = vectors[:, 2]


def prepare_matrix_data(mesh_object: Any) -> Any:
    """
    Normalize transform-animation samples and precompute per-interval rates.

    Missing timelines and matrices fall back to a single identity transform.
    Samples are truncated to their shared length; positive-duration intervals
    receive element-wise matrix rates for later interpolation.
    """
    animation = mesh_object.get("transform_animation") or {}

    times = animation.get("times")

    if times is None:
        timeline = mesh_object.get("animation_timeline") or {}
        times = timeline.get("times")

    if times is None:
        times = np.array([0.0], dtype=np.float64)
    else:
        times = np.asarray(times)

    matrices = animation.get("matrices_world")

    if matrices is None:
        matrices = IDENTITY_4[None, ...]
    else:
        matrices = np.asarray(matrices).reshape(-1, 4, 4)

    n = min(times.shape[0], matrices.shape[0])

    times = times[:n]
    matrices = matrices[:n]

    if n > 1:
        dt = np.diff(times)
        delta = np.diff(matrices, axis=0)

        rates = np.zeros_like(delta)

        valid = dt > 0
        rates[valid] = delta[valid] / dt[valid, None, None]

    else:
        rates = None

    return times, matrices, rates


def matrix_rates(times: Any, matrices: Any) -> Any:
    """Build element-wise interpolation rates for a matrix time series."""
    times = np.asarray(times)
    matrices = np.asarray(matrices)

    if len(matrices) <= 1:
        return None

    durations = np.diff(times)
    deltas = np.diff(matrices, axis=0)
    rates = np.zeros_like(deltas)
    valid = durations > 0
    rates[valid] = deltas[valid] / durations[valid, None, None]
    return rates


def make_matrix_data_relative(
    times: Any,
    matrices: Any,
    reference_times: Any,
    reference_matrices: Any,
    reference_rates: Any,
) -> Any:
    """Express sampled world matrices in an animated reference-frame space."""
    times = np.asarray(times)
    matrices = np.asarray(matrices)
    relative_matrices = np.empty_like(matrices)

    for index, (time_value, matrix) in enumerate(zip(times, matrices)):
        reference_matrix, _ = get_matrix_data(
            reference_times,
            reference_matrices,
            reference_rates,
            float(time_value),
        )
        relative_matrices[index] = np.linalg.solve(reference_matrix, matrix)

    return times, relative_matrices, matrix_rates(times, relative_matrices)


def get_matrix_data(times: Any, matrices: Any, rates: Any, time_value: float) -> Any:
    """
    Interpolate a world matrix and return its current element-wise rate.

    Within an animation interval, the transform is evaluated linearly between
    its two surrounding samples. Times outside the sampled range clamp to the
    first or last interval.
    """
    n = matrices.shape[0]

    if n == 0:
        return IDENTITY_4, ZERO_4

    if n == 1:
        return matrices[0], ZERO_4

    if time_value <= times[0]:
        idx = 0
        alpha = 0.0

    elif time_value >= times[-1]:
        idx = n - 2
        alpha = 1.0

    else:
        idx = (
            np.searchsorted(
                times,
                time_value,
                side="right",
            )
            - 1
        )

        dt = times[idx + 1] - times[idx]

        if dt <= 0:
            return matrices[idx], ZERO_4

        alpha = (time_value - times[idx]) / dt

    rate = rates[idx]

    matrix = matrices[idx] + rate * ((times[idx + 1] - times[idx]) * alpha)

    return matrix, rate
