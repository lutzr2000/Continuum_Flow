import os
from pathlib import Path

import bpy
from . import sockets
from . import node_base
from ..Core.solver import solver_status
from ..Core import baking as bake_main
from bpy.props import IntProperty
from bpy.props import EnumProperty
from bpy.props import BoolProperty
from bpy.props import StringProperty

INVALID_OUTPUT_PATH_MESSAGE = "Bake disabled: invalid output path"


def output_path_valid(path_value):
    path_text = str(path_value or "").strip()
    if not path_text:
        return INVALID_OUTPUT_PATH_MESSAGE
    if "\0" in path_text:
        return INVALID_OUTPUT_PATH_MESSAGE

    try:
        output_path = Path(bpy.path.abspath(path_text)).expanduser().resolve()
    except (OSError, RuntimeError, TypeError, ValueError):
        return INVALID_OUTPUT_PATH_MESSAGE

    try:
        if output_path.exists():
            if not output_path.is_dir():
                return INVALID_OUTPUT_PATH_MESSAGE
            if not os.access(output_path, os.W_OK):
                return INVALID_OUTPUT_PATH_MESSAGE
            return None

        existing_parent = output_path.parent
        while (
            not existing_parent.exists() and existing_parent != existing_parent.parent
        ):
            existing_parent = existing_parent.parent

        if not existing_parent.is_dir():
            return INVALID_OUTPUT_PATH_MESSAGE
        if not os.access(existing_parent, os.W_OK):
            return INVALID_OUTPUT_PATH_MESSAGE
    except (OSError, ValueError):
        return INVALID_OUTPUT_PATH_MESSAGE

    return None


class CONTINUUM_FLOW_OT_output_bake_button(bpy.types.Operator):
    bl_idname = "continuum_flow.output_bake_button"
    bl_label = "Bake"
    bl_description = "Run the solver and write a new baked VDB sequence for this output"

    def execute(self, context):
        return bpy.ops.continuum_flow.bake()


class CONTINUUM_FLOW_OT_output_free_bake_button(bpy.types.Operator):
    bl_idname = "continuum_flow.output_free_bake_button"
    bl_label = "Free Bake"
    bl_description = "Delete the last baked VDB result folder for this output"

    def execute(self, context):
        return bpy.ops.continuum_flow.free_bake()


class ContinuumFlowOutputNode(node_base.ContinuumFlowBaseNode):
    """
    Node used to configure the output of the simulation to disk.
    """

    bl_idname = "CONTINUUM_FLOW_OUTPUT_NODE"
    bl_label = "Output"
    bl_icon = "OUTPUT"
    bl_width_default = 260.0
    bl_width_min = 240.0
    bl_width_max = 420.0
    field_rows = (
        ("export_velocity", "velocity", "velocity_field_name"),
        ("export_p", "pressure", "pressure_field_name"),
        ("export_t", "temperature", "temperature_field_name"),
        ("export_smoke", "smoke", "smoke_field_name"),
        ("export_fuel", "fuel", "fuel_field_name"),
        ("export_flame", "flame", "flame_field_name"),
    )

    fps: IntProperty(name="FPS", default=24, min=1, soft_min=1, description="Output frame rate", options=set())  # type: ignore
    output_frame_delay: IntProperty(
        name="Output Frame Delay",
        default=0,
        min=0,
        soft_min=0,
        description="Number of frames to simulate before writing VDB output",
        options=set(),
    )  # type: ignore
    output_precision: EnumProperty(  # type: ignore
        name="Precision",
        items=(
            (
                "float16",
                "Half (float16)",
                "Write VDB grids with 16-bit floating point values",
            ),
            (
                "float32",
                "Full (float32)",
                "Write VDB grids with 32-bit floating point values",
            ),
        ),
        default="float16",
        options=set(),
    )
    export_velocity: BoolProperty(name="velocity", default=False, options=set())  # type: ignore
    export_p: BoolProperty(name="pressure", default=False, options=set())  # type: ignore
    export_t: BoolProperty(name="temperature", default=False, options=set())  # type: ignore
    export_smoke: BoolProperty(name="smoke", default=True, options=set())  # type: ignore
    export_fuel: BoolProperty(name="fuel", default=False, options=set())  # type: ignore
    export_flame: BoolProperty(name="flame", default=True, options=set())  # type: ignore
    bake_preview: BoolProperty(
        name="Preview",
        description="Show the simulation in the viewport while baking",
        default=True,
        options=set(),
    )  # type: ignore
    velocity_field_name: StringProperty(name="Field Name", default="velocity", options=set())  # type: ignore
    pressure_field_name: StringProperty(name="Field Name", default="pressure", options=set())  # type: ignore
    temperature_field_name: StringProperty(name="Field Name", default="temperature", options=set())  # type: ignore
    smoke_field_name: StringProperty(name="Field Name", default="density", options=set())  # type: ignore
    fuel_field_name: StringProperty(name="Field Name", default="fuel", options=set())  # type: ignore
    flame_field_name: StringProperty(name="Field Name", default="flame", options=set())  # type: ignore
    output_path: StringProperty(name="Path", default="", subtype="DIR_PATH", options=set())  # type: ignore
    last_bake_directory: StringProperty(default="", options={"HIDDEN"})  # type: ignore
    last_material_name: StringProperty(default="", options={"HIDDEN"})  # type: ignore

    def _ensure_input_socket(self):
        socket = self.inputs.get("Result")
        if socket is None:
            socket = self.inputs.new(
                sockets.ContinuumFlowResultSocket.bl_idname,
                "Result",
            )
        return socket

    def _sync_node(self):
        self._ensure_input_socket()

    def _sync_defaults_from_scene(self, context):
        scene = getattr(context, "scene", None) or getattr(bpy.context, "scene", None)
        if scene is None:
            return
        render = getattr(scene, "render", None)
        if render is None:
            return
        fps = getattr(render, "fps", None)
        if fps is not None and self.fps == 24:
            self.fps = fps

    def init(self, context):
        self._sync_node()
        self._sync_defaults_from_scene(context)

    def copy(self, node):
        self._sync_node()

    def update(self):
        self._sync_node()

    def _draw_field_row(self, layout, export_attr, label, name_attr):
        row = layout.row(align=True)
        row.prop(self, export_attr, text=label)
        row.prop(self, name_attr, text="")

    def _linked_simulation_node(self):
        socket = self.inputs.get("Result")
        if socket is None or not socket.is_linked:
            return None

        for link in socket.links:
            simulation_node = getattr(link, "from_node", None)
            if simulation_node is None:
                continue
            if (
                getattr(simulation_node, "bl_idname", "")
                == "CONTINUUM_FLOW_SIMULATION_NODE"
            ):
                return simulation_node
        return None

    def _bake_disable_reason(self):
        path_disable_reason = output_path_valid(self.output_path)
        if path_disable_reason is not None:
            return path_disable_reason

        node_tree = getattr(self, "id_data", None)
        if sockets.node_tree_has_invalid_links(node_tree):
            return "Bake disabled: node tree has invalid connections"

        simulation_node = self._linked_simulation_node()
        if simulation_node is None:
            return "Bake disabled: output is not connected to a simulation"

        domain_socket = simulation_node.inputs.get("Domain")
        if domain_socket is None or not domain_socket.is_linked:
            return "Bake disabled: simulation has no domain node"

        physics_socket = simulation_node.inputs.get("Physics")
        if physics_socket is None or not physics_socket.is_linked:
            return "Bake disabled: simulation has no physics node"

        if not simulation_node.has_selected_opencl_device():
            backend = str(getattr(simulation_node, "solver_backend", "CPU"))
            return f"Bake disabled: no {backend} device selected"

        return None

    def draw_buttons(self, context, layout):
        self._set_layout_enabled(context, layout)

        layout.prop(self, "fps")
        layout.prop(self, "output_frame_delay")
        layout.prop(self, "output_precision")

        layout.separator()

        for export_attr, label, name_attr in self.field_rows:
            self._draw_field_row(layout, export_attr, label, name_attr)

        layout.separator()

        layout.prop(self, "output_path")

        layout.separator()

        disable_reason = self._bake_disable_reason()
        is_free_bake = (
            bake_main.output_node_has_baked_data(self)
            and not solver_status.bake_running
        )

        layout.prop(self, "bake_preview")

        button_row = layout.row()
        button_row.enabled = (
            disable_reason is None
            and not solver_status.bake_running
            and not solver_status.preview_running
        )
        if is_free_bake:
            button_row.operator(
                "continuum_flow.output_free_bake_button", text="Free Bake", icon="TRASH"
            )
        else:
            button_row.operator(
                "continuum_flow.output_bake_button", text="Bake", icon="RENDER_STILL"
            )

        if disable_reason is not None:
            layout.label(text=disable_reason, icon="INFO")
        elif solver_status.bake_running:
            layout.label(text="Bake is running", icon="INFO")
        elif solver_status.preview_running:
            layout.label(text="Stop the live preview before baking", icon="INFO")
