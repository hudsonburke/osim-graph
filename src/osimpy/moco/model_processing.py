from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field, FilePath, model_validator

from ..utils import rebase_model_geometry


class CoordinateReserveOptimalForceOverride(BaseModel):
    coordinate: str
    optimal_force: float


class MocoModelProcessingSettings(BaseModel):
    """Declarative options for constructing a Moco model processor."""

    replace_muscles_with_dgf: bool = True
    ignore_tendon_compliance: bool = True
    ignore_passive_fiber_forces: bool = True
    active_fiber_force_scale_width: float = 1.5
    dgf_fiber_damping: float | None = None
    reserve_optimal_force: float = 1.0
    muscle_path_set_file: FilePath | None = None
    rigid_tendon_muscle_names: list[str] = Field(default_factory=list)
    coordinate_reserve_optimal_force_overrides: list[
        CoordinateReserveOptimalForceOverride
    ] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_compatible_options(self) -> MocoModelProcessingSettings:
        rigid_names = {name for name in self.rigid_tendon_muscle_names if name}
        if rigid_names and self.ignore_tendon_compliance:
            raise ValueError(
                "ignore_tendon_compliance=True cannot be combined with "
                "rigid_tendon_muscle_names. Set ignore_tendon_compliance=False "
                "to use mixed compliant/rigid tendons."
            )
        if (
            rigid_names or self.dgf_fiber_damping is not None
        ) and not self.replace_muscles_with_dgf:
            raise ValueError(
                "rigid_tendon_muscle_names and dgf_fiber_damping require "
                "replace_muscles_with_dgf=True"
            )
        duplicate_coordinates = sorted(
            coordinate
            for coordinate in {
                override.coordinate
                for override in self.coordinate_reserve_optimal_force_overrides
            }
            if sum(
                override.coordinate == coordinate
                for override in self.coordinate_reserve_optimal_force_overrides
            ) > 1
        )
        if duplicate_coordinates:
            raise ValueError(
                "Duplicate coordinate names in coordinate_reserve_optimal_force_overrides: "
                + ", ".join(duplicate_coordinates)
            )
        return self


def write_moco_settings_snapshot(settings: BaseModel, solution_path: Path) -> Path:
    """Write the complete Pydantic settings beside a Moco solution artifact."""
    snapshot_path = Path(solution_path).with_suffix(".settings.json")
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        settings.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return snapshot_path


def validate_requested_muscle_names(requested_names: set[str], muscles) -> None:
    if not requested_names:
        return
    available_names = {
        muscles.get(index).getName() for index in range(muscles.getSize())
    }
    unknown = sorted(requested_names - available_names)
    if unknown:
        raise ValueError(
            "Unknown muscle names in rigid_tendon_muscle_names: " + ", ".join(unknown)
        )


def validate_coordinate_force_overrides(overrides, forces) -> None:
    if not overrides:
        return
    import opensim as osim

    available_coordinates: set[str] = set()

    for index in range(forces.getSize()):
        actuator = osim.CoordinateActuator.safeDownCast(forces.get(index))
        if actuator is None:
            continue
        available_coordinates.add(actuator.getCoordinate().getName())

    unknown = sorted({item.coordinate for item in overrides} - available_coordinates)
    if unknown:
        raise ValueError(
            "Unknown coordinate names in coordinate_reserve_optimal_force_overrides: "
            + ", ".join(unknown)
        )


def rewrite_external_load_paths(model_file: Path, external_loads_path: Path | None) -> None:
    if external_loads_path is None or not external_loads_path.exists():
        return

    external_loads_text = external_loads_path.read_text()
    match = re.search(r"<datafile>(.*?)</datafile>", external_loads_text)
    if match is None:
        return

    datafile = match.group(1).strip()
    absolute_datafile = (external_loads_path.parent / datafile).resolve()

    model_text = model_file.read_text()
    model_text = re.sub(r"<datafile>.*?</datafile>", f"<datafile>{absolute_datafile}</datafile>", model_text)
    data_source_name = absolute_datafile.as_posix()
    model_text = re.sub(
        r"<data_source_name>.*?</data_source_name>",
        f"<data_source_name>{data_source_name}</data_source_name>",
        model_text,
    )
    model_file.write_text(model_text)


def build_runtime_model_path(results_directory: Path, temp_model_stem: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    return results_directory / f"{temp_model_stem}_{timestamp}_runtime_model.osim"


def freeze_locked_coordinates(model) -> list[str]:
    """Remove locked mobilities while retaining their original default pose.

    Prescribed MocoInverse motion cannot coexist with redundant coordinate-lock
    constraints in native Simbody. This is a topology reduction, not unlocking:
    fixed joints become welds and locked-only CustomJoint axes become constants.
    """
    import opensim as osim

    original_state = model.initSystem()
    model.realizePosition(original_state)
    locked_coordinate_names: list[str] = []
    weld_reductions = []
    custom_reductions = []
    joints = []
    for component in model.getComponentsList():
        joint = osim.Joint.safeDownCast(component)
        if joint is not None:
            joints.append(joint)
    # Exhaust the native iterator before validation can raise; its Python
    # generator does not close cleanly when interrupted by an exception.
    for joint in joints:
        coordinates = [
            joint.get_coordinates(index) for index in range(joint.numCoordinates())
        ]
        locked = {
            coordinate.getName(): coordinate.get_default_value()
            for coordinate in coordinates
            if coordinate.get_locked()
        }
        if not locked:
            continue
        locked_coordinate_names.extend(locked)
        joint_path = joint.getAbsolutePathString()
        if len(locked) == len(coordinates):
            parent = joint.getParentFrame()
            child = joint.getChildFrame()
            parent_offset = osim.PhysicalOffsetFrame.safeDownCast(parent)
            child_offset = osim.PhysicalOffsetFrame.safeDownCast(child)
            if parent_offset is None or child_offset is None:
                raise ValueError(
                    f"Native weld replacement requires PhysicalOffsetFrame "
                    f"joint frames: {joint_path}"
                )
            parent_to_child = child.findTransformBetween(original_state, parent)
            # Native weld replacement copies only static offset properties;
            # bake the nonzero locked pose into the replacement parent offset.
            parent_transform = parent_offset.getOffsetTransform().compose(parent_to_child)
            weld_reductions.append((joint.getName(), parent_transform))
            continue
        custom_joint = osim.CustomJoint.safeDownCast(joint)
        if custom_joint is None:
            raise ValueError(
                f"Cannot freeze a partially locked {joint.getConcreteClassName()} "
                f"joint: {joint_path}"
            )
        transform = custom_joint.getSpatialTransform()
        frozen_axes = []
        for axis_index in range(6):
            axis = transform.getTransformAxis(axis_index)
            names_array = axis.getCoordinateNamesInArray()
            names = [
                names_array.get(index) for index in range(names_array.getSize())
            ]
            if not any(name in locked for name in names):
                continue
            if not all(name in locked for name in names):
                raise ValueError(
                    f"Cannot freeze TransformAxis {axis.getName()} in {joint_path}: "
                    "its function mixes locked and moving coordinates"
                )
            arguments = osim.Vector(len(names), 0.0)
            for index, name in enumerate(names):
                arguments.set(index, locked[name])
            frozen_axes.append((axis_index, axis.getFunction().calcValue(arguments)))
        surviving_coordinates = [
            coordinate.clone()
            for coordinate in coordinates
            if not coordinate.get_locked()
        ]
        custom_reductions.append(
            (joint_path, frozen_axes, surviving_coordinates)
        )

    # Validate every mixed axis before changing topology. Apply welds while
    # the original coordinates are intact, then restore their fixed poses.
    if weld_reductions:
        osim.ModOpReplaceJointsWithWelds(
            [name for name, _ in weld_reductions]
        ).operate(model, "")
        for name, parent_transform in weld_reductions:
            joint = model.updJointSet().get(name)
            parent_offset = osim.PhysicalOffsetFrame.safeDownCast(joint.getParentFrame())
            parent_offset.set_translation(parent_transform.p())
            parent_offset.set_orientation(
                parent_transform.R().convertRotationToBodyFixedXYZ()
            )
    for joint_path, frozen_axes, surviving_coordinates in custom_reductions:
        joint = osim.CustomJoint.safeDownCast(model.updComponent(joint_path))
        transform = joint.updSpatialTransform()
        for axis_index, value in frozen_axes:
            axis = transform.updTransformAxis(axis_index)
            # The property setter clones; setFunction also has an adopting
            # pointer overload that is unsafe with a temporary Python owner.
            axis.set_function(osim.Constant(value))
            axis.setCoordinateNames(osim.ArrayStr())
        # CustomJoint finalization reconstructs/reorders, but does not remove
        # stale coordinates. Preserve all properties of the surviving clones.
        joint.updPropertyByName("coordinates").clear()
        for coordinate in surviving_coordinates:
            joint.append_coordinates(osim.Coordinate.safeDownCast(coordinate))
    if locked_coordinate_names:
        model.finalizeConnections()
        model.initSystem()
    return locked_coordinate_names


def build_moco_model_processor(
    *,
    model_path: Path,
    external_loads_path: Path | None,
    model_processing: MocoModelProcessingSettings,
    results_directory: Path,
    temp_model_stem: str,
) -> osim.ModelProcessor:
    import opensim as osim

    model_path = model_path.resolve()
    results_directory = results_directory.resolve()
    if external_loads_path is not None:
        external_loads_path = external_loads_path.resolve()
    muscle_path_set_file = model_processing.muscle_path_set_file
    if muscle_path_set_file is not None:
        muscle_path_set_file = Path(muscle_path_set_file).resolve()

    selected_rigid_names = {
        name for name in model_processing.rigid_tendon_muscle_names if name
    }
    coordinate_overrides = model_processing.coordinate_reserve_optimal_force_overrides
    requires_materialized_model = bool(
        selected_rigid_names
        or model_processing.dgf_fiber_damping is not None
        or coordinate_overrides
    )

    mp = osim.ModelProcessor(str(model_path))
    if external_loads_path is not None:
        mp.append(osim.ModOpAddExternalLoads(str(external_loads_path)))
    if model_processing.replace_muscles_with_dgf:
        mp.append(osim.ModOpReplaceMusclesWithDeGrooteFregly2016())
        if not model_processing.ignore_tendon_compliance:
            mp.append(osim.ModOpUseImplicitTendonComplianceDynamicsDGF())
    if model_processing.ignore_tendon_compliance:
        mp.append(osim.ModOpIgnoreTendonCompliance())
    if model_processing.ignore_passive_fiber_forces:
        mp.append(osim.ModOpIgnorePassiveFiberForcesDGF())
    if model_processing.active_fiber_force_scale_width != 1.0:
        mp.append(
            osim.ModOpScaleActiveFiberForceCurveWidthDGF(
                model_processing.active_fiber_force_scale_width
            )
        )
    if muscle_path_set_file is not None:
        mp.append(osim.ModOpReplacePathsWithFunctionBasedPaths(str(muscle_path_set_file)))
    mp.append(osim.ModOpAddReserves(model_processing.reserve_optimal_force))

    if not requires_materialized_model:
        return mp

    runtime_model = mp.process()
    runtime_model.initSystem()
    muscles = runtime_model.updMuscles()
    forces = runtime_model.updForceSet()

    validate_requested_muscle_names(selected_rigid_names, muscles)
    validate_coordinate_force_overrides(coordinate_overrides, forces)

    for index in range(muscles.getSize()):
        muscle = muscles.get(index)
        dgf = osim.DeGrooteFregly2016Muscle.safeDownCast(muscle)
        if dgf is None:
            continue
        if model_processing.dgf_fiber_damping is not None:
            dgf.set_fiber_damping(model_processing.dgf_fiber_damping)
        if muscle.getName() in selected_rigid_names:
            dgf.set_ignore_tendon_compliance(True)

    override_map = {
        item.coordinate: item.optimal_force
        for item in coordinate_overrides
    }
    for index in range(forces.getSize()):
        actuator = osim.CoordinateActuator.safeDownCast(forces.get(index))
        if actuator is None:
            continue
        coordinate_name = actuator.getCoordinate().getName()
        override_force = override_map.get(coordinate_name)
        if override_force is not None:
            actuator.setOptimalForce(override_force)

    results_directory.mkdir(parents=True, exist_ok=True)
    temp_model_path = build_runtime_model_path(results_directory, temp_model_stem)
    runtime_model.printToXML(str(temp_model_path))
    rebase_model_geometry(model_path, temp_model_path)
    rewrite_external_load_paths(temp_model_path, external_loads_path)
    return osim.ModelProcessor(str(temp_model_path))
