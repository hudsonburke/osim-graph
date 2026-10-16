import json
import importlib.util
import sys
import types
from pathlib import Path
from xml.etree import ElementTree

import pytest
import math


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
MODULE_PATH = SRC_ROOT / "osimpy" / "moco" / "model_processing.py"


class FakeModOp:
    def __init__(self, *args):
        self.args = args


class FakeCoordinate:
    def __init__(self, name):
        self._name = name

    def getName(self):
        return self._name


class FakeCoordinateActuator:
    def __init__(self, coordinate_name):
        self.coordinate = FakeCoordinate(coordinate_name)

    def getCoordinate(self):
        return self.coordinate


    @staticmethod
    def safeDownCast(obj):
        return obj if isinstance(obj, FakeCoordinateActuator) else None


class FakeMuscle:
    def __init__(self, name):
        self._name = name

    def getName(self):
        return self._name


class FakeCollection:
    def __init__(self, items):
        self._items = items

    def getSize(self):
        return len(self._items)

    def get(self, index):
        return self._items[index]


class FakeModel:
    def __init__(self):
        self.muscles = FakeCollection([FakeMuscle("R_GS"), FakeMuscle("L_GS")])
        self.forces = FakeCollection([
            FakeCoordinateActuator("sacrum_y"),
            FakeCoordinateActuator("hip_r_flx"),
        ])

    def initSystem(self):
        return None

    def updMuscles(self):
        return self.muscles

    def updForceSet(self):
        return self.forces



class FakeModelProcessor:
    def __init__(self, path):
        self.path = path
        self.ops = []
        self.model = FakeModel()

    def append(self, op):
        self.ops.append(op)

    def process(self):
        return self.model


def load_module(monkeypatch):
    opensim = types.ModuleType("opensim")
    opensim.ModelProcessor = FakeModelProcessor
    opensim.ModOpAddExternalLoads = type("ModOpAddExternalLoads", (FakeModOp,), {})
    opensim.ModOpReplaceMusclesWithDeGrooteFregly2016 = type(
        "ModOpReplaceMusclesWithDeGrooteFregly2016", (FakeModOp,), {}
    )
    opensim.ModOpUseImplicitTendonComplianceDynamicsDGF = type(
        "ModOpUseImplicitTendonComplianceDynamicsDGF", (FakeModOp,), {}
    )
    opensim.ModOpIgnoreTendonCompliance = type("ModOpIgnoreTendonCompliance", (FakeModOp,), {})
    opensim.ModOpIgnorePassiveFiberForcesDGF = type(
        "ModOpIgnorePassiveFiberForcesDGF", (FakeModOp,), {}
    )
    opensim.ModOpScaleActiveFiberForceCurveWidthDGF = type(
        "ModOpScaleActiveFiberForceCurveWidthDGF", (FakeModOp,), {}
    )
    opensim.ModOpReplacePathsWithFunctionBasedPaths = type(
        "ModOpReplacePathsWithFunctionBasedPaths", (FakeModOp,), {}
    )
    opensim.ModOpAddReserves = type("ModOpAddReserves", (FakeModOp,), {})
    opensim.CoordinateActuator = FakeCoordinateActuator
    monkeypatch.setitem(sys.modules, "opensim", opensim)

    spec = importlib.util.spec_from_file_location("osimpy.moco.model_processing", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "osimpy.moco.model_processing", module)
    spec.loader.exec_module(module)
    return module


def test_build_model_processor_rejects_unknown_rigid_tendon_name(tmp_path, monkeypatch):
    module = load_module(monkeypatch)

    try:
        module.build_moco_model_processor(
            model_path=tmp_path / "model.osim",
            external_loads_path=None,
            model_processing=module.MocoModelProcessingSettings(
                replace_muscles_with_dgf=True,
                ignore_tendon_compliance=False,
                rigid_tendon_muscle_names=["BAD_NAME"],
            ),
            results_directory=tmp_path,
            temp_model_stem="demo",
        )
    except ValueError as exc:
        assert "BAD_NAME" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unknown rigid tendon name")


def test_model_processing_settings_reject_duplicate_coordinate_overrides(
    tmp_path, monkeypatch
):
    module = load_module(monkeypatch)

    with pytest.raises(ValueError, match="Duplicate coordinate names"):
        module.MocoModelProcessingSettings(
            coordinate_reserve_optimal_force_overrides=[
                module.CoordinateReserveOptimalForceOverride(
                    coordinate="sacrum_y", optimal_force=3.0
                ),
                module.CoordinateReserveOptimalForceOverride(
                    coordinate="sacrum_y", optimal_force=4.0
                ),
            ]
        )


@pytest.mark.parametrize(
    "settings, message",
    [
        (
            {
                "replace_muscles_with_dgf": False,
                "dgf_fiber_damping": 0.01,
            },
            "dgf_fiber_damping require",
        ),
        (
            {
                "replace_muscles_with_dgf": False,
                "ignore_tendon_compliance": False,
                "rigid_tendon_muscle_names": ["left"],
            },
            "rigid_tendon_muscle_names and dgf_fiber_damping require",
        ),
        (
            {
                "rigid_tendon_muscle_names": ["left"],
                "ignore_tendon_compliance": True,
            },
            "cannot be combined",
        ),
    ],
)
def test_model_processing_settings_reject_incompatible_options(
    monkeypatch, settings, message
):
    module = load_module(monkeypatch)

    with pytest.raises(ValueError, match=message):
        module.MocoModelProcessingSettings(**settings)


def test_task_settings_preserve_distinct_reserve_force_defaults(tmp_path):
    from osimpy.moco.inverse import MocoInverseSettings
    from osimpy.moco.track import MocoTrackSettings

    model_path = tmp_path / "model.osim"
    coordinates_path = tmp_path / "coordinates.mot"
    model_path.touch()
    coordinates_path.touch()

    inverse = MocoInverseSettings(
        model_path=model_path,
        coordinates_path=coordinates_path,
    )
    track = MocoTrackSettings(
        model_path=model_path,
        coordinates_path=coordinates_path,
    )

    assert inverse.model_processing.reserve_optimal_force == 1.0
    assert track.model_processing.reserve_optimal_force == 0.1
    assert inverse.model_dump(mode="json")["model_processing"]["reserve_optimal_force"] == 1.0
    assert track.model_dump(mode="json")["model_processing"]["reserve_optimal_force"] == 0.1



@pytest.fixture
def native_slider_model(tmp_path):
    osim = pytest.importorskip("opensim")
    source_directory = tmp_path / "source"
    geometry_directory = source_directory / "Geometry"
    geometry_directory.mkdir(parents=True)
    mesh = geometry_directory / "slider.stl"
    mesh.write_text(
        "solid slider\nfacet normal 0 0 1\nouter loop\n"
        "vertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\n"
        "endloop\nendfacet\nendsolid slider\n",
        encoding="utf-8",
    )
    model = osim.Model()
    model.setName("muscle_slider")
    model.setGravity(osim.Vec3(0))
    body = osim.Body("slider", 1.0, osim.Vec3(0), osim.Inertia(0.001))
    body.attachGeometry(osim.Mesh("Geometry/slider.stl"))
    joint = osim.SliderJoint(
        "slider_joint", model.getGround(), osim.Vec3(0), osim.Vec3(0),
        body, osim.Vec3(0), osim.Vec3(0),
    )
    coordinate = joint.updCoordinate()
    coordinate.setName("position")
    coordinate.setDefaultValue(0.3)
    coordinate.setRangeMin(0.25)
    coordinate.setRangeMax(0.4)
    model.addBody(body)
    model.addJoint(joint)
    for name in ("left", "right"):
        muscle = osim.Millard2012EquilibriumMuscle(name, 100.0, 0.1, 0.2, 0.0)
        muscle.addNewPathPoint("origin", model.getGround(), osim.Vec3(0))
        muscle.addNewPathPoint("insertion", body, osim.Vec3(0))
        model.addForce(muscle)
    model.finalizeConnections()
    path = source_directory / "slider.osim"
    model.printToXML(str(path))
    return osim, path, mesh
@pytest.mark.parametrize(
    "damping,rigid_names,ignore_compliance,implicit_count",
    [
        (None, [], False, 2),
        (0.01, [], False, 2),
        (0.01, ["left"], False, 1),
        (0.01, [], True, 0),
    ],
)
def test_native_model_processor_preserves_tendon_dynamics_and_source(
    tmp_path, native_slider_model, damping, rigid_names, ignore_compliance,
    implicit_count,
):
    from osimpy.moco.model_processing import (
        CoordinateReserveOptimalForceOverride,
        MocoModelProcessingSettings,
        build_moco_model_processor,
    )

    osim, source, mesh = native_slider_model
    source_bytes = source.read_bytes()
    processor = build_moco_model_processor(
        model_path=source,
        external_loads_path=None,
        model_processing=MocoModelProcessingSettings(
            replace_muscles_with_dgf=True,
            ignore_tendon_compliance=ignore_compliance,
            ignore_passive_fiber_forces=True,
            active_fiber_force_scale_width=1.5,
            reserve_optimal_force=0.1,
            rigid_tendon_muscle_names=rigid_names,
            dgf_fiber_damping=damping,
            coordinate_reserve_optimal_force_overrides=[
                CoordinateReserveOptimalForceOverride(
                    coordinate="position", optimal_force=0.7
                )
            ] if damping is not None else [],
        ),
        results_directory=tmp_path / "results",
        temp_model_stem="slider",
    )
    model = processor.process()
    model.initSystem()
    for index in range(model.getMuscles().getSize()):
        muscle = osim.DeGrooteFregly2016Muscle.safeDownCast(model.getMuscles().get(index))
        assert muscle is not None
        assert muscle.get_ignore_tendon_compliance() == (
            ignore_compliance or muscle.getName() in rigid_names
        )
        if damping is not None:
            assert muscle.get_fiber_damping() == pytest.approx(damping)
    problem = osim.MocoProblem()
    problem.setModelProcessor(processor)
    problem.setTimeBounds(0, 0.1)
    # Native auxiliary residuals distinguish implicit dynamics from explicit
    # compliant tendons, not merely an operator name or echoed setter value.
    rep = problem.createRep()
    assert rep.getNumImplicitAuxiliaryResiduals() == implicit_count
    assert source.read_bytes() == source_bytes
    if damping is not None:
        runtime_models = list((tmp_path / "results").glob("*_runtime_model.osim"))
        assert len(runtime_models) == 1
        tree = ElementTree.parse(runtime_models[0])
        assert tree.find(".//mesh_file").text == str(mesh.resolve())
        forces = model.getForceSet()
        reserves = [
            osim.CoordinateActuator.safeDownCast(forces.get(index))
            for index in range(forces.getSize())
        ]
        reserves = [actuator for actuator in reserves if actuator is not None]
        assert len(reserves) == 1
        assert reserves[0].getOptimalForce() == pytest.approx(0.7)


def test_native_failed_inverse_preserves_diagnostic_without_success_report(
    tmp_path, monkeypatch, native_slider_model,
):
    from osimpy.moco.inverse import MocoInverseSettings
    from osimpy.moco.model_processing import MocoModelProcessingSettings

    osim, model_path, _ = native_slider_model
    coordinates = tmp_path / "coordinates.sto"
    coordinates.write_text(
        "slider\nnRows=51\nnColumns=2\ninDegrees=no\nendheader\n"
        "time\tposition\n"
        + "".join(
            f"{index * 0.01:.8f}\t{0.3 + 0.02 * (index / 50) ** 2:.8f}\n"
            for index in range(51)
        ),
        encoding="utf-8",
    )
    report_calls = []

    def unexpected_report(*args, **kwargs):
        report_calls.append((args, kwargs))
        raise AssertionError("Failed solves must not generate success reports")

    monkeypatch.setattr(osim.report, "Report", unexpected_report)
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "results"
    output.mkdir()
    normal_solution = output / "solution.sto"
    normal_solution.write_text("previous successful solution", encoding="utf-8")
    settings = MocoInverseSettings(
        model_path=model_path.relative_to(tmp_path),
        coordinates_path=coordinates.relative_to(tmp_path),
        results_directory=Path("results"),
        solution_filename="solution.sto",
        model_processing=MocoModelProcessingSettings(
            ignore_tendon_compliance=False,
            dgf_fiber_damping=0.01,
        ),
        kinematics_lowpass_cutoff_frequency=15.0,
        initial_time=0.05,
        final_time=0.45,
        mesh_interval=0.05,
        max_iterations=0,
        convergence_tolerance=1e-8,
        constraint_tolerance=1e-8,
        generate_report=True,
    )

    result = settings.run()
    settings_snapshot = json.loads(
        (output / "solution_failed.settings.json").read_text(encoding="utf-8")
    )
    assert settings_snapshot["mesh_interval"] == 0.05
    assert settings_snapshot["model_processing"]["ignore_tendon_compliance"] is False
    assert settings_snapshot["model_processing"]["dgf_fiber_damping"] == 0.01

    assert result.success is False
    assert result.solver_status == "Maximum_Iterations_Exceeded"
    assert any(result.solver_status in error for error in result.errors)
    assert result.solution_file == output / "solution_failed.sto"
    assert result.results_directory == output
    assert normal_solution.read_text(encoding="utf-8") == "previous successful solution"
    assert settings._solution.success() is False
    assert settings._solution.isSealed() is False
    frame, _ = result.load_solution()
    timestamps = frame["time"].to_list()
    assert timestamps[0] == pytest.approx(0.05)
    assert timestamps[-1] == pytest.approx(0.45)
    assert all(math.isfinite(value) for value in timestamps)
    assert not report_calls
    assert Path.cwd() == tmp_path


@pytest.fixture
def native_locked_joint_model(tmp_path):
    osim = pytest.importorskip("opensim")
    model = osim.Model()
    model.setGravity(osim.Vec3(0))
    platform = osim.Body("platform", 1.0, osim.Vec3(0), osim.Inertia(0.001))
    body = osim.Body("moving_body", 1.0, osim.Vec3(0), osim.Inertia(0.001))
    fixed_joint = osim.PinJoint(
        "fixed_joint", model.getGround(), osim.Vec3(0), osim.Vec3(0),
        platform, osim.Vec3(0), osim.Vec3(0),
    )
    fixed_joint.updCoordinate().setName("fixed_rotation")
    fixed_joint.updCoordinate().setDefaultValue(0.17)
    fixed_joint.updCoordinate().set_locked(True)
    transform = osim.SpatialTransform()
    for index, name, slope, offset in (
        (0, "locked_tilt", 2.0, 0.03),
        (1, "flexion", 1.0, 0.0),
    ):
        axis = transform.updTransformAxis(index)
        names = osim.ArrayStr()
        names.append(name)
        axis.setCoordinateNames(names)
        axis.set_function(osim.LinearFunction(slope, offset))
    mixed_joint = osim.CustomJoint(
        "mixed_joint", platform, osim.Vec3(0.1, 0, 0), osim.Vec3(0),
        body, osim.Vec3(0), osim.Vec3(0), transform,
    )
    model.addBody(platform)
    model.addBody(body)
    model.addJoint(fixed_joint)
    model.addJoint(mixed_joint)
    muscle = osim.Millard2012EquilibriumMuscle(
        "muscle", 100.0, 0.1, 0.1, 0.0
    )
    muscle.addNewPathPoint("origin", model.getGround(), osim.Vec3(0, -0.1, 0))
    muscle.addNewPathPoint("insertion", body, osim.Vec3(0.1, 0, 0))
    model.addForce(muscle)
    model.finalizeConnections()
    mixed_joint.updCoordinate(0).setDefaultValue(0.12)
    mixed_joint.updCoordinate(0).set_locked(True)
    moving = mixed_joint.updCoordinate(1)
    moving.setDefaultValue(0.15)
    moving.set_default_speed_value(0.02)
    moving.setRangeMin(-0.3)
    moving.setRangeMax(0.4)
    moving.set_clamped(True)
    model.finalizeConnections()
    source = tmp_path / "locked.osim"
    model.printToXML(str(source))
    coordinates = tmp_path / "locked_coordinates.sto"
    coordinates.write_text(
        "locked\nnRows=21\nnColumns=4\ninDegrees=no\nendheader\n"
        "time\tfixed_rotation\tlocked_tilt\tflexion\n"
        + "".join(
            f"{index * 0.01:.8f}\t0.17\t0.12\t{0.15 + index * 0.0002:.8f}\n"
            for index in range(21)
        ),
        encoding="utf-8",
    )
    return osim, source, coordinates


def test_native_inverse_freezes_locks_preserving_pose_and_prescribed_motion(
    tmp_path, native_locked_joint_model,
):
    from osimpy.moco.inverse import MocoInverseSettings
    from osimpy.moco.model_processing import MocoModelProcessingSettings

    osim, source, coordinates = native_locked_joint_model
    source_bytes = source.read_bytes()
    coordinate_bytes = coordinates.read_bytes()
    settings = MocoInverseSettings(
        model_path=source,
        coordinates_path=coordinates,
        results_directory=tmp_path / "results",
        model_processing=MocoModelProcessingSettings(
            ignore_tendon_compliance=False,
            dgf_fiber_damping=0.01,
        ),
    )
    processor = settings._build_model_processor()
    reduced = processor.process()
    original = osim.Model(str(source))
    old_state = original.initSystem()
    new_state = reduced.initSystem()
    assert original.getCoordinateSet().getSize() == 3
    assert reduced.getCoordinateSet().getSize() == 1
    moving = reduced.getCoordinateSet().get(0)
    assert moving.getName() == "flexion"
    assert moving.get_locked() is False
    assert moving.getDefaultValue() == pytest.approx(0.15)
    assert moving.get_default_speed_value() == pytest.approx(0.02)
    assert moving.getRangeMin() == pytest.approx(-0.3)
    assert moving.getRangeMax() == pytest.approx(0.4)
    assert moving.get_clamped() is True
    assert reduced.getJointSet().get("fixed_joint").getConcreteClassName() == "WeldJoint"
    # A nonzero locked rotation and a slope/intercept function must be retained,
    # not replaced by zero or by the raw locked coordinate value.
    for value in (-0.2, 0.15, 0.3):
        original.getCoordinateSet().get("flexion").setValue(old_state, value, False)
        moving.setValue(new_state, value, False)
        original.realizePosition(old_state)
        reduced.realizePosition(new_state)
        for body_name in ("platform", "moving_body"):
            old_transform = original.getBodySet().get(body_name).getTransformInGround(old_state)
            new_transform = reduced.getBodySet().get(body_name).getTransformInGround(new_state)
            assert [new_transform.p().get(index) for index in range(3)] == pytest.approx(
                [old_transform.p().get(index) for index in range(3)], abs=1e-12
            )
            assert [
                new_transform.R().asMat33().get(row, column)
                for row in range(3) for column in range(3)
            ] == pytest.approx(
                [
                    old_transform.R().asMat33().get(row, column)
                    for row in range(3) for column in range(3)
                ],
                abs=1e-12,
            )
        assert reduced.getMuscles().get(0).getLength(new_state) == pytest.approx(
            original.getMuscles().get(0).getLength(old_state), abs=1e-12
        )
    # Only the original moving coordinate receives a reserve; no new DOF or
    # actuator is introduced as an escape from the lock/prescription conflict.
    assert reduced.getForceSet().getSize() == 2
    reserve = osim.CoordinateActuator.safeDownCast(reduced.getForceSet().get(1))
    assert reserve.getCoordinate().getName() == "flexion"
    assert reserve.getOptimalForce() == pytest.approx(
        settings.model_processing.reserve_optimal_force
    )
    runtime_models = list((tmp_path / "results").glob("*_reduced_*_runtime_model.osim"))
    assert len(runtime_models) == 1
    saved = osim.Model(str(runtime_models[0]))
    saved.initSystem()
    assert saved.getCoordinateSet().getSize() == 1
    inverse = osim.MocoInverse()
    inverse.setModel(processor)
    inverse.setKinematics(osim.TableProcessor(str(coordinates)))
    inverse.set_kinematics_allow_extra_columns(True)
    inverse.set_initial_time(0.02)
    inverse.set_final_time(0.18)
    study = inverse.initialize()
    # Native initialization and problem representation build the prescribed
    # motion system that previously failed with redundant coordinate locks.
    rep = study.updProblem().createRep()
    assert rep.getNumImplicitAuxiliaryResiduals() == 1
    assert source.read_bytes() == source_bytes
    assert coordinates.read_bytes() == coordinate_bytes


def test_native_freeze_rejects_mixed_axis_without_changing_topology(
    native_locked_joint_model,
):
    from osimpy.moco.model_processing import freeze_locked_coordinates

    osim, source, _ = native_locked_joint_model
    model = osim.Model(str(source))
    joint = osim.CustomJoint.safeDownCast(model.updJointSet().get("mixed_joint"))
    axis = joint.updSpatialTransform().updTransformAxis(0)
    names = osim.ArrayStr()
    names.append("locked_tilt")
    names.append("flexion")
    axis.setCoordinateNames(names)
    function = osim.MultivariatePolynomialFunction()
    function.setDimension(2)
    function.setOrder(1)
    function.setCoefficients(osim.Vector(3, 1.0))
    axis.set_function(function)
    with pytest.raises(ValueError, match="mixes locked and moving"):
        freeze_locked_coordinates(model)
    assert model.getCoordinateSet().getSize() == 3
    assert model.getCoordinateSet().get("locked_tilt").get_locked() is True
    assert model.getJointSet().get("fixed_joint").getConcreteClassName() == "PinJoint"
