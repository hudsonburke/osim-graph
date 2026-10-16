from pathlib import Path

import polars as pl
import pytest

from osimpy.io.forces import transform_forceplate_wrenches


from osimpy.io import sto as sto_module


def load_sto_module():
    return sto_module


def write_sto(tmp_path: Path, name: str, contents: str) -> Path:
    path = tmp_path / name
    path.write_text(contents, encoding="utf-8")
    return path


def test_sto_to_df_reads_conventional_sto_metadata(tmp_path):
    module = load_sto_module()
    path = write_sto(
        tmp_path,
        "classic.sto",
        """Inverse Dynamics Generalized Forces
version=1
nRows=2
nColumns=3
inDegrees=no
endheader
time\thip_flexion\tknee_angle
0.0\t1.0\t2.0
0.1\t3.0\t4.0
""",
    )

    df, metadata = module.sto_to_df(path)

    assert isinstance(metadata, module.STOMetadata)
    assert metadata.name == "Inverse Dynamics Generalized Forces"
    assert metadata.version == 1
    assert metadata.nRows == 2
    assert metadata.nColumns == 3
    assert metadata.inDegrees == "no"
    assert metadata.extra == {}
    assert df.columns == ["time", "hip_flexion", "knee_angle"]
    assert df.shape == (2, 3)


def test_sto_to_df_reads_moco_metadata_into_extra(tmp_path):
    module = load_sto_module()
    path = write_sto(
        tmp_path,
        "moco_solution.sto",
        """inDegrees=no
num_controls=2
num_derivatives=0
num_input_controls=0
num_iterations=611
num_multipliers=0
num_parameters=0
num_slacks=0
num_states=3
objective=0.009539
solver_duration=4787.070201
status=Solve_Succeeded
success=true
DataType=double
version=3
OpenSimVersion=4.5.2
endheader
time\t/state_1\t/state_2\t/state_3\t/control_1\t/control_2
0.0\t1\t2\t3\t4\t5
0.1\t6\t7\t8\t9\t10
""",
    )

    df, metadata = module.sto_to_df(path)

    assert isinstance(metadata, module.STOMetadata)
    assert metadata.name == ""
    assert metadata.version == 3
    assert metadata.nRows == 2
    assert metadata.nColumns == 6
    assert metadata.inDegrees == "no"
    assert metadata.extra["num_states"] == "3"
    assert metadata.extra["num_controls"] == "2"
    assert metadata.extra["status"] == "Solve_Succeeded"
    assert metadata.extra["success"] == "true"
    assert metadata.extra["OpenSimVersion"] == "4.5.2"
    assert df.columns == [
        "time",
        "/state_1",
        "/state_2",
        "/state_3",
        "/control_1",
        "/control_2",
    ]
    assert df.shape == (2, 6)


def test_df_to_sto_roundtrip_preserves_extra_metadata(tmp_path):
    module = load_sto_module()
    df = pl.DataFrame({"time": [0.0, 0.1], "value": [1.0, 2.0]})
    metadata = module.STOMetadata(
        version=3,
        inDegrees="no",
        extra={"num_states": "1", "status": "Solve_Succeeded"},
    )

    output_path = tmp_path / "roundtrip.sto"
    module.df_to_sto(output_path, df, metadata=metadata)

    written = output_path.read_text(encoding="utf-8")
    assert "version=3" in written
    assert "nRows=2" in written
    assert "nColumns=2" in written
    assert "num_states=1" in written
    assert "status=Solve_Succeeded" in written
    assert "nRows=None" not in written
    assert "nColumns=None" not in written

    roundtrip_df, roundtrip_metadata = module.sto_to_df(output_path)
    assert roundtrip_df.shape == (2, 2)
    assert roundtrip_metadata.nRows == 2
    assert roundtrip_metadata.nColumns == 2
    assert roundtrip_metadata.extra["num_states"] == "1"
    assert roundtrip_metadata.extra["status"] == "Solve_Succeeded"


def test_sto_to_df_preserves_legitimate_column_prefixes(tmp_path):
    module = load_sto_module()
    path = write_sto(
        tmp_path,
        "column_prefix.sto",
        """version=1
endheader
time\tcolumn_1\tcolumn_2
0.0\t1.0\t2.0
0.1\t3.0\t4.0
""",
    )

    df, metadata = module.sto_to_df(path)

    assert df.columns == ["time", "column_1", "column_2"]
    assert df.shape == (2, 3)
    assert metadata.nColumns == 3


def test_forceplate_reshape_preserves_null_channels_and_sample_order():
    module = load_sto_module()
    samples = pl.DataFrame({
        "frame": [43, 41, 41, 43],
        "time": [0.43, 0.41, 0.41, 0.43],
        "fp_name": ["B", "B", "A", "A"],
        "variable": ["force", "force", "cop", "moment"],
        "axis": ["x", "x", "z", "y"],
        "value": [30.0, 10.0, 4.0, float("nan")],
    })
    wide, plates = module.forceplates_to_mot_dataframe(samples)
    assert plates == ["A", "B"]
    assert wide["time"].to_list() == [0.41, 0.43]
    assert wide["B_force_x"].to_list() == [10.0, 30.0]
    assert wide["A_cop_z"].to_list() == [4.0, None]
    assert wide["A_moment_y"].is_nan().to_list() == [None, True]
    assert wide["B_cop_x"].to_list() == [None, None]
    assert wide.columns == [
        "time",
        *[f"{plate}_{variable}_{axis}" for plate in plates
          for variable in ("force", "moment", "cop") for axis in ("x", "y", "z")],
    ]


def test_forceplate_reshape_empty_input():
    df = pl.DataFrame(schema={
        "frame": pl.Int64, "time": pl.Float64, "fp_name": pl.String,
        "variable": pl.String, "axis": pl.String, "value": pl.Float64,
    })
    wide, plates = sto_module.forceplates_to_mot_dataframe(df)
    assert plates == []
    assert wide.schema == {"time": pl.Float64}
    assert wide.height == 0


def wrench_samples():
    return pl.DataFrame([
        {
            "frame": frame, "time": time, "fp_name": "plate",
            "variable": variable, "axis": axis, "value": value,
        }
        for frame, time in ((43, 0.43), (41, 0.41))
        for variable, vector in (
            ("force", (2.0, 3.0, 5.0)),
            ("cop", (110.0, 220.0, 330.0)),
            ("moment", (700.0, 800.0, 900.0)),
        )
        for axis, value in zip(("x", "y", "z"), vector)
    ])


def normalize_wrench(samples, axes=("x", "z", "-y")):
    return transform_forceplate_wrenches(
        samples, axes=axes, force_scale=2.0, position_scale=0.001,
        moment_scale=0.001, moment_origins={"plate": (10.0, 20.0, 30.0)},
    )


@pytest.mark.parametrize("axes, expected_force, expected_cop, expected_torque, origin, moment", [
    (
        ("x", "z", "-y"), (4.0, 10.0, -6.0), (0.11, 0.33, -0.22),
        (0.5, 1.1, -0.6), (0.01, 0.03, -0.02), (0.7, 0.9, -0.8),
    ),
    (
        ("-x", "y", "z"), (-4.0, 6.0, 10.0), (-0.11, 0.22, 0.33),
        (0.5, -0.6, -1.1), (-0.01, 0.02, 0.03), (0.7, -0.8, -0.9),
    ),
])
def test_wrench_si_translation_preserves_origin_moment_under_signed_axes(
    axes, expected_force, expected_cop, expected_torque, origin, moment,
):
    samples = wrench_samples()
    output = normalize_wrench(samples, axes)
    assert output.select("frame", "time", "fp_name", "variable").equals(
        samples.select("frame", "time", "fp_name", "variable")
    )
    for frame in (43, 41):
        vectors = {
            variable: tuple(
                output.filter(
                    (pl.col("frame") == frame)
                    & (pl.col("variable") == variable)
                    & (pl.col("axis") == axis)
                )["value"].item()
                for axis in ("x", "y", "z")
            )
            for variable in ("force", "cop", "moment")
        }
        assert vectors["force"] == pytest.approx(expected_force)
        assert vectors["cop"] == pytest.approx(expected_cop)
        assert vectors["moment"] == pytest.approx(expected_torque)
        offset = tuple(cop - reference for cop, reference in zip(vectors["cop"], origin))
        force = vectors["force"]
        cross = (
            offset[1] * force[2] - offset[2] * force[1],
            offset[2] * force[0] - offset[0] * force[2],
            offset[0] * force[1] - offset[1] * force[0],
        )
        assert tuple(torque + shift for torque, shift in zip(vectors["moment"], cross)) == pytest.approx(moment)


def test_wrench_missing_force_channel_remains_absent_and_propagates_to_dependent_torques():
    samples = wrench_samples().filter(
        ~((pl.col("variable") == "force") & (pl.col("axis") == "z"))
    )
    output = normalize_wrench(samples)
    assert output.height == samples.height
    assert output.filter((pl.col("variable") == "force") & (pl.col("axis") == "y")).is_empty()
    assert output.filter(
        (pl.col("variable") == "moment") & pl.col("axis").is_in(["x", "z"])
    )["value"].null_count() == 4
    assert output.filter(
        (pl.col("variable") == "moment") & (pl.col("axis") == "y")
    )["value"].to_list() == pytest.approx([1.1, 1.1])


@pytest.mark.parametrize("gap", [None, float("nan")])
def test_wrench_coordinate_gaps_only_affect_dependent_torque_components(gap):
    samples = wrench_samples().with_columns(
        pl.when((pl.col("variable") == "cop") & (pl.col("axis") == "x"))
        .then(pl.lit(gap, dtype=pl.Float64)).otherwise(pl.col("value")).alias("value")
    )
    output = normalize_wrench(samples)
    dependent = output.filter(
        (pl.col("variable") == "moment") & pl.col("axis").is_in(["y", "z"])
    )["value"]
    cop = output.filter(
        (pl.col("variable") == "cop") & (pl.col("axis") == "x")
    )["value"]
    if gap is None:
        assert dependent.null_count() == 4
        assert cop.null_count() == 2
    else:
        assert dependent.is_nan().all()
        assert cop.is_nan().all()
    assert output.filter(
        (pl.col("variable") == "moment") & (pl.col("axis") == "x")
    )["value"].to_list() == pytest.approx([0.5, 0.5])


def test_wrench_requires_reference_origin_for_every_present_plate():
    with pytest.raises(ValueError, match="Missing moment origins.*plate"):
        transform_forceplate_wrenches(
            wrench_samples(), axes=("x", "y", "z"), force_scale=1.0,
            position_scale=0.001, moment_scale=0.001, moment_origins={},
        )


@pytest.mark.parametrize("axes, expected_force, expected_point, expected_moment", [
    (("x", "z", "-y"), (4., 10., -6.), (.01, .03, -.02), (.7, .9, -.8)),
    (("-x", "y", "z"), (-4., 6., 10.), (-.01, .02, .03), (.7, -.8, -.9)),
])
@pytest.mark.parametrize("gap", [None, float("nan")])
def test_wrench_origin_reference_does_not_depend_on_measured_cop(
    axes, expected_force, expected_point, expected_moment, gap,
):
    samples = wrench_samples().with_columns(
        pl.when(pl.col("variable") == "cop").then(pl.lit(gap, dtype=pl.Float64))
        .otherwise(pl.col("value")).alias("value")
    )
    output = transform_forceplate_wrenches(
        samples, axes=axes, force_scale=2., position_scale=.001,
        moment_scale=.001, moment_origins={"plate": (10., 20., 30.)},
        point_reference="moment_origin",
    )
    assert output.select("frame", "time", "fp_name", "variable").equals(
        samples.select("frame", "time", "fp_name", "variable")
    )
    for variable, expected in (
        ("force", expected_force), ("cop", expected_point), ("moment", expected_moment),
    ):
        for axis, value in zip(("x", "y", "z"), expected):
            assert output.filter(
                (pl.col("variable") == variable) & (pl.col("axis") == axis)
            )["value"].to_list() == pytest.approx([value, value])


def test_wrench_origin_reference_retains_force_and_moment_gaps_and_absent_rows():
    samples = wrench_samples().filter(
        ~((pl.col("variable") == "force") & (pl.col("axis") == "z"))
    ).with_columns(
        pl.when((pl.col("variable") == "moment") & (pl.col("axis") == "x"))
        .then(pl.lit(float("nan"))).otherwise(pl.col("value")).alias("value")
    )
    output = transform_forceplate_wrenches(
        samples, axes=("x", "z", "-y"), force_scale=2., position_scale=.001,
        moment_scale=.001, moment_origins={"plate": (10., 20., 30.)},
        point_reference="moment_origin",
    )
    assert output.height == samples.height
    assert output.filter((pl.col("variable") == "force") & (pl.col("axis") == "y")).is_empty()
    assert output.filter(
        (pl.col("variable") == "moment") & (pl.col("axis") == "x")
    )["value"].is_nan().all()
    assert output.filter(
        (pl.col("variable") == "moment") & (pl.col("axis") == "y")
    )["value"].to_list() == pytest.approx([.9, .9])


def test_wrench_rejects_unknown_point_reference():
    with pytest.raises(ValueError, match="point_reference"):
        transform_forceplate_wrenches(
            wrench_samples(), axes=("x", "y", "z"), force_scale=1.,
            position_scale=.001, moment_scale=.001,
            moment_origins={"plate": (10., 20., 30.)}, point_reference="unknown",
        )


@pytest.mark.parametrize("dtype", [pl.Categorical, pl.Enum(["plate"])])
def test_wrench_transform_preserves_categorical_plate_name_dtype(dtype):
    samples = wrench_samples().with_columns(pl.col("fp_name").cast(dtype))

    actual = normalize_wrench(samples)
    expected = normalize_wrench(wrench_samples())

    assert actual.schema["fp_name"] == dtype
    assert actual.select("frame", "variable", "axis", "value").equals(
        expected.select("frame", "variable", "axis", "value")
    )
