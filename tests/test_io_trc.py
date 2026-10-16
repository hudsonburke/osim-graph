
import polars as pl
from polars.testing import assert_frame_equal
import pytest


from osimpy.io import trc as trc_module


@pytest.fixture
def trc():
    return trc_module


def marker_frame(count):
    return pl.DataFrame({
        "Frame#": pl.Series(range(41, 41 + count), dtype=pl.Int64),
        "Time": pl.Series([2.0 + i / 100 for i in range(count)], dtype=pl.Float64),
        **{
            f"{name}_{axis}": pl.Series(
                [float(i + j) for i in range(count)], dtype=pl.Float64
            )
            for j, (name, axis) in enumerate(
                (name, axis) for name in ["R hip", "L:ankle"] for axis in ("x", "y", "z")
            )
        },
    })


def metadata_for(trc, count):
    return trc.TRCMetadata(
        name="original acquisition.trc",
        PathFileType=4,
        DataRate=100,
        CameraRate=200,
        NumFrames=count,
        NumMarkers=2,
        Units="mm",
        OrigDataRate=400,
        OrigDataStartFrame=41,
        OrigNumFrames=1000,
        MarkerNames=["R hip", "L:ankle"],
    )


@pytest.mark.parametrize("count", [0, 1, 2, 7])
def test_trc_roundtrip_preserves_every_sample_and_explicit_metadata(tmp_path, trc, count):
    df = marker_frame(count)
    metadata = metadata_for(trc, count)
    output = tmp_path / "renamed.trc"

    trc.df_to_trc(output, df, metadata, precision=8)
    recovered, recovered_metadata = trc.trc_to_df(output)

    assert_frame_equal(recovered, df)
    assert recovered_metadata.model_dump() == metadata.model_dump()

@pytest.mark.parametrize("marker_names", [[" hip "], ["hip", "hip "]])
def test_trc_roundtrip_preserves_marker_label_whitespace(tmp_path, trc, marker_names):
    df = pl.DataFrame({
        "Frame#": pl.Series([41], dtype=pl.Int64),
        "Time": pl.Series([2.0], dtype=pl.Float64),
        **{
            f"{name}_{axis}": [float(index)]
            for index, (name, axis) in enumerate(
                (name, axis)
                for name in marker_names
                for axis in ("x", "y", "z")
            )
        },
    })
    metadata = trc.TRCMetadata(
        name="whitespace labels.trc",
        DataRate=100,
        CameraRate=200,
        NumFrames=1,
        NumMarkers=len(marker_names),
        Units="mm",
        MarkerNames=marker_names,
    )
    path = tmp_path / "whitespace-labels.trc"

    trc.df_to_trc(path, df, metadata)
    recovered, recovered_metadata = trc.trc_to_df(path)

    assert_frame_equal(recovered, df)
    assert recovered_metadata.MarkerNames == marker_names


@pytest.mark.parametrize("separator", ["\n", ""])
def test_trc_reader_reads_conventional_header_and_coordinate_gaps(tmp_path, trc, separator):
    path = tmp_path / "conventional.trc"
    path.write_text(
        "PathFileType\t4\t(X/Y/Z)\tinput.trc\n"
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n"
        "100\t200\t3\t2\tm\t400\t51\t90\n"
        "Frame#\tTime\tR hip\t\t\tL:ankle\t\t\t\n"
        "\t\tX1\tY1\tZ1\tX2\tY2\tZ2\t\n"
        + separator
        + "51\t1.25\t1\t\t3\t4\t5\t6\t\n"
        "52\t1.26\t\t\t\t7\t8\t\n"
        "53\t1.27\t9\t10\t11\n",
        encoding="utf-8",
    )

    df, metadata = trc.trc_to_df(path)
    assert df["Frame#"].to_list() == [51, 52, 53]
    assert df["Time"].to_list() == [1.25, 1.26, 1.27]
    assert df["R hip_y"].to_list() == [None, None, 10.0]
    assert df["L:ankle_z"].to_list() == [6.0, None, None]
    assert metadata.MarkerNames == ["R hip", "L:ankle"]
    assert metadata.Units == "m"
    assert (metadata.DataRate, metadata.CameraRate, metadata.OrigDataRate) == (100, 200, 400)
    assert (metadata.OrigDataStartFrame, metadata.OrigNumFrames) == (51, 90)

    output = tmp_path / "gaps.trc"
    trc.df_to_trc(output, df, metadata)
    roundtrip_df, roundtrip_metadata = trc.trc_to_df(output)
    assert_frame_equal(roundtrip_df, df)
    assert roundtrip_metadata.model_dump() == metadata.model_dump()


def test_trc_writer_requires_explicit_physical_metadata(tmp_path, trc):
    output = tmp_path / "unknown-units.trc"
    with pytest.raises(ValueError, match="requires TRCMetadata.*physical Units"):
        trc.df_to_trc(output, marker_frame(2))
    assert not output.exists()


@pytest.mark.parametrize("changes, message", [
    ({"Units": ""}, "Units"),
    ({"Units": " "}, "Units must specify physical"),
    ({"DataRate": 0}, "DataRate"),
    ({"NumMarkers": 3}, "NumMarkers 3 does not match"),
    ({"MarkerNames": ["hip", "hip"]}, "MarkerNames must be unique"),
    ({"MarkerNames": ["hip", ""]}, "MarkerNames must be nonempty"),
])
def test_trc_invalid_metadata_reports_actionable_field(trc, changes, message):
    values = metadata_for(trc, 2).model_dump()
    values.update(changes)
    with pytest.raises(ValueError, match=message):
        trc.TRCMetadata(**values)


def test_trc_writer_rejects_sample_count_and_label_mismatch_before_writing(tmp_path, trc):
    output = tmp_path / "invalid.trc"
    with pytest.raises(ValueError, match="NumFrames=3.*height 2"):
        trc.df_to_trc(output, marker_frame(2), metadata_for(trc, 3))
    with pytest.raises(ValueError, match="columns must match metadata in order"):
        trc.df_to_trc(output, marker_frame(2).rename({"R hip_x": "other_x"}), metadata_for(trc, 2))
    assert not output.exists()

def test_trc_writer_applies_rotation_to_each_marker_triplet(tmp_path, trc):
    df = marker_frame(1)
    output = tmp_path / "rotated.trc"
    rotation = ((0, -1, 0), (1, 0, 0), (0, 0, 1))

    trc.df_to_trc(output, df, metadata_for(trc, 1), rotation=rotation)
    rotated, _ = trc.trc_to_df(output)

    assert rotated.select("R hip_x", "R hip_y", "R hip_z").row(0) == (-1.0, 0.0, 2.0)
    assert rotated.select("L:ankle_x", "L:ankle_y", "L:ankle_z").row(0) == (-4.0, 3.0, 5.0)


def test_trc_reader_rejects_incorrect_header_sample_count(tmp_path, trc):
    path = tmp_path / "truncated.trc"
    path.write_text(metadata_for(trc, 2).header + "\n\n41\t2.0\t1\t2\t3\t4\t5\t6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="NumFrames=2, but read 1 data rows"):
        trc.trc_to_df(path)


def test_marker_reshape_preserves_gaps_frames_and_signed_components(trc):
    markers = pl.DataFrame({
        "frame": [43, 41, 41],
        "time": [0.43, 0.41, 0.41],
        "marker_name": ["B", "B", "A"],
        "x": [3.0, 1.0, 4.0],
        "y": [None, 2.0, float("nan")],
        "z": [9.0, None, 6.0],
    })
    wide = trc.markers_to_trc_dataframe(markers, axes=("x", "z", "-y"))
    assert wide.columns == ["Frame#", "Time", "A_x", "A_y", "A_z", "B_x", "B_y", "B_z"]
    assert wide["Frame#"].to_list() == [41, 43]
    assert wide["A_x"].to_list() == [4.0, None]
    assert wide["A_y"].to_list() == [6.0, None]
    assert wide["A_z"].is_nan().to_list() == [True, None]
    assert wide["B_x"].to_list() == [1.0, 3.0]
    assert wide["B_y"].to_list() == [None, 9.0]
    assert wide["B_z"].to_list() == [-2.0, None]


@pytest.mark.parametrize("axes", [("x", "x", "z"), ("x", "z"), ("x", "+y", "z")])
def test_marker_reshape_rejects_nonpermutation(trc, axes):
    with pytest.raises(ValueError, match="signed permutation"):
        trc.markers_to_trc_dataframe(pl.DataFrame(), axes=axes)


@pytest.mark.parametrize("count", [0, 2])
def test_metadata_factory_preserves_order_and_explicit_physics(trc, count):
    df = marker_frame(count)
    metadata = trc.TRCMetadata.from_dataframe(
        df, name="new.trc", data_rate=100, camera_rate=200, units="m",
    )
    assert metadata.MarkerNames == ["R hip", "L:ankle"]
    assert metadata.NumFrames == count
    assert metadata.NumMarkers == 2
    assert metadata.OrigDataStartFrame == (41 if count else 1)
    assert metadata.DataRate == 100
    assert metadata.CameraRate == 200
    assert metadata.Units == "m"


def test_metadata_factory_rejects_incomplete_triplet(trc):
    with pytest.raises(ValueError, match="triplets"):
        trc.TRCMetadata.from_dataframe(
            marker_frame(2).drop("L:ankle_z"),
            name="new.trc", data_rate=100, camera_rate=100, units="mm",
        )
