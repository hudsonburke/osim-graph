"""Read and write OpenSim's five-line, tab-delimited TRC format."""

import polars as pl
import numpy as np
import logging
from pathlib import Path
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


class TRCMetadata(BaseModel):
    name: str = ""
    # Header
    PathFileType: int = 4

    DataRate: float = Field(gt=0, allow_inf_nan=False)
    CameraRate: float = Field(gt=0, allow_inf_nan=False)
    NumFrames: int = Field(ge=0)
    NumMarkers: int = Field(ge=0)
    Units: str = Field(min_length=1)
    OrigDataRate: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    OrigDataStartFrame: int | None = None
    OrigNumFrames: int | None = Field(default=None, ge=0)

    MarkerNames: list[str]

    @model_validator(mode="after")
    def set_orig_fields(self) -> "TRCMetadata":
        if self.OrigDataRate is None:
            self.OrigDataRate = self.DataRate
        if self.OrigNumFrames is None:
            self.OrigNumFrames = self.NumFrames
        if self.OrigDataStartFrame is None:
            self.OrigDataStartFrame = 1
        return self

    @model_validator(mode="after")
    def ensure_num_markers(self) -> "TRCMetadata":
        if self.NumMarkers != len(self.MarkerNames):
            raise ValueError(
                f"NumMarkers {self.NumMarkers} does not match length of MarkerNames {len(self.MarkerNames)}"
            )
        if not self.Units.strip() or any(c in self.Units for c in "\t\r\n"):
            raise ValueError("Units must specify physical coordinate units, e.g. 'mm' or 'm'")
        if len(set(self.MarkerNames)) != len(self.MarkerNames):
            raise ValueError("MarkerNames must be unique")
        if any(not name.strip() or any(c in name for c in "\t\r\n") for name in self.MarkerNames):
            raise ValueError("MarkerNames must be nonempty labels without tabs or newlines")
        if any(c in self.name for c in "\t\r\n"):
            raise ValueError("name must not contain tabs or newlines")
        return self

    @classmethod
    def from_dataframe(
        cls,
        df: pl.DataFrame,
        *,
        name: str,
        data_rate: float,
        camera_rate: float,
        units: str,
    ) -> "TRCMetadata":
        """Derive ordered marker labels/counts; never infer physical metadata."""
        if df.columns[:2] != ["Frame#", "Time"]:
            raise ValueError("TRC columns must begin with Frame# and Time")
        coordinates = df.columns[2:]
        names = [column.removesuffix("_x") for column in coordinates[::3]]
        expected = [f"{marker}_{axis}" for marker in names for axis in ("x", "y", "z")]
        if coordinates != expected:
            raise ValueError("TRC marker columns must be ordered <marker>_x/y/z triplets")
        return cls(
            name=name,
            DataRate=data_rate,
            CameraRate=camera_rate,
            Units=units,
            NumFrames=df.height,
            NumMarkers=len(names),
            MarkerNames=names,
            OrigDataStartFrame=df["Frame#"][0] if df.height else 1,
        )

    @property
    def header(self) -> str:
        """Classic 5-line TRC header expected by OpenSim's MarkerData."""
        keys = [
            "DataRate", "CameraRate", "NumFrames", "NumMarkers", "Units",
            "OrigDataRate", "OrigDataStartFrame", "OrigNumFrames",
        ]
        values = [
            f"{self.DataRate:.12g}", f"{self.CameraRate:.12g}", self.NumFrames, self.NumMarkers,
            self.Units, f"{self.OrigDataRate:.12g}", self.OrigDataStartFrame, self.OrigNumFrames,
        ]
        marker_row = "Frame#\tTime\t" + "\t".join(
            part for name in self.MarkerNames for part in (name, "", "")
        )
        coord_row = "\t\t" + "\t".join(
            f"{axis}{i}" for i in range(1, self.NumMarkers + 1) for axis in ("X", "Y", "Z")
        )
        return "\n".join([
            f"PathFileType\t{self.PathFileType}\t(X/Y/Z)\t{self.name}",
            "\t".join(keys),
            "\t".join(str(v) for v in values),
            marker_row,
            coord_row,
        ])


def markers_to_trc_dataframe(
    markers_df: pl.DataFrame,
    *,
    axes: tuple[str, str, str] = ("x", "y", "z"),
) -> pl.DataFrame:
    """Reshape long marker samples into Frame#/Time/<marker>_x/y/z columns.

    Input columns are frame, time, marker_name, x, y and z. Frames and marker
    names are sorted, original frame numbers are retained, and absent samples
    remain null. ``axes`` maps each output component to a signed input component;
    applying each separately preserves partial coordinate gaps.
    """
    if len(axes) != 3 or sorted(axis.removeprefix("-") for axis in axes) != ["x", "y", "z"]:
        raise ValueError("axes must be a signed permutation of x, y and z")
    names = sorted(markers_df["marker_name"].unique().to_list())
    frames = markers_df.select("frame", "time").unique().sort(["frame", "time"])
    columns = [f"{name}_{axis}" for name in names for axis in ("x", "y", "z")]
    if not names:
        return frames.rename({"frame": "Frame#", "time": "Time"})
    mapped = markers_df.select(
        "frame", "time", "marker_name",
        *[
            (pl.col(source.removeprefix("-")) * (-1 if source.startswith("-") else 1)).alias(target)
            for target, source in zip(("x", "y", "z"), axes)
        ],
    )
    long = mapped.unpivot(
        on=["x", "y", "z"], index=["frame", "time", "marker_name"],
        variable_name="axis", value_name="value",
    ).with_columns(
        pl.concat_str("marker_name", "axis", separator="_").alias("channel")
    )
    wide = long.pivot(on="channel", index=["frame", "time"], values="value")
    return frames.join(
        wide, on=["frame", "time"], how="left", maintain_order="left",
    ).select("frame", "time", *columns).rename({"frame": "Frame#", "time": "Time"})


def trc_to_df(filepath: Path) -> tuple[pl.DataFrame, TRCMetadata]:
    """Read all TRC samples and metadata without renumbering frames.

    Columns are ``Frame#``, ``Time``, then ``<marker>_x``, ``<marker>_y``,
    ``<marker>_z`` in header order. Empty coordinate fields become nulls.
    The optional blank separator after the five header lines is not a sample.
    """
    filepath = Path(filepath)
    with filepath.open("r", encoding="utf-8-sig") as f:
        header = [f.readline().rstrip("\r\n") for _ in range(5)]
        first = header[0].split("\t", 3)
        if len(first) < 3:
            first = header[0].split(maxsplit=3)
        if len(first) < 3 or first[0] != "PathFileType" or first[2] != "(X/Y/Z)":
            raise ValueError(f"{filepath}: expected PathFileType TRC header on line 1")
        keys = header[1].split()
        values = header[2].split()
        required = {
            "DataRate", "CameraRate", "NumFrames", "NumMarkers", "Units",
            "OrigDataRate", "OrigDataStartFrame", "OrigNumFrames",
        }
        if set(keys) != required or len(keys) != len(required) or len(values) != len(keys):
            raise ValueError(f"{filepath}: lines 2–3 must specify {', '.join(sorted(required))}")
        raw_metadata = dict(zip(keys, values))
        try:
            num_markers = int(raw_metadata["NumMarkers"])
            if num_markers < 0:
                raise ValueError("NumMarkers must be nonnegative")
            width = 2 + 3 * num_markers
            markers = _trc_fields(header[3], width, filepath, 4)
            coordinates = _trc_fields(header[4], width, filepath, 5)
            if markers[:2] != ["Frame#", "Time"]:
                raise ValueError("line 4 must begin with Frame# and Time")
            names = [markers[2 + 3 * i] for i in range(num_markers)]
            expected_coordinates = [
                f"{axis}{i}" for i in range(1, num_markers + 1) for axis in ("X", "Y", "Z")
            ]
            if coordinates[:2] != ["", ""] or coordinates[2:] != expected_coordinates:
                raise ValueError("line 5 must contain X1/Y1/Z1 triplets for each marker")
            if any(markers[3 + 3 * i].strip() or markers[4 + 3 * i].strip() for i in range(num_markers)):
                raise ValueError("line 4 must leave the Y/Z marker label fields empty")
            metadata = TRCMetadata(
                name=first[3] if len(first) == 4 else "",
                PathFileType=int(first[1]),
                MarkerNames=names,
                **raw_metadata,
            )
        except ValueError as exc:
            raise ValueError(f"{filepath}: invalid TRC header: {exc}") from exc

        rows = []
        for line_number, line in enumerate(f, start=6):
            if not line.strip():
                continue
            fields = _trc_fields(line.rstrip("\r\n"), width, filepath, line_number)
            try:
                coordinate_values = [
                    float(value.strip()) if value.strip() else None
                    for value in fields[2:]
                ]
                rows.append([int(fields[0]), float(fields[1]), *coordinate_values])
            except ValueError as exc:
                raise ValueError(f"{filepath}: invalid frame, time or coordinate on line {line_number}") from exc
    if len(rows) != metadata.NumFrames:
        raise ValueError(
            f"{filepath}: NumFrames={metadata.NumFrames}, but read {len(rows)} data rows"
        )
    schema = {"Frame#": pl.Int64, "Time": pl.Float64}
    schema.update({column: pl.Float64 for column in _marker_columns(metadata)})
    return pl.DataFrame(rows, schema=schema, orient="row"), metadata


def _trc_fields(line: str, width: int, filepath: Path, line_number: int) -> list[str]:
    """Split tab-delimited fields without normalizing marker labels."""
    fields = line.split("\t")
    if len(fields) > width and any(field.strip() for field in fields[width:]):
        raise ValueError(f"{filepath}: too many fields on line {line_number}; expected {width}")
    return fields[:width] + [""] * max(0, width - len(fields))


def _marker_columns(metadata: TRCMetadata) -> list[str]:
    return [f"{name}_{axis}" for name in metadata.MarkerNames for axis in ("x", "y", "z")]


def df_to_trc(
    filepath: Path,
    df: pl.DataFrame,
    metadata: TRCMetadata | None = None,
    precision: int = 5,
    rotation: np.ndarray | None = None,
) -> None:
    """Write a TRC with explicit physical units and ordered marker labels.

    ``df`` must contain ``Frame#``, ``Time`` and marker x/y/z triplets named
    ``<marker>_<axis>``. Metadata must match the sample/marker counts. Polars
    columns do not carry physical units, so omitted metadata raises an
    actionable error rather than assuming millimetres or metres. An optional
    3x3 rotation is applied to each marker coordinate triplet before writing.
    """
    if metadata is None:
        raise ValueError(
            "df_to_trc requires TRCMetadata: physical Units and acquisition rates "
            "cannot be inferred from DataFrame columns. Supply Units, DataRate, "
            "CameraRate, NumFrames, NumMarkers and ordered MarkerNames."
        )
    metadata = TRCMetadata.model_validate(metadata.model_dump())
    marker_columns = _marker_columns(metadata)
    expected_columns = ["Frame#", "Time", *marker_columns]
    if df.columns != expected_columns:
        raise ValueError(f"TRC columns must match metadata in order: {expected_columns}; got {df.columns}")
    if df.height != metadata.NumFrames:
        raise ValueError(f"NumFrames={metadata.NumFrames} does not match DataFrame height {df.height}")
    if not df.schema["Frame#"].is_integer():
        raise ValueError("Frame# must contain integer frame numbers")
    if any(not dtype.is_numeric() and dtype != pl.Null for dtype in list(df.schema.values())[1:]):
        raise ValueError("Time and marker coordinates must be numeric (coordinate gaps may be null)")
    if df["Frame#"].null_count() or df["Time"].null_count():
        raise ValueError("Frame# and Time must not contain gaps")
    if precision < 0:
        raise ValueError("precision must be nonnegative")
    if rotation is not None and marker_columns:
        rotation = np.asarray(rotation, dtype=float)
        if rotation.shape != (3, 3):
            raise ValueError("rotation must be a 3x3 matrix")
        coordinates = df.select(marker_columns).to_numpy()
        n_markers = metadata.NumMarkers
        rotated = coordinates.reshape(df.height * n_markers, 3) @ rotation.T
        rotated = rotated.reshape(df.height, len(marker_columns))
        rotated_df = pl.DataFrame(rotated, schema=marker_columns, orient="row")
        df = df.with_columns(rotated_df).with_columns(
            pl.when(pl.col(column).is_nan()).then(None).otherwise(pl.col(column)).alias(column)
            for column in marker_columns
        )
    with Path(filepath).open("w", encoding="utf-8", newline="") as f:
        f.write(metadata.header)
        f.write("\n\n")  # Finish line 5, then write the blank separator.
        df.write_csv(f, separator="\t", float_precision=precision, include_header=False)


def export_tensor_as_trc(
    filepath: str,
    markers_tensor: np.ndarray,  # Expected shape: (Frames, Markers, 3)
    marker_names: list[str],
    time: np.ndarray,
    rate: float,
    units: str,
    output_units: str | None = None,
    rotation: np.ndarray = np.eye(3),
) -> None:
    """Export marker data to TRC file format used by OpenSim."""
    import opensim as osim
    from ..utils import get_unit_conversion


    num_frames, _, dims = markers_tensor.shape
    if dims != 3:
        raise ValueError("All marker coordinates must be 3D")
    if num_frames != len(time):
        raise ValueError("Frames in tensor must match time array length")

    conversion_factor = 1.0
    if output_units is not None and units != output_units:
        logger.warning(
            f"Output units {output_units} do not match points units {units}. Converting coordinates."
        )
        conversion_factor = get_unit_conversion(units, output_units)

    processed_tensor = (markers_tensor @ rotation.T) * conversion_factor

    # Set up OpenSim Table
    table = osim.TimeSeriesTableVec3()
    table.setColumnLabels(marker_names)

    table.addTableMetaDataString(
        "Units", units if output_units is None else output_units
    )
    table.addTableMetaDataString("DataRate", str(rate))

    # Iterating is required by the osim C++ API
    for i in range(num_frames):
        row = [osim.Vec3(*coords) for coords in processed_tensor[i]]
        table.appendRow(time[i], osim.RowVectorVec3(row))

    adapter = osim.TRCFileAdapter()
    adapter.write(table, filepath)
