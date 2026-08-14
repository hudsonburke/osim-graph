"""OpenSim export functionality."""

import polars as pl
import numpy as np
import opensim as osim
from ..utils import get_unit_conversion
import logging
from pathlib import Path
from pydantic import BaseModel, model_validator

logger = logging.getLogger(__name__)


class TRCMetadata(BaseModel):
    name: str = ""
    # Header
    PathFileType: int = 4

    DataRate: float
    CameraRate: float
    NumFrames: int
    NumMarkers: int
    Units: str

    OrigDataRate: float | None = None
    OrigDataStartFrame: int | None = None
    OrigNumFrames: int | None = None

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
        return self

    @property
    def header(self) -> str:
        """Classic 5-line TRC header expected by OpenSim's MarkerData."""
        keys = [
            "DataRate", "CameraRate", "NumFrames", "NumMarkers", "Units",
            "OrigDataRate", "OrigDataStartFrame", "OrigNumFrames",
        ]
        values = [
            self.DataRate, self.CameraRate, self.NumFrames, self.NumMarkers,
            self.Units, self.OrigDataRate, self.OrigDataStartFrame, self.OrigNumFrames,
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


def trc_to_df(filepath: Path) -> tuple[pl.DataFrame, TRCMetadata]:
    """Read a TRC file into a DataFrame with properly named columns.
    
    Returns
    -------
    df : pl.DataFrame
        Marker data with columns: frame, time, {marker}_x, {marker}_y, {marker}_z
    metadata : TRCMetadata
        Header metadata from the TRC file.
    """
    with open(filepath, "r") as f:
        lines = [f.readline() for _ in range(5)]
    
    # Parse header line 4 (marker names)
    marker_line = lines[3].strip().split("\t")
    # Skip empty strings from tab formatting
    marker_names = [m for m in marker_line[2:] if m]  # Skip 'Frame#', 'Time'
    
    # Parse header line 2 (metadata values)
    meta_vals = lines[2].strip().split("\t")
    data_rate = float(meta_vals[0])
    n_frames = int(meta_vals[2])
    units = meta_vals[4]
    
    metadata = TRCMetadata(
        name=filepath.name,
        DataRate=data_rate,
        CameraRate=data_rate,
        NumFrames=n_frames,
        NumMarkers=len(marker_names),
        Units=units,
        MarkerNames=marker_names,
    )
    
    # Read data (skip 5 header lines - 4 header + 1 coordinate labels)
    df = pl.read_csv(filepath, separator="\t", skip_rows=5, has_header=False)
    
    # Rename columns: frame, time, then x/y/z for each marker
    new_columns = ["frame", "time"]
    for name in marker_names:
        new_columns.extend([f"{name}_x", f"{name}_y", f"{name}_z"])
    
    # Ensure we have the right number of columns
    if len(new_columns) == len(df.columns):
        df = df.rename(dict(zip(df.columns, new_columns)))
    
    return df, metadata


def df_to_trc(
    filepath: Path,
    df: pl.DataFrame,
    metadata: TRCMetadata | None = None,
    precision: int = 5,
    rotation: np.ndarray | None = None,
) -> None:
    """Write a DataFrame to TRC format.
    
    Parameters
    ----------
    filepath : Path
        Output file path.
    df : pl.DataFrame
        Marker data with columns: frame, time, {marker}_x, {marker}_y, {marker}_z
    metadata : TRCMetadata or None
        Header metadata. If None, inferred from df.
    precision : int
        Decimal precision for float values.
    rotation : np.ndarray or None
        3x3 rotation matrix to apply to coordinates. Useful for converting
        between coordinate systems (e.g., Vicon to OpenSim).
    """
    if metadata is None:
        # Infer marker names from columns
        marker_cols = [c for c in df.columns if c not in ("frame", "time")]
        marker_names = sorted(set(c.rsplit("_", 1)[0] for c in marker_cols))
        metadata = TRCMetadata(
            name=filepath.stem,
            DataRate=200.0,
            CameraRate=200.0,
            NumFrames=df.shape[0],
            NumMarkers=len(marker_names),
            Units="mm",
            MarkerNames=marker_names,
        )
    
    # Apply rotation if provided
    if rotation is not None:
        marker_names = metadata.MarkerNames
        xyz_cols = []
        for name in marker_names:
            xyz_cols.extend([f"{name}_x", f"{name}_y", f"{name}_z"])
        xyz_cols = [c for c in xyz_cols if c in df.columns]
        
        if xyz_cols:
            all_coords = df.select(xyz_cols).to_numpy()
            n_frames = len(all_coords)
            n_markers = len(xyz_cols) // 3
            rotated = all_coords.reshape(n_frames * n_markers, 3) @ rotation.T
            rotated = rotated.reshape(n_frames, n_markers * 3)
            df = df.drop(xyz_cols).hstack(pl.DataFrame(rotated, schema=xyz_cols))
    
    # Ensure columns are in correct order for TRC format
    ordered_cols = ["frame", "time"]
    for name in metadata.MarkerNames:
        for suffix in ["_x", "_y", "_z"]:
            col = f"{name}{suffix}"
            if col in df.columns:
                ordered_cols.append(col)
    df = df.select(ordered_cols)
    
    with open(filepath, "w") as f:
        f.write(metadata.header)
        f.write("\n")  # Empty line between header and data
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
