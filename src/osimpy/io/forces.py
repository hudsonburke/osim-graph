from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import polars as pl


def transform_forceplate_wrenches(
    fp_df: pl.DataFrame,
    *,
    axes: tuple[str, str, str],
    force_scale: float,
    position_scale: float,
    moment_scale: float,
    moment_origins: Mapping[str, tuple[float, float, float]],
    point_reference: Literal["cop", "moment_origin"] = "cop",
) -> pl.DataFrame:
    """Convert source-origin wrenches to SI at an explicit application point.

    Input rows have ``frame, time, fp_name, variable, axis, value`` columns,
    where variable is force/moment/cop and axis is x/y/z. Other columns form
    part of the sample identity and are retained, as are row order and gaps.
    Origins are per-plate (x, y, z) positions in source position units; every
    present plate requires an explicit origin.
    ``point_reference="cop"`` (default) shifts torque to measured COP.
    ``"moment_origin"`` retains the source moment at the supplied origin:
    output ``cop`` rows then contain that known application point, not measured
    or imputed COP. Missing force/moment measurements still remain missing.

    Scales convert force to N, position to m and moment to N m. In source
    axes, the COP torque is ``M_origin - (COP - origin) cross F`` after unit
    conversion. Each entry of ``axes`` specifies the signed source component
    for an output component, as in markers_to_trc_dataframe. Force and COP
    transform by R, whereas torque transforms by det(R) R (an axial vector).
    Absent channels are never emitted; unknown components propagate only to
    torque components that depend on them. No native OpenSim is required.
    """
    if point_reference not in {"cop", "moment_origin"}:
        raise ValueError("point_reference must be cop or moment_origin")
    if len(axes) != 3 or sorted(axis.removeprefix("-") for axis in axes) != [
        "x",
        "y",
        "z",
    ]:
        raise ValueError("axes must be a signed permutation of x, y and z")
    plate_names = fp_df["fp_name"].unique()
    plates = plate_names.to_list()
    missing_origins = [plate for plate in plates if plate not in moment_origins]
    if missing_origins:
        raise ValueError(f"Missing moment origins for force plates: {missing_origins}")
    if not fp_df["variable"].is_in(["force", "moment", "cop"]).all():
        raise ValueError("variable must be force, moment or cop")
    if not fp_df["axis"].is_in(["x", "y", "z"]).all():
        raise ValueError("axis must be x, y or z")
    if fp_df.is_empty():
        return fp_df.with_columns(pl.col("value").cast(pl.Float64))

    # Reshape only for cross-component arithmetic; join back to the original
    # rows so neither missing channels nor additional samples are manufactured.
    identity = [
        column
        for column in fp_df.columns
        if column not in ("variable", "axis", "value")
    ]
    prefix = "__wrench_"
    while any(column.startswith(prefix) for column in fp_df.columns):
        prefix = "_" + prefix
    channels = [
        f"{prefix}{variable}_{axis}"
        for variable in ("force", "moment", "cop")
        for axis in ("x", "y", "z")
    ]
    wide = fp_df.select(
        *identity,
        pl.concat_str(pl.lit(prefix), "variable", pl.lit("_"), "axis").alias(
            f"{prefix}channel"
        ),
        "value",
    ).pivot(on=f"{prefix}channel", index=identity, values="value")
    absent = [channel for channel in channels if channel not in wide.columns]
    if absent:
        wide = wide.with_columns(
            pl.lit(None, dtype=pl.Float64).alias(channel) for channel in absent
        )
    origins = pl.DataFrame(
        {
            "fp_name": plate_names,
            **{
                f"{prefix}origin_{axis}": [
                    moment_origins[plate][component] * position_scale
                    for plate in plates
                ]
                for component, axis in enumerate(("x", "y", "z"))
            },
        }
    )
    wide = wide.join(origins, on="fp_name", how="left", nulls_equal=True)
    force = {
        axis: pl.col(f"{prefix}force_{axis}") * force_scale for axis in ("x", "y", "z")
    }
    offset = {
        axis: pl.col(f"{prefix}cop_{axis}") * position_scale
        - pl.col(f"{prefix}origin_{axis}")
        for axis in ("x", "y", "z")
    }
    torque_expressions = []
    for axis, first, second in (("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y")):
        torque = pl.col(f"{prefix}moment_{axis}") * moment_scale
        if point_reference == "cop":
            torque = torque - (
                offset[first] * force[second] - offset[second] * force[first]
            )
        torque_expressions.append(torque.alias(f"{prefix}torque_{axis}"))
    torques = wide.select(
        *identity,
        *torque_expressions,
        *[pl.col(f"{prefix}origin_{axis}") for axis in ("x", "y", "z")],
    )
    permutation = [("x", "y", "z").index(axis.removeprefix("-")) for axis in axes]
    inversions = sum(
        permutation[i] > permutation[j] for i in range(3) for j in range(i + 1, 3)
    )
    determinant = (-1) ** (inversions + sum(axis.startswith("-") for axis in axes))
    values = (
        pl.when(pl.col("variable") == "force")
        .then(pl.col("value") * force_scale)
        .otherwise(pl.col("value") * position_scale)
    )
    for axis in ("x", "y", "z"):
        values = (
            pl.when((pl.col("variable") == "moment") & (pl.col("axis") == axis))
            .then(pl.col(f"{prefix}torque_{axis}") * determinant)
            .otherwise(values)
        )
        if point_reference == "moment_origin":
            values = (
                pl.when((pl.col("variable") == "cop") & (pl.col("axis") == axis))
                .then(pl.col(f"{prefix}origin_{axis}"))
                .otherwise(values)
            )
    signs = {
        source.removeprefix("-"): -1 if source.startswith("-") else 1 for source in axes
    }
    targets = {
        source.removeprefix("-"): target
        for target, source in zip(("x", "y", "z"), axes)
    }
    joined = fp_df.join(
        torques, on=identity, how="left", nulls_equal=True, maintain_order="left"
    )
    return joined.select(
        *[
            (values * pl.col("axis").replace_strict(signs)).alias("value")
            if column == "value"
            else pl.col("axis").replace_strict(targets).alias("axis")
            if column == "axis"
            else pl.col(column)
            for column in fp_df.columns
        ]
    )


@dataclass
class OpenSimExternalForce:
    name: str
    applied_to_body: str
    force_expressed_in_body: str = "ground"
    point_expressed_in_body: str = "ground"
    force_identifier: str = r"force_v"
    point_identifier: str = r"force_p"
    torque_identifier: str = r"moment_"
    data_source_name: str | None = None


def force_to_opensim(force: OpenSimExternalForce) -> "osim.ExternalForce":
    """
    Convert to OpenSim ExternalForce object.
    """
    import opensim as osim

    ext_force = osim.ExternalForce()
    ext_force.setName(force.name)
    ext_force.setAppliedToBodyName(force.applied_to_body)
    ext_force.setForceExpressedInBodyName(force.force_expressed_in_body)
    ext_force.setPointExpressedInBodyName(force.point_expressed_in_body)
    ext_force.setForceIdentifier(force.force_identifier)
    ext_force.setPointIdentifier(force.point_identifier)
    ext_force.setTorqueIdentifier(force.torque_identifier)

    if force.data_source_name is not None:
        ext_force.set_data_source_name(force.data_source_name)

    return ext_force


def export_external_loads(
    filepath: str,
    external_forces: list[OpenSimExternalForce],
    datafile_name: str | None = None,
) -> None:
    """
    Export external loads to OpenSim ExternalLoads .xml file.
    """
    import opensim as osim

    ext_loads = osim.ExternalLoads()
    for force in external_forces:
        ext_loads.cloneAndAppend(force_to_opensim(force))
    if datafile_name is not None:
        ext_loads.setDataFileName(datafile_name)
    ext_loads.printToXML(filepath)
