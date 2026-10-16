# osimpy

## Disclaimer

I developed this library for my own workflow, so I do not claim that it is the best way to work with OpenSim data in Python. It is simply a tool that I found useful for my own research, and I am sharing it in the hopes that it may be useful to others as well. I welcome feedback and contributions, but please keep in mind that this is a personal project and may not be suitable for all use cases.

## Description

This repository contains tools for working with OpenSim models and simulations in Python. It includes functionality for manipulating OpenSim models, setting up and running simulations, and analyzing results. It strives to be Pythonic and user-friendly, making it easier for researchers and developers to work with OpenSim data by providing type hints and descriptions for IDE support.

## Quickstart

### Installation

File/dataframe conversion needs no native OpenSim installation:

```shell
uv sync
```

Native model, scaling, IK, ID and Moco operations require the native extra:

```shell
uv sync --extra native
```

Imports are explicit submodules; the package root does not re-export native
classes. `osimpy.io.trc` and `osimpy.io.sto` remain usable without OpenSim.


### Usage

#### Moco example

```python
from pathlib import Path

from osimpy.moco.inverse import MocoInverseSettings
from osimpy.moco.model_processing import (
    CoordinateReserveOptimalForceOverride,
    MocoModelProcessingSettings,
)


settings = MocoInverseSettings(
    name="walk11_inverse",
    model_path=Path("scaled_moco.osim"),
    coordinates_path=Path("BAA01_Baseline_Walk11_ik.mot"),
    external_loads_path=Path("BAA01_Baseline_Walk11_fp_setup.xml"),
    results_directory=Path("MocoInverse"),
    initial_time=9.025,
    final_time=9.435,
    model_processing=MocoModelProcessingSettings(
        replace_muscles_with_dgf=True,
        ignore_tendon_compliance=False,
        rigid_tendon_muscle_names=[],
        dgf_fiber_damping=0.01,
        coordinate_reserve_optimal_force_overrides=[
            CoordinateReserveOptimalForceOverride(coordinate="sacrum_y", optimal_force=3.0),
            CoordinateReserveOptimalForceOverride(coordinate="hip_r_flx", optimal_force=0.5),
        ],
    ),
    kinematics_lowpass_cutoff_frequency=15.0,
    max_iterations=300,
    convergence_tolerance=1e-3,
    constraint_tolerance=1e-3,
)

result = settings.run()
print(result.success, result.solver_status, result.solution_file)
```

Both Moco settings models share a nested `model_processing`
(`MocoModelProcessingSettings`) configuration. Their reserve-force defaults
remain task-specific: `1.0` for MocoInverse and `0.1` for MocoTrack.

With `model_processing.replace_muscles_with_dgf=True` and
`model_processing.ignore_tendon_compliance=False`, DGF replacement is followed
by native implicit tendon-compliance dynamics, including when
`model_processing.rigid_tendon_muscle_names=[]`: no muscle is made rigid in that
configuration. For a deliberately mixed model, supply only the muscle names
that should be rigid; all remaining compliant DGF muscles still use implicit
dynamics. Selective rigid names cannot be combined with globally ignored
compliance.

`model_processing.dgf_fiber_damping` is optional (`None` preserves native
replacement defaults); an explicit value such as `0.01` is applied to every DGF
muscle without changing the source model. Selected rigid tendons, damping and
reserve-force overrides are materialized in a separate runtime model in the
results directory. Existing source-relative geometry references are rebased
against the original model's directory (and its `Geometry` directory), not the
results directory.

Each Moco run writes a complete Pydantic settings snapshot beside its solution
as `.settings.json`, including defaults and `null` values. Failed solves use a
`_failed.settings.json` sidecar so their parameters remain associated with the
failed solution rather than replacing the settings for an earlier successful
solution.

MocoInverse additionally reduces locked coordinates before prescribing motion.
Fully locked joints become native weld joints at their original default pose;
locked-only axes of partially locked CustomJoints become constant transforms
evaluated at the original native-unit defaults. The native test covers a simple
fixed muscle path and preserves the pose, moving-coordinate properties and
surviving reserve. No coordinate is unlocked and no extra reserve or degree of
freedom is introduced. Axes whose functions mix locked and moving coordinates
are rejected rather than approximated. This removes redundant Simbody lock
constraints that can otherwise fail prescribed-motion initialization
(`FactorQTZ` with a zero-column constraint system). The actual reduced model
is saved as `*_reduced_*_runtime_model.osim`, with rebased geometry and
external-load data paths; source model and kinematics files are unchanged.
MocoTrack does not apply this inverse-specific topology reduction.

The reduction changes joint topology but does not rewrite every dependent
component. Models with `MovingPathPoint` or `CoordinateActuator` references to
removed coordinates, or components attached to offset frames owned by a
replaced joint, are outside the current use case and have not been validated;
they may fail native connection or system initialization. Future work could
preserve or freeze those references, or reject such models with targeted
validation.

`MocoInverseSettings.kinematics_lowpass_cutoff_frequency` defaults to `None`
(no filter). A supplied cutoff in Hz uses native `TableProcessor` with
`TabOpLowPassFilter`, preserving native angular-unit handling described below.
`max_iterations=None` leaves the native iteration limit unchanged;
`convergence_tolerance` and `constraint_tolerance` both default to `1e-3`.
All three solver controls are passed to native MocoInverse.

A returned trajectory is not proof of convergence. Results use native
`MocoSolution.success()` and expose `solver_status` from `getStatus()`.
Unsuccessful native solutions are unsealed only to write diagnostic
`*_failed.sto` trajectories, returned via `solution_file` with `success=False`
and an error containing the solver status. They never generate a normal
success report or overwrite the configured successful-solution file.
Successful solves retain the configured filename and optional report.

### TRC files

`osimpy.io.trc.trc_to_df(path)` reads the conventional five-line TRC header,
the optional blank separator, and every sample. It returns `(df, metadata)`,
preserving frame numbers, times, marker labels verbatim (including surrounding
whitespace), units, acquisition rates and original-acquisition fields.
DataFrame columns are `Frame#`, `Time`, then `<marker>_x`, `<marker>_y`,
`<marker>_z` in marker-header order. Empty coordinate fields are nulls and
remain gaps when written again; whitespace around numeric fields is ignored.

```python
from osimpy.io.trc import df_to_trc, trc_to_df

df, metadata = trc_to_df(Path("markers.trc"))
df_to_trc(Path("markers_copy.trc"), df, metadata=metadata, precision=8)
```

For a new DataFrame, supply `TRCMetadata` with known `Units`, `DataRate`,
`CameraRate`, `NumFrames`, `NumMarkers` and ordered `MarkerNames`. Units and
acquisition rates cannot reliably be inferred from Polars columns:
`df_to_trc(filepath, df, metadata=None, precision=5)` raises an actionable
`ValueError` when metadata is omitted rather than assuming physical units.
The writer validates counts and column labels before opening the destination;
the reader rejects headers whose sample count disagrees with the data.

Header rates (`DataRate`, `CameraRate`, `OrigDataRate`) are serialized with
12 significant digits, so floating-point noise such as `200.000000000004`
is written as `200`. Noninteger rates remain noninteger; formatting does not
mutate metadata values. The sample-data precision remains controlled separately
by the writer's `precision` argument.

### Long-format marker and force tables

```python
from osimpy.io.trc import markers_to_trc_dataframe, TRCMetadata, df_to_trc
from osimpy.io.sto import forceplates_to_mot_dataframe, df_to_sto

# frame, time, marker_name, x, y, z; signed axis permutation is caller policy.
wide = markers_to_trc_dataframe(markers, axes=("x", "z", "-y"))
metadata = TRCMetadata.from_dataframe(
    wide, name="markers.trc", data_rate=200, camera_rate=200, units="mm",
)
df_to_trc(Path("markers.trc"), wide, metadata)

# frame, time, fp_name, variable (force/moment/cop), axis, value.
forces, plate_names = forceplates_to_mot_dataframe(forceplates)
df_to_sto(Path("forces.mot"), forces)
```

Marker axes default to identity; this library has no rat-specific rotation.
Both converters retain missing samples as gaps, not zeros. Force axes and
units are unchanged. Native external loads are defined through
`osimpy.io.forces.OpenSimExternalForce` and `export_external_loads`;
choosing the physical body for each plate belongs to the consumer.

`osimpy.io.forces.transform_forceplate_wrenches` explicitly normalizes long
force-plate tables before MOT conversion; it does not require native OpenSim:

```python
from osimpy.io.forces import transform_forceplate_wrenches

si_forceplates = transform_forceplate_wrenches(
    forceplates,
    axes=("x", "z", "-y"),
    force_scale=1.0,          # source N -> N
    position_scale=0.001,    # source mm -> m
    moment_scale=0.001,      # source N mm -> N m
    moment_origins={"plate1": (100.0, 200.0, 0.0)},  # source-axis mm
)
forces, plate_names = forceplates_to_mot_dataframe(si_forceplates)
```

Input `moment` must be about the supplied per-plate `moment_origins`, expressed
in **source position units and axes**, not already about the COP. Every plate
present in the input requires an explicit origin; the helper never assumes a
zero origin. After conversion to SI it computes
`torque_COP = moment_origin - (COP - origin) cross force`. Output `force` is in
N, `cop` in m, and `moment` is torque **about the output COP** in N m.
`axes` uses the same signed-output-component convention as the marker
converter. With its matrix `R`, force and COP transform by `R`; torque
transforms by `det(R) R`, including when the axis mapping is a reflection.
Consequently, `torque_COP + (outputCOP - outputOrigin) cross outputForce`
equals the transformed SI origin moment.

The returned table keeps the original rows, timing, identity/side metadata, and
the `fp_name` Polars dtype (including `Categorical` and `Enum`). Absent channels
remain absent; null/NaN components are not filled or interpolated. Unknown
force/COP components also make dependent torque components unknown, without
discarding independent components. `forceplates_to_mot_dataframe` still only
reshapes and never changes units, axes or moment reference.

### Inverse kinematics tasks

`osimpy.tools.ik.IKSettings(marker_weights={"marker": 1.0}, ...)`
constructs native IK tasks. Supply either `marker_weights` or `task_set_path`,
not both. Consumers need not import OpenSim to construct settings; running a
tool requires the native extra.


### Tool results and angular units

Classic `ToolSettings.run()` treats a native `False` return as failure, records
the error and returns `success=False`. Exceptions retain the same logged,
structured-error behavior. On either failure, analysis output paths are `None`,
even if output files from an earlier run remain in the results directory.
A successfully written setup XML remains available for diagnosis, and the
caller's working directory is restored in all cases.

`ScaleSettings` rebases existing source-relative mesh references after native
scaling so the saved model retains its geometry when written in another
directory. Shared meshes are referenced by absolute physical paths, not copied;
unresolved input references remain unresolved for native diagnostics.


`MocoInverseSettings` passes coordinate tables to native OpenSim without an
additional manual degree conversion. OpenSim 4.6's
[`MocoInverse::initializeInternal()`](https://github.com/opensim-org/opensim-core/blob/4.6/OpenSim/Moco/MocoInverse.cpp)
calls `processAndConvertToRadians()`, which checks `inDegrees` and converts
applicable model coordinates through the Simbody engine
([`TableProcessor`](https://github.com/opensim-org/opensim-core/blob/4.6/OpenSim/Simulation/TableProcessor.h)).
This handling was also confirmed in the installed 4.6 native implementation.
Keep the input table's `inDegrees` metadata accurate; pre-converting values
while leaving `inDegrees=yes` would cause a second conversion.

## Contributing

### TODO

- [ ] Define metadata schemas for files
- [ ] Clean up osim_graph
- [ ] Implement other moco functionality
- [ ] Create tests
- [ ] OpenSim Python bindings using nanobind or pybind11
  - Doing this would essentially supplant most of this repo's functionality
- [ ] Switch to uv for dependency management
  - Currently waiting for opensim bindings to be easily available
  - Pyopensim doesn't quite work

## Citing

If you use osimpy in your research, please cite:

```bibtex

```
