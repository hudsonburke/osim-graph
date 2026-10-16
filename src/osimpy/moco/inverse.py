"""MocoInverse tool wrapper.

Provides both the legacy ``solveMocoInverse()`` function and a Pydantic-based
``MocoInverseSettings`` that follows the same contract as ``MocoTrackSettings``.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime
from pathlib import Path

import polars as pl
from pydantic import BaseModel, Field, FilePath, PrivateAttr

from ..io.sto import STOMetadata, sto_to_df
from ..utils import rebase_model_geometry
from .model_processing import (
    MocoModelProcessingSettings,
    build_moco_model_processor,
    build_runtime_model_path,
    freeze_locked_coordinates,
    rewrite_external_load_paths,
    write_moco_settings_snapshot,
)

logger = logging.getLogger(__name__)


class MocoInverseResult(BaseModel):
    """Result from a MocoInverse solve."""

    success: bool
    objective: float | None = None
    num_iterations: int | None = None
    solver_duration_s: float | None = None
    solver_status: str | None = None

    solution_file: FilePath | None = None
    results_directory: Path | None = None

    start_time: datetime | None = None
    end_time: datetime | None = None

    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    def load_solution(self) -> tuple[pl.DataFrame, STOMetadata]:
        if self.solution_file is None:
            raise FileNotFoundError("No solution file (solve may have failed)")
        return sto_to_df(self.solution_file)


class MocoInverseSettings(BaseModel):
    """Configure MocoInverse with native OpenSim angular-unit handling.

    OpenSim 4.6 processes kinematics with ``processAndConvertToRadians()``,
    converting applicable coordinates when the table declares ``inDegrees=yes``.
    Preserve accurate input metadata; this wrapper does not convert twice.
    """

    name: str = "moco_inverse"

    model_path: FilePath
    coordinates_path: FilePath
    external_loads_path: FilePath | None = None
    results_directory: Path = Field(default_factory=lambda: Path.cwd())
    solution_filename: str = "moco_inverse_solution.sto"

    initial_time: float | None = None
    final_time: float | None = None

    model_processing: MocoModelProcessingSettings = Field(
        default_factory=MocoModelProcessingSettings
    )
    allow_extra_columns: bool = True
    kinematics_lowpass_cutoff_frequency: float | None = None

    mesh_interval: float = 0.02
    max_iterations: int | None = None
    convergence_tolerance: float = 1e-3
    constraint_tolerance: float = 1e-3
    generate_report: bool = True
    bilateral: bool = True

    _solution: osim.MocoSolution | None = PrivateAttr(default=None)

    def _build_model_processor(self) -> osim.ModelProcessor:
        import opensim as osim

        processor = build_moco_model_processor(
            model_path=Path(self.model_path),
            external_loads_path=(
                Path(self.external_loads_path)
                if self.external_loads_path is not None
                else None
            ),
            model_processing=self.model_processing,
            results_directory=Path(self.results_directory),
            temp_model_stem=self.name,
        )
        model = processor.process()
        if not freeze_locked_coordinates(model):
            return processor
        results_directory = Path(self.results_directory).resolve()
        results_directory.mkdir(parents=True, exist_ok=True)
        runtime_path = build_runtime_model_path(
            results_directory, f"{self.name}_reduced"
        )
        model.printToXML(str(runtime_path))
        rebase_model_geometry(Path(self.model_path).resolve(), runtime_path)
        rewrite_external_load_paths(
            runtime_path,
            Path(self.external_loads_path).resolve()
            if self.external_loads_path is not None else None,
        )
        return osim.ModelProcessor(str(runtime_path))

    def run(self) -> MocoInverseResult:
        results_dir = Path(self.results_directory).resolve()
        results_dir.mkdir(parents=True, exist_ok=True)

        warnings: list[str] = []
        errors: list[str] = []
        start = datetime.now()
        prev_dir = os.getcwd()
        solver_status: str | None = None
        elapsed: float | None = None
        self._solution = None

        try:
            import opensim as osim

            inverse = osim.MocoInverse()
            model_proc = self._build_model_processor()
            inverse.setModel(model_proc)
            kinematics = osim.TableProcessor(str(Path(self.coordinates_path).resolve()))
            if self.kinematics_lowpass_cutoff_frequency is not None:
                kinematics.append(
                    osim.TabOpLowPassFilter(self.kinematics_lowpass_cutoff_frequency)
                )
            inverse.setKinematics(kinematics)

            if self.initial_time is not None:
                inverse.set_initial_time(self.initial_time)
            if self.final_time is not None:
                inverse.set_final_time(self.final_time)
            inverse.set_mesh_interval(self.mesh_interval)
            inverse.set_kinematics_allow_extra_columns(self.allow_extra_columns)
            if self.max_iterations is not None:
                inverse.set_max_iterations(self.max_iterations)
            inverse.set_convergence_tolerance(self.convergence_tolerance)
            inverse.set_constraint_tolerance(self.constraint_tolerance)

            os.chdir(str(results_dir))
            t0 = time.time()
            solution_wrapper = inverse.solve()
            elapsed = time.time() - t0

            solution = solution_wrapper.getMocoSolution()
            self._solution = solution
            success = bool(solution.success())
            solver_status = solution.getStatus()
            sol_path = results_dir / self.solution_filename
            if not success:
                error = f"MocoInverse solver failed: {solver_status}"
                errors.append(error)
                logger.error("%s", error)
                sol_path = sol_path.with_name(f"{sol_path.stem}_failed.sto")
                # Native failed solutions are sealed against trajectory access.
                solution.unseal()
            solution.write(str(sol_path))
            write_moco_settings_snapshot(self, sol_path)

            if success and self.generate_report:
                try:
                    model = model_proc.process()
                    report = osim.report.Report(
                        model, str(sol_path), bilateral=self.bilateral
                    )
                    report.generate()
                except Exception as e:
                    warnings.append(f"Report generation failed: {e}")

            return MocoInverseResult(
                success=success,
                objective=solution.getObjective(),
                num_iterations=solution.getNumIterations(),
                solver_duration_s=elapsed,
                solver_status=solver_status,
                solution_file=sol_path,
                results_directory=results_dir,
                start_time=start,
                end_time=datetime.now(),
                warnings=warnings,
                errors=errors,
            )

        except Exception as e:
            errors.append(str(e))
            logger.error("MocoInverse failed: %s", e)
            failed_path = Path(self.solution_filename)
            failed_path = (results_dir / failed_path).with_name(
                f"{failed_path.stem}_failed.sto"
            )
            try:
                write_moco_settings_snapshot(self, failed_path)
            except Exception as snapshot_error:
                errors.append(f"Settings snapshot failed: {snapshot_error}")
            return MocoInverseResult(
                success=False,
                solver_status=solver_status,
                solver_duration_s=elapsed,
                warnings=warnings,
                results_directory=results_dir,
                start_time=start,
                end_time=datetime.now(),
                errors=errors,
            )
        finally:
            os.chdir(prev_dir)

    def cli_cmd(self) -> None:
        print(self.run().model_dump_json(indent=2, exclude_none=True))


def solveMocoInverse(
    model_file: str,
    external_loads_file: str,
    coordinates_file: str,
    solution_path: str | None = None,
    initial_time: float = 0.0,
    final_time: float = -1.0,
    mesh_interval: float = 0.02,
    active_fiber_force_scale: float = 1.5,
    muscle_path_set_file: str | None = None,
    generate_report: bool = True,
    bilateral: bool = True,
):
    """Legacy functional interface — delegates to MocoInverseSettings."""
    sol_filename = "moco_inverse_solution.sto"
    if solution_path is not None:
        p = Path(solution_path)
        results_dir = p.parent
        sol_filename = p.name
    else:
        results_dir = Path.cwd()
        sol_filename = Path(coordinates_file).stem + "_MocoInverse_solution.sto"

    settings = MocoInverseSettings(
        model_path=Path(model_file),
        coordinates_path=Path(coordinates_file),
        external_loads_path=Path(external_loads_file) if external_loads_file else None,
        results_directory=results_dir,
        solution_filename=sol_filename,
        initial_time=initial_time,
        final_time=final_time if final_time > 0 else None,
        model_processing=MocoModelProcessingSettings(
            active_fiber_force_scale_width=active_fiber_force_scale,
            muscle_path_set_file=Path(muscle_path_set_file) if muscle_path_set_file else None,
        ),
        mesh_interval=mesh_interval,
        generate_report=generate_report,
        bilateral=bilateral,
    )
    return settings.run()
