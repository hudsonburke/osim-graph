from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
from pydantic import Field, FilePath, model_validator

from ..io.sto import STOMetadata
from .tool import ToolResult, ToolSettings

logger = logging.getLogger(__name__)


class IKResult(ToolResult):
    """Result from Inverse Kinematics analysis.

    Attributes
    ----------
    motion_file : FilePath
        Path to the output motion (.mot) file containing computed coordinates
    """

    motion_file: FilePath | None = Field(
        None, description="Name of output motion file (.mot)"
    )

    def load_motion(self) -> tuple[pl.DataFrame, STOMetadata]:
        """Load the output motion file as a DataFrame."""
        return self._load_sto(self.motion_file)


class IKSettings(ToolSettings[IKResult]):
    """Inverse Kinematics tool settings.

    Configure and run inverse kinematics analysis to compute joint angles
    from marker trajectories.

    If ``setup_file`` is provided, the InverseKinematicsTool is initialised
    from that XML template (preserving IKTaskSet marker weights, constraint
    weight, accuracy, etc.) and then individual fields are applied on top.
    Otherwise a blank InverseKinematicsTool is created.
    """

    marker_path: FilePath = Field(description="Path to marker data file (.trc)")
    output_motion_file: str = Field(description="Name of output motion file (.mot)")

    task_set_path: FilePath | None = Field(
        None, description="IK task set for tracking (overrides template)"
    )
    marker_weights: dict[str, float] | None = Field(
        None, description="Marker tracking weights (overrides template task set)"
    )
    constraint_weight: float | None = Field(
        None,
        description="Weight for kinematic constraints (None = use template default)",
    )
    accuracy: float | None = Field(
        None, description="Convergence accuracy (None = use template default)"
    )
    report_marker_locations: bool | None = Field(
        None,
        description="Report marker locations in output (None = use template default)",
    )

    @model_validator(mode="after")
    def exclusive_task_specification(self) -> "IKSettings":
        if self.marker_weights is not None and self.task_set_path is not None:
            raise ValueError(
                "marker_weights and task_set_path cannot be specified together"
            )
        return self

    def resolve_output_files(self) -> dict[str, Path | None]:
        return {"motion_file": self._resolve_output(self.output_motion_file)}

    def create_tool(self) -> osim.InverseKinematicsTool:
        """Create and configure an InverseKinematicsTool instance.

        If ``setup_file`` is set, the tool is loaded from the template XML
        first (preserving IKTaskSet, constraint weight, accuracy, etc.).
        Individual settings are then applied on top.

        Returns
        -------
        InverseKinematicsTool
            Configured InverseKinematicsTool instance
        """
        import opensim as osim

        # --- Load from template or create blank ---
        if self.setup_path is not None:
            tool = osim.InverseKinematicsTool(str(self.setup_path.resolve()))
        else:
            tool = osim.InverseKinematicsTool()

        rel_model_path = self.get_relative_path(self.model_path)
        rel_marker_path = self.get_relative_path(self.marker_path)
        rel_results_dir = self.get_relative_path(self.results_directory)

        tool.set_model_file(rel_model_path)
        tool.setResultsDir(rel_results_dir)
        tool.setMarkerDataFileName(rel_marker_path)
        tool.setOutputMotionFileName(self.output_motion_file)

        initial_time = self.initial_time
        final_time = self.final_time
        if initial_time is None or final_time is None:
            try:
                trc = osim.MarkerData(str(self.marker_path.resolve()))
                if initial_time is None:
                    initial_time = trc.getStartFrameTime()
                if final_time is None:
                    final_time = trc.getLastFrameTime()
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load marker data from '{self.marker_path}': {e}"
                ) from e

        tool.setStartTime(initial_time)
        tool.setEndTime(final_time)

        # Override task set only if explicitly provided
        if self.task_set_path is not None:
            tool.set_IKTaskSet(osim.IKTaskSet(str(self.task_set_path)))
        elif self.marker_weights is not None:
            tasks = osim.IKTaskSet()
            for name, weight in self.marker_weights.items():
                task = osim.IKMarkerTask()
                task.setName(name)
                task.setWeight(weight)
                task.setApply(True)
                tasks.cloneAndAppend(task)
            tool.set_IKTaskSet(tasks)

        # Override constraint weight only if explicitly provided
        if self.constraint_weight is not None:
            tool.set_constraint_weight(self.constraint_weight)

        # Override accuracy only if explicitly provided
        if self.accuracy is not None:
            tool.set_accuracy(self.accuracy)

        # Override report_marker_locations only if explicitly provided
        if self.report_marker_locations is not None:
            tool.set_report_marker_locations(self.report_marker_locations)

        return tool
