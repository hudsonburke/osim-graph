import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
from pathlib import Path

from pydantic import BaseModel, Field, FilePath
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
TOOL_MODULE_PATH = SRC_ROOT / "osimpy" / "tools" / "tool.py"
CLI_MODULE_PATH = SRC_ROOT / "osimpy" / "cli.py"


def load_tool_module(monkeypatch):
    pydantic_settings_pkg = types.ModuleType("pydantic_settings")

    class CliApp:
        @staticmethod
        def run(cls, cli_args=None):
            if cli_args is None:
                cli_args = []
            parsed = {}
            index = 0
            while index < len(cli_args):
                key = cli_args[index]
                if not key.startswith("--"):
                    index += 1
                    continue
                parsed[key[2:].replace("-", "_")] = cli_args[index + 1]
                index += 2
            instance = cls(**parsed)
            instance.cli_cmd()
            return instance

    setattr(pydantic_settings_pkg, "CliApp", CliApp)
    monkeypatch.setitem(sys.modules, "pydantic_settings", pydantic_settings_pkg)

    osimpy_pkg = types.ModuleType("osimpy")
    osimpy_pkg.__path__ = [str(SRC_ROOT / "osimpy")]
    monkeypatch.setitem(sys.modules, "osimpy", osimpy_pkg)

    tools_pkg = types.ModuleType("osimpy.tools")
    tools_pkg.__path__ = [str(SRC_ROOT / "osimpy" / "tools")]
    monkeypatch.setitem(sys.modules, "osimpy.tools", tools_pkg)

    io_pkg = types.ModuleType("osimpy.io")
    io_pkg.__path__ = [str(SRC_ROOT / "osimpy" / "io")]

    monkeypatch.setitem(sys.modules, "osimpy.io", io_pkg)

    spec = importlib.util.spec_from_file_location("osimpy.tools.tool", TOOL_MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "osimpy.tools.tool", module)
    spec.loader.exec_module(module)
    return module


def test_make_cli_smoke(monkeypatch):
    module = load_tool_module(monkeypatch)
    ToolResult = module.ToolResult
    ToolSettings = module.ToolSettings

    class DummyResult(ToolResult):
        marker_file: FilePath | None = Field(None, description="Dummy output file")

    class DummyTool:
        def __init__(self, marker_name: str):
            self.marker_name = marker_name

        def printToXML(self, path: str) -> None:
            Path(path).write_text("<dummy />", encoding="utf-8")

        def run(self) -> bool:
            Path(self.marker_name).write_text("done", encoding="utf-8")
            return True

    class DummySettings(ToolSettings[DummyResult]):
        marker_output: str = Field(description="Marker output file name")

        def create_tool(self):
            return DummyTool(self.marker_output)

        def resolve_output_files(self):
            return {"marker_file": self._resolve_output(self.marker_output)}

    with tempfile.TemporaryDirectory(prefix="osimpy-cli-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        model_path = tmp_path / "model.osim"
        model_path.write_text("model", encoding="utf-8")
        results_dir = tmp_path / "results"
        results_dir.mkdir()

        cli = DummySettings.make_cli()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            result = cli(
                [
                    "--name",
                    "demo",
                    "--model-path",
                    str(model_path),
                    "--results-directory",
                    str(results_dir),
                    "--marker-output",
                    "marker.txt",
                ]
            )

        payload = stdout.getvalue().strip()
        parsed = json.loads(payload)

        assert result.success is True
        assert result.marker_file is not None
        assert Path(result.marker_file).name == "marker.txt"
        assert Path(parsed["setup_file"]).exists()
        assert Path(parsed["marker_file"]).exists()


def test_top_level_cli_registers_moco_subcommands(monkeypatch):
    pydantic_settings_pkg = types.ModuleType("pydantic_settings")

    class CliApp:
        @staticmethod
        def run_subcommand(instance):
            return instance

    class CliSubCommand:
        def __class_getitem__(cls, item):
            return item

    setattr(pydantic_settings_pkg, "CliApp", CliApp)
    setattr(pydantic_settings_pkg, "CliSubCommand", CliSubCommand)
    monkeypatch.setitem(sys.modules, "pydantic_settings", pydantic_settings_pkg)

    osimpy_pkg = types.ModuleType("osimpy")
    osimpy_pkg.__path__ = [str(SRC_ROOT / "osimpy")]
    monkeypatch.setitem(sys.modules, "osimpy", osimpy_pkg)

    tools_pkg = types.ModuleType("osimpy.tools")
    tools_pkg.__path__ = [str(SRC_ROOT / "osimpy" / "tools")]
    monkeypatch.setitem(sys.modules, "osimpy.tools", tools_pkg)

    moco_pkg = types.ModuleType("osimpy.moco")
    moco_pkg.__path__ = [str(SRC_ROOT / "osimpy" / "moco")]
    monkeypatch.setitem(sys.modules, "osimpy.moco", moco_pkg)

    class DummySettings(BaseModel):
        def cli_cmd(self) -> None:
            return None

    for module_name, attr_name in [
        ("osimpy.tools.scale", "ScaleSettings"),
        ("osimpy.tools.ik", "IKSettings"),
        ("osimpy.tools.id", "IDSettings"),
        ("osimpy.tools.cmc", "CMCSettings"),
        ("osimpy.moco.inverse", "MocoInverseSettings"),
        ("osimpy.moco.track", "MocoTrackSettings"),
    ]:
        module = types.ModuleType(module_name)
        setattr(module, attr_name, DummySettings)
        monkeypatch.setitem(sys.modules, module_name, module)

    spec = importlib.util.spec_from_file_location("osimpy.cli", CLI_MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "osimpy.cli", module)
    spec.loader.exec_module(module)

    model_fields = module.OsimPyCli.model_fields
    assert model_fields["moco_inverse"].alias == "moco-inverse"
    assert model_fields["moco_track"].alias == "moco-track"


@pytest.mark.parametrize("failure", ["false", "exception", "create", "setup"])
def test_tool_failure_hides_stale_output_and_restores_cwd(tmp_path, monkeypatch, caplog, failure):
    module = load_tool_module(monkeypatch)

    class AnalysisResult(module.ToolResult):
        motion_file: FilePath | None = None

        def load_motion(self):
            return self._load_sto(self.motion_file)

    class NativeTool:
        def printToXML(self, path):
            if failure == "setup":
                raise RuntimeError("could not serialize setup")
            Path(path).write_text("<OpenSimDocument />", encoding="utf-8")

        def run(self):
            if failure == "exception":
                raise RuntimeError("native analysis failed")
            return False

    class AnalysisSettings(module.ToolSettings[AnalysisResult]):
        def create_tool(self):
            if failure == "create":
                raise RuntimeError("could not create native tool")
            return NativeTool()

        def resolve_output_files(self):
            return {"motion_file": self._resolve_output("motion.sto")}

    model = tmp_path / "model.osim"
    model.write_text("model", encoding="utf-8")
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    stale = results_dir / "motion.sto"
    stale.write_text("previous successful analysis", encoding="utf-8")
    settings = AnalysisSettings(
        name="failure", model_path=model, results_directory=results_dir,
        output_setup_file="setup.xml",
    )
    previous_cwd = Path.cwd()

    result = settings.run()

    assert Path.cwd() == previous_cwd
    assert result.success is False
    assert result.motion_file is None
    assert result.errors
    assert result.errors[0] in caplog.text
    assert stale.read_text(encoding="utf-8") == "previous successful analysis"
    assert result.end_time >= result.start_time
    if failure in {"false", "exception"}:
        assert result.setup_file == results_dir / "setup.xml"
    else:
        assert result.setup_file is None
    if failure == "false":
        assert "returned False" in result.errors[0]
    with pytest.raises(FileNotFoundError, match="Output file not available"):
        result.load_motion()
