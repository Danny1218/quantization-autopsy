from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.model_registry import expected_gguf_path, get_model_config, list_models
from src.transfer_probe_set import DEFAULT_TARGETED_QUANTS, DEFAULT_TRANSFER_PROBES, OPTIONAL_CONTROL_PROBES


def run_cmd(args: list[str], *, expect_success: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, *args],
        cwd=config.ROOT_DIR,
        text=True,
        capture_output=True,
        check=False,
    )
    if expect_success and proc.returncode != 0:
        raise AssertionError(
            f"command failed: {args}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    if not expect_success and proc.returncode == 0:
        raise AssertionError(f"command unexpectedly succeeded: {args}\nstdout:\n{proc.stdout}")
    return proc


def assert_probe_files_exist() -> None:
    missing = []
    for probe in [*DEFAULT_TRANSFER_PROBES, *OPTIONAL_CONTROL_PROBES]:
        path = config.V2_PROBES_DIR / f"{probe}.jsonl"
        if not path.exists():
            missing.append(str(path))
    if missing:
        raise AssertionError("missing transfer probe files: " + ", ".join(missing))


def assert_registry_loads() -> None:
    models = list_models()
    if not models:
        raise AssertionError("model registry returned no entries")
    cfg = get_model_config("qwen2_5_3b")
    if "fp16" not in cfg.quant_levels:
        raise AssertionError("qwen2_5_3b registry entry does not declare fp16")
    for quant in DEFAULT_TARGETED_QUANTS:
        expected_gguf_path(cfg.model_key, quant)


def assert_transfer_dry_run() -> None:
    proc = run_cmd(["src\\run_transfer_targeted.py", "--model-key", "qwen2_5_3b", "--dry-run"])
    if "transfer targeted sweep matrix" not in proc.stdout:
        raise AssertionError("dry-run did not print transfer matrix")
    for quant in DEFAULT_TARGETED_QUANTS:
        if f"model {quant}" not in proc.stdout:
            raise AssertionError(f"dry-run did not print model path status for {quant}")


def assert_missing_data_failures_are_clear() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        analyze = run_cmd(
            ["src\\analyze_transfer.py", "--model-key", "qwen2_5_3b", "--results-root", str(root)],
            expect_success=False,
        )
        if "ERROR: no transfer raw directory found" not in analyze.stderr:
            raise AssertionError(f"analyze_transfer missing-data message was unclear:\n{analyze.stderr}")

        compare = run_cmd(
            [
                "src\\compare_transfer.py",
                "--model-key",
                "qwen2_5_3b",
                "--transfer-results-dir",
                str(root / "missing_transfer"),
                "--out-dir",
                str(root / "comparison"),
            ],
            expect_success=False,
        )
        if "ERROR: missing required transfer artifact" not in compare.stderr:
            raise AssertionError(f"compare_transfer missing-artifact message was unclear:\n{compare.stderr}")


def assert_compileall() -> None:
    run_cmd(["-m", "compileall", "src"])


def main() -> None:
    assert_registry_loads()
    assert_probe_files_exist()
    assert_transfer_dry_run()
    assert_missing_data_failures_are_clear()
    assert_compileall()
    print("transfer tool validation ok")


if __name__ == "__main__":
    main()
