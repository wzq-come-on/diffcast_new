"""Minimal dependency-free runner for the migrated native model tests."""
from __future__ import annotations

import importlib
import inspect
import sys
import tempfile
import traceback
from pathlib import Path


MODULES = (
    "test_deterministic_registry",
    "test_lightning_optimizer_groups",
    "test_model_composition",
    "test_rescasformer",
    "test_temporal_residual_dit",
    "test_trajres_diffusion",
    "test_udip",
)


def main() -> int:
    failed = 0
    for module_name in MODULES:
        module = importlib.import_module(module_name)
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if not name.startswith("test_"):
                continue
            try:
                parameters = inspect.signature(function).parameters
                if parameters:
                    if tuple(parameters) != ("tmp_path",):
                        raise TypeError(f"unsupported test fixture(s): {tuple(parameters)}")
                    with tempfile.TemporaryDirectory(prefix="native-model-test-") as folder:
                        function(Path(folder))
                else:
                    function()
            except Exception:
                failed += 1
                print(f"FAILED {module_name}::{name}", flush=True)
                traceback.print_exc()
            else:
                print(f"PASSED {module_name}::{name}", flush=True)
    print(f"SUMMARY failed={failed}", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
