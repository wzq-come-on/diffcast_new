from __future__ import annotations

from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tests.native_migration.test_motion_residual_dit import (
    test_adapter_only_mode_and_motion_gradient,
    test_ddim_reuses_one_motion_encoding,
    test_motion_model_is_zero_init_equivalent_to_temporal_checkpoint,
    test_motion_registry_entry,
)


def main() -> None:
    checks = (
        test_motion_model_is_zero_init_equivalent_to_temporal_checkpoint,
        test_adapter_only_mode_and_motion_gradient,
        test_ddim_reuses_one_motion_encoding,
        test_motion_registry_entry,
    )
    for check in checks:
        check()
        print(f"PASS {check.__name__}", flush=True)


if __name__ == "__main__":
    main()
