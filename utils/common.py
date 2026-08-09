from __future__ import annotations
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def setup_logging(log_file: Path, is_main: bool = True) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handlers = [logging.FileHandler(log_file)]
    if is_main:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True,
    )


def print_log(message: Any, is_main: bool = True) -> None:
    if is_main:
        print(message)
        logging.info(str(message))


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def strip_module_prefix(state_dict: dict) -> dict:
    return {k.replace('module.', '', 1) if k.startswith('module.') else k: v for k, v in state_dict.items()}
