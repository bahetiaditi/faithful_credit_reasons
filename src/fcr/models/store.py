"""Find, load and carry forward saved models (C10 onwards).

Models are saved as `models/<name>.txt` (LightGBM) plus `models/<name>.json`
(features, levels, parameters, metrics, and the dataset commit they were trained
on). A model script looks in its own output first, then in any attached Kaggle
input (the fcr-models Dataset, or a previous fcr-models notebook's output).

Every script that writes models also copies the ones it loaded into its own
output, so the newest fcr-models version always holds the full set.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import lightgbm as lgb

from fcr.data.dataset import KAGGLE_INPUT_ROOT


def model_candidates(name: str, search_root: Path = KAGGLE_INPUT_ROOT, max_depth: int = 7,
                     suffix: str = ".txt") -> list[Path]:
    found: list[Path] = []
    if not search_root.is_dir():
        return found
    for depth in range(1, max_depth + 1):
        for path in sorted(search_root.glob("/".join(["*"] * depth) + f"/{name}{suffix}")):
            meta = path.with_suffix(".json")
            try:
                if meta.is_file() and json.loads(meta.read_text()).get("model", "").lower() == name.lower():
                    found.append(path)
            except (OSError, json.JSONDecodeError):
                continue
    return found


def locate_model(name: str, work: Path, search_root: Path = KAGGLE_INPUT_ROOT, suffix: str = ".txt",
                 use_env: bool = True) -> Path | None:
    """$FCR_MODELS_DIR/<name><suffix>, else this run's models/, else an attached Kaggle input. Synthetic runs pass
    use_env=False: real models cannot score the fixture's features."""
    env = os.environ.get("FCR_MODELS_DIR") if use_env else None
    if env and (Path(env) / f"{name}{suffix}").is_file():
        return Path(env) / f"{name}{suffix}"
    own = work / "models" / f"{name}{suffix}"
    if own.is_file() and own.with_suffix(".json").is_file():
        return own
    found = model_candidates(name, search_root, suffix=suffix)
    return found[0] if found else None


def load_model(path: Path) -> tuple[lgb.Booster, dict]:
    return lgb.Booster(model_file=str(path)), json.loads(path.with_suffix(".json").read_text())


def carry_forward(path: Path, work: Path) -> Path:
    """Copy a model found in an input into this run's output, so the next Dataset version keeps it."""
    dest = work / "models"
    dest.mkdir(parents=True, exist_ok=True)
    if path.parent.resolve() == dest.resolve():
        return path
    for suffix in (path.suffix, ".json"):
        shutil.copy2(path.with_suffix(suffix), dest / path.with_suffix(suffix).name)
    return dest / path.name
