"""Shared start of every model script (C8 onwards): find the feature dataset, verify it, drop the test rows.

Three modes:
    real        the fcr-features Kaggle Dataset (or $FCR_FEATURES_DIR), full table
    local       the 50k sample installed in data/ by `smoke_c07.py --local`
    synthetic   the C5-C7 pipeline run on generated fixtures, in a temp dir
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from fcr.config import Config, resolve_path
from fcr.data.dataset import (
    REGISTRY, SAMPLE, FeatureTable, feature_dataset_candidates, load_feature_table, locate_feature_dataset,
)
from fcr.models.guard import development_table, train_validation
from fcr.runinfo import expected_commit_problem, git_commit


@dataclass
class Run:
    mode: str
    cfg: Config
    table: FeatureTable          # test rows already removed
    train: pl.DataFrame
    validation: pl.DataFrame
    directory: Path              # the dataset
    work: Path                   # where results go
    registry: dict[str, dict]    # kept features only

    @property
    def label(self) -> str:
        return {"real": "REAL", "local": "LOCAL (50k sample)", "synthetic": "SYNTHETIC"}[self.mode]


def synthetic_cfg(cfg: Config) -> Config:
    return cfg.model_copy(update={"features": cfg.features.model_copy(
        update={"corr_sample_cases": 1500, "min_minority_rows": 20})})


def build_synthetic_dataset(cfg: Config) -> Path:
    """C5-C7 on fixtures, into a temp dir; returns the dataset directory."""
    from fcr.data.build import ensure_features
    from fcr.data.dataset import write_feature_dataset
    from fcr.data.loader import discover_families, load_base
    from fcr.data.split import assign_split, build_lock
    from fcr.data.synthetic import SyntheticSpec, generate_synthetic_dataset
    from fcr.features.matrix import build_model_matrix

    root = Path(tempfile.mkdtemp(prefix="fcr_synthetic_run_"))
    generate_synthetic_dataset(root, SyntheticSpec(seed=cfg.project.seed))
    families = discover_families(root / "parquet_files" / "train")
    base = assign_split(load_base(families), cfg.split)
    manifest = ensure_features(families, base, cfg, root / "c05" / "features", root / "c05" / "manifest.csv",
                               log=lambda *_: None)
    result = build_model_matrix(root / "c05" / "features", manifest, base, cfg)
    matrix = result.matrix.join(base.select("case_id", "split"), on="case_id")
    out = root / "fcr_features"
    write_feature_dataset(out, matrix, result.slices, pl.DataFrame(result.registry), result.levels,
                          build_lock(base, cfg.split), cfg, commit=git_commit(), sample_cases=500)
    return out


def _load(cfg: Config, mode: str) -> tuple[Config, FeatureTable, Path, Path] | None:
    """The verified feature table for `mode` with every split still in it; None (message printed) if not found."""
    problem = expected_commit_problem()
    if problem:
        print(problem)
        return None
    if mode == "synthetic":
        cfg = synthetic_cfg(cfg)
        directory = build_synthetic_dataset(cfg)
        table = load_feature_table(directory, cfg, sample=False, expected_lock=None)
        work = directory.parent
    elif mode == "local":
        directory = resolve_path(cfg.paths.local_data_dir)
        table = load_feature_table(directory, cfg, sample=True)
        work = Path(tempfile.mkdtemp(prefix="fcr_local_run_"))
    elif mode == "real":
        directory = locate_feature_dataset(cfg)
        if directory is None:
            candidates = feature_dataset_candidates(cfg)
            print(f"feature dataset '{cfg.paths.feature_dataset_name}' with features.parquet not found under /kaggle/input.")
            for c in candidates:
                print(f"  manifest without the full table: {c}  ({', '.join(sorted(p.name for p in c.iterdir()))})")
            print("Attach the fcr-features Dataset (latest version), or set FCR_FEATURES_DIR.")
            return None
        table = load_feature_table(directory, cfg, sample=False)
        work = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(tempfile.mkdtemp())
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return cfg, table, directory, work


def _run(mode: str, cfg: Config, full: FeatureTable, directory: Path, work: Path) -> Run:
    table = development_table(full, cfg)
    train, validation = train_validation(table, cfg)
    registry = pl.read_csv(directory / REGISTRY, infer_schema_length=10000).filter(pl.col("status") == "kept")
    return Run(mode, cfg, table, train, validation, directory, work,
               {r["feature"]: r for r in registry.iter_rows(named=True)})


def open_run(cfg: Config, mode: str) -> Run | None:
    """Load and verify the dataset for `mode`; None (with a message printed) if it cannot be found."""
    loaded = _load(cfg, mode)
    return None if loaded is None else _run(mode, *loaded)


@dataclass
class FinalRun:
    """The development run plus the test weeks, for the final evaluation only (C23 onwards, Section 7.5).

    `run` is exactly what open_run returns (test rows removed). `test` and `test_slices` are the test-week rows;
    `sample_ids` are the case ids of the 50k local sample (the LLM evaluation set is drawn from these, so that C24
    can run on the Mac). Locally the table is the sample, so every row is in it."""
    run: Run
    test: pl.DataFrame
    test_slices: pl.DataFrame
    sample_ids: pl.Series


def open_final(cfg: Config, mode: str) -> FinalRun | None:
    loaded = _load(cfg, mode)
    if loaded is None:
        return None
    cfg, full, directory, work = loaded
    run = _run(mode, cfg, full, directory, work)
    test = full.split("test")
    if test.height and test["WEEK_NUM"].min() < cfg.split.test_weeks[0]:
        raise AssertionError("rows labelled test fall before the first test week")
    test_slices = full.slices.join(test.select("case_id"), on="case_id", how="semi")
    if mode == "real":
        sample_ids = pl.read_parquet(directory / SAMPLE, columns=["case_id"])["case_id"]
    else:
        sample_ids = full.matrix["case_id"]
    return FinalRun(run, test, test_slices, sample_ids)


def mode_from_args(args) -> str:
    return "synthetic" if getattr(args, "synthetic", False) else "local" if getattr(args, "local", False) else "real"
