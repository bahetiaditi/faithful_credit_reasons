"""Facts about the current run that every smoke script prints: commit and peak memory."""

from __future__ import annotations

import resource
import subprocess
import sys
from pathlib import Path


def git_commit(repo: Path | None = None) -> str:
    """Short SHA of the checked-out commit, with '+dirty' when there are uncommitted changes."""
    repo = repo or Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                        stderr=subprocess.DEVNULL, text=True).strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown (not a git checkout)"


def peak_rss_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes.
    return peak / (1024**3 if sys.platform == "darwin" else 1024**2)


EXPECT_ENV = "FCR_EXPECT_COMMIT"


def expected_commit_problem(repo: Path | None = None) -> str | None:
    """A message if FCR_EXPECT_COMMIT is set and the checkout is a different commit.

    Set it in the Kaggle driver cell to the commit just pushed, so a run cannot silently use an older checkout
    (it did once: the C15.2 rerun ran at 064cb0e)."""
    import os
    want = os.environ.get(EXPECT_ENV, "").strip()
    if not want:
        return None
    have = git_commit(repo)
    if have.split("+")[0].startswith(want[:7]) or want.startswith(have.split("+")[0]):
        return None
    return f"{EXPECT_ENV}={want} but the checkout is {have}: pull the latest commit before running"


def changed_since(commit: str, paths: list[str], repo: Path | None = None) -> bool | None:
    """Whether any of `paths` differs between `commit` and HEAD; None if git cannot tell (unknown commit)."""
    repo = repo or Path(__file__).resolve().parents[2]
    sha = commit.split("+")[0].strip()
    if not sha or sha.startswith("unknown"):
        return None
    try:
        res = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", sha, "HEAD", "--", *paths],
                             stderr=subprocess.DEVNULL)
    except OSError:
        return None
    return {0: False, 1: True}.get(res.returncode)
