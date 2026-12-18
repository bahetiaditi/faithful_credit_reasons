"""C28: the clean-clone check. Clones the repository into a fresh folder and runs the tests and the whole pipeline
there on the synthetic fixtures, with no competition data, no saved models and no API key.

    python scripts/smoke_c28.py                     # clone this checkout's HEAD (commit first)
    python scripts/smoke_c28.py --from-github       # clone origin's main from GitHub instead
    python scripts/smoke_c28.py --fresh-venv        # also build a new virtualenv from requirements.txt (slow)

By default the clone runs on this interpreter's installed libraries with the clone's own src/ first on the path, so
the check is of the code and configs at that commit, not of this checkout's working tree. --fresh-venv also checks the
lock installs from scratch. Each step's output goes to a log in the clone; the table at the end says which passed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = "https://github.com/bahetiaditi/faithful_credit_reasons.git"

# Every smoke script, in build order, with its synthetic flags. The LLM steps run offline on fixtures; C24 writes a
# letter store that C25 then re-judges, as on real data.
STEPS: list[tuple[str, list[str]]] = [
    ("c01", []), ("c02", ["--dry-run"]),
    ("c03", ["--synthetic"]), ("c04", ["--synthetic"]), ("c05", ["--synthetic"]), ("c06", ["--synthetic"]),
    ("c07", ["--synthetic"]), ("c08", ["--synthetic"]), ("c09", ["--synthetic"]), ("c10", ["--synthetic"]),
    ("c11", ["--synthetic"]), ("c12", ["--synthetic"]), ("c13", []),
    ("c14", ["--synthetic"]), ("c15", ["--synthetic"]), ("c16", ["--synthetic"]), ("c17", ["--synthetic"]),
    ("c17_1", ["--synthetic"]), ("c18", ["--synthetic"]),
    ("c19", ["--synthetic", "--offline"]), ("c20", ["--synthetic", "--offline"]),
    ("c21", ["--synthetic", "--offline"]), ("c22", ["--synthetic", "--offline"]),
    ("c23", ["--synthetic"]), ("c24", ["--synthetic", "--offline", "--store", "{store}"]),
    ("c25", ["--synthetic", "--offline", "--records", "{store}"]), ("c26", []), ("c26", ["--synthetic"]),
]


def run(cmd: list[str], cwd: Path, env: dict, log: Path, timeout: int = 3600) -> tuple[bool, float]:
    started = time.perf_counter()
    with log.open("w") as fh:
        try:
            p = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
            ok = p.returncode == 0
        except subprocess.TimeoutExpired:
            fh.write(f"\nTIMEOUT after {timeout}s\n")
            ok = False
    return ok, time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-github", action="store_true")
    parser.add_argument("--fresh-venv", action="store_true")
    parser.add_argument("--keep", action="store_true", help="keep the clone folder afterwards")
    parser.add_argument("--only", nargs="*", help="run only these steps, e.g. c18 c24 c25")
    args = parser.parse_args()
    here = Path(__file__).resolve().parents[1]
    base = Path(tempfile.mkdtemp(prefix="fcr_clean_"))
    clone = base / "repo"
    source = REPO if args.from_github else str(here)
    subprocess.run(["git", "clone", "-q", source, str(clone)], check=True)
    if not args.from_github:
        head = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        subprocess.run(["git", "-C", str(clone), "checkout", "-q", head.strip()], check=True)
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            print("note: this checkout has uncommitted changes; the clone checks the last commit, not them")
    commit = subprocess.run(["git", "-C", str(clone), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    print(f"clean clone of {commit} in {clone}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FCR_")}
    for key in ("DEEPINFRA_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "GEMINI_PAID_TIER"):
        env.pop(key, None)
    python = sys.executable
    logs = base / "logs"
    logs.mkdir()
    results: list[tuple[str, bool, float]] = []
    if args.fresh_venv:
        venv = base / "venv"
        ok, t = run([sys.executable, "-m", "venv", str(venv)], clone, env, logs / "venv.log")
        python = str(venv / "bin" / "python")
        ok2, t2 = run([python, "-m", "pip", "install", "-q", "-r", "requirements.txt"], clone, env,
                      logs / "pip.log")
        ok3, t3 = run([python, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"], clone, env, logs / "pip_e.log")
        results.append(("fresh virtualenv from requirements.txt", ok and ok2 and ok3, t + t2 + t3))
    else:
        env["PYTHONPATH"] = str(clone / "src") + os.pathsep + env.get("PYTHONPATH", "")
    # The clone has no .env, so no key is read; scripts that would call an API run offline or dry.
    store = base / "c24_store"
    if not args.only:
        ok, t = run([python, "-m", "pytest", "-q", "-p", "no:cacheprovider"], clone, env, logs / "pytest.log")
        results.append(("pytest", ok, t))
        print(f"  pytest: {'passed' if ok else 'FAILED'} ({t:.0f}s)", flush=True)
    for i, (step, flags) in enumerate(STEPS):
        if args.only and step not in args.only:
            continue
        cmd = [python, f"scripts/smoke_{step}.py", *[f.format(store=store) for f in flags]]
        name = f"smoke_{step} {' '.join(flags).replace('{store}', '<store>')}".strip()
        ok, t = run(cmd, clone, env, logs / f"{i:02d}_{step}.log")
        if ok:
            ok = "SMOKE PASSED" in (logs / f"{i:02d}_{step}.log").read_text()
        results.append((name, ok, t))
        print(f"  {name}: {'passed' if ok else 'FAILED'} ({t:.0f}s)", flush=True)
    failed = [r for r in results if not r[1]]
    print(f"\n== Clean clone of {commit}: {len(results) - len(failed)} of {len(results)} steps passed, "
          f"{sum(r[2] for r in results) / 60:.1f} min; logs in {logs}")
    for name, ok, t in results:
        if not ok:
            print(f"  FAILED: {name} (see {logs})")
    print("\n== Result")
    if failed:
        print("SMOKE FAILED")
        return 1
    if not args.keep:
        import shutil
        shutil.rmtree(base, ignore_errors=True)
    print("SMOKE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
