# Where every committed result was produced

Each results folder records the commit it ran at (`commit` in its `cNN_summary.json`). The Kaggle runs below use
one of the two drivers in this folder: set `SHA` and the last line to the row's values. `fcr-build.ipynb` and
`fcr-models.ipynb` are committed pinned to the dataset build and the final test-week evaluation. The local runs use the
50k sample on the Mac (`--local`, with `FCR_MODELS_DIR` pointing at the saved models); the LLM runs need
`DEEPINFRA_API_KEY` in `.env` and are cached, so a rerun at the same commit costs nothing.

| Results | Commit | Where | Last line of the driver, or the local command | Inputs |
| --- | --- | --- | --- | --- |
| c04 | c531cdc | Kaggle | `!python /tmp/fcr/scripts/smoke_c04.py` | competition |
| c06 | dd43195 | Kaggle | `!python /tmp/fcr/scripts/smoke_c06.py` | competition |
| c07 (features a04a6f3) | a04a6f3 | Kaggle, `fcr-build` | `smoke_c05.py`, then `smoke_c07.py --clean-working` | competition |
| c08, c09 | f4e9340 | Kaggle, `fcr-models` | `!python /tmp/fcr/scripts/smoke_c08.py`, then `smoke_c09.py` | fcr-build output, competition |
| c10 | 5a05a40 | Kaggle, `fcr-models` | `!python /tmp/fcr/scripts/smoke_c10.py` | fcr-build output, models, competition |
| c11 | 4fb132d | Kaggle, `fcr-models` | `!python /tmp/fcr/scripts/smoke_c11.py` | as above |
| c12 | 886ed57 | Kaggle, `fcr-models` | `!python /tmp/fcr/scripts/smoke_c12.py` | as above |
| c14 | 12645bf | Kaggle, `fcr-models` | `!python /tmp/fcr/scripts/smoke_c14.py` | as above |
| c15, c16, c17, c17_1 | 43b474f | Kaggle, `fcr-models` | `smoke_c15.py`, `smoke_c16.py`, `smoke_c17.py`, `smoke_c17_1.py` | as above |
| c18 | d15eb05 | Kaggle, `fcr-models` | `!python /tmp/fcr/scripts/smoke_c18.py` | as above |
| c19 | e81cd22 | Mac | `python scripts/smoke_c19.py --local` | sample, models |
| c20, c21 | db2a3ae | Mac | `python scripts/smoke_c20.py --local`, `smoke_c21.py --local` | sample, models |
| c22 | dd0e7bb | Mac | `python scripts/smoke_c22.py --local` | the C19-C21 dev letters |
| c23 | 91f3ad4 | Kaggle, `fcr-models` (as committed) | `!python /tmp/fcr/scripts/smoke_c23.py` | as above; reads the test weeks once |
| c23_1 | 37b84fc | Kaggle, `fcr-models` | `!python /tmp/fcr/scripts/smoke_c17.py --test-weeks` | as above |
| c24 | 0e1f29c | Mac | `python scripts/smoke_c24.py --local` | sample, models, `data/c23_llm_set.json` |
| c25 | 0f9acfc | Mac | `python scripts/smoke_c25.py --local` | the C24 store and the C25 sheets |
| c26 | 179dd8c | Mac | `python scripts/smoke_c26.py --local` | as above |

A `+dirty` suffix in a summary means the run used uncommitted changes that were committed with its results in the
next commit (C20, C21, C24 to C26); the build log in REFERENCE.md gives each run's exact history.

**Without the data.** `python scripts/smoke_c28.py` clones the repository and runs the tests and every step above on
synthetic, competition-shaped fixtures, offline and with no models, which checks that the code at a commit runs end to
end. It cannot reproduce the numbers; only the runs above can.
