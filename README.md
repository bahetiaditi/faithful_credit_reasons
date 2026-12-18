# Faithful Credit Reasons

When a lender rejects an application, it must tell the applicant the main reasons, and those reasons must accurately
describe what its model actually scored. Banks now want LLMs to write those letters. This project builds an
out-of-time-validated credit default model on Home Credit's stability benchmark, adds an LLM letter-writing layer,
and **uses the model itself as ground truth**: an LLM extractor reads the claims a letter makes, and code checks each
one against the model, re-scoring the application for any advice the letter gives.

**Read first:** the [write-up](docs/WRITEUP.md) (8-10 pages), then the [case studies](docs/CASE_STUDIES.md) and the
[model card](docs/MODEL_CARD.md). The full specification, every decision and the build log of all 28 commits are in
[REFERENCE.md](REFERENCE.md).

## Results

300 rejected test-week applicants, four ways to write their letter, 1,200 letters:

| Condition | The writer is given | Verifier pass, first attempt | after verify-and-regenerate | LLM grader pass | Adjudicated pass (upper bound) | Words | Reading grade |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | The model's 40 most important features, with this applicant's values | 0% | (no loop) | 0% | 0% | 179 | 9.1 |
| E1 | The true reasons and their weights | 17% | (no loop) | 34% | 5% | 175 | 9.1 |
| E2 | Only the verified reasons | **83%** | 100% | 68% | 89% | 73 | 7.2 |
| E3 | E2 plus advice already re-scored by the model | **86%** | 100% | 38% | 90% | 78 | 7.2 |

The "after verify-and-regenerate" 100% is true by construction: the loop stops only when the verifier accepts the
letter, so the first attempt and the adjudicated rate are the numbers that measure faithfulness.

![Faithful letters by condition](results/c26/figures/faithfulness.png)

| Claim, with its rule fixed before any letter was written | Verdict |
| --- | --- |
| 1. Ungrounded LLM letters are fluent but unfaithful | **Supported**: no E0 letter passes; its reasons match the model's a third of the time; E2 passes 83% at the first attempt |
| 1b. An LLM grader under-detects their errors | **Inconclusive**: pooled over all letters it misses 13-16% of failing ones (the rule needed 25%); on E1 alone it misses 34%, and it almost never sees infeasible advice or invented numbers (2-3%) |
| 2. Grounding plus verification makes letters faithful at a small readability cost | **Supported** on the pre-registered verifier rule; **falsified** on the adjudicated verdicts (89-90%); no readability cost |
| 3. Monotone constraints and the SHAP reference set explanation quality | **Falsified**: every effect under 2 points; grouping features into reasons is what matters (+18.7) |

What it shows: letting code decide the reasons and the LLM only phrase them removes fabrication, omission and invalid
advice almost entirely, but a verifier built on extracted claims has blind spots of its own ("your credit history is
limited", generic advice), so a letter is only as faithful as the checks behind it. The adjudication of the 402 letters
where the grader and the verifier disagreed was done by blind LLM annotators from a fourth model family, not by a
person; see the write-up.

**The model.** G2, LightGBM on 453 features with monotone constraints on 79 of them, trained on weeks 0-63 of 1.5 million applications and read
once on test weeks 78-91: ROC-AUC 0.867 (unconstrained G1 0.868, logistic scorecard S0 0.807), calibrated PD, an
85%-approval threshold. Calibration differs by group (women 0.71, men 1.14, under-25 1.78 observed over predicted);
see the model card. Outcomes exist only for loans Home Credit granted, so the study's "rejected applicants" are
approved loans this model would reject.

## How it works

Code decides what the reasons are, the LLM only puts them into words, and a verifier checks every claim before a letter
is released.

1. **Attribution**: exact interventional TreeSHAP on G2's log-odds, against applicants the model approved but only
   just (`fcr.explain.treeshap`, written from scratch because shap refuses interventional mode with categorical splits).
2. **Reason groups**: a reviewed map of the 453 features into 27 customer-language reasons, with masked and
   family-status proxies never named (`configs/reason_groups.yaml`, `docs/REASON_GROUPS_REVIEW.md`).
3. **Recourse**: five consistent levers (a smaller amount, paying down debt, clearing arrears, pausing applications,
   documenting income), each change confirmed by re-scoring the model (`fcr.explain.recourse`).
4. **Letters**: gpt-oss-120b writes, Gemma 4 31B extracts claims, DeepSeek-V3.2 grades, all on DeepInfra
   (`fcr.generate`, `fcr.llm`); the run cost $1.58.
5. **Verifier**: plain Python, nine failure modes, every recourse claim re-scored (`fcr.verify`).

## Reproducing

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest -q
python scripts/smoke_c28.py
```

On macOS LightGBM also needs OpenMP (`brew install libomp`). `smoke_c28.py` clones the repository into a fresh folder
and runs the tests and every smoke step there on synthetic, competition-shaped fixtures, offline, with no data, models or
API key. That checks the code runs end to end; the numbers come only from the real runs, each listed with its commit
and driver in [notebooks/RUNS.md](notebooks/RUNS.md). The competition data, the 50k-application sample, the letters and
the annotation sheets are not redistributed; only aggregates are committed under `results/`.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/fcr/` | The package: data, features, models, monitoring, explain, generate, verify, llm, eval |
| `configs/` | Every tunable value (validated on load), the reason-group map, recourse levers, verifier lexicon, grader rubric |
| `scripts/smoke_cNN.py` | One script per commit; each prints its commit and ends `SMOKE PASSED` or says what failed |
| `tests/` | Runs on synthetic fixtures; no download needed |
| `notebooks/` | Thin Kaggle drivers pinned to a commit, and the table of every run |
| `results/` | Metrics, tables and figures (aggregates only) |
| `docs/` | Write-up, model card, case studies, annotation guide, reason-group review |
| `annotations/` | The annotation labels (labels and condition only, no text or ids) |

## License

MIT
