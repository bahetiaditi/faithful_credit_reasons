"""C13: the model card is generated from results/, fills or marks every heading, and never invents numbers."""

import json
import shutil

from fcr.eval.model_card import HEADINGS, PENDING, Evidence, missing_sections, render


def test_card_from_the_committed_results_fills_every_heading(repo_root):
    card = render(Evidence.load(repo_root), "abc1234")
    assert missing_sections(card) == []
    for h in HEADINGS:
        assert f"## {h}\n" in card
    assert "## 10. Test-week performance\n\nRead once, at commit" in card       # C23.2: results/c23 is committed
    assert "Claim 3, final (C23.1, test weeks)" in card


def test_card_numbers_come_from_the_results_files(repo_root):
    card = render(Evidence.load(repo_root), "abc1234")
    g2 = json.loads((repo_root / "results/c10/g2_metrics.json").read_text())["validation"]
    th = json.loads((repo_root / "results/c11/thresholds.json").read_text())
    assert f"| G2 | {g2['roc_auc']:.3f} | {g2['gini']:.3f} |" in card
    assert f"tau = {100 * th['tau']:.2f}%" in card
    assert f"`{th['dataset_commit']}`" in card


def test_without_evidence_every_section_is_marked_pending(repo_root, tmp_path):
    (tmp_path / "results").mkdir()
    card = render(Evidence.load(tmp_path), "abc1234")
    assert missing_sections(card) == []
    for h in ("5. Performance on validation weeks", "6. Calibration and the decision threshold",
              "7. Stability and drift", "8. Fairness slices", "9. Explanations", "10. Test-week performance"):
        body = card.split(f"## {h}\n", 1)[1].split("\n## ", 1)[0].strip()
        assert body.startswith(PENDING), h


def test_partial_evidence_still_renders(repo_root, tmp_path):
    shutil.copytree(repo_root / "results" / "c10", tmp_path / "results" / "c10")
    card = render(Evidence.load(tmp_path), "abc1234")
    assert missing_sections(card) == []
    assert "| G2 | " in card and "Pending (C12)" in card


def test_missing_sections_catches_gaps():
    assert missing_sections("# x\n") == [f"missing: {h}" for h in HEADINGS]
    card = "\n".join(f"## {h}\n\ntext\n" for h in HEADINGS).replace("## 3. Data\n\ntext\n", "## 3. Data\n\n")
    assert missing_sections(card) == ["empty: 3. Data"]


def test_explanations_section_fills_from_c14(repo_root, tmp_path):
    shutil.copytree(repo_root / "results", tmp_path / "results")
    ref = {"reference": {"label": "R-approved", "rows": 1000}, "base_raw": -3.2, "base_pd": 0.035,
           "max_additivity_error": 1e-14, "mean_top4_share_of_positive": 0.41, "mean_masked_share_of_positive": 0.12,
           "first_feature_masked_share": 0.08}
    c14 = {"model": "G2", "max_reasons": 4, "leaf_mismatch_share": 0.0, "leaf_check_rows": 2000, "trees": 1009,
           "explained": {"explained": 5000, "rejected": 13931},
           "references": {"approved_near_threshold": ref,
                          "all": {**ref, "reference": {"label": "R-all", "rows": 1000}, "base_raw": -4.0}},
           "reference_comparison": {"first_feature_agreement": 0.55, "mean_top4_jaccard": 0.48}}
    (tmp_path / "results" / "c14").mkdir(exist_ok=True)
    (tmp_path / "results" / "c14" / "c14_summary.json").write_text(json.dumps(c14))
    card = render(Evidence.load(tmp_path), "abc1234")
    body = card.split("## 9. Explanations\n", 1)[1].split("\n## ", 1)[0].strip()
    assert not body.startswith(PENDING)
    assert "| R-approved | 1,000 | -3.200 | 3.50% |" in body and "55.0%" in body and "0.48" in body
    assert missing_sections(card) == []


def test_explanations_section_adds_reason_groups_from_c15(repo_root, tmp_path):
    shutil.copytree(repo_root / "results", tmp_path / "results")
    ref = {"max_additivity_error": 2e-14, "mean_top4_share_of_positive": 0.62,
           "mean_top4_share_of_positive_nameable": 0.58, "non_nameable_share_of_positive": 0.11,
           "adverse_set_has_non_nameable_share": 0.3, "adverse_set_has_changeable_share": 0.7}
    c15 = {"features": 453, "groups": 24, "references": {"approved_near_threshold": ref},
           "reference_comparison": {"nameable_groups": {"first_reason_agreement": 0.8, "mean_top4_jaccard": 0.75}}}
    (tmp_path / "results" / "c15").mkdir(exist_ok=True)
    (tmp_path / "results" / "c15" / "c15_summary.json").write_text(json.dumps(c15))
    card = render(Evidence.load(tmp_path), "abc1234")
    body = card.split("## 9. Explanations\n", 1)[1].split("\n## ", 1)[0]
    assert "**Reason groups (C15).**" in body and "62.0%" in body and "58.0%" in body and "0.75" in body
    assert "reason groups and the true adverse set (C15)" not in body


def test_explanations_section_adds_recourse_from_c16(repo_root, tmp_path):
    shutil.copytree(repo_root / "results", tmp_path / "results")
    c16 = {"recourse_share": 0.7, "single_lever_share": 0.6, "pair_share": 0.1, "confirmed_share": 1.0,
           "cheapest_on_stated_reason_share": 0.45,
           "levers": [{"action": "Apply for a smaller amount", "flips_alone_share": 0.3},
                      {"action": "Pay down existing debt", "flips_alone_share": 0.2}]}
    (tmp_path / "results" / "c16").mkdir(exist_ok=True)
    (tmp_path / "results" / "c16" / "c16_summary.json").write_text(json.dumps(c16))
    card = render(Evidence.load(tmp_path), "abc1234")
    body = card.split("## 9. Explanations\n", 1)[1].split("\n## ", 1)[0]
    assert "**Recourse (C16).**" in body and "apply for a smaller amount 30.0%" in body and "100.0%" in body
    assert "recourse (C16)," not in body


def test_explanations_section_adds_stability_from_c17(repo_root, tmp_path):
    shutil.copytree(repo_root / "results", tmp_path / "results")
    c17 = {"seeds": [43, 44, 45, 46, 47], "draws": 5, "perturbation_share": 0.01,
           "range_validity_pooled": {"G2": 0.81, "G1": 0.62}, "claim3_verdict": "supported",
           "effects": {"M1 range validity (G2 - G1)": 0.19, "M2 seed stability (R-approved - R-all)": None}}
    (tmp_path / "results" / "c17").mkdir(exist_ok=True)
    (tmp_path / "results" / "c17" / "c17_summary.json").write_text(json.dumps(c17))
    card = render(Evidence.load(tmp_path), "abc1234")
    body = card.split("## 9. Explanations\n", 1)[1].split("\n## ", 1)[0]
    assert "**Stability and claim 3 (C17" in body and "+19.0 points" in body and "**supported**" in body
    assert "stability (C17)," not in body


def test_test_week_numbers_come_from_the_c23_results(repo_root):
    import csv
    card = render(Evidence.load(repo_root), "abc1234")
    with (repo_root / "results/c23/test_metrics.csv").open() as fh:
        g2 = next(r for r in csv.DictReader(fh) if r["model"] == "G2" and r["split"] == "test")
    assert f"| G2 | test | {int(g2['cases']):,} | {float(g2['roc_auc']):.3f} |" in card
    c23_1 = json.loads((repo_root / "results/c23_1/c23_1_summary.json").read_text())
    assert f"Claim 3 is **{c23_1['claim3_verdict']}**" in card
    s10 = card.split("## 10. Test-week performance\n", 1)[1].split("\n## ", 1)[0]
    s5 = card.split("## 5. Performance on validation weeks\n", 1)[1].split("\n## ", 1)[0]
    assert "test" not in s5.lower().replace("test-week", "")       # validation sections stay validation-only
    assert "G2" in s10


def test_committed_card_reports_the_letters_and_their_caveats(repo_root):
    card = render(Evidence.load(repo_root), "abc1234")
    body = card.split("## 9. Explanations\n", 1)[1].split("\n## ", 1)[0]
    assert "**Letters (C24-C26).**" in body and "| E2 | 100.0%" in body
    assert "not a person's" in body and "What the verifier misses" in body
    assert "blind Claude annotator, not a person" in card.split("## 11.", 1)[1]
