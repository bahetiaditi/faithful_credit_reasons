"""C13: the model card is generated from results/, fills or marks every heading, and never invents numbers."""

import json
import shutil

from fcr.eval.model_card import HEADINGS, PENDING, Evidence, missing_sections, render


def test_card_from_the_committed_results_fills_every_heading(repo_root):
    card = render(Evidence.load(repo_root), "abc1234")
    assert missing_sections(card) == []
    for h in HEADINGS:
        assert f"## {h}\n" in card
    assert "## 10. Test-week performance\n\nPending (C23)" in card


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
