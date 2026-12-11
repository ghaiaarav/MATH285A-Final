import csv

import pytest

from battle8.analysis import analyze_run
from battle8.export import read_run_tables
from tests.replay.test_export_replay import build_fixture, write_csv


def test_canonical_figures(tmp_path):
    build_fixture(tmp_path)
    result = analyze_run(tmp_path)
    assert result["run_id"] == "synthetic-fixture"
    assert result["summary_rows"] == 4
    assert set(result["figures"]) == {
        "learning_curves", "final_scores", "time_price_heatmap", "budget_allocation", "game_comparison",
    }
    for name in result["figures"]:
        assert (tmp_path / "figures" / f"{name}.png").read_bytes().startswith(b"\x89PNG")
        assert (tmp_path / "figures" / f"{name}.pdf").read_bytes().startswith(b"%PDF")


def test_summary_math_is_checked_against_raw_heldout_rows(tmp_path):
    build_fixture(tmp_path)
    summary = tmp_path / "summary.csv"
    with summary.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    rows[0]["mean_score"] = "0.75"
    write_csv(summary, rows)
    with pytest.raises(ValueError, match="Summary mismatch.*mean_score"):
        read_run_tables(tmp_path)


def test_csv_schema_rejects_invalid_side(tmp_path):
    build_fixture(tmp_path)
    matches = tmp_path / "matches.csv"
    with matches.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    rows[0]["side"] = "2"
    write_csv(matches, rows)
    with pytest.raises(ValueError, match="side"):
        read_run_tables(tmp_path)
