import csv
import gzip
import json

import numpy as np
import pytest

from battle8 import canonical_hash
from battle8.evaluate import aggregate_summary_rows
from battle8.export import export_run, load_exhibition
from battle8.games import make_game
from battle8.games.base import play_match


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")


def build_fixture(run):
    """Exercise file contracts with simulator-generated test matches."""
    config = {"chess": {"max_plies": 4}, "spleef": {"max_plies": 4},
              "conditions": [{"name": "smoke", "budget_seconds": 1, "price_multiplier": 1}]}
    manifest = {"schema_version": 1, "run_id": "synthetic-fixture", "config": config,
                "config_hash": canonical_hash(config), "created_utc": "2000-01-01T00:00:00Z",
                "budget_mode": "work", "source_commit": "fixture", "benchmark_hashes": {},
                "baseline_hashes": {}, "hardware": {}, "completed_units": [], "missing_units": ["other-condition"]}
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    matches, trajectories, updates, events = [], [], [], []
    for game_name in ("chess", "spleef"):
        game = make_game(game_name, config)
        baseline = game.common_baseline()
        common = {"schema_version": 1, "run_id": manifest["run_id"], "game": game_name}
        group = {**common, "condition": "smoke", "learner": "sa", "replicate": 0}
        for phase in range(2):
            for side in (0, 1):
                mid = f"{game_name}-{phase}-{side}"
                match = play_match(game, baseline, baseline, side, side=side, learner_rng=np.random.default_rng(side))
                matches.append({**group, "match_id": mid, "phase": phase, "split": "eval", "elapsed_s": 0.0,
                                "trajectory_ref": mid, **{key: match[key] for key in (
                                    "seed", "side", "policy_hash", "opponent_hash", "outcome", "score",
                                    "turns", "termination_reason")}})
                trajectories.append({**common, "match_id": mid, "split": "eval", "side": side, "seed": side,
                                     "initial_state": match["initial_state"], "events": match["events"],
                                     "terminal_reason": match["termination_reason"],
                                     "terminal_score": match["score"], "final_state_hash": match["final_state_hash"]})
        updates.append({**group, "phase": 1, "policy_before_hash": baseline.policy_hash(),
                        "policy_after_hash": baseline.policy_hash(), "budget_seconds": 1,
                        "charged_data_seconds": 0.0, "active_seconds": 0.1, "total_effective_seconds": 0.1,
                        "bytes_acquired": 0, "records_by_tier": "{}", "simulated_games": 2,
                        "optimizer_steps": 1, "timed_out": False, "checkpoint_status": "committed"})
        events.append({**group, "phase": 1, "elapsed_s": 0.1, "charged_s": 0.0, "event_index": 0,
                       "event_type": "commit", "payload": {"policy_hash": baseline.policy_hash()}})
    write_csv(run / "matches.csv", matches)
    write_csv(run / "updates.csv", updates)
    write_csv(run / "summary.csv", aggregate_summary_rows(matches, manifest["run_id"]))
    write_jsonl(run / "trajectories.jsonl.gz", trajectories)
    write_jsonl(run / "algorithm_events.jsonl.gz", events)
    return trajectories


def test_export_and_consumer_validate_both_games(tmp_path):
    build_fixture(tmp_path)
    output = export_run(tmp_path)
    exhibition, replays = load_exhibition(output, tmp_path / "trajectories.jsonl.gz")
    assert len(exhibition["summary_series"]) == 4
    assert set(item["game"] for item in exhibition["selected_replays"]) == {"chess", "spleef"}
    assert exhibition["captions"]["missing_units"] == ["other-condition"]
    for record, frames in replays.values():
        assert len(frames) == len(record["events"]) + 1
    text = output.read_text(encoding="utf-8").replace('"other-condition"', '"invented"')
    output.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_exhibition(output, tmp_path / "trajectories.jsonl.gz")


@pytest.mark.parametrize("field", ["state_hash", "delta"])
def test_selected_replay_tampering_is_rejected(tmp_path, field):
    trajectories = build_fixture(tmp_path)
    for record in trajectories:
        if record["match_id"].startswith("chess"):
            record["events"][0][field] = "tampered" if field == "state_hash" else {"fen": "tampered"}
    write_jsonl(tmp_path / "trajectories.jsonl.gz", trajectories)
    with pytest.raises(ValueError, match="Replay (hash|delta) mismatch"):
        export_run(tmp_path)
    assert not (tmp_path / "exhibition.json").exists()
