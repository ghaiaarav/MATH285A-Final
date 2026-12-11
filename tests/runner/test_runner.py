"""End-to-end runner integration tests: isolation, seed pairing, replay validation, and --resume."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from battle8.games.spleef import SpleefGame
from battle8.runner import run_experiment


class TestRunnerSmoke(unittest.TestCase):
    def test_smoke_run_and_resume_no_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "run_name": "test_smoke",
                "seed": 999,
                "budget_mode": "wall",
                "games": ["spleef"],
                "learners": ["sfp", "mc", "mh", "mab"],
                "conditions": [
                    {
                        "name": "smoke_cond",
                        "budget_seconds": 0.25,
                        "price_multiplier": 1.0,
                        "allow_tiers": ["batch_summary", "game_summaries", "action_summaries", "full_trajectories"],
                    }
                ],
                "protocol": {
                    "phases": 2,
                    "batch_games": 8,
                    "eval_games": 6,
                    "replicates": 1,
                    "hard_timeout_grace_s": 1.0,
                    "oracle_rollout": False,
                },
                "spleef": {"size": 11, "max_plies": 150, "layout": "solid_11", "opponent_depth": 1},
            }
            cfg_path = root / "smoke.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            run_dir = run_experiment(
                config_path=cfg_path,
                run_id="unit_smoke",
                runs_root=root / "runs",
                resume=False,
                isolate_worker=True,
            )

            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(len(manifest["completed_units"]), 4 * 3)  # 4 learners x phases 0,1,2

            with (run_dir / "matches.csv").open("r", encoding="utf-8") as fh:
                matches = list(csv.DictReader(fh))
            # Expected: per learner: 6 eval (p0) + 2*(8 train + 6 eval) = 34 matches -> 136 total.
            self.assertEqual(len(matches), 4 * (6 + 2 * (8 + 6)))

            # Verify side balance (equal side 0 and side 1).
            sides = [int(m["side"]) for m in matches]
            self.assertEqual(sides.count(0), sides.count(1))

            # Verify summary.csv reproduces mean scores from matches.csv.
            with (run_dir / "summary.csv").open("r", encoding="utf-8") as fh:
                summaries = list(csv.DictReader(fh))
            self.assertEqual(len(summaries), 4 * 3)
            for s in summaries:
                eval_rows = [
                    float(m["score"])
                    for m in matches
                    if m["split"] == "eval" and m["learner"] == s["learner"] and int(m["phase"]) == int(s["phase"])
                ]
                self.assertAlmostEqual(float(s["mean_score"]), sum(eval_rows) / len(eval_rows), places=5)

            # Replay trajectories through authoritative SpleefGame.replay().
            game = SpleefGame(size=11, max_plies=150, layout="solid_11")
            with gzip.open(run_dir / "trajectories.jsonl.gz", "rt", encoding="utf-8") as fh:
                trajs = [json.loads(line) for line in fh]
            self.assertGreater(len(trajs), 0)
            for tr in trajs[:10]:
                out = game.replay(tr["initial_state"], tr["events"])
                self.assertEqual(out["final_state_hash"], tr["final_state_hash"])
                self.assertEqual(out["score_player0"], tr["terminal_score"])

            # --resume on already completed run must not duplicate rows.
            run_experiment(
                config_path=cfg_path,
                run_id="unit_smoke",
                runs_root=root / "runs",
                resume=True,
                isolate_worker=True,
            )
            with (run_dir / "matches.csv").open("r", encoding="utf-8") as fh:
                matches_after = list(csv.DictReader(fh))
            self.assertEqual(len(matches_after), len(matches))

    def test_work_mode_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "run_name": "work_det",
                "seed": 31415,
                "budget_mode": "work",
                "games": ["spleef"],
                "learners": ["sfp", "mc", "mh", "mab"],
                "conditions": [
                    {
                        "name": "work_cond",
                        "budget_seconds": 0.4,
                        "price_multiplier": 1.0,
                        "allow_tiers": ["batch_summary", "game_summaries", "action_summaries", "full_trajectories"],
                    }
                ],
                "protocol": {"phases": 2, "batch_games": 6, "eval_games": 4, "replicates": 1, "match_workers": 1},
                "spleef": {"size": 11, "max_plies": 80, "layout": "solid_11", "opponent_depth": 1},
            }
            cfg_path = root / "work.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            r1 = run_experiment(cfg_path, run_id="w1", runs_root=root / "runs", resume=False, isolate_worker=False)
            r2 = run_experiment(cfg_path, run_id="w2", runs_root=root / "runs", resume=False, isolate_worker=False)

            with (r1 / "updates.csv").open("r", encoding="utf-8") as f1, (r2 / "updates.csv").open("r", encoding="utf-8") as f2:
                u1 = [(r["learner"], r["phase"], r["policy_after_hash"], r["simulated_games"]) for r in csv.DictReader(f1)]
                u2 = [(r["learner"], r["phase"], r["policy_after_hash"], r["simulated_games"]) for r in csv.DictReader(f2)]
            self.assertEqual(u1, u2)

    def test_resume_prunes_partial_uncommitted_records(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "run_name": "crash_rec",
                "seed": 777,
                "budget_mode": "work",
                "games": ["spleef"],
                "learners": ["mab"],
                "conditions": [
                    {
                        "name": "c",
                        "budget_seconds": 0.4,
                        "price_multiplier": 1.0,
                        "allow_tiers": ["batch_summary", "game_summaries"],
                    }
                ],
                "protocol": {"phases": 2, "batch_games": 4, "eval_games": 4, "replicates": 1, "match_workers": 1},
                "spleef": {"size": 11, "max_plies": 60, "layout": "solid_11", "opponent_depth": 1},
            }
            cfg_path = root / "crash.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            run_dir = run_experiment(cfg_path, run_id="crash_rec", runs_root=root / "runs", resume=False, isolate_worker=False)

            # Simulate an interrupted phase 2: remove p2 from completed_units while leaving p2 rows in CSV/JSONL.
            manifest_path = run_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["completed_units"] = [u for u in manifest["completed_units"] if not u.endswith("|p2")]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            run_experiment(cfg_path, run_id="crash_rec", runs_root=root / "runs", resume=True, isolate_worker=False)
            with (run_dir / "matches.csv").open("r", encoding="utf-8") as fh:
                m_rows = list(csv.DictReader(fh))
            ids = [r["match_id"] for r in m_rows]
            self.assertEqual(len(ids), len(set(ids)))
            with gzip.open(run_dir / "trajectories.jsonl.gz", "rt", encoding="utf-8") as fh:
                t_ids = [json.loads(line)["match_id"] for line in fh]
            self.assertEqual(len(t_ids), len(set(t_ids)))


if __name__ == "__main__":
    unittest.main()
