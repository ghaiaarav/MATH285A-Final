"""Isolated experiment runner with paired seeds, worker timeout isolation, and resume support."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np
import yaml

from . import SCHEMA_VERSION, canonical_hash
from .budget import BudgetLedger, SimulatorAccess
from .data_market import DEFAULT_PRICES, DataMarket
from .evaluate import aggregate_summary_rows, evaluate_policy
from .games import available_games, make_game
from .games.base import Game, Policy, play_match
from .learners import available_learners, make_learner
from .learners.base import BudgetExhausted
from .opponents import make_opponent

MATCH_FIELDS = [
    "schema_version",
    "run_id",
    "game",
    "condition",
    "learner",
    "replicate",
    "phase",
    "split",
    "match_id",
    "seed",
    "side",
    "policy_hash",
    "opponent_hash",
    "outcome",
    "score",
    "turns",
    "elapsed_s",
    "termination_reason",
    "trajectory_ref",
]

UPDATE_FIELDS = [
    "schema_version",
    "run_id",
    "game",
    "condition",
    "learner",
    "replicate",
    "phase",
    "policy_before_hash",
    "policy_after_hash",
    "budget_seconds",
    "charged_data_seconds",
    "active_seconds",
    "total_effective_seconds",
    "bytes_acquired",
    "records_by_tier",
    "simulated_games",
    "optimizer_steps",
    "timed_out",
    "checkpoint_status",
]

SUMMARY_FIELDS = [
    "schema_version",
    "run_id",
    "game",
    "condition",
    "learner",
    "phase",
    "n_replicates",
    "n_eval_games",
    "mean_score",
    "win_rate",
    "draw_rate",
    "loss_rate",
    "uncertainty_type",
    "ci_low",
    "ci_high",
    "baseline_score",
    "improvement",
]


def _git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "uncommitted"


def _hardware_info() -> dict[str, Any]:
    return {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }


def _train_match_task(task: tuple[Game, Policy, Policy, int, int, Any, str]) -> tuple[dict[str, Any], float]:
    game, deployed, opponent, m_seed, side, opening, learner_id = task
    l_rng = np.random.default_rng(_seed_int(m_seed, side, learner_id, "L"))
    o_rng = np.random.default_rng(_seed_int(m_seed, side, "OPP"))
    t0 = time.perf_counter()
    rec = play_match(
        game=game,
        learner_policy=deployed,
        opponent_policy=opponent,
        seed=m_seed,
        side=side,
        opening=opening,
        learner_rng=l_rng,
        opponent_rng=o_rng,
        record_events=True,
    )
    return rec, round(time.perf_counter() - t0, 6)


def _select_trajectory_indices(records: list[dict[str, Any]], cap: int, include_all_below: int = 20) -> set[int]:
    """Select deterministic representative trajectory indices, guaranteeing outcome diversity when available."""
    n = len(records)
    if n <= include_all_below:
        return set(range(n))
    chosen: set[int] = set()
    # Ensure at least one win, draw, and loss (when present) are archived for export replay selection.
    for target_outcome in ("win", "draw", "loss"):
        for i, rec in enumerate(records):
            if rec.get("outcome") == target_outcome:
                chosen.add(i)
                break
    for i in range(n):
        if len(chosen) >= cap:
            break
        chosen.add(i)
    return chosen


def _seed_int(*parts: Any) -> int:
    h = canonical_hash(list(parts))
    return int(h, 16) % (2**31 - 1)


def _adapt_worker(conn, args: dict[str, Any]) -> None:
    """Isolated worker process for one Learner.adapt() window."""
    try:
        game = make_game(args["game_name"], args["config"])
        learner = make_learner(args["learner_id"])
        learner.initialize(
            game=game,
            baseline_policy=game.common_baseline(),
            rng=np.random.default_rng(args["init_seed"]),
            config=args["config"],
        )
        if args["learner_checkpoint"] is not None:
            learner.restore(args["learner_checkpoint"], game)

        prev_policy = learner.current_policy()
        checkpoint_path = Path(args["checkpoint_path"])

        # Signal parent that imports & state restore are done before starting the budget clock.
        conn.send({"status": "ready"})

        budget = BudgetLedger(
            budget_seconds=float(args["budget_seconds"]),
            initial_policy=prev_policy,
            budget_mode=str(args["budget_mode"]),
            checkpoint_path=checkpoint_path,
        )
        market = DataMarket(
            records=args["batch_records"],
            budget=budget,
            prices=args.get("prices", DEFAULT_PRICES),
            price_multiplier=float(args["price_multiplier"]),
            allowed_tiers=tuple(args["allow_tiers"]),
        )
        # Never pass true opponent unless allow_oracle is explicitly True.
        sim = SimulatorAccess(game=game, budget=budget, allow_oracle=bool(args.get("allow_oracle", False)))

        timed_out = False
        try:
            res = learner.adapt(
                market=market,
                budget=budget,
                sim=sim,
                rng=np.random.default_rng(args["adapt_seed"]),
            )
            if res.timed_out:
                timed_out = True
            # Ensure final candidate is committed if budget remains and learner didn't commit it yet.
            if (not budget.has_committed) or (res.policy.policy_hash() != budget.last_committed_policy.policy_hash()):
                try:
                    budget.commit(res.policy, step_count=max(0, res.optimizer_steps - budget.optimizer_steps))
                except BudgetExhausted:
                    timed_out = True
        except BudgetExhausted:
            timed_out = True

        final_policy = budget.last_committed_policy if budget.has_committed else prev_policy
        if not budget.has_committed:
            ckpt_status = "fallback_previous"
        elif timed_out:
            ckpt_status = "fallback_committed"
        else:
            ckpt_status = "committed"

        # Restore final committed policy into learner so full internal + deployed state persists.
        full_ckpt = learner.checkpoint()
        final_payload = final_policy.to_payload()
        full_ckpt["deployed_policy"] = final_payload
        if "policy" in full_ckpt:
            full_ckpt["policy"] = final_payload

        events_out = [
            {
                "event_index": ev.event_index,
                "event_type": ev.event_type,
                "elapsed_s": ev.elapsed_s,
                "charged_s": ev.charged_s,
                "payload": ev.payload,
            }
            for ev in budget.events
        ]
        conn.send(
            {
                "status": "ok",
                "learner_checkpoint": full_ckpt,
                "policy_after_hash": final_policy.policy_hash(),
                "charged_data_seconds": round(budget.charged_data_seconds, 6),
                "active_seconds": round(budget.elapsed_active_seconds(), 6),
                "total_effective_seconds": round(budget.effective_seconds(), 6),
                "bytes_acquired": budget.bytes_acquired,
                "records_by_tier": budget.records_by_tier,
                "simulated_games": budget.simulated_games,
                "optimizer_steps": budget.optimizer_steps,
                "timed_out": timed_out,
                "checkpoint_status": ckpt_status,
                "events": events_out,
            }
        )
    except Exception as exc:
        conn.send({"status": "error", "error": repr(exc)})
    finally:
        conn.close()


def _run_adapt_isolated(args: dict[str, Any], hard_grace_s: float) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    proc = ctx.Process(target=_adapt_worker, args=(child_conn, args))
    proc.start()
    child_conn.close()

    # Wait up to 15s for worker Python import/setup readiness.
    if not parent_conn.poll(15.0):
        proc.kill()
        proc.join(timeout=2.0)
        return {
            "status": "timeout_setup",
            "timed_out": True,
            "checkpoint_status": "fallback_previous",
        }
    ready_msg = parent_conn.recv()
    if ready_msg.get("status") == "error":
        proc.join(timeout=2.0)
        return ready_msg

    # Hard timeout once worker starts adapt clock.
    budget_s = float(args["budget_seconds"])
    wait_s = (budget_s if args["budget_mode"] == "wall" else max(budget_s, 10.0)) + float(hard_grace_s)
    if parent_conn.poll(wait_s):
        result = parent_conn.recv()
        proc.join(timeout=2.0)
        return result

    # Hard kill on overrun; recover atomic checkpoint if present.
    proc.kill()
    proc.join(timeout=2.0)
    return {
        "status": "hard_killed",
        "timed_out": True,
        "checkpoint_path": args["checkpoint_path"],
    }


def _safe_replace(src: Path, dst: Path) -> None:
    """Atomic file replacement resilient to transient Windows file-lock Sharing Violations."""
    for attempt in range(10):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05 * (attempt + 1))


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True), encoding="utf-8")
    _safe_replace(tmp, path)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    _safe_replace(tmp, path)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _append_jsonl_gz(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=True) + "\n")


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def run_experiment(
    config_path: Path,
    run_id: str | None = None,
    runs_root: Path = Path("runs"),
    resume: bool = False,
    isolate_worker: bool = True,
) -> Path:
    cfg = load_config(config_path)
    cfg_hash = canonical_hash(cfg)
    if run_id is None:
        run_id = f"{cfg.get('run_name', 'run')}_{cfg_hash[:8]}"
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = run_dir / "manifest.json"
    matches_path = run_dir / "matches.csv"
    updates_path = run_dir / "updates.csv"
    summary_path = run_dir / "summary.csv"
    traj_path = run_dir / "trajectories.jsonl.gz"
    events_path = run_dir / "algorithm_events.jsonl.gz"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    protocol = cfg["protocol"]
    phases = int(protocol["phases"])
    batch_games = int(protocol["batch_games"])
    eval_games = int(protocol["eval_games"])
    replicates = int(protocol["replicates"])
    hard_grace_s = float(protocol.get("hard_timeout_grace_s", 1.5))
    budget_mode = str(cfg.get("budget_mode", "wall"))
    base_seed = int(cfg.get("seed", 20261210))
    prices = cfg.get("data_market", DEFAULT_PRICES)
    save_eval_cap = int(protocol.get("save_eval_trajectories", 16))
    save_train_cap = int(protocol.get("save_train_trajectories", 16))
    default_workers = min(8, os.cpu_count() or 1) if (isolate_worker and (batch_games >= 16 or eval_games >= 16)) else 1
    match_workers = max(1, int(protocol.get("match_workers", default_workers)))

    requested_games = list(cfg["games"])
    requested_learners = list(cfg["learners"])
    avail_games = set(available_games())
    avail_learners = set(available_learners())

    games_to_run = [g for g in requested_games if g in avail_games]
    learners_to_run = [l for l in requested_learners if l in avail_learners]
    conditions = list(cfg["conditions"])

    completed_units: set[str] = set()
    match_rows: list[dict[str, Any]] = []
    update_rows: list[dict[str, Any]] = []

    if resume and manifest_path.exists():
        old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old_manifest.get("config_hash") != cfg_hash:
            raise ValueError("Cannot --resume: config hash differs from existing manifest.json")
        completed_units = set(old_manifest.get("completed_units", []))
        match_rows = [
            r for r in _read_csv(matches_path)
            if f"{r['game']}|{r['condition']}|{r['learner']}|r{r['replicate']}|p{r['phase']}" in completed_units
        ]
        update_rows = [
            r for r in _read_csv(updates_path)
            if f"{r['game']}|{r['condition']}|{r['learner']}|r{r['replicate']}|p{r['phase']}" in completed_units
        ]
        valid_traj_ids = {r["match_id"] for r in match_rows if r.get("trajectory_ref")}
        if traj_path.exists():
            kept_traj: list[str] = []
            seen_traj: set[str] = set()
            with gzip.open(traj_path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    mid = rec.get("match_id", "")
                    if mid in valid_traj_ids and mid not in seen_traj:
                        seen_traj.add(mid)
                        kept_traj.append(line)
            tmp_gz = traj_path.with_suffix(".tmp.gz")
            with gzip.open(tmp_gz, "wt", encoding="utf-8") as fh:
                fh.writelines(kept_traj)
            _safe_replace(tmp_gz, traj_path)
        if events_path.exists():
            kept_ev: list[str] = []
            seen_ev: set[tuple[str, int]] = set()
            with gzip.open(events_path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    ev = json.loads(line)
                    ukey = f"{ev['game']}|{ev['condition']}|{ev['learner']}|r{ev['replicate']}|p{ev['phase']}"
                    eid = (ukey, int(ev["event_index"]))
                    if ukey in completed_units and eid not in seen_ev:
                        seen_ev.add(eid)
                        kept_ev.append(line)
            tmp_ev = events_path.with_suffix(".tmp.gz")
            with gzip.open(tmp_ev, "wt", encoding="utf-8") as fh:
                fh.writelines(kept_ev)
            _safe_replace(tmp_ev, events_path)
    elif not resume and (matches_path.exists() or manifest_path.exists()):
        # Start fresh cleanly when not resuming.
        for p in (matches_path, updates_path, summary_path, traj_path, events_path, manifest_path):
            if p.exists():
                p.unlink()

    benchmark_hashes: dict[str, str] = {}
    baseline_hashes: dict[str, str] = {}
    game_objs: dict[str, Game] = {}
    opp_objs: dict[str, Policy] = {}

    for g_name in games_to_run:
        g = make_game(g_name, cfg)
        opp = make_opponent(g_name, g, cfg)
        game_objs[g_name] = g
        opp_objs[g_name] = opp
        benchmark_hashes[g_name] = opp.policy_hash()
        baseline_hashes[g_name] = g.common_baseline().policy_hash()

    missing_units: list[str] = []
    for g_name in requested_games:
        if g_name not in avail_games:
            missing_units.append(f"game:{g_name}:not_implemented")
    for l_name in requested_learners:
        if l_name not in avail_learners:
            missing_units.append(f"learner:{l_name}:not_implemented")

    def save_manifest() -> None:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config_hash": cfg_hash,
            "config": cfg,
            "budget_mode": budget_mode,
            "source_commit": _git_commit(),
            "benchmark_hashes": benchmark_hashes,
            "baseline_hashes": baseline_hashes,
            "hardware": _hardware_info(),
            "completed_units": sorted(completed_units),
            "missing_units": sorted(missing_units),
            "notes": str(cfg.get("description", "")),
        }
        _atomic_write_json(manifest_path, manifest)

    save_manifest()

    pool: ProcessPoolExecutor | None = ProcessPoolExecutor(max_workers=match_workers) if match_workers > 1 else None
    try:
        return _run_experiment_body(
            cfg=cfg,
            cfg_hash=cfg_hash,
            run_id=run_id,
            run_dir=run_dir,
            manifest_path=manifest_path,
            matches_path=matches_path,
            updates_path=updates_path,
            summary_path=summary_path,
            traj_path=traj_path,
            events_path=events_path,
            ckpt_dir=ckpt_dir,
            phases=phases,
            batch_games=batch_games,
            eval_games=eval_games,
            replicates=replicates,
            hard_grace_s=hard_grace_s,
            budget_mode=budget_mode,
            base_seed=base_seed,
            prices=prices,
            save_eval_cap=save_eval_cap,
            save_train_cap=save_train_cap,
            allow_oracle=bool(protocol.get("oracle_rollout", False)),
            isolate_worker=isolate_worker,
            games_to_run=games_to_run,
            learners_to_run=learners_to_run,
            conditions=conditions,
            completed_units=completed_units,
            match_rows=match_rows,
            update_rows=update_rows,
            game_objs=game_objs,
            opp_objs=opp_objs,
            save_manifest=save_manifest,
            pool=pool,
        )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def _run_experiment_body(
    *,
    cfg: dict[str, Any],
    cfg_hash: str,
    run_id: str,
    run_dir: Path,
    manifest_path: Path,
    matches_path: Path,
    updates_path: Path,
    summary_path: Path,
    traj_path: Path,
    events_path: Path,
    ckpt_dir: Path,
    phases: int,
    batch_games: int,
    eval_games: int,
    replicates: int,
    hard_grace_s: float,
    budget_mode: str,
    base_seed: int,
    prices: dict[str, Any],
    save_eval_cap: int,
    save_train_cap: int,
    allow_oracle: bool,
    isolate_worker: bool,
    games_to_run: list[str],
    learners_to_run: list[str],
    conditions: list[dict[str, Any]],
    completed_units: set[str],
    match_rows: list[dict[str, Any]],
    update_rows: list[dict[str, Any]],
    game_objs: dict[str, Game],
    opp_objs: dict[str, Policy],
    save_manifest,
    pool: ProcessPoolExecutor | None,
) -> Path:
    for g_name in games_to_run:
        game = game_objs[g_name]
        opponent = opp_objs[g_name]
        opp_hash = opponent.policy_hash()
        baseline_policy = game.common_baseline()
        baseline_hash = baseline_policy.policy_hash()
        train_openings = game.opening_pool("train")

        for cond in conditions:
            cond_name = str(cond["name"])
            for rep in range(replicates):
                for learner_id in learners_to_run:
                    unit_prefix = f"{g_name}|{cond_name}|{learner_id}|r{rep}"
                    learner = make_learner(learner_id)
                    init_seed = _seed_int(base_seed, g_name, cond_name, learner_id, rep, "init")
                    learner.initialize(game, baseline_policy, np.random.default_rng(init_seed), cfg)

                    if learner.current_policy().policy_hash() != baseline_hash:
                        raise AssertionError(
                            f"Learner {learner_id} failed common Phase-0 baseline check"
                        )

                    # Restore state if earlier phases were already completed under --resume.
                    rep_ckpt_file = ckpt_dir / f"{g_name}_{cond_name}_{learner_id}_r{rep}_state.json"
                    last_done_phase = -1
                    for p in range(phases + 1):
                        if f"{unit_prefix}|p{p}" in completed_units:
                            last_done_phase = p
                        else:
                            break
                    if last_done_phase == phases:
                        continue
                    if last_done_phase >= 0 and rep_ckpt_file.exists():
                        learner.restore(json.loads(rep_ckpt_file.read_text(encoding="utf-8")), game)

                    # Phase 0 evaluation.
                    p0_unit = f"{unit_prefix}|p0"
                    if p0_unit not in completed_units:
                        eval_seed = _seed_int(base_seed, g_name, cond_name, rep, 0, "eval")
                        eval_recs = evaluate_policy(
                            game=game,
                            learner_policy=learner.current_policy(),
                            opponent_policy=opponent,
                            eval_games=eval_games,
                            base_seed=eval_seed,
                            record_trajectories=True,
                            executor=pool,
                        )
                        keep_eval_traj = _select_trajectory_indices(eval_recs, save_eval_cap)
                        traj_batch: list[dict[str, Any]] = []
                        for i, rec in enumerate(eval_recs):
                            mid = f"{run_id}_{g_name}_{cond_name}_{learner_id}_r{rep}_p0_eval_{i}"
                            save_tr = i in keep_eval_traj
                            match_rows.append(
                                {
                                    "schema_version": SCHEMA_VERSION,
                                    "run_id": run_id,
                                    "game": g_name,
                                    "condition": cond_name,
                                    "learner": learner_id,
                                    "replicate": rep,
                                    "phase": 0,
                                    "split": "eval",
                                    "match_id": mid,
                                    "seed": rec["seed"],
                                    "side": rec["side"],
                                    "policy_hash": rec["policy_hash"],
                                    "opponent_hash": opp_hash,
                                    "outcome": rec["outcome"],
                                    "score": rec["score"],
                                    "turns": rec["turns"],
                                    "elapsed_s": rec["elapsed_s"],
                                    "termination_reason": rec["termination_reason"],
                                    "trajectory_ref": mid if save_tr else "",
                                }
                            )
                            if save_tr:
                                traj_batch.append(
                                    {
                                        "schema_version": SCHEMA_VERSION,
                                        "run_id": run_id,
                                        "match_id": mid,
                                        "game": g_name,
                                        "split": "eval",
                                        "side": rec["side"],
                                        "seed": rec["seed"],
                                        "initial_state": rec["initial_state"],
                                        "events": rec["events"],
                                        "terminal_reason": rec["termination_reason"],
                                        "final_state_hash": rec["final_state_hash"],
                                        "terminal_score": rec["score"],
                                    }
                                )
                        _append_jsonl_gz(traj_path, traj_batch)
                        _write_csv(matches_path, MATCH_FIELDS, match_rows)
                        _atomic_write_json(rep_ckpt_file, learner.checkpoint())
                        completed_units.add(p0_unit)
                        save_manifest()

                    # Phases 1..phases
                    for phase in range(1, phases + 1):
                        unit_key = f"{unit_prefix}|p{phase}"
                        if unit_key in completed_units:
                            continue

                        deployed = learner.current_policy()
                        policy_before_hash = deployed.policy_hash()

                        # 1. Generate frozen batch D_k of B games.
                        batch_records: list[dict[str, Any]] = []
                        traj_batch = []
                        train_base_seed = _seed_int(base_seed, g_name, cond_name, rep, phase, "train")
                        train_tasks = []
                        for i in range(batch_games):
                            side = i % 2
                            pair_idx = i // 2
                            m_seed = train_base_seed + pair_idx
                            opening = train_openings[pair_idx % len(train_openings)] if train_openings else None
                            train_tasks.append((game, deployed, opponent, m_seed, side, opening, learner_id))
                        if pool is not None and len(train_tasks) >= 16:
                            chunksize = max(1, len(train_tasks) // 24)
                            train_results = list(pool.map(_train_match_task, train_tasks, chunksize=chunksize))
                        else:
                            train_results = [_train_match_task(t) for t in train_tasks]

                        keep_train_traj = _select_trajectory_indices(
                            [r for r, _ in train_results], save_train_cap
                        )
                        for i, (rec, elapsed) in enumerate(train_results):
                            mid = f"{run_id}_{g_name}_{cond_name}_{learner_id}_r{rep}_p{phase}_train_{i}"
                            rec["match_id"] = mid
                            batch_records.append(rec)
                            save_tr = i in keep_train_traj
                            match_rows.append(
                                {
                                    "schema_version": SCHEMA_VERSION,
                                    "run_id": run_id,
                                    "game": g_name,
                                    "condition": cond_name,
                                    "learner": learner_id,
                                    "replicate": rep,
                                    "phase": phase,
                                    "split": "train",
                                    "match_id": mid,
                                    "seed": rec["seed"],
                                    "side": rec["side"],
                                    "policy_hash": rec["policy_hash"],
                                    "opponent_hash": opp_hash,
                                    "outcome": rec["outcome"],
                                    "score": rec["score"],
                                    "turns": rec["turns"],
                                    "elapsed_s": elapsed,
                                    "termination_reason": rec["termination_reason"],
                                    "trajectory_ref": mid if save_tr else "",
                                }
                            )
                            if save_tr:
                                traj_batch.append(
                                    {
                                        "schema_version": SCHEMA_VERSION,
                                        "run_id": run_id,
                                        "match_id": mid,
                                        "game": g_name,
                                        "split": "train",
                                        "side": rec["side"],
                                        "seed": rec["seed"],
                                        "initial_state": rec["initial_state"],
                                        "events": rec["events"],
                                        "terminal_reason": rec["termination_reason"],
                                        "final_state_hash": rec["final_state_hash"],
                                        "terminal_score": rec["score"],
                                    }
                                )

                        # Verify frozen policy hash was not mutated during batch & opponent unchanged.
                        if learner.current_policy().policy_hash() != policy_before_hash:
                            raise AssertionError(f"{learner_id} mutated its deployed policy during batch {phase}")
                        if opponent.policy_hash() != opp_hash:
                            raise AssertionError("Benchmark opponent hash changed during batch")

                        # 2. Run adaptation inside budget.
                        atomic_ckpt = ckpt_dir / f"{g_name}_{cond_name}_{learner_id}_r{rep}_p{phase}_atomic.json"
                        if atomic_ckpt.exists():
                            atomic_ckpt.unlink()

                        adapt_seed = _seed_int(base_seed, g_name, cond_name, learner_id, rep, phase, "adapt")
                        worker_args = {
                            "game_name": g_name,
                            "config": cfg,
                            "learner_id": learner_id,
                            "init_seed": init_seed,
                            "learner_checkpoint": learner.checkpoint(),
                            "checkpoint_path": str(atomic_ckpt),
                            "budget_seconds": float(cond["budget_seconds"]),
                            "budget_mode": budget_mode,
                            "prices": prices,
                            "price_multiplier": float(cond["price_multiplier"]),
                            "allow_tiers": list(cond["allow_tiers"]),
                            "batch_records": batch_records,
                            "adapt_seed": adapt_seed,
                            "allow_oracle": allow_oracle,
                        }

                        if isolate_worker:
                            w_res = _run_adapt_isolated(worker_args, hard_grace_s=hard_grace_s)
                        else:
                            # Direct in-process mode (used for quick debugging or restricted test environments).
                            budget = BudgetLedger(
                                budget_seconds=float(cond["budget_seconds"]),
                                initial_policy=deployed,
                                budget_mode=budget_mode,
                                checkpoint_path=atomic_ckpt,
                            )
                            market = DataMarket(
                                records=batch_records,
                                budget=budget,
                                prices=prices,
                                price_multiplier=float(cond["price_multiplier"]),
                                allowed_tiers=tuple(cond["allow_tiers"]),
                            )
                            sim = SimulatorAccess(game=game, budget=budget, allow_oracle=False)
                            timed_out = False
                            try:
                                a_res = learner.adapt(market, budget, sim, np.random.default_rng(adapt_seed))
                                if a_res.timed_out:
                                    timed_out = True
                                if (not budget.has_committed) or (
                                    a_res.policy.policy_hash() != budget.last_committed_policy.policy_hash()
                                ):
                                    try:
                                        budget.commit(a_res.policy, step_count=max(0, a_res.optimizer_steps - budget.optimizer_steps))
                                    except BudgetExhausted:
                                        timed_out = True
                            except BudgetExhausted:
                                timed_out = True
                            final_pol = budget.last_committed_policy if budget.has_committed else deployed
                            ckpt_payload = learner.checkpoint()
                            final_payload = final_pol.to_payload()
                            ckpt_payload["deployed_policy"] = final_payload
                            if "policy" in ckpt_payload:
                                ckpt_payload["policy"] = final_payload
                            w_res = {
                                "status": "ok",
                                "learner_checkpoint": ckpt_payload,
                                "policy_after_hash": final_pol.policy_hash(),
                                "charged_data_seconds": round(budget.charged_data_seconds, 6),
                                "active_seconds": round(budget.elapsed_active_seconds(), 6),
                                "total_effective_seconds": round(budget.effective_seconds(), 6),
                                "bytes_acquired": budget.bytes_acquired,
                                "records_by_tier": budget.records_by_tier,
                                "simulated_games": budget.simulated_games,
                                "optimizer_steps": budget.optimizer_steps,
                                "timed_out": timed_out,
                                "checkpoint_status": (
                                    "fallback_previous"
                                    if not budget.has_committed
                                    else ("fallback_committed" if timed_out else "committed")
                                ),
                                "events": [
                                    {
                                        "event_index": ev.event_index,
                                        "event_type": ev.event_type,
                                        "elapsed_s": ev.elapsed_s,
                                        "charged_s": ev.charged_s,
                                        "payload": ev.payload,
                                    }
                                    for ev in budget.events
                                ],
                            }

                        if w_res.get("status") == "ok":
                            learner.restore(w_res["learner_checkpoint"], game)
                            policy_after_hash = w_res["policy_after_hash"]
                            ckpt_status = w_res["checkpoint_status"]
                            timed_out = bool(w_res["timed_out"])
                            charged_s = float(w_res["charged_data_seconds"])
                            active_s = float(w_res["active_seconds"])
                            total_eff_s = float(w_res["total_effective_seconds"])
                            bytes_acq = int(w_res["bytes_acquired"])
                            rec_tiers = w_res["records_by_tier"]
                            sim_games = int(w_res["simulated_games"])
                            opt_steps = int(w_res["optimizer_steps"])
                            algo_events = w_res["events"]
                        else:
                            # Hard-killed or error: fall back to last valid atomic checkpoint or previous policy.
                            timed_out = True
                            if atomic_ckpt.exists():
                                deployed_payload = json.loads(atomic_ckpt.read_text(encoding="utf-8"))
                                merged = learner.checkpoint()
                                merged["deployed_policy"] = deployed_payload
                                if "policy" in merged:
                                    merged["policy"] = deployed_payload
                                learner.restore(merged, game)
                                ckpt_status = "fallback_committed"
                            else:
                                ckpt_status = "fallback_previous" if w_res.get("status") != "error" else "error"
                            policy_after_hash = learner.current_policy().policy_hash()
                            charged_s = 0.0
                            active_s = float(cond["budget_seconds"])
                            total_eff_s = active_s
                            bytes_acq = 0
                            rec_tiers = {}
                            sim_games = 0
                            opt_steps = 0
                            algo_events = [
                                {
                                    "event_index": 0,
                                    "event_type": "worker_fallback",
                                    "elapsed_s": active_s,
                                    "charged_s": 0.0,
                                    "payload": {"status": w_res.get("status"), "error": w_res.get("error", "")},
                                }
                            ]

                        update_rows.append(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "run_id": run_id,
                                "game": g_name,
                                "condition": cond_name,
                                "learner": learner_id,
                                "replicate": rep,
                                "phase": phase,
                                "policy_before_hash": policy_before_hash,
                                "policy_after_hash": policy_after_hash,
                                "budget_seconds": float(cond["budget_seconds"]),
                                "charged_data_seconds": charged_s,
                                "active_seconds": active_s,
                                "total_effective_seconds": total_eff_s,
                                "bytes_acquired": bytes_acq,
                                "records_by_tier": json.dumps(rec_tiers, sort_keys=True),
                                "simulated_games": sim_games,
                                "optimizer_steps": opt_steps,
                                "timed_out": timed_out,
                                "checkpoint_status": ckpt_status,
                            }
                        )

                        ev_records = [
                            {
                                "schema_version": SCHEMA_VERSION,
                                "run_id": run_id,
                                "game": g_name,
                                "condition": cond_name,
                                "learner": learner_id,
                                "replicate": rep,
                                "phase": phase,
                                "elapsed_s": ev["elapsed_s"],
                                "charged_s": ev["charged_s"],
                                "event_index": ev["event_index"],
                                "event_type": ev["event_type"],
                                "payload": ev["payload"],
                            }
                            for ev in algo_events
                        ]

                        # 3. Held-out evaluation of frozen updated policy.
                        eval_seed = _seed_int(base_seed, g_name, cond_name, rep, phase, "eval")
                        eval_recs = evaluate_policy(
                            game=game,
                            learner_policy=learner.current_policy(),
                            opponent_policy=opponent,
                            eval_games=eval_games,
                            base_seed=eval_seed,
                            record_trajectories=True,
                            executor=pool,
                        )
                        keep_eval_traj = _select_trajectory_indices(eval_recs, save_eval_cap)
                        for i, rec in enumerate(eval_recs):
                            mid = f"{run_id}_{g_name}_{cond_name}_{learner_id}_r{rep}_p{phase}_eval_{i}"
                            save_tr = i in keep_eval_traj
                            match_rows.append(
                                {
                                    "schema_version": SCHEMA_VERSION,
                                    "run_id": run_id,
                                    "game": g_name,
                                    "condition": cond_name,
                                    "learner": learner_id,
                                    "replicate": rep,
                                    "phase": phase,
                                    "split": "eval",
                                    "match_id": mid,
                                    "seed": rec["seed"],
                                    "side": rec["side"],
                                    "policy_hash": rec["policy_hash"],
                                    "opponent_hash": opp_hash,
                                    "outcome": rec["outcome"],
                                    "score": rec["score"],
                                    "turns": rec["turns"],
                                    "elapsed_s": rec["elapsed_s"],
                                    "termination_reason": rec["termination_reason"],
                                    "trajectory_ref": mid if save_tr else "",
                                }
                            )
                            if save_tr:
                                traj_batch.append(
                                    {
                                        "schema_version": SCHEMA_VERSION,
                                        "run_id": run_id,
                                        "match_id": mid,
                                        "game": g_name,
                                        "split": "eval",
                                        "side": rec["side"],
                                        "seed": rec["seed"],
                                        "initial_state": rec["initial_state"],
                                        "events": rec["events"],
                                        "terminal_reason": rec["termination_reason"],
                                        "final_state_hash": rec["final_state_hash"],
                                        "terminal_score": rec["score"],
                                    }
                                )

                        _write_csv(matches_path, MATCH_FIELDS, match_rows)
                        _write_csv(updates_path, UPDATE_FIELDS, update_rows)
                        _append_jsonl_gz(events_path, ev_records)
                        _append_jsonl_gz(traj_path, traj_batch)
                        _atomic_write_json(rep_ckpt_file, learner.checkpoint())
                        completed_units.add(unit_key)
                        save_manifest()
                        print(
                            f"[{run_id}] done {g_name}|{cond_name}|{learner_id}|r{rep}|p{phase} "
                            f"status={ckpt_status} eff={total_eff_s:.2f}s",
                            flush=True,
                        )

    summary_rows = aggregate_summary_rows(match_rows, run_id=run_id)
    _write_csv(summary_path, SUMMARY_FIELDS, summary_rows)
    save_manifest()
    return run_dir
