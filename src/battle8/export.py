"""Validate run artifacts and export an offline exhibition linked to verified replays."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import ALGORITHM_METADATA, canonical_hash
from .evaluate import aggregate_summary_rows
from .games import make_game
from .games.base import Action


_SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"


def _validator(name):
    from jsonschema import Draft202012Validator

    schema = json.loads((_SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _invalid_constant(value):
    raise ValueError(f"Non-finite JSON value {value}")


def _json(line):
    value = json.loads(line, parse_constant=_invalid_constant)
    _assert_finite(value)
    return value


def _assert_finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite number")
    if isinstance(value, dict):
        for nested in value.values():
            _assert_finite(nested)
    elif isinstance(value, list):
        for nested in value:
            _assert_finite(nested)


def _validate(validator, payload, location):
    error = next(iter(validator.iter_errors(payload)), None)
    if error is not None:
        raise ValueError(f"{location} {error.json_path}: {error.message}")


def _read_csv(path):
    validator = _validator(path.stem)
    codecs = {"integer": int, "number": float, "boolean": {"true": True, "false": False}.__getitem__}
    properties = validator.schema["properties"]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Missing or duplicate CSV headers in {path}")
        if set(validator.schema["required"]) - set(reader.fieldnames):
            raise ValueError(f"Missing schema fields in {path}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}:{reader.line_num} has a malformed row")
            try:
                row = {
                    key: codecs[properties[key]["type"]](value.lower() if properties[key]["type"] == "boolean" else value)
                    if key in properties and properties[key]["type"] in codecs else value
                    for key, value in row.items()
                }
                _assert_finite(row)
                _validate(validator, row, f"{path.name}:{reader.line_num}")
            except (ValueError, KeyError) as error:
                raise ValueError(f"Invalid {path.name}:{reader.line_num}: {error}") from error
            yield row


def _read_jsonl(path, schema):
    validator = _validator(schema)
    with gzip.open(path, "rt", encoding="utf-8") as data:
        for number, line in enumerate(data, 1):
            record = _json(line)
            _validate(validator, record, f"{path.name}:{number}")
            yield record


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _summary_key(row):
    return row["game"], row["condition"], row["learner"], row["phase"]


def _unique(rows, key):
    index = {}
    for row in rows:
        identifier = key(row)
        if identifier in index:
            raise ValueError(f"Duplicate record {identifier!r}")
        index[identifier] = row
    return index


def read_run_tables(run_dir):
    """Read typed tables and verify that every recorded summary matches raw evaluations."""
    run_dir = Path(run_dir)
    manifest = _json((run_dir / "manifest.json").read_text(encoding="utf-8"))
    _validate(_validator("manifest"), manifest, "manifest.json")
    if canonical_hash(manifest["config"]) != manifest["config_hash"]:
        raise ValueError("Manifest config hash mismatch")
    matches, updates, summary = [
        list(_read_csv(run_dir / name)) for name in ("matches.csv", "updates.csv", "summary.csv")
    ]
    if any(row["run_id"] != manifest["run_id"] for row in (*matches, *updates, *summary)):
        raise ValueError("CSV run ID mismatch")
    _unique(matches, lambda r: r["match_id"])
    _unique(updates, lambda r: (*_summary_key(r), r["replicate"]))
    actual = _unique(summary, _summary_key)
    expected = _unique(aggregate_summary_rows(matches, manifest["run_id"]), _summary_key)
    if actual.keys() != expected.keys():
        raise ValueError("Summary rows do not match the observed evaluation groups")
    for key, row in expected.items():
        for field, value in row.items():
            if actual[key][field] != value:
                raise ValueError(f"Summary mismatch for {key}, {field}: {actual[key][field]} != {value}")
    outcomes = {0.0: "loss", 0.5: "draw", 1.0: "win"}
    if any(row["outcome"] != outcomes[row["score"]] for row in matches):
        raise ValueError("Match outcome and score disagree")
    return manifest, matches, updates, summary


def verify_replay(record, game=None):
    """Check the authoritative replay and return validated public frame snapshots."""
    game = game if game is not None else make_game(record["game"])
    initial = record["initial_state"]
    events = record["events"]
    result = game.replay(initial, events)
    if (result["terminal_reason"], result["score_player0"], result["final_state_hash"]) != (
        record["terminal_reason"], record["terminal_score"], record["final_state_hash"]
    ):
        raise ValueError(f"Replay terminal mismatch for {record['match_id']}")
    state = game.deserialize_state(initial)
    if state.side != record["side"] or game.serialize_state(state) != initial:
        raise ValueError(f"Replay initial state or side mismatch for {record['match_id']}")
    frames = [game.serialize_state(state)]
    for index, event in enumerate(events):
        state, delta = game.step(state, Action.from_dict(event["action"]), player=event["actor"])
        if event["turn"] != index:
            raise ValueError(f"Replay turn order mismatch for {record['match_id']}")
        if "delta" in event and canonical_hash(event["delta"]) != canonical_hash(delta):
            raise ValueError(f"Replay delta mismatch for {record['match_id']} at turn {index}")
        prob = event.get("action_prob")
        if prob is not None and not 0 < prob <= 1:
            raise ValueError(f"Invalid behavior probability for {record['match_id']}")
        frames.append(game.serialize_state(state))
    return frames


def export_run(run_dir: Path, target: str = "minecraft") -> Path:
    if target not in {"minecraft", "offline"}:
        raise ValueError(f"Unsupported exhibition target {target!r}")
    run_dir = Path(run_dir)
    manifest, matches, updates, summary = read_run_tables(run_dir)
    run_id = manifest["run_id"]
    for name, expected in manifest.get("artifact_hashes", {}).items():
        if name in {"matches.csv", "updates.csv", "summary.csv", "trajectories.jsonl.gz", "algorithm_events.jsonl.gz"}:
            if _digest(run_dir / name) != expected:
                raise ValueError(f"Manifest artifact hash mismatch for {name}")

    refs = _unique((m for m in matches if m["trajectory_ref"]), lambda r: r["trajectory_ref"])
    seen = set()
    selected = {}
    trajectory_path = run_dir / "trajectories.jsonl.gz"
    ordered = sorted(matches, key=lambda m: (-m["phase"], m["replicate"], m["match_id"]))
    for match in ordered:
        if match["split"] == "eval" and match["trajectory_ref"]:
            selected.setdefault((match["game"], match["outcome"]), match["trajectory_ref"])
    chosen = set(selected.values())
    replays = []
    for record in _read_jsonl(trajectory_path, "trajectory"):
        ref = record["match_id"]
        match = refs.get(ref)
        if match is None or ref in seen or record["run_id"] != run_id:
            raise ValueError(f"Unexpected or duplicate trajectory {ref!r}")
        seen.add(ref)
        for key in ("match_id", "game", "split", "seed", "side"):
            if record[key] != match[key]:
                raise ValueError(f"Trajectory {ref!r} disagrees with match {key}")
        if (record["terminal_score"], record["terminal_reason"], len(record["events"])) != (
            match["score"], match["termination_reason"], match["turns"]
        ):
            raise ValueError(f"Trajectory {ref!r} disagrees with the match outcome")
        if ref in chosen:
            verify_replay(record, make_game(record["game"], manifest["config"]))
            replays.append({"match_id": ref, "game": match["game"], "condition": match["condition"],
                            "learner": match["learner"], "phase": match["phase"], "side": match["side"],
                            "outcome": match["outcome"], "score": match["score"], "turns": match["turns"],
                            "trajectory_hash": canonical_hash(record)})
    if seen != refs.keys():
        raise ValueError(f"Missing referenced trajectories: {sorted(refs.keys() - seen)[:5]}")

    traces = {}
    first_by_kind = {}
    event_ids = set()
    update_keys = {(*_summary_key(update), update["replicate"]) for update in updates}
    for event in _read_jsonl(run_dir / "algorithm_events.jsonl.gz", "algorithm_event"):
        key = (*_summary_key(event), event["replicate"])
        identity = (*key, event["event_index"])
        if event["run_id"] != run_id or key not in update_keys or identity in event_ids:
            raise ValueError(f"Unexpected or duplicate algorithm event {identity}")
        event_ids.add(identity)
        learner = event["learner"]
        first_by_kind.setdefault(learner, {}).setdefault(event["event_type"], event)
        excerpt = traces.setdefault(learner, [])
        if len(excerpt) < 40:
            excerpt.append(event)

    # Frequent intermediate commits can fill an excerpt before the first completed
    # update. Reserve a slot for the first occurrence of each recorded event type.
    for learner, excerpt in traces.items():
        selected = list(first_by_kind[learner].values())
        selected.extend(event for event in excerpt if event is not first_by_kind[learner][event["event_type"]])
        traces[learner] = selected[:40]

    learners = {row["learner"] for row in summary} | traces.keys()
    payload = {
        "schema_version": manifest["schema_version"], "run_id": run_id,
        "manifest_hash": canonical_hash(manifest),
        "trajectories_sha256": _digest(trajectory_path),
        "algorithms": [meta for key, meta in ALGORITHM_METADATA.items() if key in learners],
        "summary_series": sorted(summary, key=_summary_key),
        "selected_replays": sorted(replays, key=lambda replay: (replay["game"], replay["outcome"])),
        "algorithm_traces": traces,
        "captions": {"score": "Held-out score: win 1, draw 0.5, loss 0",
                     "replay_selection": "Latest available held-out phase per game/outcome, then lowest replicate and match ID.",
                     "missing_units": manifest["missing_units"],
                     "protocol": manifest["notes"] if "notes" in manifest else ""},
    }
    payload["exhibition_hash"] = canonical_hash(payload)
    _validate(_validator("exhibition"), payload, "exhibition.json")
    output = run_dir / "exhibition.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write("\n")
    try:
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def load_exhibition(exhibition_path: Path, trajectory_path: Path):
    """Verify the two transport files and revalidate selected replays for renderers."""
    payload = _json(Path(exhibition_path).read_text(encoding="utf-8"))
    _validate(_validator("exhibition"), payload, "exhibition.json")
    digest = payload.pop("exhibition_hash", None)
    if digest != canonical_hash(payload) or payload.get("trajectories_sha256") != _digest(Path(trajectory_path)):
        raise ValueError("Exhibition checksum mismatch. Regenerate the exhibition from the run.")
    selected = _unique(payload["selected_replays"], lambda row: row["match_id"])
    replays = {}
    for record in _read_jsonl(Path(trajectory_path), "trajectory"):
        match_id = record["match_id"]
        if match_id in selected:
            meta = selected[match_id]
            if (
                record["run_id"] != payload["run_id"] or canonical_hash(record) != meta["trajectory_hash"]
                or match_id in replays or record["game"] != meta["game"].lower()
            ):
                raise ValueError(f"Exhibition replay mismatch for {match_id!r}")
            replays[match_id] = (record, verify_replay(record))
    if replays.keys() != selected.keys():
        raise ValueError("Exhibition is missing selected replays")
    return payload, replays
