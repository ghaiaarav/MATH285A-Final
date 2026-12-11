"""Canonical figures from verified held-out scores and recorded adaptation budgets."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from . import ALGORITHM_METADATA
from .export import read_run_tables


def _meta(learner):
    return ALGORITHM_METADATA.get(learner, {"abbr": learner.upper(), "hex": "#475569"})


def _grid(count, *, width=5.4, height=3.5):
    columns = min(max(count, 1), 3)
    rows = max(1, (count + columns - 1) // columns)
    figure = Figure(figsize=(width * columns, height * rows + 0.55), layout="constrained")
    FigureCanvasAgg(figure)
    axes = list(figure.subplots(rows, columns, squeeze=False).flat)
    for axis in axes[count or 1:]:
        axis.set_visible(False)
    if count == 0:
        axes[0].text(0.5, 0.5, "No recorded data", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_axis_off()
    return figure, axes


def _by(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return dict(sorted(groups.items()))


def _learning(summary, matches):
    groups = _by(summary, "game", "condition")
    by_replicate = _by([row for row in matches if row["split"] == "eval"],
                       "game", "condition", "learner", "phase", "replicate")
    points = defaultdict(list)
    for key, rows in by_replicate.items():
        points[key[:3]].append((key[3], float(np.mean([row["score"] for row in rows]))))
    figure, axes = _grid(len(groups))
    figure.suptitle("Held-out learning curves  |  Bands show replicate bootstrap intervals")
    for axis, ((game, condition), rows) in zip(axes, groups.items()):
        for (learner,), values in _by(rows, "learner").items():
            values.sort(key=lambda row: row["phase"])
            meta = _meta(learner)
            phases = range(values[0]["phase"], values[-1]["phase"] + 1)
            by_phase = {row["phase"]: row for row in values}
            axis.plot(phases, [by_phase[p]["mean_score"] if p in by_phase else np.nan for p in phases],
                      label=meta["abbr"], color=meta["hex"], marker="o", linewidth=1.4)
            lower = [by_phase[p]["ci_low"] if p in by_phase else np.nan for p in phases]
            upper = [by_phase[p]["ci_high"] if p in by_phase else np.nan for p in phases]
            axis.fill_between(phases, lower, upper, color=meta["hex"], alpha=0.15)
            x, y = zip(*points[(game, condition, learner)])
            axis.scatter(x, y, s=8, color=meta["hex"], alpha=0.5)
        axis.set(title=f"{game.title()} · {condition}", xlabel="Checkpoint", ylabel="Mean score", ylim=(-0.03, 1.03))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(ncol=4, loc="best", fontsize=7)
    return figure


def _final(summary):
    groups = _by(summary, "game", "condition")
    figure, axes = _grid(len(groups), height=4)
    figure.suptitle("Latest held-out scores  |  Win 1 · Draw ½ · Loss 0")
    for axis, ((game, condition), rows) in zip(axes, groups.items()):
        phase = max(row["phase"] for row in rows)
        final = sorted((row for row in rows if row["phase"] == phase), key=lambda row: row["mean_score"])
        for index, row in enumerate(final):
            color = _meta(row["learner"])["hex"]
            axis.hlines(index, row["ci_low"], row["ci_high"], color=color, linewidth=2)
            axis.scatter(row["mean_score"], index, color=color, s=36, zorder=3)
            axis.scatter(row["baseline_score"], index, color="#475569", marker="|", s=116, zorder=2)
        axis.set_yticks(range(len(final)), [f"{_meta(row['learner'])['abbr']}  n={row['n_replicates']}"
                                            for row in final])
        counts = sorted({row["n_eval_games"] for row in final})
        count_label = ", ".join(map(str, counts))
        axis.set(title=f"{game.title()} · {condition} · phase {phase}",
                 xlabel=f"Score  |  gray mark: phase 0  |  eval games: {count_label}", xlim=(-0.04, 1.04))
        axis.xaxis.set_major_formatter(PercentFormatter(1))
    return figure


def _heatmap(summary, manifest):
    conditions = manifest["config"].get("conditions", [])
    axes_values = {row["name"]: (float(row["budget_seconds"]), float(row["price_multiplier"])) for row in conditions}
    groups = _by(summary, "game", "learner") if axes_values else {}
    figure, axes = _grid(len(groups))
    figure.suptitle("Time × information price  |  Latest common checkpoint in each game")
    times = sorted({budget for budget, _ in axes_values.values()})
    prices = sorted({price for _, price in axes_values.values()})
    latest = {key[0]: max(row["phase"] for row in rows) for key, rows in _by(summary, "game").items()}
    for axis, ((game, learner), rows) in zip(axes, groups.items()):
        phase = latest[game]
        values = np.full((len(prices), len(times)), np.nan)
        cells = defaultdict(list)
        for row in rows:
            if row["phase"] == phase and row["condition"] in axes_values:
                cells[axes_values[row["condition"]]].append(row["mean_score"])
        for (seconds, price), scores in cells.items():
            if len(scores) == 1:
                values[prices.index(price), times.index(seconds)] = scores[0]
        cmap = colormaps["viridis"].with_extremes(bad="#e2e8f0")
        axis.imshow(values, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        for y, x in np.ndindex(values.shape):
            score = values[y, x]
            duplicate = len(cells[times[x], prices[y]]) > 1
            label = ("Multiple" if duplicate else "Missing") if np.isnan(score) else f"{score:.0%}"
            axis.text(x, y, label, ha="center", va="center", fontsize=8,
                      color="#0f172a" if np.isnan(score) or score > 0.65 else "white")
        axis.set(title=f"{game.title()} · {_meta(learner)['abbr']} · phase {phase}",
                 xlabel="Update budget (s)", ylabel="Information price multiplier")
        axis.set_xticks(range(len(times)), [f"{value:g}" for value in times])
        axis.set_yticks(range(len(prices)), [f"{value:g}×" for value in prices])
    return figure


def _budget(updates, mode):
    groups = _by(updates, "game", "condition")
    figure, axes = _grid(len(groups), height=4.4)
    active = "Wall compute" if mode == "wall" else "Compute (work-equivalent seconds)"
    figure.suptitle(f"Adaptation budget  |  Mean per update  |  {active} + virtual data fees")
    for axis, ((game, condition), rows) in zip(axes, groups.items()):
        methods = _by(rows, "learner")
        for index, ((learner,), entries) in enumerate(methods.items()):
            compute = np.mean([row["active_seconds"] for row in entries])
            charge = np.mean([row["charged_data_seconds"] for row in entries])
            timeout = np.mean([row["timed_out"] for row in entries])
            simulated = np.mean([row["simulated_games"] for row in entries])
            records = defaultdict(int)
            for entry in entries:
                for tier, count in json.loads(entry["records_by_tier"]).items():
                    records[tier] += count
            tier = {"batch_summary": "batch", "game_summaries": "game",
                    "action_summaries": "action", "full_trajectories": "full"}
            acquired = ", ".join(f"{tier.get(key, key)} {count / len(entries):.1f}"
                                 for key, count in sorted(records.items())) or "0 records"
            axis.barh(index, compute, color="#334155", label="Compute" if index == 0 else None)
            axis.barh(index, charge, left=compute, color="#0284c7", label="Data fee" if index == 0 else None)
            axis.annotate(f"{timeout:.0%} timeout · {simulated:.1f} sim · {acquired}", (compute + charge, index),
                          xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
        axis.set_yticks(range(len(methods)), [_meta(learner)["abbr"] for (learner,) in methods])
        budget = max(row["budget_seconds"] for row in rows)
        axis.axvline(budget, color="#94a3b8", linestyle="--", label="Configured cap")
        axis.set(title=f"{game.title()} · {condition}", xlabel="Effective seconds")
        axis.set_xlim(0, max(budget, axis.get_xlim()[1]) * 1.9)
        axis.legend(fontsize=7, loc="lower right")
    return figure


def _rank(summary):
    comparisons = {}
    for (condition,), rows in _by(summary, "condition").items():
        by_game = _by(rows, "game")
        if not {("chess",), ("spleef",)} <= by_game.keys():
            continue
        phases = [{row["phase"] for row in by_game[(game,)]} for game in ("spleef", "chess")]
        for phase in sorted(phases[0] & phases[1], reverse=True):
            scores = [{row["learner"]: row["mean_score"] for row in by_game[(game,)] if row["phase"] == phase}
                      for game in ("spleef", "chess")]
            common = scores[0].keys() & scores[1].keys()
            if common:
                comparisons[condition] = (phase, scores, common)
                break
    figure, axes = _grid(len(comparisons), width=6)
    figure.suptitle("Rank across games  |  Same condition, phase, and learners")
    for axis, (condition, (phase, scores, common)) in zip(axes, comparisons.items()):
        endpoints = [defaultdict(list), defaultdict(list)]
        for learner in sorted(common):
            ranks = [1 + sum(side[other] > side[learner] for other in common) for side in scores]
            meta = _meta(learner)
            axis.plot([0, 1], ranks, color=meta["hex"], marker="o", linewidth=1.4)
            for x, rank in enumerate(ranks):
                endpoints[x][rank].append(f"{meta['abbr']} {scores[x][learner]:.0%}")
        for x, endpoint in enumerate(endpoints):
            for rank, labels in endpoint.items():
                axis.annotate("\n".join(labels), (x, rank), xytext=(-8 if x == 0 else 8, 0),
                              textcoords="offset points", va="center", ha="right" if x == 0 else "left", fontsize=7)
        axis.set_xticks([0, 1], ["Spleef", "Chess"])
        axis.set(title=f"{condition} · phase {phase}", ylabel="Rank (ties share rank)",
                 xlim=(-0.42, 1.42), ylim=(len(common) + 0.65, 0.35))
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    return figure


def analyze_run(run_dir: Path, output_dir: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    manifest, matches, updates, summary = read_run_tables(run_dir)
    output = Path(output_dir) if output_dir is not None else run_dir / "figures"
    output.mkdir(parents=True, exist_ok=True)
    figures = {
        "learning_curves": _learning(summary, matches), "final_scores": _final(summary),
        "time_price_heatmap": _heatmap(summary, manifest), "budget_allocation": _budget(updates, manifest["budget_mode"]),
        "game_comparison": _rank(summary),
    }
    files = {}
    for name, figure in figures.items():
        files[name] = {}
        for extension in ("png", "pdf"):
            path = output / f"{name}.{extension}"
            figure.savefig(path, dpi=160, metadata={"Title": f"{manifest['run_id']} | {name}"})
            files[name][extension] = str(path)
        figure.clear()
    return {"run_id": manifest["run_id"], "summary_rows": len(summary), "figures": files}
