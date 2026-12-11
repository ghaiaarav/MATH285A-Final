"""Measure the restricted tactic game from simulated, paired-side bouts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from .policies import POLICIES
from .spleef_game import Config, play


def run(replicates: int = 80, base_seed: int = 2852026, output: Path = Path("results"),
        config: Config = Config()) -> list[dict]:
    if replicates < 2:
        raise ValueError("at least two seeds needed for sample variability")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    bouts = []
    examples: dict[str, dict] = {}
    for row in POLICIES:
        for col in POLICIES:
            scores = []
            left_scores = []
            reasons: dict[str, int] = {}
            for k in range(replicates):
                seed = base_seed + k
                for side, left, right in (("left", row, col), ("right", col, row)):
                    # Self-play needs a second independent game; repeating the same
                    # seed with identical policies would exactly cancel its score.
                    game_seed = seed + 1_000_000 if side == "right" and row.id == col.id else seed
                    match = play(left, right, game_seed, config)
                    score = match["score_left"] * (1 if side == "left" else -1)
                    scores.append(score)
                    if side == "left":
                        left_scores.append(score)
                    reasons[match["terminal"]] = reasons.get(match["terminal"], 0) + 1
                    bouts.append({"row": row.id, "column": col.id, "pair": k,
                                  "side": side, "seed": game_seed, "score": score,
                                  "ticks": len(match["trace"]), "terminal": match["terminal"]})
                    outcome = "win" if score == 1 else "loss" if score == -1 else "draw"
                    key = f"{row.id}_vs_{col.id}_{outcome}"
                    if key not in examples:
                        examples[key] = {"row_policy": row.id, "column_policy": col.id,
                                         "row_side": side, "match": match}
            n = len(scores)
            mu = mean(scores)
            sd = stdev(scores)
            # The two side games at each seed form one paired observation.
            paired = [(scores[2 * k] + scores[2 * k + 1]) / 2 for k in range(replicates)]
            se = stdev(paired) / math.sqrt(replicates)
            # Distribution-free 95% Hoeffding interval for the mean of paired
            # seed scores, each of which lies in [-1, 1]. This stays honest when
            # all observed games have the same result (sample SE would be zero).
            radius = math.sqrt(2 * math.log(40) / replicates)
            rows.append({"row": row.id, "column": col.id, "n": n,
                         "wins": scores.count(1), "draws": scores.count(0), "losses": scores.count(-1),
                         "mean": round(mu, 4), "sd": round(sd, 4),
                         "paired_se": round(se, 4),
                         "ci95_low": round(max(-1, mu - radius), 4),
                         "ci95_high": round(min(1, mu + radius), 4),
                         "draw_rate": round(scores.count(0) / n, 4),
                         "row_as_left_mean": round(mean(left_scores), 4),
                         "row_as_right_mean": round(mean(scores[2 * k + 1] for k in range(replicates)), 4),
                         "terminal_counts": reasons})
    with (output / "matchups.csv").open("w", newline="", encoding="utf-8") as f:
        fields = [k for k in rows[0] if k != "terminal_counts"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in rows)
    with (output / "bouts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=bouts[0])
        writer.writeheader()
        writer.writerows(bouts)
    (output / "matchups.json").write_text(json.dumps({"replicates_per_side": replicates,
        "base_seed": base_seed, "config": vars(config), "rows": rows}, indent=2), encoding="utf-8")
    (output / "representative_traces.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    make_heatmap(rows, output / "matchups.svg")
    return rows


def make_heatmap(rows: list[dict], path: Path) -> None:
    names = [p.id for p in POLICIES]
    cells = []
    for y, row_name in enumerate(names):
        for x, col_name in enumerate(names):
            result = next(r for r in rows if r["row"] == row_name and r["column"] == col_name)
            value = result["mean"]
            # Blue = row advantage, orange = column advantage, gray = draw or parity.
            intensity = min(1, abs(value))
            base = (70, 125, 200) if value >= 0 else (210, 120, 65)
            color = "#" + "".join(f"{round(235 * (1-intensity) + c * intensity):02x}" for c in base)
            px, py = 140 + x * 150, 75 + y * 120
            cells.append(f'<rect x="{px}" y="{py}" width="148" height="118" fill="{color}"/>')
            cells.append(f'<text x="{px+74}" y="{py+53}" text-anchor="middle" font-size="25">{value:+.2f}</text>')
            cells.append(f'<text x="{px+74}" y="{py+82}" text-anchor="middle" font-size="14">{result["wins"]}W {result["draws"]}D {result["losses"]}L</text>')
    headers = [f'<text x="{215+x*150}" y="60" text-anchor="middle" font-size="17">{name}</text>' for x, name in enumerate(names)]
    headers += [f'<text x="130" y="{145+y*120}" text-anchor="end" font-size="17">{name}</text>' for y, name in enumerate(names)]
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="610" height="480" viewBox="0 0 610 480">'
           '<rect width="610" height="480" fill="white"/>'
           '<text x="305" y="25" text-anchor="middle" font-size="18">Mean row payoff (paired sides)</text>'
           + "".join(headers + cells) + '</svg>')
    path.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=80, help="seeds per ordered pair per side")
    parser.add_argument("--seed", type=int, default=2852026)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--layout", choices=("solid", "bridges", "channels"), default="solid")
    parser.add_argument("--cutoff-connectivity", action="store_true")
    args = parser.parse_args()
    config = Config(layout=args.layout, cutoff_connectivity=args.cutoff_connectivity)
    for row in run(args.replicates, args.seed, args.output, config):
        print(f'{row["row"]:9} vs {row["column"]:9}: '
              f'{row["wins"]}W {row["draws"]}D {row["losses"]}L '
              f'mean={row["mean"]:+.3f} 95% CI [{row["ci95_low"]:+.3f},{row["ci95_high"]:+.3f}]')
