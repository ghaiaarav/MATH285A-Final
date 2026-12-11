"""Build the course PDF directly from the saved experimental results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .spleef_game import Config, initial_state

INK = "#1b2639"
MUTED = "#4e6074"
BLUE = "#27658b"
TEAL = "#167969"
RUST = "#ad5832"
NAMES = {"pressure": "Pressure", "cutoff": "Cut-off", "survival": "Survival"}
OUT = Path("output/pdf")
FIGURES = Path("report/figures")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def find_row(experiment, condition, method, budget, c=2, tau=0.2):
    return next(r for r in experiment["rows"] if (r["condition"], r["method"], r["budget"], r["c"], r["tau"])
                == (condition, method, budget, c, tau))


def make_figures(experiment, trajectory):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    state = initial_state(Config(layout="channels"))
    grid = np.zeros((7, 7), dtype=int)
    for x, y in state.solid:
        grid[y, x] = 1
    fig, ax = plt.subplots(figsize=(3.1, 2.05), layout="constrained")
    ax.imshow(grid, cmap=ListedColormap(["#30455e", "#e1edf3"]), vmin=0, vmax=1)
    ax.set_xticks(np.arange(-0.5, 7, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(which="minor", length=0)
    for (x, y), shade in zip(state.positions, (BLUE, RUST)):
        ax.scatter(x, y, c=shade, s=110, edgecolor="white", linewidth=0.9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(FIGURES / "arena.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(8.25, 2.7), sharey=True, layout="constrained")
    for ax, name in zip(axes, NAMES):
        condition = f"strong_{name}"
        budgets = [0, 1, 3, 5]
        for method, label, shade, mark in (("static", "Fixed mix", MUTED, "s"),
                                            ("adaptive", "Gradual", TEAL, "o"),
                                            ("recent", "Latest only", RUST, "^")):
            values = [find_row(experiment, condition, method, budget)["exact_score"] for budget in budgets]
            ax.plot(budgets, values, marker=mark, color=shade, label=label, linewidth=1.7, markersize=5)
        ax.axhline(0, color="#e1e8ee", linewidth=1, zorder=0)
        ax.set_title(f"{NAMES[name]} at 70%", fontsize=10, fontweight="bold")
        ax.set_xticks(budgets)
        ax.set_ylim(-0.18, 0.46)
        ax.set_xlabel("Practice matches")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Expected final score")
    axes[1].legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(FIGURES / "fixed-opponents.png", dpi=210)
    plt.close(fig)

    bouts = trajectory["bouts"]
    fig, ax = plt.subplots(figsize=(7.15, 2.2), layout="constrained")
    ax.plot([b["learner_belief"][0] for b in bouts], "o-", color=BLUE, label="Belief opponent picks Pressure")
    ax.plot([b["mixtures"][0][2] for b in bouts], "s-", color=TEAL, label="Chance learner picks Survival")
    ax.set_xlabel("Pressure tactics observed before the next match")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    ax.set_xticks(range(len(bouts)))
    ax.grid(axis="y", color="#e0e7ed")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(FIGURES / "belief-trajectory.png", dpi=210)
    plt.close(fig)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    exp = read("results/tournament/summary.json")
    held = read("results/holdout/matchups.json")
    traj = next(t for t in read("results/tournament/trajectories.json") if t["condition"] == "strong_pressure")
    with Path("results/holdout/bouts.csv").open(newline="", encoding="utf-8") as f:
        cross = [r for r in csv.DictReader(f) if r["row"] != r["column"]]
    early = sum(int(r["ticks"]) <= 2 for r in cross)
    timeout = sum(r["terminal"] == "timeout" for r in cross)
    make_figures(exp, traj)

    font_dir = Path(matplotlib.get_data_path()) / "fonts/ttf"
    for name, suffix in (("Body", ""), ("BodyBold", "-Bold"), ("BodyItalic", "-Oblique")):
        pdfmetrics.registerFont(TTFont(name, str(font_dir / f"DejaVuSans{suffix}.ttf")))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold", italic="BodyItalic", boldItalic="BodyBold")
    style = {
        "kicker": ParagraphStyle("kicker", fontName="BodyBold", fontSize=9, leading=12, textColor=BLUE, spaceAfter=9),
        "title": ParagraphStyle("title", fontName="BodyBold", fontSize=25, leading=30, textColor=INK, spaceAfter=14),
        "h2": ParagraphStyle("h2", fontName="BodyBold", fontSize=13, leading=17, textColor=INK, spaceBefore=8, spaceAfter=6),
        "p": ParagraphStyle("p", fontName="Body", fontSize=9.8, leading=15, textColor=INK, spaceAfter=9),
        "caption": ParagraphStyle("caption", fontName="Body", fontSize=8.2, leading=12, textColor=MUTED, spaceBefore=5, spaceAfter=8),
        "cell": ParagraphStyle("cell", fontName="Body", fontSize=8.1, leading=12, textColor=INK, alignment=TA_CENTER),
    }
    story = []

    def p(text, kind="p"):
        story.append(Paragraph(text, style[kind]))

    def table(rows, widths):
        grid = Table([[Paragraph(str(value), style["cell"]) for value in row] for row in rows], colWidths=widths)
        grid.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe9f1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f7")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        story.append(grid)

    def page(kicker, heading):
        p(kicker, "kicker")
        p(heading, "title")

    page("MATH 285A FINAL PROJECT   /   01  ARENA", "When does practice help in a game where the floor disappears?")
    p("A player with only a few practice matches can learn to punish predictable opponents, but the same rule can act on an unrepresentative sample. In this Spleef-inspired experiment, three practice matches helped against opponents who often chose Pressure or Cut-off. Against an opponent who often chose Survival, the benefit was small or absent.")
    p("Build a game with real choices", "h2")
    p("Two agents share a 7 × 7 snow floor. On each simultaneous turn they move one square, shovel an adjacent tile to earn a snowball, throw a snowball at a tile two to four steps away, or wait. A fall loses the bout. Double falls and a 40-turn timeout are draws. Each match scores +1, 0, or −1 from the row agent's perspective.")
    p("Pressure shoots the tile under its opponent or closes the gap. Cut-off targets tiles that shrink the opponent's reachable area. Survival keeps distance and waits for a close shot. In the original arena, Survival won 160 of 160 bouts against Pressure and 142 of 160 against Cut-off. We piloted two symmetric layouts and one change to Cut-off, then selected the channels layout and verified it on fresh seeds.")
    story.append(Image(str(FIGURES / "arena.png"), width=210, height=139))
    p("Figure 1. Starting channels layout. Dark cells are gaps. Colored dots show one of three symmetric starting positions.", "caption")
    cells = {(r["row"], r["column"]): r for r in held["rows"]}
    rows = [["Row versus column", *NAMES.values()]]
    for row in NAMES:
        values = [NAMES[row]]
        for col in NAMES:
            r = cells[row, col]
            values.append(f'{r["mean"]:+.3f}<br/>{r["wins"]}W {r["draws"]}D {r["losses"]}L')
        rows.append(values)
    table(rows, [126, 126, 126, 126])
    p(f"Table 1. Holdout mean and raw counts over 320 pairs of sides per cell. Among {len(cross):,} cross-tactic games shown, {early} ended in two turns or fewer and {timeout:,} timed out. The reversed off-diagonal cells reuse the same games.", "caption")

    story.append(PageBreak())
    page("MATH 285A FINAL PROJECT   /   02  METHOD", "A fixed mix and two ways to adapt")
    p("Estimate the payoff table before either player practices", "h2")
    p("We simulated 320 paired seeds per cell (640 bouts) for calibration. We estimated the expected row score M[i,j] for each tactic pair and solved two zero-sum linear programs. The row mix maximizes its guaranteed score and the column mix minimizes it. In Pressure, Cut-off, Survival order, the row mix was "
      + ", ".join(f"{x:.1%}" for x in exp["baseline_row"]) + " and the column mix was "
      + ", ".join(f"{x:.1%}" for x in exp["baseline_column"]) + ". These mixes apply to the three tactics in this experiment.")
    p("Use practice to estimate what this opponent will play", "h2")
    p("The gradual learner starts with the opponent's baseline mix q₀. After t practice bouts it uses the belief q = (c q₀ + observed tactic counts) / (c + t). It sees the opponent's chosen tactic ID after each practice bout. The row player's expected scores are Mq and the column player's are −Mᵀq. The learner samples from weights proportional to exp(expected score / τ).")
    p("The default c = 2 supplies two prior observations' worth of weight and τ = 0.2 controls how sharply the learner favors the best response. The latest-only method chooses a best response to the last observed tactic, splitting exact ties. All methods start from the same mix for their role. At B = 0 they use that mix for the final bout.")
    story.append(Image(str(FIGURES / "belief-trajectory.png"), width=435, height=134))
    p("Figure 2. One recorded trajectory against the Pressure-heavy opponent. Five repeated observations raise the learner's chance of choosing Survival from 44% to 93%.", "caption")
    p("Separate the payoff estimate from the evaluation", "h2")
    p("Fixed opponents favored one tactic with probability 45% or 70% and divided the remaining probability equally. We reset beliefs for each of 500 tournaments per condition and paired the opponent and arena randomness across methods. Only the final bout was scored. Practice outcome simulation can be skipped in the batch because the update uses only tactic IDs. We simulated full bouts for the example trajectories and the demo.")
    p("The evaluator uses a second payoff table from 320 fresh seed pairs. For fixed opponents, it sums over all 3ᴮ ordered tactic histories, weighting each by its probability under the true opponent mix. This gives a conditional expected score and regret (the gap from the best response to that mix). The estimate still depends on the calibration and holdout tables.")

    story.append(PageBreak())
    page("MATH 285A FINAL PROJECT   /   03  RESULTS", "The clearest gains came against Pressure and Cut-off")
    gains = []
    for name in NAMES:
        condition = f"strong_{name}"
        slow = find_row(exp, condition, "adaptive", 3)
        static = find_row(exp, condition, "static", 3)
        gains.append(f'{slow["exact_score"] - static["exact_score"]:+.3f}')
    p(f"For a 70% Pressure opponent, three observations produced an estimated gain of <b>{gains[0]}</b> points over the fixed mix. For a 70% Cut-off opponent the gain was <b>{gains[1]}</b>. The estimated gain against the 70% Survival opponent was <b>{gains[2]}</b>. The direct simulation showed the same broad pattern.")
    story.append(Image(str(FIGURES / "fixed-opponents.png"), width=504, height=165))
    p("Figure 3. Expected score after averaging all practice histories under each known opponent mix. Only the evaluator knows these mixes. The plotted scores use the holdout payoffs.", "caption")
    rows = [["Opponent's bias", "Gradual wins / draws / losses", "Simulated gain [95% CI]", "Exact gain", "Latest-only gain"]]
    for strength in ("mild", "strong"):
        for name in NAMES:
            condition = f"{strength}_{name}"
            slow = find_row(exp, condition, "adaptive", 3)
            static = find_row(exp, condition, "static", 3)
            recent = find_row(exp, condition, "recent", 3)
            lo, hi = slow["paired_gain_ci95"]
            rows.append([f"{NAMES[name]} {45 if strength == 'mild' else 70}%",
                         f'{slow["wins"]} / {slow["draws"]} / {slow["losses"]}',
                         f'{slow["paired_gain"]:+.3f} [{lo:+.3f}, {hi:+.3f}]',
                         f'{slow["exact_score"]-static["exact_score"]:+.3f}',
                         f'{recent["exact_score"]-static["exact_score"]:+.3f}'])
    table(rows, [105, 107, 127, 75, 90])
    p("Table 2. Results at B = 3. Gains compare with the fixed mix for the same opponent. The simulated interval is a pointwise normal approximation using paired final-score differences. Counts are from 500 gradual-learning bouts per row.", "caption")
    p("When a short sample points the wrong way", "h2")
    p("Against 70% Survival, reacting to the latest tactic alone gives a worse expected score than the fixed mix on 85% of practice histories. The gradual learner gives a worse expected score on 39% of three-match histories. Its average regret at B = 3 was 0.119 compared with 0.106 for the fixed mix and 0.167 for latest-only. Against 70% Cut-off, latest-only had higher expected score than gradual learning at three bouts, so extra smoothing can also leave gains on the table.")

    story.append(PageBreak())
    page("MATH 285A FINAL PROJECT   /   04  CHECKS", "What changes when both agents learn?")
    p("With two gradual learners and three practice bouts, the row side won 127 finals, drew 243, and lost 130. With two fixed mixes it won 77, drew 334, and lost 89. Average row scores stayed close to zero, while the draw rate fell from 66.8% to 48.6%. The final score alone misses this change in how the game plays out.")
    p("Sensitivity at three practice matches", "h2")
    params = [(2, .2), (.5, .2), (5, .2), (2, .1), (2, .5)]
    rows = [["Prior strength c", "Temperature τ", "70% Pressure", "70% Cut-off", "70% Survival"]]
    for c, tau in params:
        rows.append([f"{c:g}", f"{tau:g}", *[f'{find_row(exp, f"strong_{name}", "adaptive", 3, c, tau)["exact_score"]:+.3f}' for name in NAMES]])
    table(rows, [100, 100, 100, 100, 104])
    p("Table 3. Expected final scores from all practice histories. Lower temperature increased the gain against Pressure and Cut-off in this grid. That is a sensitivity result for these opponents.", "caption")
    p("What limits the result", "h2")
    p("Cut-off versus Survival is the weakest edge of the cycle. The holdout mean is +0.103 for Cut-off, with a conservative paired Hoeffding interval of [−0.049, +0.255], and 432 draws in 640 bouts. Survival mirrors always timed out. Both drawbacks make it harder to infer small effects. Tournament intervals quantify simulation noise conditional on the chosen arena and calibration. Model-based expectations and regret also depend on finite holdout estimates.")
    p("Agents receive exact tactic IDs after practice. Inferring a tactic from movement alone would add another source of uncertainty. The arena, opponents, and short budgets are fixed experimental choices. The model uses empirical beliefs and probabilistic responses from stochastic fictitious play [1]. Its few practice bouts answer a finite-time question.")
    p("Reproduce the project", "h2")
    p("The code archive includes the simulator, tests, command lines, raw game counts, final-bout samples, and representative traces. Calibration and holdout seed bases are 410000 and 510000. Tournament trial seeds start at 730000. The optional Minecraft Java 1.21.11 demo displays moves and terrain changes generated by the Python simulator.")
    p('[1] S. Perkins and D. S. Leslie (2014). “Stochastic fictitious play with continuous action sets.” <i>Journal of Economic Theory</i> 152, 179–213. <link href="https://doi.org/10.1016/j.jet.2014.04.008" color="#27658b">doi:10.1016/j.jet.2014.04.008</link>.', "caption")

    def footer(canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#d4e0e8"))
        canvas.line(54, 43, 558, 43)
        canvas.setFont("Body", 8)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(54, 29, "MATH 285A  /  FINITE PRACTICE IN A SPLEEF ARENA")
        canvas.drawRightString(558, 29, str(doc.page))

    dest = OUT / "math285a-final-report.pdf"
    doc = SimpleDocTemplate(str(dest), pagesize=(612, 792), topMargin=43, bottomMargin=56,
                            leftMargin=48, rightMargin=48, title="When does practice help in Spleef?")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(dest)


if __name__ == "__main__":
    build()
