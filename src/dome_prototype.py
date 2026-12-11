"""Minecraft broadcast prototype: one full practice bout, belief update, and draw."""

from pathlib import Path
import json
import math
import random
import zipfile

from .learning import TACTICS, belief, choose, expected_scores, minimax, payoff_table
from .minecraft_demo import NAMES, message
from .policies import POLICIES
from .spleef_game import Config, play
from .tournament import opponents, series

SEED = 730010
NOISE_SEED = 730003
Y = 100
PALETTE = ("blue", "orange")
TACTIC_BLOCKS = ("orange_concrete", "purple_concrete", "cyan_concrete")
TACTIC_COLORS = ("gold", "light_purple", "aqua")
DARK_BACKING = 1879048192  # 0x70000000 ARGB semi-transparent black for legible floating labels.
PREVIEW = Path("demo/dome-prototype")
BEATS = (
    "start", "tick_1", "tick_2", "tick_3", "tick_4", "tick_5",
    "aim", "shot", "flight_mid", "flight_end", "impact",
    "analysis", "observe", "respond", "settle", "draw", "sweep", "reveal", "hold_aim",
)


def xyz(values):
    return " ".join(f"{value:.4f}".rstrip("0").rstrip(".") or "0" for value in values)


def center(tile, height=Y + 1):
    x, z = tile
    return 3 * x + 1.5, height, 3 * z + 1.5


def patch(tile, block):
    x, z = (coordinate * 3 for coordinate in tile)
    return f"fill {x} {Y} {z} {x + 2} {Y} {z + 2} minecraft:{block}"


def tile_block(tile):
    return "white_concrete" if sum(tile) % 2 else "snow_block"


def transform(offset, scale, rotation=(0, 0, 0, 1)):
    def floats(values):
        return ",".join(f"{value:.5f}f" for value in values)

    return (f"{{translation:[{floats(offset)}],left_rotation:[{floats(rotation)}],"
            f"scale:[{floats(scale)}],right_rotation:[0f,0f,0f,1f]}}")


def solid_display(pos, block, group, scale, offset=(0, 0, 0), movement=0, tags=()):
    return (f'summon minecraft:block_display {xyz(pos)} {{Tags:{json.dumps(("dome_preview", group, *tags))},'
            f'block_state:{{Name:"minecraft:{block}"}},teleport_duration:{movement},'
            'brightness:{block:15,sky:15},'
            f'transformation:{transform(offset, scale)}}}')


def caption(text, pos, group, color="white", scale=1.65, tags=(), background=0):
    component = json.dumps({"text": text, "color": color, "bold": True}, ensure_ascii=True)
    return (f'summon minecraft:text_display {xyz(pos)} {{Tags:{json.dumps(("dome_preview", group, *tags))},'
            f'billboard:"vertical",text:{component},line_width:320,background:{background},'
            f'shadow:1b,brightness:{{block:15,sky:15}},transformation:{transform((0, 0, 0), (scale,) * 3)}}}')


def pose(player, cell, tactic_id, is_learner, ammo=0):
    """A block-built figure with separate feet, torso, visor, shovel, and backed nameplate."""
    color = PALETTE[0 if is_learner else 1]
    team = f"{color}_concrete"
    group = f"dome_actor_{player}"
    pos = center(cell)
    parts = [
        ("dark_prismarine", (-.32, 0, -.19), (.29, .56, .38)),
        ("dark_prismarine", (.03, 0, -.19), (.29, .56, .38)),
        (team, (-.35, .56, -.21), (.7, .59, .42)),
        (team, (-.59, .57, -.16), (.23, .55, .32)),
        (team, (.36, .57, -.16), (.23, .55, .32)),
        ("smooth_quartz", (-.25, 1.15, -.24), (.5, .49, .48)),
        (team, (-.26, 1.53, -.25), (.52, .13, .50)),
        ("cyan_stained_glass", (-.20, 1.32, .235), (.40, .13, .024)),
    ]
    enlargement = 1.35
    yield from (solid_display(pos, block, group, tuple(size * enlargement for size in scale),
                              tuple(delta * enlargement for delta in offset), movement=5)
                for block, offset, scale in parts)
    yield (f'summon minecraft:item_display {xyz(pos)} {{Tags:["dome_preview","{group}"],'
           f'item:{{id:"minecraft:iron_shovel",count:1}},item_display:"fixed",teleport_duration:5,'
           f'transformation:{transform((.675, 1.026, .324), (.945,) * 3, (0, 0, -.30, .954))}}}')
    yield from player_label(player, cell, tactic_id, is_learner, ammo)


def player_label(player, cell, tactic_id, is_learner, ammo):
    role = "Learner" if is_learner else "Opponent"
    text = f"{role} / {NAMES[tactic_id]}" + (f" [{ammo}]" if ammo else "")
    pos = center(cell)
    yield f"kill @e[tag=dome_name_{player}]"
    yield caption(text, (pos[0], pos[1] + 2.85, pos[2]), "dome_name",
                  "aqua" if is_learner else "gold", 1.5,
                  tags=(f"dome_name_{player}",), background=DARK_BACKING)


def board_backing():
    yield "fill -1 100 -13 21 111 -12 minecraft:polished_deepslate"
    yield "fill -1 101 -11 21 110 -11 minecraft:black_concrete"
    yield "fill -1 111 -11 21 111 -11 minecraft:sea_lantern"


def room():
    for bottom, top in ((84, 94), (95, 105), (106, 116), (117, 125)):
        yield f"fill -11 {bottom} -15 31 {top} 32 minecraft:air"
    yield "fill -5 86 -5 25 86 25 minecraft:black_stained_glass"
    yield from board_backing()
    for x in (0, 5, 10, 15, 20):
        for z in (0, 5, 10, 15, 20):
            yield f"setblock {x} 104 {z} minecraft:light[level=14]"
    for x in range(-8, 29):
        for z in range(-8, 29):
            radius = math.hypot(x - 10, z - 10)
            if not 15.5 <= radius <= 18.5:
                continue
            height = 99 if radius < 16.4 else 100 if radius < 17.5 else 101
            block = "polished_deepslate" if height != 100 else "waxed_oxidized_cut_copper"
            yield f"setblock {x} {height} {z} minecraft:{block}"
    for x, z in ((-2, 22), (22, 22), (-2, -2), (22, -2)):
        yield f"fill {x} 98 {z} {x} 105 {z} minecraft:polished_deepslate"
        yield f"setblock {x} 106 {z} minecraft:sea_lantern"
        rib = set()
        for step in range(81):
            arc = math.pi / 2 * step / 80
            xx = round(10 + (x - 10) * math.cos(arc))
            zz = round(10 + (z - 10) * math.cos(arc))
            yy = round(106 + 15 * math.sin(arc))
            rib.add((xx, yy, zz))
        for xx, yy, zz in sorted(rib):
            yield f"setblock {xx} {yy} {zz} minecraft:waxed_oxidized_cut_copper"
            if (xx + zz) % 8 == 0:
                yield f"setblock {xx} {yy - 1} {zz} minecraft:sea_lantern"
    yield "fill 8 121 8 12 121 12 minecraft:polished_deepslate"
    yield "fill 9 120 9 11 120 11 minecraft:sea_lantern"


def band_labels(band, y, values):
    yield f"kill @e[tag=dome_labels_{band}]"
    for x, tactic, value, color in zip((3.6, 10.5, 17.4), TACTICS, values, TACTIC_COLORS):
        yield caption(f"{NAMES[tactic]} {value:.0%}", (x, y - .74, -9.68), "dome_board",
                      color=color, scale=2.3, tags=(f"dome_labels_{band}",))


def board_heading(text):
    yield "kill @e[tag=dome_heading]"
    yield caption(text, (10.5, 110.15, -9.68), "dome_board", "aqua", 3.4, ("dome_heading",))


def probability_board(heading, top, bottom, titles=("GUESS ABOUT OPPONENT", "LEARNER'S NEXT PICK")):
    yield "kill @e[tag=dome_board]"
    yield from board_backing()
    # The backing blocks occupy -11 <= z < -10. Displays sit on their front face.
    yield from board_heading(heading)
    for band, (title, values, y) in enumerate(zip(titles, (top, bottom), (107.65, 104.0))):
        yield caption(title, (10.5, y + .92, -9.68), "dome_board", scale=2.65)
        left = 0.0
        for index, (value, block) in enumerate(zip(values, TACTIC_BLOCKS)):
            width = 16 * value
            yield solid_display((2.5, y, -9.96), block, "dome_board", (width, .45, .17),
                                (left, 0, 0), tags=(f"dome_bar_{band}_{index}",))
            left += width
        yield from band_labels(band, y, values)


def matrix_board(matrix):
    """Display the 3x3 calibrated payoff table on the main board."""
    yield "kill @e[tag=dome_board]"
    yield from board_backing()
    yield from board_heading("PAYOFF TABLE  /  ROW VS COLUMN")
    xs = (5.8, 11.2, 16.6)
    ys = (107.5, 105.4, 103.3)
    for x, tactic, color in zip(xs, TACTICS, TACTIC_COLORS):
        yield caption(f"vs {NAMES[tactic]}", (x, 108.95, -9.68), "dome_board", color=color, scale=2.1)
    for r, (y, row_tactic, color) in enumerate(zip(ys, TACTICS, TACTIC_COLORS)):
        yield caption(NAMES[row_tactic], (1.3, y, -9.68), "dome_board", color=color, scale=2.2)
        for c, x in enumerate(xs):
            val = float(matrix[r, c])
            val_color = "aqua" if val > 0.08 else "gold" if val < -0.08 else "white"
            block = "cyan_concrete" if val > 0.08 else "orange_concrete" if val < -0.08 else "gray_concrete"
            yield solid_display((x - 1.6, y - .22, -9.95), block, "dome_board", (3.2, .9, .14))
            yield caption(f"{val:+.2f}", (x, y - .02, -9.65), "dome_board", color=val_color, scale=2.5)
    yield caption("SURVIVAL > PRESSURE > CUT-OFF > SURVIVAL", (10.5, 101.6, -9.68), "dome_board", "aqua", 2.35)


def animate_band(band, values):
    left = 0.0
    for index, value in enumerate(values):
        width = 16 * value
        motion = transform((left, 0, 0), (width, .45, .17))
        yield (f"data merge entity @e[tag=dome_bar_{band}_{index},limit=1] "
               f"{{start_interpolation:0,interpolation_duration:22,transformation:{motion}}}")
        left += width


def draw_marker(draw, y, moving=False):
    x = 2.5 + 16 * draw - .07
    tags = ("dome_draw_marker",) if moving else ()
    return solid_display((x, y - .15, -9.70), "yellow_concrete", "dome_board", (.16, .76, .14),
                         movement=22 if moving else 0, tags=tags)


def target_corners(tile, block="gold_block"):
    x, _, z = center(tile)
    for dx in (-1.3, .72):
        for dz in (-1.3, .72):
            yield solid_display((x + dx, 101.025, z + dz), block, "dome_target", (.58, .11, .58))


def arc_point(start_tile, end_tile, frac, peak=2.4):
    sx, _, sz = center(start_tile)
    ex, _, ez = center(end_tile)
    x = sx + (ex - sx) * frac
    z = sz + (ez - sz) * frac
    y = 102.2 * (1 - frac) + 101.14 * frac + peak * 4 * frac * (1 - frac)
    return x, y, z


def trajectory_arc(start_tile, end_tile):
    """Draw cyan trajectory beads from shooter to target tile plus a poised snowball."""
    sx, sy, sz = arc_point(start_tile, end_tile, 0.0)
    yield solid_display((sx, sy, sz), "snow_block", "dome_target", (.34, .34, .34), (-.17, -.17, -.17))
    for step in range(1, 7):
        pos = arc_point(start_tile, end_tile, step / 7.0)
        yield solid_display(pos, "light_blue_stained_glass", "dome_target", (.24, .24, .24), (-.12, -.12, -.12))


def move_cue(from_tile, to_tile):
    """Draw orange stepping indicators showing which direction the mover is stepping."""
    fx, _, fz = center(from_tile)
    tx, _, tz = center(to_tile)
    for frac, size in ((0.35, .36), (0.65, .44)):
        mx = fx + (tx - fx) * frac
        mz = fz + (tz - fz) * frac
        yield solid_display((mx, 101.03, mz), "orange_stained_glass", "dome_target",
                            (size, .12, size), (-size / 2, 0, -size / 2))


def camera(name):
    return {
        "wide": "tp @s 10.5 118 28.5 180 43",
        "top": "tp @s 10.5 132 24 180 67",
        "action": "tp @s 13.0 111.5 21.5 180 49",
        "board": "tp @s 10.5 106.8 -0.5 180 4",
    }[name]


def describe_action(color_name, action):
    kind = action["kind"]
    cell = action["target"]
    if kind == "move":
        return f"{color_name} moves"
    if kind == "shovel":
        return f"{color_name} shovels {cell}"
    if kind == "throw":
        return f"{color_name} throws at {cell}"
    return f"{color_name} waits"


def tick_commands(event, tactics, row_side, next_beat):
    cmds = ["kill @e[tag=dome_target]"]
    for tile in event["removed"]:
        tx, _, tz = center(tile, 101.1)
        cmds.append(patch(tile, "air"))
        cmds.append(f"particle minecraft:snowflake {xyz((tx, 101.2, tz))} .55 .2 .55 .03 20 force")
    if event["removed"]:
        tx, ty, tz = center(event["removed"][0])
        cmds.append(f"playsound minecraft:block.snow.break master @a {xyz((tx, ty, tz))} .8 .9")
    for player, (cell, alive, ammo, tactic_id) in enumerate(
            zip(event["positions"], event["alive"], event["inventory"], tactics)):
        cmds.append(f"tp @e[tag=dome_actor_{player}] {xyz(center(cell, 101 if alive else 93))}")
        cmds.extend(player_label(player, cell, tactic_id, player == row_side, ammo))
    summary = "  /  ".join(describe_action("BLUE" if p == row_side else "ORANGE", act)
                           for p, act in enumerate(event["applied"]))
    cmds.append(message(f"PRACTICE 1  /  TICK {event['tick']}: {summary}"))
    cmds.append(f"schedule function dome:{next_beat} 26t")
    return cmds


def build():
    calibration_path = Path("results/calibration/matchups.json")
    matrix = payoff_table(calibration_path)
    row, column, _ = minimax(matrix)
    config = Config(**json.loads(calibration_path.read_text(encoding="utf-8"))["config"])
    opponent = dict(opponents())["strong_pressure"]
    match_one, match_two, *_ = series(matrix, (row, column), ("adaptive", "fixed"), (None, opponent), 3, SEED)
    left, right = (POLICIES[t] for t in match_one.tactics)
    if match_one.row_side:
        left, right = right, left
    tactics = (left.id, right.id)
    trace = play(left, right, match_one.seed, config)

    pre_event = trace["trace"][-2]
    positions = pre_event["positions"]
    event = trace["trace"][-1]
    solid_start = set(map(tuple, trace["start"]["solid"]))
    solid_pre = set(solid_start)
    for prior_event in trace["trace"][:-1]:
        solid_pre.difference_update(map(tuple, prior_event["removed"]))

    shooter = next(p for p, action in enumerate(event["applied"]) if action["kind"] == "throw")
    mover = 1 - shooter
    target = event["applied"][shooter]["target"]
    mover_from = positions[mover]
    mover_to = event["positions"][mover]

    rng = random.Random(SEED)
    for _ in range(2):
        rng.random()
        rng.random()
        rng.getrandbits(63)
        rng.randrange(2)
    draw = rng.random()

    updated = belief(column, match_two.observations[0], 2)
    next_choice = match_two.probabilities[0]
    fixed_pick = NAMES[TACTICS[choose(row, draw)]]
    learned_pick = NAMES[TACTICS[choose(next_choice, draw)]]
    observed = NAMES[TACTICS[match_two.observations[0][0]]]
    response_scores = expected_scores(matrix, 0, updated)
    best_index = max(range(len(TACTICS)), key=lambda i: response_scores[i])
    best_response = NAMES[TACTICS[best_index]]

    survival_opponent = dict(opponents())["strong_survival"]
    _, noisy_final = series(matrix, (row, column), ("adaptive", "fixed"), (None, survival_opponent), 1, NOISE_SEED)
    noisy_choice = noisy_final.probabilities[0]
    noisy_observation = NAMES[TACTICS[noisy_final.observations[0][0]]]
    holdout = payoff_table(Path("results/holdout/matchups.json"))
    true_scores = expected_scores(holdout, 0, survival_opponent)
    fixed_expected = float(row @ true_scores)
    noisy_expected = float(noisy_choice @ true_scores)
    stop = [f"schedule clear dome:{beat}" for beat in BEATS]

    def spawn_actors(pos_pair, inv_pair):
        cmds = []
        for p, (cell, tactic_id, ammo) in enumerate(zip(pos_pair, tactics, inv_pair)):
            cmds.extend(pose(p, cell, tactic_id, p == match_one.row_side, ammo))
        return cmds

    aim_visuals = [
        f"execute as @a[tag=dome_viewer] run {camera('action')}",
        *target_corners(target),
        *trajectory_arc(positions[shooter], target),
        *move_cue(mover_from, mover_to),
        message("TICK 6: BLUE THROWS AT [3,4]  /  ORANGE STEPS TO [3,4]"),
    ]

    mid_mover = ((center(mover_from)[0] + center(mover_to)[0]) / 2,
                 101,
                 (center(mover_from)[2] + center(mover_to)[2]) / 2)

    functions = {
        "watch": ["tag @s add dome_viewer", "gamemode spectator @s", camera("wide")],
        "top": [camera("top")],
        "board": [camera("board")],
        "replay": [*stop, "forceload add -11 -15 31 32", "schedule function dome:start 8t"],
        "hold": [*stop, message("REPLAY HELD  /  RUN DOME:REPLAY TO RESTART")],
        "inspect": [*stop, "tag @s add dome_viewer", "gamemode spectator @s",
                    "forceload add -11 -15 31 32", "schedule function dome:hold_aim 8t"],
        "hold_aim": [
            "kill @e[tag=dome_preview]",
            *room(),
            *(patch(tile, tile_block(tile)) for tile in sorted(solid_pre)),
            *spawn_actors(positions, pre_event["inventory"]),
            *probability_board("BEFORE PRACTICE", column, row),
            *aim_visuals,
        ],
        "start": [
            "kill @e[tag=dome_preview]",
            *room(),
            *(patch(tile, tile_block(tile)) for tile in sorted(solid_start)),
            *spawn_actors(trace["start"]["positions"], (0, 0)),
            *probability_board("BEFORE PRACTICE", column, row),
            f"execute as @a[tag=dome_viewer] run {camera('wide')}",
            message("PRACTICE 1  /  CUT-OFF (BLUE) VS PRESSURE (ORANGE)"),
            "schedule function dome:tick_1 45t",
        ],
        "tick_1": tick_commands(trace["trace"][0], tactics, match_one.row_side, "tick_2"),
        "tick_2": tick_commands(trace["trace"][1], tactics, match_one.row_side, "tick_3"),
        "tick_3": tick_commands(trace["trace"][2], tactics, match_one.row_side, "tick_4"),
        "tick_4": tick_commands(trace["trace"][3], tactics, match_one.row_side, "tick_5"),
        "tick_5": tick_commands(trace["trace"][4], tactics, match_one.row_side, "aim"),
        "aim": [*aim_visuals, "schedule function dome:shot 45t"],
        "shot": [
            "kill @e[tag=dome_target]",
            solid_display(arc_point(positions[shooter], target, 0.0), "snow_block", "dome_projectile",
                          (.36,) * 3, (-.18,) * 3, movement=4),
            f"playsound minecraft:entity.snowball.throw master @a {xyz(center(positions[shooter]))} .9 .9",
            "schedule function dome:flight_mid 2t",
            "schedule function dome:flight_end 7t",
            "schedule function dome:impact 12t",
        ],
        "flight_mid": [
            f"tp @e[tag=dome_projectile] {xyz(arc_point(positions[shooter], target, 0.5))}",
            f"tp @e[tag=dome_actor_{mover}] {xyz(mid_mover)}",
        ],
        "flight_end": [
            f"tp @e[tag=dome_projectile] {xyz(arc_point(positions[shooter], target, 1.0))}",
            f"tp @e[tag=dome_actor_{mover}] {xyz(center(mover_to, 101))}",
        ],
        "impact": [
            "kill @e[tag=dome_target]", "kill @e[tag=dome_projectile]", "kill @e[tag=dome_name]",
            *(patch(tile, "air") for tile in event["removed"]),
            *(f"tp @e[tag=dome_actor_{player}] {xyz(center(cell, 101 if event['alive'][player] else 93))}"
              for player, cell in enumerate(event["positions"])),
            f"particle minecraft:snowflake {xyz(center(target, 101.2))} .65 .2 .65 .035 32 force",
            f"playsound minecraft:block.snow.break master @a {xyz(center(target))} .9 .82",
            message("THE LEARNER WINS  /  THE OPPONENT PLAYED PRESSURE"),
            "schedule function dome:analysis 45t",
        ],
        "analysis": [
            *probability_board("BEFORE THE UPDATE", column, row),
            f"execute as @a[tag=dome_viewer] run {camera('board')}",
            message("THE LEARNER STARTS WITH A GUESS"),
            "schedule function dome:observe 25t",
        ],
        "observe": [
            *board_heading(f"OBSERVED  /  {observed.upper()}"),
            *animate_band(0, updated),
            message("THE OBSERVATION CHANGES THE GUESS"),
            "schedule function dome:respond 30t",
        ],
        "respond": [
            *band_labels(0, 107.65, updated),
            *board_heading("COMPARE THE THREE RESPONSES"),
            *animate_band(1, next_choice),
            message(f"{best_response.upper()} HAS THE HIGHEST EXPECTED SCORE ({response_scores[best_index]:+.2f})"),
            "schedule function dome:settle 30t",
        ],
        "settle": [*band_labels(1, 104.0, next_choice), "schedule function dome:draw 29t"],
        "draw": [
            *board_heading("SAMPLE THE NEXT TACTIC"),
            draw_marker(0, 104.0, moving=True),
            message("ONE RANDOM NUMBER PICKS FROM THE NEW ODDS"),
            "schedule function dome:sweep 2t",
            "schedule function dome:reveal 27t",
        ],
        "sweep": [f"tp @e[tag=dome_draw_marker] {xyz((2.5 + 16 * draw - .07, 103.85, -9.70))}"],
        "reveal": [
            caption(f"DRAW {draw:.1%}  ->  {learned_pick.upper()}", (10.5, 101.85, -9.68),
                    "dome_board", "aqua", 3.3),
            message(f"THE LEARNER PICKS {learned_pick.upper()}"),
        ],
        "compare": [
            *stop,
            "forceload add -11 -15 31 32",
            *probability_board("SAME DRAW, DIFFERENT PICKS", row, next_choice,
                               (f"FIXED MIX  /  {fixed_pick.upper()}",
                                f"AFTER PRACTICE  /  {learned_pick.upper()}")),
            draw_marker(draw, 107.65),
            draw_marker(draw, 104.0),
            caption(f"DRAW {draw:.1%}", (10.5, 101.85, -9.68), "dome_board", "yellow", 3.1),
            camera("board"),
            message(f"SAME DRAW: {draw:.1%}  /  PRACTICE CHANGES THE ODDS"),
        ],
        "noise": [
            *stop,
            "forceload add -11 -15 31 32",
            *probability_board("WHEN PRACTICE MISLEADS", survival_opponent, noisy_choice,
                               ("OPPONENT'S TRUE MIX", f"RESPONSE AFTER SEEING {noisy_observation.upper()}")),
            caption(f"EST. SCORE: FIXED {fixed_expected:+.3f}  /  LEARNED {noisy_expected:+.3f}",
                    (10.5, 101.85, -9.68), "dome_board", "aqua", 2.85),
            camera("board"),
            message(f"ONE SAMPLE: {noisy_observation.upper()}  /  USUAL TACTIC: SURVIVAL"),
        ],
        "matrix": [
            *stop,
            "forceload add -11 -15 31 32",
            *matrix_board(matrix),
            camera("board"),
            message("CALIBRATED 3X3 PAYOFFS  /  HOW EXPECTED SCORES ARE COMPUTED"),
        ],
    }

    PREVIEW.mkdir(parents=True, exist_ok=True)
    path = PREVIEW / "math285-dome-prototype.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("pack.mcmeta", json.dumps({
            "pack": {"min_format": [94, 1], "max_format": [94, 1],
                     "description": "MATH 285A | Dome prototype"}}))
        archive.writestr("data/dome/dimension/stage.json", json.dumps({
            "type": "minecraft:overworld", "generator": {"type": "minecraft:flat", "settings": {
                "biome": "minecraft:the_void", "features": False, "lakes": False,
                "layers": [{"block": "minecraft:air", "height": 1}], "structure_overrides": []}}}))
        archive.writestr("data/dome/function/exit.mcfunction",
                         "tag @s remove dome_viewer\n"
                         "execute in minecraft:overworld run tp @s 3.5 110 12.5 180 46\n")
        for name, commands in functions.items():
            archive.writestr(f"data/dome/function/{name}.mcfunction",
                             f"execute in dome:stage run function dome:stage/{name}\n")
            archive.writestr(f"data/dome/function/stage/{name}.mcfunction", "\n".join(commands) + "\n")

    notes = {
        "seed": SEED, "practice": trace, "pre_impact_positions": positions,
        "before": {"belief": column.tolist(), "choice": row.tolist()},
        "after": {"belief": updated.tolist(), "choice": next_choice.tolist()},
        "random_draw": draw, "fixed_pick": fixed_pick, "next_tactic": TACTICS[match_two.tactics[0]],
        "misleading_practice": {
            "seed": NOISE_SEED, "observed": noisy_observation,
            "true_opponent_mix": survival_opponent.tolist(), "learned_mix": noisy_choice.tolist(),
            "fixed_expected_score": fixed_expected, "learned_expected_score": noisy_expected,
        },
    }
    (PREVIEW / "scene.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    build()
