"""Render an offline 1080p MP4 and stills from verified exhibition records."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess

from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from battle8.export import load_exhibition
from minecraft.exhibition import METHODS, board_cells, featured_trace, result_panels, trace_card


WIDTH, HEIGHT = 1920, 1080
FPS = 24
INK, PAPER, MUTED, ACCENT = "#101a2b", "#eef2f7", "#a9b7ce", "#63ddde"
COLORS = {"sfp": "#659cff", "sa": "#ff9669", "ga": "#77d27f", "sgd": "#56c7ee",
          "mc": "#bd8cff", "mh": "#f080c9", "cem": "#f3cc58", "mab": "#47d5b7"}


@lru_cache(maxsize=None)
def _font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / name), size)


def _text(draw, at, value, size, *, color=PAPER, bold=False, anchor=None):
    draw.text(at, str(value), font=_font(size, bold), fill=color, anchor=anchor)


def _base(exhibition, section, title, subtitle, *, footnote=True):
    image = Image.new("RGB", (WIDTH, HEIGHT), INK)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 12), fill=ACCENT)
    _text(draw, (110, 64), section.upper(), 30, color=ACCENT, bold=True)
    _text(draw, (110, 117), title, 69, bold=True)
    _text(draw, (113, 211), subtitle, 30, color=MUTED)
    draw.line((110, 996, 1810, 996), fill="#3d526b", width=2)
    _text(draw, (111, 1020), exhibition["run_id"], 22, color=MUTED)
    if footnote:
        _text(draw, (1810, 1020), "BATTLE OF THE EIGHT", 22, color=MUTED, anchor="ra")
    return image, draw


def _cover(exhibition):
    image, draw = _base(exhibition, "MATH 285A", "Battle of the Eight",
                        "Stochastic learning under computational and information constraints")
    for index, (learner, (short, explanation)) in enumerate(METHODS.items()):
        x, y = 110 + (index % 2) * 875, 330 + (index // 2) * 135
        draw.rounded_rectangle((x, y, x + 825, y + 100), radius=15, fill="#20334d")
        _text(draw, (x + 25, y + 30), short, 29, color=COLORS[learner], bold=True)
        _text(draw, (x + 123, y + 33), explanation, 23)
    return image


def _replay(exhibition, meta, record, frame, index):
    game = record["game"]
    image, draw = _base(exhibition, "Validated replay", game.title(),
                        f"{meta['learner'].upper()} · {meta['condition']} · Checkpoint {meta['phase']}")
    size, tiles, pieces = board_cells(game, frame)
    cell = min(81, 650 // size)
    x0, y0 = 171, 292
    draw.rounded_rectangle((x0-19, y0-19, x0+size*cell+19, y0+size*cell+19),
                           radius=14, fill="#223550", outline="#5b738f", width=2)
    tile_colors = {"light": "#a9becc", "dark": "#4c637c", "snow": "#dfedf6"}
    for (x, y), tile in tiles.items():
        px, py = x0 + x * cell, y0 + y * cell
        draw.rectangle((px, py, px+cell-2, py+cell-2), fill=tile_colors[tile])
    for (x, y), piece in pieces.items():
        center = (x0 + x * cell + cell / 2, y0 + y * cell + cell / 2)
        if game == "chess":
            code = ord("♔") + "kqrbnp".index(piece.lower()) + (0 if piece.isupper() else 6)
            _text(draw, center, chr(code), int(cell * 0.77), color="#ffffff" if piece.isupper() else "#101a2b",
                  anchor="mm")
        else:
            fill = ACCENT if piece == "0" else "#ffad70"
            cx, cy = center
            draw.ellipse((cx-22, cy-22, cx+22, cy+22), fill=fill, outline=INK, width=3)
    if game == "chess":
        for i in range(8):
            _text(draw, (x0 - 31, y0 + (i + 0.5) * cell), str(8-i), 23, color=MUTED, anchor="mm")
            _text(draw, (x0 + (i + 0.5) * cell, y0 + 8 * cell + 34), "abcdefgh"[i], 23,
                  color=MUTED, anchor="mm")
    side = ("White", "Black")[meta["side"]] if game == "chess" else "Cyan"
    _text(draw, (925, 343), f"Learner side  {side}", 31, color=ACCENT)
    _text(draw, (925, 417), f"Move {index} of {len(record['events'])}", 54, bold=True)
    if index:
        event = record["events"][index - 1]
        role = "Learner" if event["actor"] == 0 else "Benchmark"
        action = event["delta"].get("san", event["action"]["kind"])
        _text(draw, (927, 501), f"{role} · {action}", 36, color=MUTED)
    else:
        _text(draw, (927, 501), "Recorded opening position", 36, color=MUTED)
    if index == len(record["events"]):
        _text(draw, (927, 621), f"Learner {meta['outcome']} · score {meta['score']:g}", 42, bold=True)
        _text(draw, (929, 684), record["terminal_reason"].replace("_", " ").capitalize(), 32, color=MUTED)
    return image


def _scorecard(exhibition, key, rows):
    game, condition = key
    image, draw = _base(exhibition, "Held-out evaluation", f"{game.title()} · {condition}",
                        f"Checkpoint {rows[0]['phase']}  |  Win 1 · Draw ½ · Loss 0  |  n counts independent replicates")
    x0, x1, top, bottom = 327, 1510, 306, 930
    for tick in range(5):
        x = x0 + (x1 - x0) * tick / 4
        draw.line((x, top, x, bottom), fill="#3d526b", width=2)
        _text(draw, (x, top-28), f"{tick/4:.0%}", 24, color=MUTED, anchor="mm")
    for index, row in enumerate(rows):
        learner = row["learner"]
        color = COLORS.get(learner, ACCENT)
        y = top + (index + 0.5) * (bottom - top) / len(rows)
        score, base, low, high = (x0 + (x1 - x0) * row[field]
                                  for field in ("mean_score", "baseline_score", "ci_low", "ci_high"))
        _text(draw, (275, y), learner.upper(), 35, color=color, bold=True, anchor="rm")
        if score > x0:
            draw.rounded_rectangle((x0, y-17, score, y+17), radius=6, fill=color)
        draw.line((base, y-25, base, y+25), fill="#f7fafc", width=4)
        if high > low:
            draw.line((low, y, high, y), fill=INK, width=3)
            draw.line((low, y-9, low, y+9), fill=PAPER, width=3)
            draw.line((high, y-9, high, y+9), fill=PAPER, width=3)
        _text(draw, (1570, y), f"{row['mean_score']:.0%} · n={row['n_replicates']}", 27, anchor="lm")
    _text(draw, (113, 948), "White marker: phase-zero score   ·   Whiskers: available replicate intervals", 23, color=MUTED)
    return image


def _learning_card(exhibition, learner, event):
    short, explanation = METHODS[learner]
    image, draw = _base(exhibition, "Recorded adaptation", short, explanation)
    color = COLORS[learner]
    if event is None:
        _text(draw, (115, 390), "No recorded update trace", 52, color=MUTED)
        return image
    heading, values, note = trace_card(learner, event)
    _text(draw, (112, 305), heading, 49, color=color, bold=True)
    _text(draw, (114, 379), note, 31, color=MUTED)
    for index, (label, value) in enumerate(values):
        x = 114 + (index % 4) * 434
        y = 480 + (index // 4) * 175
        draw.rounded_rectangle((x, y, x + 395, y + 138), radius=14, fill="#20334d")
        _text(draw, (x + 21, y + 16), label.replace("_", " "), 24)
        _text(draw, (x + 21, y + 61), f"{value:.3g}", 41, color=color, bold=True)
    _text(draw, (114, 914), f"{event['game'].title()} · Replicate {event['replicate'] + 1} · "
                            f"Checkpoint {event['phase']} · Event {event['event_index']}", 25, color=MUTED)
    return image


def _program(exhibition, replays):
    yield _cover(exhibition), 7, "01-arrival"
    featured = set()
    for meta in exhibition["selected_replays"]:
        if meta["game"] in featured:
            continue
        featured.add(meta["game"])
        record, frames = replays[meta["match_id"]]
        duration = {"spleef": 25, "chess": 43}[meta["game"]]
        seconds_per_move = max(0.22, (duration - 5) / max(1, len(frames) - 2))
        for index, frame in enumerate(frames):
            seconds = 2.5 if index in (0, len(frames)-1) else seconds_per_move
            still = f"02-{meta['game']}" if index == min(len(frames)-1, len(frames)//2) else None
            yield _replay(exhibition, meta, record, frame, index), seconds, still
    for learner in METHODS:
        events = featured_trace(exhibition, learner)
        yield _learning_card(exhibition, learner, events[0] if events else None), 6, f"03-lab-{learner}"
    for index, (key, rows) in enumerate(result_panels(exhibition).items()):
        yield _scorecard(exhibition, key, rows), 11, f"04-results-{index}"


def _encoder(explicit):
    if explicit:
        return str(explicit)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as error:
        raise RuntimeError("Supply --ffmpeg or install imageio-ffmpeg") from error
    return get_ffmpeg_exe()


def render(exhibition_path, trajectories_path, output_dir, ffmpeg=None):
    exhibition, replays = load_exhibition(exhibition_path, trajectories_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "battle8-offline.mp4"
    temporary = output.with_name("battle8-offline.tmp.mp4")
    args = [_encoder(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(temporary)]
    try:
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            for still, seconds, preview in _program(exhibition, replays):
                if preview:
                    still.save(output_dir / f"{preview}.png")
                pixels = still.tobytes()
                for _ in range(max(1, round(seconds * FPS))):
                    encoder.stdin.write(pixels)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the exhibition")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exhibition", type=Path)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--ffmpeg", type=Path)
    args = parser.parse_args()
    print(render(args.exhibition, args.trajectories, args.output_dir, args.ffmpeg))


if __name__ == "__main__":
    main()
