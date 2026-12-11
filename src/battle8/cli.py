"""Command-line interface for Battle of the Eight."""

from __future__ import annotations

import argparse
from pathlib import Path

from .games import available_games
from .learners import available_learners
from .runner import run_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="battle8", description="Battle of the Eight experiment CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run an experiment from a YAML config")
    p_run.add_argument("--config", type=Path, required=True)
    p_run.add_argument("--run-id", type=str, default=None)
    p_run.add_argument("--runs-root", type=Path, default=Path("runs"))
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--no-isolate", action="store_true")

    p_analyze = sub.add_parser("analyze", help="Analyze a completed run and generate figures")
    p_analyze.add_argument("--run", type=Path, required=True)
    p_analyze.add_argument("--output", type=Path, default=None)

    p_export = sub.add_parser("export", help="Validate run artifacts and export exhibition bundle")
    p_export.add_argument("--run", type=Path, required=True)
    p_export.add_argument("--target", type=str, default="minecraft")

    sub.add_parser("status", help="Show available games and learners")

    args = parser.parse_args(argv)

    if args.command == "status":
        print("Available games:", ", ".join(available_games()))
        print("Available learners:", ", ".join(available_learners()))
        return 0

    if args.command == "run":
        out = run_experiment(
            config_path=args.config,
            run_id=args.run_id,
            runs_root=args.runs_root,
            resume=args.resume,
            isolate_worker=not args.no_isolate,
        )
        print(f"Run written to {out}")
        return 0

    if args.command == "analyze":
        try:
            from .analysis import analyze_run
        except ImportError as exc:
            raise SystemExit(
                "analysis module is not available yet (owned by Track B in src/battle8/analysis.py)"
            ) from exc
        res = analyze_run(args.run, output_dir=args.output)
        print("Analysis complete:", res)
        return 0

    if args.command == "export":
        try:
            from .export import export_run
        except ImportError as exc:
            raise SystemExit(
                "export module is not available yet (owned by Track B in src/battle8/export.py)"
            ) from exc
        out = export_run(args.run, target=args.target)
        print(f"Export written to {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
