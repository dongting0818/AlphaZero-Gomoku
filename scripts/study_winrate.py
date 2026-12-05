#!/usr/bin/env python3
"""Studies how win rate varies with playout budget or think-time budget.

Player 1 (under test) plays against Player 2 (baseline) via `gomoku --simulation`,
alternating Black/White colors each game. By default Player 2 uses the same
budget as Player 1 with 1 thread; pass --opponent-budget to hold Player 2 at a
fixed budget (e.g., 4000 playouts or 1000 ms) while scaling Player 1.

Examples:
  # Playout budget sweep (4000..20000): 8-thread Player 1 vs 1-thread Player 2
  python3 scripts/study_winrate.py \
      --build omp-pool=/tmp/gomoku-build/pure-mcts-omp-pool/gomoku \
      --mode playouts --budgets 4000,8000,12000,16000,20000 \
      --strategies tree,root,leaf --tree-modes none,virtual_loss,wu_uct \
      --threads 8 --games 20 --output results/winrate_playouts

  # Think-time sweep (1s..5s): 8-thread Player 1 vs 1-thread Player 2
  python3 scripts/study_winrate.py \
      --build omp-pool=/tmp/gomoku-build/pure-mcts-omp-pool/gomoku \
      --mode think_time --budgets 1000,2000,3000,4000,5000 \
      --strategies tree,root,leaf --tree-modes none,virtual_loss,wu_uct \
      --threads 8 --games 20 --output results/winrate_think_time
"""

import argparse
import csv
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

STRATEGIES = ("tree", "root", "leaf")
TREE_MODES = ("none", "virtual_loss", "wu_uct")

DEFAULT_PLAYOUT_BUDGETS = "4000,8000,12000,16000,20000"
DEFAULT_TIME_BUDGETS_MS = "1000,2000,3000,4000,5000"

CSV_COLUMNS = (
    "build",
    "limit_mode",
    "budget",
    "opponent_budget",
    "strategy",
    "tree_mode",
    "threads",
    "opponent_threads",
    "games",
    "p1_wins",
    "p1_losses",
    "draws",
    "win_rate_pct",
    "score",
    "ci95",
    "p1_black_wins",
    "p1_white_wins",
    "p1_think_ms",
    "p1_playouts_per_move",
    "p1_playouts_per_s",
    "p2_think_ms",
    "p2_playouts_per_move",
    "p1_collisions_per_move",
    "wall_s",
    "status",
    "log_dir",
)


def parse_int_list(text):
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError(
            f"expected positive integers, got '{text}'"
        )
    return values


def parse_choice_list(text, allowed):
    values = [item.strip() for item in text.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("list must not be empty")
    for v in values:
        if v not in allowed:
            raise argparse.ArgumentTypeError(
                f"invalid choice '{v}', expected one of {allowed}"
            )
    return values


def parse_build(text):
    name, sep, path = text.partition("=")
    if not sep or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got '{text}'")
    return name.strip(), Path(path.strip()).resolve()


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--build",
        action="append",
        required=True,
        type=parse_build,
        help="NAME=PATH to a gomoku executable (repeatable)",
    )
    parser.add_argument(
        "--mode",
        choices=("playouts", "think_time"),
        required=True,
        help="Sweep mode: 'playouts' (counts) or 'think_time' (milliseconds)",
    )
    parser.add_argument(
        "--budgets",
        default=None,
        help=(
            f"Comma-separated budgets. Defaults: {DEFAULT_PLAYOUT_BUDGETS} "
            f"(playouts) or {DEFAULT_TIME_BUDGETS_MS} (think_time ms)"
        ),
    )
    parser.add_argument(
        "--opponent-budget",
        type=int,
        default=None,
        help=(
            "Optional fixed budget for Player 2 (same unit as --mode). "
            "If omitted, Player 2 uses the same budget as Player 1."
        ),
    )
    parser.add_argument(
        "--strategies",
        default="tree",
        type=lambda s: parse_choice_list(s, STRATEGIES),
        help="Comma-separated parallel strategies: tree,root,leaf",
    )
    parser.add_argument(
        "--tree-modes",
        default="wu_uct",
        type=lambda s: parse_choice_list(s, TREE_MODES),
        help="Comma-separated tree modes (used when strategy=tree)",
    )
    parser.add_argument(
        "--threads",
        default="4",
        type=parse_int_list,
        help="Comma-separated Player 1 thread counts",
    )
    parser.add_argument(
        "--opponent-threads",
        type=int,
        default=1,
        help="Thread count for Player 2 baseline (default: 1)",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=20,
        help="Games per configuration (even number recommended, default: 20)",
    )
    parser.add_argument("--c-uct", type=float, default=1.41421356)
    parser.add_argument("--virtual-loss", type=float, default=3.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: results/winrate_<mode>)",
    )
    args = parser.parse_args()

    if args.budgets is None:
        raw = (
            DEFAULT_PLAYOUT_BUDGETS
            if args.mode == "playouts"
            else DEFAULT_TIME_BUDGETS_MS
        )
        args.budgets = parse_int_list(raw)
    else:
        args.budgets = parse_int_list(args.budgets)

    if args.opponent_threads < 1:
        parser.error("--opponent-threads must be >= 1")
    if args.opponent_budget is not None and args.opponent_budget < 1:
        parser.error("--opponent-budget must be >= 1")
    if args.games < 1:
        parser.error("--games must be >= 1")
    if args.output is None:
        args.output = Path(f"results/winrate_{args.mode}")
    return args


def write_config(path, args, strategy, tree_mode, threads, p1_budget, p2_budget):
    lines = [
        "# Generated by scripts/study_winrate.py",
        "undo_enabled = false",
        "time_limit_enabled = false",
        "time_limit_seconds = 60",
    ]
    players = (
        (1, threads, p1_budget, strategy, tree_mode),
        (2, args.opponent_threads, p2_budget, "tree", "wu_uct"),
    )
    for player_id, t, budget, strat, mode in players:
        prefix = f"ai_player_{player_id}_"
        playouts = budget if args.mode == "playouts" else 3200
        think_ms = budget if args.mode == "think_time" else 1000
        lines.extend(
            [
                f"{prefix}search_limit = {args.mode}",
                f"{prefix}playouts = {playouts}",
                f"{prefix}think_time_ms = {think_ms}",
                f"{prefix}c_uct = {args.c_uct}",
                f"{prefix}parallel_strategy = {strat}",
                f"{prefix}tree_mode = {mode}",
                f"{prefix}virtual_loss = {args.virtual_loss}",
                f"{prefix}threads = {t}",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_summary(summary_path):
    text = summary_path.read_text(encoding="utf-8")
    sections = {}
    current = None
    for line in text.splitlines():
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            sections[current] = []
        elif current is not None and line.strip():
            sections[current].append(line.strip())

    def find_row(section, player_id, color, metric=None):
        rows = sections.get(section, [])[1:]
        for r in rows:
            parts = r.split(",")
            if parts[0] == str(player_id) and parts[1] == color:
                if metric is None or parts[3] == metric:
                    return parts
        return None

    def mean_val(row):
        return float(row[5]) if row and row[5] != "N/A" else 0.0

    p1_all = find_row("players", 1, "all")
    p1_black = find_row("players", 1, "black")
    p1_white = find_row("players", 1, "white")

    games = int(p1_all[2]) if p1_all else 0
    wins = int(p1_all[3]) if p1_all else 0
    losses = int(p1_all[4]) if p1_all else 0
    draws = int(p1_all[5]) if p1_all else 0
    black_wins = int(p1_black[3]) if p1_black else 0
    white_wins = int(p1_white[3]) if p1_white else 0

    win_rate_pct = (100.0 * wins / games) if games > 0 else 0.0
    score = ((wins + 0.5 * draws) / games) if games > 0 else 0.0
    ci95 = (
        1.96 * math.sqrt(max(0.0, score * (1.0 - score)) / games)
        if games > 0
        else 0.0
    )

    p1_think_ms = mean_val(find_row("timing", 1, "all", "think"))
    p2_think_ms = mean_val(find_row("timing", 2, "all", "think"))
    p1_playouts = mean_val(find_row("counters", 1, "all", "playouts"))
    p2_playouts = mean_val(find_row("counters", 2, "all", "playouts"))
    p1_collisions = mean_val(find_row("counters", 1, "all", "collisions"))
    p1_pps = (p1_playouts / (p1_think_ms / 1000.0)) if p1_think_ms > 0 else 0.0

    return {
        "games": games,
        "p1_wins": wins,
        "p1_losses": losses,
        "draws": draws,
        "win_rate_pct": win_rate_pct,
        "score": score,
        "ci95": ci95,
        "p1_black_wins": black_wins,
        "p1_white_wins": white_wins,
        "p1_think_ms": p1_think_ms,
        "p1_playouts_per_move": p1_playouts,
        "p1_playouts_per_s": p1_pps,
        "p2_think_ms": p2_think_ms,
        "p2_playouts_per_move": p2_playouts,
        "p1_collisions_per_move": p1_collisions,
    }


def main():
    args = parse_args()
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env_lines = [
        f"platform = {platform.platform()}",
        f"cpu_count = {os.cpu_count()}",
        f"mode = {args.mode}",
        f"budgets = {args.budgets}",
        f"opponent_budget = {args.opponent_budget or 'match'}",
        f"games = {args.games}",
    ]
    (out_dir / "environment.txt").write_text(
        "\n".join(env_lines) + "\n", encoding="utf-8"
    )

    configs = []
    for strategy in args.strategies:
        modes = args.tree_modes if strategy == "tree" else ("-",)
        for tree_mode in modes:
            for threads in args.threads:
                for budget in args.budgets:
                    configs.append((strategy, tree_mode, threads, budget))

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        csv_file.flush()

        for build_name, exe_path in args.build:
            for strategy, tree_mode, threads, budget in configs:
                cfg_mode = tree_mode if strategy == "tree" else "none"
                opp_budget = (
                    args.opponent_budget
                    if args.opponent_budget is not None
                    else budget
                )
                unit = "ms" if args.mode == "think_time" else "p"
                run_name = f"{strategy}_{cfg_mode}_t{threads}_{budget}{unit}"
                run_dir = out_dir / build_name / run_name
                run_dir.mkdir(parents=True, exist_ok=True)

                write_config(
                    run_dir / "gomoku.cfg",
                    args,
                    strategy,
                    cfg_mode,
                    threads,
                    budget,
                    opp_budget,
                )

                start = time.monotonic()
                proc = subprocess.run(
                    [str(exe_path), "--simulation", str(args.games)],
                    cwd=run_dir,
                    capture_output=True,
                    text=True,
                )
                wall_s = time.monotonic() - start

                status = "ok" if proc.returncode == 0 else f"exit_{proc.returncode}"
                metrics = {
                    "games": 0,
                    "p1_wins": 0,
                    "p1_losses": 0,
                    "draws": 0,
                    "win_rate_pct": 0.0,
                    "score": 0.0,
                    "ci95": 0.0,
                    "p1_black_wins": 0,
                    "p1_white_wins": 0,
                    "p1_think_ms": 0.0,
                    "p1_playouts_per_move": 0.0,
                    "p1_playouts_per_s": 0.0,
                    "p2_think_ms": 0.0,
                    "p2_playouts_per_move": 0.0,
                    "p1_collisions_per_move": 0.0,
                }
                log_dir = ""
                logs_root = run_dir / "logs"
                if status == "ok" and logs_root.exists():
                    subdirs = sorted(logs_root.iterdir())
                    if subdirs:
                        latest = subdirs[-1]
                        log_dir = str(latest)
                        summary = latest / "summary.txt"
                        if summary.exists():
                            metrics = parse_summary(summary)

                row = {
                    "build": build_name,
                    "limit_mode": args.mode,
                    "budget": budget,
                    "opponent_budget": opp_budget,
                    "strategy": strategy,
                    "tree_mode": tree_mode,
                    "threads": threads,
                    "opponent_threads": args.opponent_threads,
                    "games": metrics["games"],
                    "p1_wins": metrics["p1_wins"],
                    "p1_losses": metrics["p1_losses"],
                    "draws": metrics["draws"],
                    "win_rate_pct": f"{metrics['win_rate_pct']:.2f}",
                    "score": f"{metrics['score']:.4f}",
                    "ci95": f"{metrics['ci95']:.4f}",
                    "p1_black_wins": metrics["p1_black_wins"],
                    "p1_white_wins": metrics["p1_white_wins"],
                    "p1_think_ms": f"{metrics['p1_think_ms']:.2f}",
                    "p1_playouts_per_move": f"{metrics['p1_playouts_per_move']:.1f}",
                    "p1_playouts_per_s": f"{metrics['p1_playouts_per_s']:.1f}",
                    "p2_think_ms": f"{metrics['p2_think_ms']:.2f}",
                    "p2_playouts_per_move": f"{metrics['p2_playouts_per_move']:.1f}",
                    "p1_collisions_per_move": f"{metrics['p1_collisions_per_move']:.2f}",
                    "wall_s": f"{wall_s:.2f}",
                    "status": status,
                    "log_dir": log_dir,
                }
                writer.writerow(row)
                csv_file.flush()

                print(
                    f"[{build_name}] {strategy}/{tree_mode} t={threads} "
                    f"budget={budget}{unit} (vs {opp_budget}{unit}, t={args.opponent_threads}): "
                    f"W-L-D={metrics['p1_wins']}-{metrics['p1_losses']}-{metrics['draws']} "
                    f"score={row['score']}±{row['ci95']} "
                    f"({row['p1_playouts_per_s']} p/s, {row['wall_s']}s) [{status}]",
                    flush=True,
                )

    print(f"Saved results to {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
