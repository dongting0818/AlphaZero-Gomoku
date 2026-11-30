#!/usr/bin/env python3
"""Runs the same search settings on several gomoku builds and compares them.

Each build is a `gomoku` executable, for example one built from the `thread`
branch and one from the `openmp` branch. For every build and every search
setting the script runs `gomoku --simulation` in its own directory, reads the
resulting summary.txt, and writes one row to results.csv.

AI Player 1 uses the setting under test. AI Player 2 is either the sequential
baseline (one thread, batch size one) or a mirror of Player 1.

Example:
  scripts/compare_search.py \\
      --build thread=../gomoku-thread/build/gomoku \\
      --build openmp=build/gomoku \\
      --threads 1,2,4,8,16 --games 20
"""

import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

PARALLEL_MODES = ("none", "virtual_loss", "wu_puct")

# Environment variables that change how the OpenMP runtime schedules threads.
RECORDED_ENVIRONMENT = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OMP_DYNAMIC",
    "OMP_WAIT_POLICY",
    "OMP_PROC_BIND",
    "OMP_PLACES",
    "GOMP_SPINCOUNT",
    "KMP_BLOCKTIME",
    "CUDA_VISIBLE_DEVICES",
)

CSV_COLUMNS = (
    "build",
    "mode",
    "threads",
    "batch_size",
    "status",
    "games",
    "think_ms",
    "playouts_per_s",
    "speedup",
    "mean_batch_size",
    "collisions_per_move",
    "inference_ms",
    "score",
    "wall_s",
    "cpu_s",
    "cpu_per_wall",
    "log_dir",
)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def parse_int_list(text):
    try:
        values = [int(item) for item in text.split(",") if item.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected integers, got '{text}'")
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError("expected positive integers")
    return values


def parse_pair(text):
    key, separator, value = text.partition("=")
    if not separator or not key.strip() or not value.strip():
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got '{text}'")
    return key.strip(), value.strip()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--build",
        action="append",
        type=parse_pair,
        required=True,
        metavar="NAME=PATH",
        help="a gomoku executable to measure; repeat once per build",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("model/alpha-zero.pt"),
        help="TorchScript model given to every run (default: %(default)s)",
    )
    parser.add_argument(
        "--games", type=int, default=20, help="games per run (default: 20)"
    )
    parser.add_argument(
        "--threads",
        type=parse_int_list,
        default=[1, 2, 4, 8, 16],
        metavar="LIST",
        help="num_threads values (default: 1,2,4,8,16)",
    )
    parser.add_argument(
        "--batch-sizes",
        default="max",
        metavar="LIST",
        help="batch_size values, or 'max' for batch_size = num_threads; "
        "values above num_threads are skipped (default: max)",
    )
    parser.add_argument(
        "--modes",
        default="wu_puct",
        metavar="LIST",
        help=f"parallel modes from {', '.join(PARALLEL_MODES)} "
        "(default: wu_puct)",
    )
    parser.add_argument(
        "--playouts",
        type=int,
        default=400,
        help="playouts per move (default: 400)",
    )
    parser.add_argument(
        "--think-time-ms",
        type=int,
        metavar="MS",
        help="search for a fixed time per move instead of fixed playouts",
    )
    parser.add_argument(
        "--opponent",
        choices=("baseline", "mirror"),
        default="baseline",
        help="AI Player 2: the sequential baseline, or a copy of Player 1 "
        "(default: baseline)",
    )
    parser.add_argument(
        "--set",
        action="append",
        type=parse_pair,
        default=[],
        metavar="KEY=VALUE",
        help="extra search option for both players, e.g. virtual_loss=3",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="output directory (default: results/compare_<timestamp>); "
        "completed runs found there are reused",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="list the runs and exit"
    )
    arguments = parser.parse_args()

    if arguments.games < 1 or arguments.playouts < 1:
        parser.error("--games and --playouts must be positive")
    if arguments.think_time_ms is not None and arguments.think_time_ms < 1:
        parser.error("--think-time-ms must be positive")

    names = [name for name, _ in arguments.build]
    if len(set(names)) != len(names):
        parser.error("--build names must be unique")

    arguments.modes = [mode.strip() for mode in arguments.modes.split(",")]
    for mode in arguments.modes:
        if mode not in PARALLEL_MODES:
            parser.error(f"unknown parallel mode '{mode}'")

    if arguments.batch_sizes != "max":
        try:
            arguments.batch_sizes = parse_int_list(arguments.batch_sizes)
        except argparse.ArgumentTypeError as error:
            parser.error(f"--batch-sizes: {error}")
    return arguments


def plan_settings(arguments):
    """Returns the (mode, threads, batch_size) settings to run, in order."""
    settings = []
    for threads in arguments.threads:
        if arguments.batch_sizes == "max":
            batch_sizes = [threads]
        else:
            batch_sizes = [b for b in arguments.batch_sizes if b <= threads]

        # With one worker every parallel mode performs the same search.
        modes = arguments.modes[:1] if threads == 1 else arguments.modes
        for batch_size in batch_sizes:
            for mode in modes:
                settings.append((mode, threads, batch_size))
    return settings


# ---------------------------------------------------------------------------
# Running one simulation
# ---------------------------------------------------------------------------


def player_options(arguments, mode, threads, batch_size):
    options = {
        "num_playouts": arguments.playouts,
        "search_limit": "playouts",
        "parallel_mode": mode,
        "num_threads": threads,
        "batch_size": batch_size,
    }
    if arguments.think_time_ms is not None:
        options["search_limit"] = "think_time"
        options["think_time_ms"] = arguments.think_time_ms
    options.update(dict(arguments.set))
    return options


def write_configuration(path, arguments, setting):
    mode, threads, batch_size = setting
    tested = player_options(arguments, mode, threads, batch_size)
    if arguments.opponent == "mirror":
        opponent = tested
    else:
        opponent = player_options(arguments, "none", 1, 1)

    lines = ["# Written by scripts/compare_search.py"]
    for prefix, options in (("ai_player_1_", tested), ("ai_player_2_", opponent)):
        lines += [f"{prefix}{key} = {value}" for key, value in options.items()]
    path.write_text("\n".join(lines) + "\n")


def find_summary(run_directory):
    summaries = sorted(run_directory.glob("logs/simulation_*/summary.txt"))
    return summaries[-1] if summaries else None


def parse_summary(path):
    """Returns (header fields, {section name: list of row dicts})."""
    header, sections = {}, {}
    name, columns = None, None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            name, columns = line[1:-1], None
            sections[name] = []
        elif name is None:
            key, _, value = line.partition("=")
            header[key.strip()] = value.strip()
        elif "," not in line:
            continue  # A "key = value" line inside a section.
        elif columns is None:
            columns = line.split(",")
        else:
            sections[name].append(dict(zip(columns, line.split(","))))
    return header, sections


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def ratio(numerator, denominator):
    if numerator is None or not denominator:
        return None
    return numerator / denominator


def player_metrics(sections, player):
    """Collects the whole-run ("all" colors) figures of one AI player."""

    def row(section, **match):
        for candidate in sections.get(section, []):
            if candidate.get("player_id") == player and all(
                candidate.get(key) == value for key, value in match.items()
            ):
                return candidate
        return {}

    results = row("players", color="all")
    think = row("timing", color="all", metric="think")
    inference = row("timing", color="all", metric="inference")
    search = row("search", color="all")

    games = number(results.get("games"))
    wins, draws = number(results.get("wins")), number(results.get("draws"))
    score = None
    if games and wins is not None and draws is not None:
        score = (wins + 0.5 * draws) / games

    think_total_ms = number(think.get("total_ms"))
    return {
        "games": games,
        "score": score,
        "think_ms": number(think.get("mean_ms")),
        "inference_ms": number(inference.get("mean_ms")),
        "playouts_per_s": ratio(
            number(search.get("total_playouts")),
            think_total_ms / 1000.0 if think_total_ms else None,
        ),
        "mean_batch_size": number(search.get("mean_batch_size")),
        "collisions_per_move": number(search.get("mean_collisions")),
    }


def run_simulation(executable, run_directory, arguments, setting, model):
    """Runs one simulation unless a completed one is already there."""
    measurements_path = run_directory / "run.json"
    summary = find_summary(run_directory)
    if summary and measurements_path.exists():
        header, _ = parse_summary(summary)
        if header.get("status") == "complete" and header.get(
            "requested_games"
        ) == str(arguments.games):
            return json.loads(measurements_path.read_text()), True

    run_directory.mkdir(parents=True, exist_ok=True)
    write_configuration(run_directory / "gomoku.cfg", arguments, setting)

    # The executable loads model/alpha-zero.pt from its working directory.
    model_link = run_directory / "model" / "alpha-zero.pt"
    model_link.parent.mkdir(exist_ok=True)
    if not model_link.is_symlink() and not model_link.exists():
        model_link.symlink_to(model)

    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.monotonic()
    with open(run_directory / "output.txt", "w") as output:
        completed = subprocess.run(
            [str(executable), "--simulation", str(arguments.games)],
            cwd=run_directory,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    wall = time.monotonic() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)

    measurements = {
        "exit_code": completed.returncode,
        "wall_s": wall,
        "cpu_s": (after.ru_utime - before.ru_utime)
        + (after.ru_stime - before.ru_stime),
    }
    measurements_path.write_text(json.dumps(measurements, indent=2) + "\n")
    return measurements, False


def collect_row(build, setting, run_directory, measurements, opponent):
    mode, threads, batch_size = setting
    row = dict.fromkeys(CSV_COLUMNS)
    row.update(build=build, mode=mode, threads=threads, batch_size=batch_size)
    row.update(wall_s=measurements["wall_s"], cpu_s=measurements["cpu_s"])
    row["cpu_per_wall"] = ratio(measurements["cpu_s"], measurements["wall_s"])

    summary = find_summary(run_directory)
    if measurements["exit_code"] != 0:
        row["status"] = f"exit {measurements['exit_code']}"
    elif summary is None:
        row["status"] = "no summary"
    if summary is None:
        return row

    header, sections = parse_summary(summary)
    row["log_dir"] = str(summary.parent)
    if row["status"] is None:
        row["status"] = header.get("status", "unknown")

    tested = player_metrics(sections, "1")
    for key, value in tested.items():
        row[key] = value

    if opponent == "baseline":
        baseline = player_metrics(sections, "2")
        row["speedup"] = ratio(
            tested["playouts_per_s"], baseline["playouts_per_s"]
        )
    return row


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def format_cell(value, digits=2):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def print_table(headers, rows):
    widths = [
        max(len(str(cell)) for cell in column) for column in zip(headers, *rows)
    ]
    for index, line in enumerate([headers] + rows):
        print("  ".join(str(c).rjust(w) for c, w in zip(line, widths)))
        if index == 0:
            print("  ".join("-" * width for width in widths))


def print_runs(rows):
    headers = [
        "build", "mode", "K", "B", "status", "games", "think_ms",
        "playouts/s", "speedup", "batch", "coll/move", "score", "cpu/wall",
    ]
    table = [
        [
            row["build"],
            row["mode"],
            row["threads"],
            row["batch_size"],
            row["status"],
            format_cell(row["games"], 0),
            format_cell(row["think_ms"]),
            format_cell(row["playouts_per_s"], 0),
            format_cell(row["speedup"]),
            format_cell(row["mean_batch_size"]),
            format_cell(row["collisions_per_move"]),
            format_cell(row["score"], 3),
            format_cell(row["cpu_per_wall"]),
        ]
        for row in rows
    ]
    print_table(headers, table)


def print_comparison(rows, builds):
    """Prints playouts per second side by side, relative to the first build."""
    if len(builds) < 2:
        return

    by_setting = {}
    for row in rows:
        key = (row["mode"], row["threads"], row["batch_size"])
        by_setting.setdefault(key, {})[row["build"]] = row

    reference = builds[0]
    headers = ["mode", "K", "B"] + [f"{name} playouts/s" for name in builds]
    headers += [f"{name}/{reference}" for name in builds[1:]]
    headers += [f"{name} cpu/wall" for name in builds]

    table = []
    for (mode, threads, batch_size), results in by_setting.items():
        rate = {n: results.get(n, {}).get("playouts_per_s") for n in builds}
        line = [mode, threads, batch_size]
        line += [format_cell(rate[name], 0) for name in builds]
        line += [
            format_cell(ratio(rate[name], rate[reference]))
            for name in builds[1:]
        ]
        line += [
            format_cell(results.get(name, {}).get("cpu_per_wall"))
            for name in builds
        ]
        table.append(line)

    print(f"\nPlayouts per second by build (ratios are relative to {reference}):")
    print_table(headers, table)


def write_environment(path, arguments, builds, model):
    lines = [
        f"date = {time.strftime('%Y-%m-%d %H:%M:%S %z')}",
        f"host = {platform.node()}",
        f"platform = {platform.platform()}",
        f"cpu_count = {os.cpu_count()}",
        f"model = {model}",
        f"games = {arguments.games}",
        f"opponent = {arguments.opponent}",
        f"command = {' '.join(sys.argv)}",
    ]
    lines += [f"build.{name} = {path}" for name, path in builds.items()]
    lines += [
        f"env.{name} = {os.environ.get(name, '(unset)')}"
        for name in RECORDED_ENVIRONMENT
    ]
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    arguments = parse_arguments()
    settings = plan_settings(arguments)
    if not settings:
        sys.exit("No settings to run: every batch size exceeds its thread count")

    builds = {}
    for name, path in arguments.build:
        executable = Path(path).resolve()
        if not arguments.dry_run and not os.access(executable, os.X_OK):
            sys.exit(f"Build '{name}': {executable} is not an executable file")
        builds[name] = executable

    total = len(builds) * len(settings)
    print(f"{len(builds)} build(s) x {len(settings)} setting(s) = {total} runs, "
          f"{arguments.games} games each")
    if arguments.dry_run:
        for name in builds:
            for mode, threads, batch_size in settings:
                print(f"  {name}: {mode} threads={threads} batch={batch_size}")
        return

    model = arguments.model.resolve()
    if not model.is_file():
        sys.exit(f"Model file not found: {model}")

    out = arguments.out or Path("results") / time.strftime("compare_%Y%m%d_%H%M%S")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_environment(out / "environment.txt", arguments, builds, model)
    print(f"Results: {out}\n")

    rows = []
    index = 0
    # Alternate builds within each setting so drift over time affects them
    # equally.
    for setting in settings:
        mode, threads, batch_size = setting
        for name, executable in builds.items():
            index += 1
            label = f"{name}: {mode} threads={threads} batch={batch_size}"
            print(f"[{index}/{total}] {label} ...", end=" ", flush=True)

            run_directory = out / name / f"{mode}_k{threads}_b{batch_size}"
            measurements, reused = run_simulation(
                executable, run_directory, arguments, setting, model
            )
            row = collect_row(
                name, setting, run_directory, measurements, arguments.opponent
            )
            rows.append(row)

            note = "reused" if reused else f"{measurements['wall_s']:.1f}s"
            print(f"{row['status']} ({note})")
            if row["status"] != "complete":
                print(f"    see {run_directory / 'output.txt'}")

            with open(out / "results.csv", "w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)

    print()
    print_runs(rows)
    print_comparison(rows, list(builds))
    print(f"\nWrote {out / 'results.csv'}")

    if any(row["status"] != "complete" for row in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
