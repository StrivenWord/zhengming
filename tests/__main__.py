"""CLI entry point for running unit tests and previewing TUI-framed inspection cards.

Examples:
    python3 -m tests
    python3 -m tests --list
    python3 -m tests --subsystem parser --list
    python3 -m tests --detail test_take_all_except
    python3 -m tests --inspect parser.parse_command
    python3 -m tests --trace-parse "take all except for the draft"
"""

from __future__ import annotations

import argparse
import sys

from zhengming.events import GameEvent
from zhengming.renderer import TerminalRenderer
from zhengming.state import DisplayPreferences
from tests.inspector import inspect_symbol
from tests.runner import (
    build_suite_overlay,
    build_symbol_overlay,
    build_test_detail_overlay,
    build_trace_overlay,
    run_test_suite,
    trace_command_parse,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m tests",
        description="Run pure-subsystem unit tests and preview TUI-ready Python/stdlib inspection cards.",
    )
    parser.add_argument(
        "--subsystem",
        default="",
        help="Filter tests to one subsystem (e.g. glyphs, parser, state, renderer, inspector).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Include every individual test case line inside the suite summary overlay.",
    )
    parser.add_argument(
        "--detail",
        default="",
        help="Run and show detailed code/stdlib lineage cards for tests matching this query.",
    )
    parser.add_argument(
        "--inspect",
        default="",
        help="Inspect a project module, class, or function and its Python standard-library origins.",
    )
    parser.add_argument(
        "--trace-parse",
        default="",
        help="Trace parse_command(...) live and display its Python & stdlib call tree.",
    )
    parser.add_argument(
        "--mode",
        choices=("stream", "ascii", "plain"),
        default="stream",
        help="Render TUI preview cards in stream, ascii, or plain display mode.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=78,
        help="Target column width (40-100) for TUI preview rendering.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color sequences.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prefs = DisplayPreferences(
        mode=args.mode,
        width=max(40, min(100, args.width)),
        hanzi="off" if args.mode == "plain" else "gloss",
    )
    use_color = (not args.no_color) and sys.stdout.isatty()
    renderer = TerminalRenderer(prefs, use_color=use_color)

    events: list[GameEvent] = []
    exit_code = 0

    if args.inspect:
        info = inspect_symbol(args.inspect)
        events.append(build_symbol_overlay(info, width=prefs.width))

    if args.trace_parse:
        trace = trace_command_parse(args.trace_parse)
        events.append(build_trace_overlay(trace, width=prefs.width))

    if args.detail:
        report = run_test_suite(subsystem_filter=args.subsystem, query=args.detail)
        if not report.results:
            print(f"No unit tests matched query: {args.detail!r}", file=sys.stderr)
            return 1
        for res in report.results:
            events.append(build_test_detail_overlay(res, width=prefs.width))
        if not report.all_passed:
            exit_code = 1

    # Default behavior when no specific inspection flag is passed: run test suite.
    if not (args.inspect or args.trace_parse or args.detail):
        report = run_test_suite(subsystem_filter=args.subsystem)
        events.append(build_suite_overlay(report, include_tests=args.list, width=prefs.width))
        if not report.all_passed:
            exit_code = 1

    output = renderer.render_events(events)
    if output:
        print(output)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
