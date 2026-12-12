"""Interactive CLI entry point for the zhengming text adventure shell."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

try:
    import readline  # noqa: F401  # Enables line editing and command history on Unix.
except ImportError:
    readline = None

if __package__ in (None, ""):
    parent_dir = str(Path(__file__).resolve().parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

from zhengming.content import load_content
from zhengming.engine import GameEngine
from zhengming.events import PromptEvent
from zhengming.renderer import TerminalRenderer
from zhengming.state import create_initial_state


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="zhengming",
        description="CLI parser shell for project zhengming.",
    )
    parser.add_argument(
        "--mode",
        choices=("stream", "ascii", "plain"),
        default="stream",
        help="Initial display mode (default: stream).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=78,
        help="Target text width in columns, 40-100 (default: 78).",
    )
    parser.add_argument(
        "--content-dir",
        type=Path,
        default=None,
        help="Optional path to a directory containing editable TOML content files.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color/style codes even in stream or ascii mode.",
    )
    return parser


def _extract_prompt(events: list) -> PromptEvent:
    """Return the final PromptEvent from an event batch, defaulting to '>'."""
    for event in reversed(events):
        if isinstance(event, PromptEvent):
            return event
    return PromptEvent(symbol=">")


def run_cli(argv: list[str] | None = None) -> int:
    """Launch the interactive parser loop."""
    args = build_arg_parser().parse_args(argv)
    width = max(40, min(100, args.width))
    content = load_content(args.content_dir)
    state = create_initial_state(content, mode=args.mode, width=width)
    engine = GameEngine(content, state)
    use_color = (not args.no_color) and sys.stdout.isatty()
    renderer = TerminalRenderer(state.prefs, use_color=use_color)

    events = engine.start_session()
    output = renderer.render_events(events)
    if output:
        print(output)

    while not state.should_quit:
        prompt_event = _extract_prompt(events)
        prompt_str = renderer.render_prompt(prompt_event)
        try:
            raw = input(prompt_str)
        except (EOFError, KeyboardInterrupt):
            print()
            print(content.messages["goodbye"])
            break

        events = engine.handle_input(raw)
        output = renderer.render_events(events)
        if output:
            print(output)
    return 0


def main() -> None:
    """Console script entry point."""
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
