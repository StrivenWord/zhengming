"""Interactive CLI entry point for the zhengming text adventure shell."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import re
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
from zhengming.events import PromptEvent, TranscriptControlEvent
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


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape codes for clean plain-text log files."""
    return re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", text)


class TranscriptManager:
    """Manages recording the terminal session transcript to a file.

    Maintains a complete record of the current session starting from when the
    program was initialized. When SCRIPT is activated, any prior session output
    is backfilled to the log file, and subsequent turns are appended in real time
    until terminated or SCRIPT OFF is issued.
    """

    def __init__(self) -> None:
        self.history: list[str] = []
        self.file_handle: io.TextIOWrapper | None = None
        self.active_path: str = ""

    def record_chunk(self, chunk: str) -> None:
        """Record rendered output or input prompt to history and active log file."""
        if not chunk:
            return
        clean = _strip_ansi(chunk)
        self.history.append(clean)
        if self.file_handle is not None and not self.file_handle.closed:
            self.file_handle.write(clean)
            self.file_handle.flush()

    def start(self, filepath: str) -> None:
        """Start recording transcript, backfilling history from session start."""
        if self.file_handle is not None and not self.file_handle.closed:
            self.close()
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Open in append mode or create
        self.file_handle = open(path, "a", encoding="utf-8")
        self.active_path = filepath
        # Backfill all prior session history from the start of the session
        for chunk in self.history:
            self.file_handle.write(chunk)
        self.file_handle.flush()

    def close(self) -> None:
        """Close the active transcript file handle if open."""
        if self.file_handle is not None:
            try:
                if not self.file_handle.closed:
                    self.file_handle.flush()
                    self.file_handle.close()
            except OSError:
                pass
            self.file_handle = None
            self.active_path = ""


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
    transcript = TranscriptManager()

    def process_events(event_batch: list) -> None:
        nonlocal transcript
        for ev in event_batch:
            if isinstance(ev, TranscriptControlEvent):
                if ev.action == "start":
                    transcript.start(ev.filepath)
                elif ev.action == "stop":
                    transcript.close()

    try:
        events = engine.start_session()
        process_events(events)
        output = renderer.render_events(events)
        if output:
            print(output)
            transcript.record_chunk(output + "\n")

        while not state.should_quit:
            prompt_event = _extract_prompt(events)
            prompt_str = renderer.render_prompt(prompt_event)
            try:
                raw = input(prompt_str)
            except (EOFError, KeyboardInterrupt):
                print()
                goodbye_msg = content.messages["goodbye"]
                print(goodbye_msg)
                transcript.record_chunk(prompt_str + "\n" + goodbye_msg + "\n")
                break

            transcript.record_chunk(f"{prompt_str}{raw}\n")
            events = engine.handle_input(raw)
            output = renderer.render_events(events)
            if output:
                print(output)
                transcript.record_chunk(output + "\n")
            process_events(events)
    finally:
        transcript.close()

    return 0


def main() -> None:
    """Console script entry point."""
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
