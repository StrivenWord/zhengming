"""Pure-subsystem unit tests for `zhengming.state`, `zhengming.events`, and CLI helpers."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import unittest

from zhengming.cli import _extract_prompt, _strip_ansi
from zhengming.events import (
    NarrationEvent,
    OverlayEvent,
    PromptEvent,
    RoomEvent,
    SystemEvent,
)
from zhengming.state import DisplayPreferences, GameState
from tests.runner import subsystem, targets


@subsystem("state")
class TestStateAndEvents(unittest.TestCase):
    """Verify semantic event immutability, watch arithmetic, ledgers, and pure CLI helpers."""

    @targets(
        "zhengming.events.RoomEvent",
        "zhengming.events.OverlayEvent",
        "zhengming.events.PromptEvent",
        "zhengming.events.SystemEvent",
    )
    def test_semantic_events_are_immutable_frozen_dataclasses(self) -> None:
        """Emitted GameEvent instances cannot be mutated downstream by renderers."""
        room = RoomEvent(
            name="Study",
            local_sign="书房",
            local_sign_gloss="Study",
            description="Cedar desk.",
        )
        with self.assertRaises(FrozenInstanceError):
            room.name = "Mutated"  # type: ignore[misc]

        overlay = OverlayEvent(title="HELP", lines=("Line 1",))
        self.assertEqual(overlay.footer, "Type any command to continue.")
        self.assertEqual(SystemEvent("Notice").tone, "normal")
        self.assertEqual(PromptEvent().symbol, ">")

    @targets(
        "zhengming.state.GameState",
        "zhengming.state.GameState.watch_number",
        "zhengming.state.GameState.advance_watch",
    )
    def test_watch_cycling_and_mission_hour_progression(self) -> None:
        """Each watch advances elapsed time by 4 hours and cycles 1..total_watches."""
        state = GameState(current_room="study", room_objects={"study": []}, total_watches=6)
        self.assertEqual(state.watch_number(), 1)
        self.assertEqual(state.mission_hour, 0)

        state.advance_watch(1)
        self.assertEqual(state.watch_number(), 2)
        self.assertEqual(state.mission_hour, 4)

        state.advance_watch(5)
        # watch_index == 6 wraps back to Watch 1 of the next cycle, at Hour 24.
        self.assertEqual(state.watch_number(), 1)
        self.assertEqual(state.mission_hour, 24)

    @targets(
        "zhengming.state.GameState.add_record",
        "zhengming.state.RecordEntry",
        "zhengming.state.DisplayPreferences",
    )
    def test_ledger_records_assign_sequential_ids_per_ledger(self) -> None:
        """Each ledger maintains its own 1-based zero-padded ID counter and watch stamp."""
        prefs = DisplayPreferences()
        self.assertEqual((prefs.mode, prefs.width, prefs.hanzi), ("stream", 78, "gloss"))

        state = GameState(current_room="study", room_objects={}, prefs=prefs)
        e1 = state.add_record("evidence", "E", "First clue")
        m1 = state.add_record("memories", "M", "Lin saw notebook")
        state.advance_watch(2)
        e2 = state.add_record("evidence", "E", "Second clue")

        self.assertEqual((e1.record_id, e1.watch_index, e1.mission_hour), ("E-01", 1, 0))
        self.assertEqual((m1.record_id, m1.watch_index, m1.mission_hour), ("M-01", 1, 0))
        self.assertEqual((e2.record_id, e2.watch_index, e2.mission_hour), ("E-02", 3, 8))

    @targets("zhengming.cli._strip_ansi", "zhengming.cli._extract_prompt")
    def test_cli_ansi_stripping_and_prompt_extraction(self) -> None:
        """_strip_ansi removes SGR escape codes cleanly; _extract_prompt picks the final prompt."""
        raw = "\x1b[1mSHUANGQU\x1b[0m \x1b[38;5;223m公\x1b[0m"
        self.assertEqual(_strip_ansi(raw), "SHUANGQU 公")

        batch = [
            NarrationEvent("First"),
            PromptEvent(symbol=">"),
            PromptEvent(symbol=">>", context="Confirm (Y/N)"),
        ]
        extracted = _extract_prompt(batch)
        self.assertEqual(extracted.symbol, ">>")
        self.assertEqual(extracted.context, "Confirm (Y/N)")

        # Falls back to default '>' prompt when batch contains no PromptEvent.
        fallback = _extract_prompt([NarrationEvent("Only prose")])
        self.assertEqual((fallback.symbol, fallback.context), (">", ""))


if __name__ == "__main__":
    unittest.main()
