"""Pure-subsystem unit tests for `zhengming.renderer`."""

from __future__ import annotations

import unittest

from zhengming.events import (
    AdvisoryEvent,
    BandEvent,
    ChoiceOption,
    DialogueEvent,
    DocumentEvent,
    NarrationEvent,
    OverlayEvent,
    PanelEvent,
    PromptEvent,
    RecordTagEvent,
    RoomEvent,
    SystemEvent,
)
from zhengming.glyphs import display_width
from zhengming.renderer import TerminalRenderer
from zhengming.state import DisplayPreferences
from tests.runner import subsystem, targets


@subsystem("renderer")
class TestTerminalRenderer(unittest.TestCase):
    """Verify display modes, Hanzi fallbacks, box geometry, and column-width bounds."""

    def _sample_events(self) -> list:
        return [
            BandEvent(
                location="SHUANGQU - STUDY",
                local_sign="双渠 · 书房",
                local_time="Dawn",
                watch_label="First Watch (1/6)",
                mission_hour=0,
                composure=2,
                centeredness=3,
                standing=4,
                flag="Draft: invitation",
            ),
            RoomEvent(
                name="SHUANGQU - STUDY",
                local_sign="双渠 · 书房",
                local_sign_gloss="Shuangqu · Study",
                description="Morning light crosses a cedar desk stacked with folders and notes.",
                visible_items=("drafting notebook", "survey excerpt"),
                visible_npcs=("Archivist Lin",),
            ),
            NarrationEvent("You open the folder carefully and inspect the seal."),
            DialogueEvent(
                speaker="Archivist Lin",
                text="Verify the provenance before transmitting anything across the channel.",
            ),
            DocumentEvent(
                title="SURVEY EXCERPT",
                doc_class="official",
                seal="official",
                provenance="Starfleet Survey Archive",
                permission="Cleared for mission review",
                language="Federation Standard",
                body="Orbital telemetry confirms a narrow observatory signal band.",
                gloss="Official translation note.",
                footer_verbs=("EXAMINE", "COMPARE", "SHOW"),
            ),
            SystemEvent("No time passed.", tone="warning"),
            RecordTagEvent(record_id="M-01", ledger_key="memories", summary="Lin saw excerpt"),
            PanelEvent(
                heading="CONFIRM TRANSMISSION",
                glyph_key="stop",
                lines=("Document: Invitation draft", "Cost: 1 watch"),
                warning="Confirm transmission? (Y/N)",
                irreversible=True,
            ),
            OverlayEvent(
                title="STATUS",
                lines=("Location: Shuangqu", "Watch: First Watch"),
            ),
            AdvisoryEvent(
                choices=(ChoiceOption(number=1, label="Ask about seal", command="ASK LIN ABOUT SEAL"),),
                hint="Numbers select inline choices.",
            ),
            PromptEvent(symbol=">>", context="Confirm (Y/N)"),
        ]

    @targets("zhengming.renderer.TerminalRenderer")
    def test_width_clamping_to_40_100_bounds(self) -> None:
        """TerminalRenderer clamps out-of-range preference widths into [40, 100]."""
        too_narrow = TerminalRenderer(DisplayPreferences(width=12))
        too_wide = TerminalRenderer(DisplayPreferences(width=240))
        self.assertEqual(too_narrow.width, 40)
        self.assertEqual(too_wide.width, 100)

    @targets("zhengming.renderer.TerminalRenderer.render_events")
    def test_plain_mode_emits_pure_ascii_without_ansi_or_hanzi(self) -> None:
        """PLAIN mode strips all ANSI escapes and replaces every UI Hanzi glyph with ASCII."""
        prefs = DisplayPreferences(mode="plain", width=72, hanzi="off")
        renderer = TerminalRenderer(prefs, use_color=True)
        rendered = renderer.render_events(self._sample_events())

        self.assertNotIn("\x1b", rendered)
        self.assertTrue(rendered.isascii(), f"Non-ASCII leaked into plain output:\n{rendered}")
        self.assertIn("[OFFICIAL]", rendered)
        self.assertIn("[STOP]", rendered)
        self.assertIn("COM [##..]", rendered)

    @targets(
        "zhengming.renderer.TerminalRenderer.render_event",
        "zhengming.renderer.TerminalRenderer._box_chars",
    )
    def test_document_border_classes_in_stream_and_ascii_modes(self) -> None:
        """Official, personal, and Andovian documents render distinct box borders."""
        for mode, expected_corners in (
            ("stream", {"official": "╔", "personal": "┌", "andovian": "╌"}),
            ("ascii", {"official": "=", "personal": "-", "andovian": "."}),
        ):
            renderer = TerminalRenderer(DisplayPreferences(mode=mode, width=60), use_color=False)
            for doc_class, marker in expected_corners.items():
                doc = DocumentEvent(
                    title="TEST",
                    doc_class=doc_class,
                    seal="private" if doc_class == "personal" else "",
                    provenance="Test",
                    permission="Open",
                    language="Standard",
                    body="Short body.",
                )
                out = renderer.render_event(doc)
                self.assertIn(marker, out, f"Missing {marker!r} for {doc_class} in {mode}")
                for line in out.splitlines():
                    if line:
                        self.assertLessEqual(display_width(line), 60)

    @targets("zhengming.renderer.TerminalRenderer.render_events")
    def test_framed_boxes_and_prose_respect_column_width_at_44_and_78_cols(self) -> None:
        """Framed documents, overlays, and panels stay within target column width."""
        events = [
            ev
            for ev in self._sample_events()
            if isinstance(
                ev,
                (
                    RoomEvent,
                    NarrationEvent,
                    DialogueEvent,
                    DocumentEvent,
                    SystemEvent,
                    PanelEvent,
                    OverlayEvent,
                ),
            )
        ]
        for mode in ("stream", "ascii", "plain"):
            for width in (44, 78):
                prefs = DisplayPreferences(
                    mode=mode,
                    width=width,
                    hanzi="off" if mode == "plain" else "gloss",
                )
                renderer = TerminalRenderer(prefs, use_color=True)
                output = renderer.render_events(events)
                for line in output.splitlines():
                    self.assertLessEqual(
                        display_width(line),
                        width,
                        f"Overflow ({display_width(line)} > {width}) in {mode}: {line!r}",
                    )

    @targets(
        "zhengming.renderer.TerminalRenderer._render_room",
        "zhengming.renderer.TerminalRenderer.render_prompt",
    )
    def test_hanzi_gloss_bare_off_and_prompt_formatting(self) -> None:
        """HANZI GLOSS/BARE/OFF toggle translation glosses and Hanzi headers independently."""
        room = RoomEvent(
            name="STUDY",
            local_sign="书房",
            local_sign_gloss="Study Room",
            description="Quiet room.",
        )
        gloss_out = TerminalRenderer(
            DisplayPreferences(mode="stream", hanzi="gloss"), use_color=False
        ).render_event(room)
        bare_out = TerminalRenderer(
            DisplayPreferences(mode="stream", hanzi="bare"), use_color=False
        ).render_event(room)
        off_out = TerminalRenderer(
            DisplayPreferences(mode="stream", hanzi="off"), use_color=False
        ).render_event(room)

        self.assertIn("书房", gloss_out)
        self.assertIn('"Study Room"', gloss_out)
        self.assertIn("书房", bare_out)
        self.assertNotIn('"Study Room"', bare_out)
        self.assertNotIn("书房", off_out)
        self.assertNotIn('"Study Room"', off_out)

        renderer = TerminalRenderer(DisplayPreferences(mode="plain"), use_color=False)
        self.assertEqual(renderer.render_prompt(PromptEvent()), "> ")
        self.assertEqual(
            renderer.render_prompt(PromptEvent(symbol=">>", context="Confirm (Y/N)")),
            "[Confirm (Y/N)] >> ",
        )


if __name__ == "__main__":
    unittest.main()
