"""Terminal renderer for the semantic event stream.

Supports three display modes from sources/interface.md (§23):
- stream (default first build): Unicode box-drawing, ANSI styling, status band
  printed above each prompt.
- ascii: pure ASCII frames (+===+, [##..]), ANSI styling retained.
- plain: pure ASCII, no ANSI escapes, Hanzi glyphs swapped for plain labels.
"""

from __future__ import annotations

from zhengming.events import (
    AdvisoryEvent,
    BandEvent,
    DialogueEvent,
    DocumentEvent,
    GameEvent,
    NarrationEvent,
    OverlayEvent,
    PanelEvent,
    PromptEvent,
    RecordTagEvent,
    RoomEvent,
    SystemEvent,
)
from zhengming.glyphs import display_width, glyph_label, pad_right, wrap_text
from zhengming.state import DisplayPreferences


# Subtle ANSI SGR codes (always paired with text labels; disabled in plain mode).
RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
YELLOW = "\x1b[33m"
RED = "\x1b[31m"
BLUE = "\x1b[34m"
CYAN = "\x1b[36m"
WARM = "\x1b[38;5;223m"


class TerminalRenderer:
    """Converts semantic GameEvent objects into formatted terminal text."""

    def __init__(self, prefs: DisplayPreferences, use_color: bool = True) -> None:
        self.prefs = prefs
        self.use_color = use_color

    @property
    def is_plain(self) -> bool:
        return self.prefs.mode == "plain"

    @property
    def is_ascii(self) -> bool:
        return self.prefs.mode in ("ascii", "plain")

    @property
    def styled(self) -> bool:
        return self.use_color and not self.is_plain

    @property
    def width(self) -> int:
        return max(40, min(100, self.prefs.width))

    def _style(self, text: str, code: str) -> str:
        if not self.styled or not code:
            return text
        return f"{code}{text}{RESET}"

    def _meter(self, value: int, maximum: int = 4) -> str:
        """Render a 0–4 stat meter in Unicode blocks or monochrome ASCII."""
        clamped = max(0, min(maximum, value))
        if self.is_ascii:
            filled = "#" * clamped
            empty = "." * (maximum - clamped)
            return f"[{filled}{empty}]"
        return ("▮" * clamped) + ("▯" * (maximum - clamped))

    def render_events(self, events: list[GameEvent]) -> str:
        """Render a batch of events (excluding the interactive PromptEvent line)."""
        chunks: list[str] = []
        for event in events:
            if isinstance(event, PromptEvent):
                continue
            rendered = self.render_event(event)
            if rendered:
                chunks.append(rendered)
        return "\n".join(chunks)

    def render_prompt(self, event: PromptEvent) -> str:
        """Render the interactive input prompt string."""
        if event.context:
            ctx = self._style(f"[{event.context}] ", DIM)
            return f"{ctx}{event.symbol} "
        return f"{event.symbol} "

    def render_event(self, event: GameEvent) -> str:
        """Dispatch a single GameEvent to its register formatter."""
        if isinstance(event, BandEvent):
            return self._render_band(event)
        if isinstance(event, RoomEvent):
            return self._render_room(event)
        if isinstance(event, NarrationEvent):
            return self._render_narration(event)
        if isinstance(event, DialogueEvent):
            return self._render_dialogue(event)
        if isinstance(event, DocumentEvent):
            return self._render_document(event)
        if isinstance(event, SystemEvent):
            return self._render_system(event)
        if isinstance(event, RecordTagEvent):
            return self._render_record_tag(event)
        if isinstance(event, PanelEvent):
            return self._render_panel(event)
        if isinstance(event, OverlayEvent):
            return self._render_overlay(event)
        if isinstance(event, AdvisoryEvent):
            return self._render_advisory(event)
        return ""

    def _render_band(self, event: BandEvent) -> str:
        rule_char = "-" if self.is_ascii else "─"
        sep = " | " if self.is_ascii else " · "
        plain_glyphs = self.is_plain or self.prefs.hanzi == "off"

        loc_left = event.location
        if event.local_sign and not plain_glyphs:
            loc_left = f"{event.location} ({event.local_sign})"
        time_right = f"{event.local_time}{sep}{event.watch_label}{sep}H{event.mission_hour}"
        gap = self.width - display_width(loc_left) - display_width(time_right) - 2
        if gap >= 2:
            row1 = f" {loc_left}{' ' * gap}{time_right} "
        else:
            row1 = f" {loc_left}{sep}{time_right}"

        g_com = glyph_label("composure", plain=plain_glyphs)
        g_ctr = glyph_label("centeredness", plain=plain_glyphs)
        g_std = glyph_label("standing", plain=plain_glyphs)

        com_seg = self._style(f"{g_com} {self._meter(event.composure)} {event.composure}", YELLOW)
        ctr_seg = self._style(f"{g_ctr} {self._meter(event.centeredness)} {event.centeredness}", BLUE)
        std_seg = self._style(f"{g_std} {self._meter(event.standing)} {event.standing}", RED)

        row2 = f" {com_seg}   {ctr_seg}   {std_seg}"
        if event.flag:
            row2 += f"   {self._style(f'[{event.flag}]', DIM)}"

        rule = self._style(rule_char * self.width, DIM)
        return f"\n{rule}\n{self._style(row1, BOLD)}\n{row2}\n{rule}"

    def _render_room(self, event: RoomEvent) -> str:
        lines: list[str] = [""]
        header = event.name
        if event.local_sign and not self.is_plain and self.prefs.hanzi != "off":
            header = f"{event.name}  {event.local_sign}"
        lines.append(self._style(header, BOLD))
        if event.local_sign_gloss and not self.is_plain and self.prefs.hanzi == "gloss":
            lines.append(self._style(f'  "{event.local_sign_gloss}"', DIM))
        for wrapped in wrap_text(event.description, self.width):
            lines.append(wrapped)
        if event.visible_items:
            items_line = "Here: " + ", ".join(event.visible_items) + "."
            lines.append(self._style(items_line, DIM))
        if event.visible_npcs:
            npcs_line = "Present: " + ", ".join(event.visible_npcs) + "."
            lines.append(self._style(npcs_line, DIM))
        return "\n".join(lines)

    def _render_narration(self, event: NarrationEvent) -> str:
        return "\n" + "\n".join(wrap_text(event.text, self.width))

    def _render_dialogue(self, event: DialogueEvent) -> str:
        wrapped = wrap_text(event.text, self.width - 2)
        speaker_line = self._style(f"  {event.speaker}:", BOLD)
        body_lines = [f"  {line}" for line in wrapped]
        return "\n" + "\n".join([speaker_line, *body_lines])

    def _box_chars(self, doc_class: str) -> tuple[str, str, str, str, str, str, str, str, str]:
        """Return (tl, h, tr, v, ml, mh, mr, bl, br) border characters."""
        if self.is_ascii:
            if doc_class == "official":
                return ("+", "=", "+", "|", "+", "-", "+", "+", "+")
            if doc_class == "andovian":
                return ("+", ".", "+", ":", "+", ".", "+", "+", "+")
            return ("+", "-", "+", "|", "+", "-", "+", "+", "+")
        if doc_class == "official":
            return ("╔", "═", "╗", "║", "╟", "─", "╢", "╚", "╝")
        if doc_class == "andovian":
            return ("┌", "╌", "┐", "╎", "├", "╌", "┤", "└", "┘")
        return ("┌", "─", "┐", "│", "├", "─", "┤", "└", "┘")

    def _render_document(self, event: DocumentEvent) -> str:
        tl, h, tr, v, ml, mh, mr, bl, br = self._box_chars(event.doc_class)
        inner_width = self.width - 4
        plain_glyphs = self.is_plain or self.prefs.hanzi == "off"

        # Set seal keystone (公 or 私) into the top rule when present (§25).
        if event.seal:
            seal_tok = f" {glyph_label(event.seal, plain=plain_glyphs)} "
            fill = max(2, (self.width - 2) - display_width(seal_tok) - 2)
            top_rule = f"{tl}{h * 2}{seal_tok}{h * fill}{tr}"
        else:
            top_rule = f"{tl}{h * (self.width - 2)}{tr}"
        mid_rule = f"{ml}{mh * (self.width - 2)}{mr}"
        bot_rule = f"{bl}{h * (self.width - 2)}{br}"

        header_lines = [
            event.title,
            f"Provenance: {event.provenance}",
            f"Permission: {event.permission} | {event.language}",
        ]
        body_lines: list[str] = []
        for raw_line in wrap_text(event.body, inner_width):
            body_lines.append(raw_line)
        if event.gloss and self.prefs.hanzi == "gloss" and not self.is_plain:
            body_lines.append("")
            for gloss_line in wrap_text(f'  "{event.gloss}"', inner_width):
                body_lines.append(gloss_line)

        out = ["", self._style(top_rule, WARM)]
        for line in header_lines:
            for wline in wrap_text(line, inner_width):
                out.append(self._style(f"{v} {pad_right(wline, inner_width)} {v}", WARM))
        out.append(self._style(mid_rule, WARM))
        for line in body_lines:
            out.append(self._style(f"{v} {pad_right(line, inner_width)} {v}", WARM))
        out.append(self._style(bot_rule, WARM))
        if event.footer_verbs:
            sep = " | " if self.is_ascii else " · "
            footer = "  " + sep.join(event.footer_verbs)
            out.append(self._style(footer, DIM))
        return "\n".join(out)

    def _render_system(self, event: SystemEvent) -> str:
        tone_map = {
            "normal": "",
            "dim": DIM,
            "warning": YELLOW,
            "danger": RED,
        }
        code = tone_map.get(event.tone, "")
        wrapped = wrap_text(event.text, self.width - 2)
        lines = [self._style(f"  {line}", code) for line in wrapped]
        return "\n" + "\n".join(lines)

    def _render_record_tag(self, event: RecordTagEvent) -> str:
        plain_glyphs = self.is_plain or self.prefs.hanzi == "off"
        glyph = glyph_label(event.ledger_key, plain=plain_glyphs)
        text = f"  [{event.record_id}] {glyph} {event.summary}"
        return self._style(text, DIM)

    def _render_panel(self, event: PanelEvent) -> str:
        plain_glyphs = self.is_plain or self.prefs.hanzi == "off"
        glyph = glyph_label(event.glyph_key, plain=plain_glyphs)
        rule_char = "=" if self.is_ascii else "─"
        title_str = f" {glyph} {event.heading} "
        rem = max(2, self.width - display_width(title_str) - 3)
        header = f"{rule_char * 3}{title_str}{rule_char * rem}"
        footer = rule_char * self.width
        accent = RED if event.irreversible else YELLOW
        lines = ["", self._style(header, accent)]
        for line in event.lines:
            for wline in wrap_text(line, self.width - 2):
                lines.append(f"  {wline}")
        if event.warning:
            lines.append(self._style(f"  {event.warning}", accent))
        lines.append(self._style(footer, accent))
        return "\n".join(lines)

    def _render_overlay(self, event: OverlayEvent) -> str:
        tl, h, tr, v, ml, mh, mr, bl, br = self._box_chars("personal")
        inner_width = self.width - 4
        title_text = f" {event.title} "
        rem = max(2, (self.width - 2) - display_width(title_text) - 2)
        top = f"{tl}{h * 2}{title_text}{h * rem}{tr}"
        mid = f"{ml}{mh * (self.width - 2)}{mr}"
        bot = f"{bl}{h * (self.width - 2)}{br}"
        lines = ["", self._style(top, CYAN)]
        for raw_line in event.lines:
            for wline in wrap_text(raw_line, inner_width):
                lines.append(f"{self._style(v, CYAN)} {pad_right(wline, inner_width)} {self._style(v, CYAN)}")
        lines.append(self._style(mid, CYAN))
        footer_line = pad_right(event.footer, inner_width)
        lines.append(f"{self._style(v, CYAN)} {self._style(footer_line, DIM)} {self._style(v, CYAN)}")
        lines.append(self._style(bot, CYAN))
        return "\n".join(lines)

    def _render_advisory(self, event: AdvisoryEvent) -> str:
        lines: list[str] = []
        if event.choices:
            for opt in event.choices:
                cmd_tag = self._style(f"[{opt.command}]", DIM)
                lines.append(f"  {opt.number}) {opt.label}   {cmd_tag}")
        if event.hint:
            lines.append(self._style(f"  {event.hint}", DIM))
        return "\n".join(lines)
