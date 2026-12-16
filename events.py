"""Semantic event stream emitted by the game engine and consumed by renderers.

Separating semantic events from terminal output allows stream, ASCII, plain,
and future fixed-screen renderers to share the exact same engine logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BandEvent:
    """Two-row status band: location/time on row 1, stats/flag on row 2."""

    location: str
    local_sign: str
    local_time: str
    watch_label: str
    mission_hour: int
    composure: int
    centeredness: int
    standing: int
    flag: str = ""


@dataclass(frozen=True)
class RoomEvent:
    """Room header and body description."""

    name: str
    local_sign: str
    local_sign_gloss: str
    description: str
    visible_items: tuple[str, ...] = ()
    visible_npcs: tuple[str, ...] = ()


@dataclass(frozen=True)
class NarrationEvent:
    """Plain narrative prose at margin 0."""

    text: str


@dataclass(frozen=True)
class DialogueEvent:
    """Attributed NPC speech at margin 2."""

    speaker: str
    text: str


@dataclass(frozen=True)
class DocumentEvent:
    """Framed document box with border class, provenance header, and footer verbs."""

    title: str
    doc_class: str  # "official", "personal", or "andovian"
    seal: str  # "official", "private", or ""
    provenance: str
    permission: str
    language: str
    body: str
    gloss: str = ""
    footer_verbs: tuple[str, ...] = ()


@dataclass(frozen=True)
class SystemEvent:
    """Bracketed or dim system feedback (never narration)."""

    text: str
    tone: str = "normal"  # "normal", "warning", "danger", or "dim"


@dataclass(frozen=True)
class RecordTagEvent:
    """Dim inline tag marking a newly logged persistent record."""

    record_id: str
    ledger_key: str
    summary: str


@dataclass(frozen=True)
class PanelEvent:
    """Confirmation or stat-change panel (e.g., headed by 止)."""

    heading: str
    glyph_key: str
    lines: tuple[str, ...]
    warning: str = ""
    irreversible: bool = False


@dataclass(frozen=True)
class OverlayEvent:
    """Framed reference overlay (HELP, STATUS, COMMANDS, GLYPHS, INTRO, ABOUT)."""

    title: str
    lines: tuple[str, ...]
    footer: str = "Type any command to continue."


@dataclass(frozen=True)
class ChoiceOption:
    """Single numbered choice shown inline and in the advisory line."""

    number: int
    label: str
    command: str


@dataclass(frozen=True)
class AdvisoryEvent:
    """Current affordance set or numbered choices shown above the prompt."""

    choices: tuple[ChoiceOption, ...] = ()
    hint: str = ""


@dataclass(frozen=True)
class PromptEvent:
    """Prompt state for the next input turn ('>' normal, '>>' sub-prompt)."""

    symbol: str = ">"
    context: str = ""


@dataclass(frozen=True)
class TranscriptControlEvent:
    """Signals the CLI session runner to start or stop writing a transcript file."""

    action: str  # "start" or "stop"
    filepath: str = ""


# Union type representing any event emitted by the engine.
GameEvent = (
    BandEvent
    | RoomEvent
    | NarrationEvent
    | DialogueEvent
    | DocumentEvent
    | SystemEvent
    | RecordTagEvent
    | PanelEvent
    | OverlayEvent
    | AdvisoryEvent
    | PromptEvent
    | TranscriptControlEvent
)
