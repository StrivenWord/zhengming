"""Mutable session state, display preferences, and persistent record ledgers."""

from __future__ import annotations

from dataclasses import dataclass, field

from zhengming.content import GameContent
from zhengming.events import ChoiceOption


@dataclass
class StatValue:
    """Single 0–4 character stat with named cause of last change."""

    value: int
    last_reason: str = "Initial value at start of prototype session."


@dataclass
class RecordEntry:
    """Timestamped entry stored in one of the persistent ledgers."""

    record_id: str
    ledger: str
    summary: str
    watch_index: int
    mission_hour: int


@dataclass
class PendingConfirmation:
    """Active confirm-then-execute prompt awaiting Y/N."""

    action: str
    target_id: str
    watch_cost: int
    irreversible: bool


@dataclass
class DisplayPreferences:
    """Player display preferences (mode, wrap width, Hanzi rendering).

    Per interface.md §23, preferences are independent of saved game state.
    """

    mode: str = "stream"  # "stream", "ascii", or "plain"
    width: int = 78
    hanzi: str = "gloss"  # "gloss", "bare", or "off"


@dataclass
class GameState:
    """Runtime state for the working CLI shell."""

    current_room: str
    room_objects: dict[str, list[str]]
    inventory: list[str] = field(default_factory=list)
    visited_rooms: set[str] = field(default_factory=set)
    watch_index: int = 0
    total_watches: int = 6
    mission_hour: int = 0
    brief_mode: bool = False
    composure: StatValue = field(default_factory=lambda: StatValue(2))
    centeredness: StatValue = field(default_factory=lambda: StatValue(2))
    standing: StatValue = field(default_factory=lambda: StatValue(3))
    records: list[RecordEntry] = field(default_factory=list)
    active_choices: list[ChoiceOption] = field(default_factory=list)
    pending_confirmation: PendingConfirmation | None = None
    active_draft_id: str = "invitation_draft"
    is_scripting: bool = False
    script_path: str = ""
    should_quit: bool = False
    prefs: DisplayPreferences = field(default_factory=DisplayPreferences)

    def watch_number(self) -> int:
        """Return 1-based watch number within the current cycle."""
        return (self.watch_index % self.total_watches) + 1

    def advance_watch(self, watches: int = 1) -> None:
        """Advance the watch counter and mission elapsed hours."""
        self.watch_index += watches
        self.mission_hour += watches * 4

    def add_record(self, ledger: str, prefix: str, summary: str) -> RecordEntry:
        """Append a timestamped record to the given ledger and return it."""
        count = sum(1 for entry in self.records if entry.ledger == ledger) + 1
        record_id = f"{prefix}-{count:02d}"
        entry = RecordEntry(
            record_id=record_id,
            ledger=ledger,
            summary=summary,
            watch_index=self.watch_number(),
            mission_hour=self.mission_hour,
        )
        self.records.append(entry)
        return entry


def create_initial_state(
    content: GameContent,
    mode: str = "stream",
    width: int = 78,
) -> GameState:
    """Build initial dummy state from loaded TOML content."""
    room_objects = {
        room_id: list(room.objects) for room_id, room in content.rooms.items()
    }
    first_room = "study" if "study" in content.rooms else next(iter(content.rooms))
    prefs = DisplayPreferences(mode=mode, width=width)
    if mode == "plain":
        prefs.hanzi = "off"
    state = GameState(
        current_room=first_room,
        room_objects=room_objects,
        prefs=prefs,
    )
    # Seed one dummy evidence entry so ledger queries have visible output right away.
    state.add_record(
        ledger="evidence",
        prefix="E",
        summary="Dummy baseline record loaded from initial shell state.",
    )
    return state
