"""Content loader that reads all editable game text from TOML files.

Every user-visible string (rooms, objects, NPCs, UI chrome, help topics)
lives under ./content/ so writers can edit prose without modifying Python.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class ChoiceTemplate:
    """Editable numbered choice attached to an NPC topic."""

    label: str
    command: str


@dataclass(frozen=True)
class RoomContent:
    """Editable definition of a location."""

    id: str
    name: str
    local_sign: str
    local_sign_gloss: str
    local_time: str
    brief: str
    description: str
    exits: dict[str, tuple[str, ...]]
    objects: tuple[str, ...]
    npcs: tuple[str, ...]


@dataclass(frozen=True)
class ObjectContent:
    """Editable definition of an inspectable or portable object/document."""

    id: str
    name: str
    aliases: tuple[str, ...]
    portable: bool
    doc_class: str
    seal: str
    provenance: str
    permission: str
    language: str
    examine: str
    body: str
    gloss: str
    footer_verbs: tuple[str, ...]


@dataclass(frozen=True)
class NpcContent:
    """Editable definition of an NPC and their dialogue topics."""

    id: str
    name: str
    aliases: tuple[str, ...]
    location: str
    examine: str
    default_reply: str
    show_default: str
    topics: dict[str, str]
    choice_triggers: dict[str, tuple[ChoiceTemplate, ...]]


@dataclass(frozen=True)
class CommandGroupContent:
    """Grouped verb reference entry for COMMANDS."""

    name: str
    verbs: str


@dataclass(frozen=True)
class GameContent:
    """Container holding all parsed text assets from the content directory."""

    meta: dict[str, str]
    intro_title: str
    intro_body: str
    about_title: str
    about_body: str
    messages: dict[str, str]
    watch_names: tuple[str, ...]
    stat_labels: dict[str, str]
    rooms: dict[str, RoomContent]
    objects: dict[str, ObjectContent]
    npcs: dict[str, NpcContent]
    help_default: str
    help_topics: dict[str, str]
    commands_title: str
    command_groups: tuple[CommandGroupContent, ...]


def default_content_dir() -> Path:
    """Locate the repository's ./content directory relative to this package."""
    return Path(__file__).resolve().parent.parent / "content"


def _load_toml(path: Path) -> dict:
    """Read and parse a single UTF-8 TOML file."""
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_content(content_dir: Path | None = None) -> GameContent:
    """Load all editable TOML content files into a structured GameContent object."""
    base = content_dir or default_content_dir()
    ui_data = _load_toml(base / "ui.toml")
    rooms_data = _load_toml(base / "rooms.toml")
    objects_data = _load_toml(base / "objects.toml")
    npcs_data = _load_toml(base / "npcs.toml")
    help_data = _load_toml(base / "help.toml")

    rooms: dict[str, RoomContent] = {}
    for room_id, raw in rooms_data.get("rooms", {}).items():
        exits = {
            dest: tuple(alias.lower() for alias in aliases)
            for dest, aliases in raw.get("exits", {}).items()
        }
        rooms[room_id] = RoomContent(
            id=room_id,
            name=raw["name"],
            local_sign=raw.get("local_sign", ""),
            local_sign_gloss=raw.get("local_sign_gloss", ""),
            local_time=raw.get("local_time", ""),
            brief=raw["brief"].strip(),
            description=raw["description"].strip(),
            exits=exits,
            objects=tuple(raw.get("objects", ())),
            npcs=tuple(raw.get("npcs", ())),
        )

    objects: dict[str, ObjectContent] = {}
    for obj_id, raw in objects_data.get("objects", {}).items():
        objects[obj_id] = ObjectContent(
            id=obj_id,
            name=raw["name"],
            aliases=tuple(a.lower() for a in raw.get("aliases", ())),
            portable=bool(raw.get("portable", True)),
            doc_class=raw.get("doc_class", "personal"),
            seal=raw.get("seal", ""),
            provenance=raw.get("provenance", ""),
            permission=raw.get("permission", ""),
            language=raw.get("language", "Federation Standard"),
            examine=raw.get("examine", "").strip(),
            body=raw.get("body", "").strip(),
            gloss=raw.get("gloss", "").strip(),
            footer_verbs=tuple(raw.get("footer_verbs", ())),
        )

    npcs: dict[str, NpcContent] = {}
    for npc_id, raw in npcs_data.get("npcs", {}).items():
        triggers: dict[str, tuple[ChoiceTemplate, ...]] = {}
        for topic_key, raw_choices in raw.get("choice_triggers", {}).items():
            triggers[topic_key.lower()] = tuple(
                ChoiceTemplate(label=item["label"], command=item["command"])
                for item in raw_choices
            )
        topics = {k.lower(): v.strip() for k, v in raw.get("topics", {}).items()}
        npcs[npc_id] = NpcContent(
            id=npc_id,
            name=raw["name"],
            aliases=tuple(a.lower() for a in raw.get("aliases", ())),
            location=raw["location"],
            examine=raw.get("examine", "").strip(),
            default_reply=raw.get("default_reply", "").strip(),
            show_default=raw.get("show_default", "").strip(),
            topics=topics,
            choice_triggers=triggers,
        )

    command_groups = tuple(
        CommandGroupContent(name=group["name"], verbs=group["verbs"])
        for group in help_data.get("commands", {}).get("groups", ())
    )

    return GameContent(
        meta=dict(ui_data.get("meta", {})),
        intro_title=ui_data["intro"]["title"],
        intro_body=ui_data["intro"]["body"].strip(),
        about_title=ui_data["about"]["title"],
        about_body=ui_data["about"]["body"].strip(),
        messages=dict(ui_data.get("messages", {})),
        watch_names=tuple(ui_data.get("watches", {}).get("names", ("First Watch",))),
        stat_labels=dict(ui_data.get("stats", {})),
        rooms=rooms,
        objects=objects,
        npcs=npcs,
        help_default=help_data["help"]["default"].strip(),
        help_topics={
            k.lower(): v.strip()
            for k, v in help_data.get("help", {}).get("topics", {}).items()
        },
        commands_title=help_data["commands"]["title"],
        command_groups=command_groups,
    )
