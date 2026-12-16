"""Command execution engine for the zhengming CLI shell.

Translates parsed player input into state updates and a semantic event stream.
All game text is sourced from GameContent (loaded from ./content/*.toml).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from zhengming.events import (
    AdvisoryEvent,
    BandEvent,
    ChoiceOption,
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
    TranscriptControlEvent,
)
from zhengming.glyphs import GLYPH_REGISTRY
from zhengming.parser import ParsedCommand, is_all_target, parse_command
from zhengming.state import GameState, PendingConfirmation


class GameEngine:
    """Stateful command dispatcher that emits semantic UI events."""

    def __init__(self, content: GameContent, state: GameState) -> None:
        self.content = content
        self.state = state

    def start_session(self) -> list[GameEvent]:
        """Emit the opening title banner, initial room, status band, and prompt."""
        events: list[GameEvent] = [self._build_title_overlay()]
        events.append(self._build_room_event(force_verbose=True))
        self.state.visited_rooms.add(self.state.current_room)
        events.extend(self._turn_footer(hint=self.content.messages["welcome_hint"]))
        return events

    def handle_input(self, raw: str) -> list[GameEvent]:
        """Process one line of player input and return resulting semantic events."""
        # If a Y/N confirmation prompt is active, resolve it before normal parsing.
        if self.state.pending_confirmation is not None:
            return self._handle_confirmation(raw)

        parsed = parse_command(raw)
        events: list[GameEvent] = []

        if parsed.kind == "empty":
            events.append(SystemEvent(self.content.messages["empty_input"], tone="dim"))
            events.extend(self._turn_footer())
            return events

        if parsed.kind == "choice":
            return self._handle_choice(parsed.choice_number or 0)

        if parsed.kind == "unknown":
            if parsed.suggestion:
                msg = self.content.messages["unknown_verb_with_guess"].format(
                    word=parsed.unknown_word,
                    guess=parsed.suggestion,
                )
            else:
                msg = self.content.messages["unknown_verb_no_guess"].format(
                    word=parsed.unknown_word,
                )
            events.append(SystemEvent(msg, tone="warning"))
            events.extend(self._turn_footer())
            return events

        events.extend(self._dispatch(parsed))
        if not self.state.should_quit:
            events.extend(self._turn_footer())
        return events

    def _handle_choice(self, number: int) -> list[GameEvent]:
        """Execute an active numbered inline choice by dispatching its command."""
        if not self.state.active_choices:
            return [
                SystemEvent(self.content.messages["no_active_choices"], tone="warning"),
                *self._turn_footer(),
            ]
        selected = next(
            (opt for opt in self.state.active_choices if opt.number == number),
            None,
        )
        if selected is None:
            msg = self.content.messages["invalid_choice"].format(number=number)
            return [
                SystemEvent(msg, tone="warning"),
                *self._turn_footer(),
            ]
        # Clear active choices once one is chosen, announce the equivalent command, and run it.
        self.state.active_choices.clear()
        events: list[GameEvent] = [
            SystemEvent(f"[{selected.command}]", tone="dim"),
        ]
        parsed = parse_command(selected.command)
        events.extend(self._dispatch(parsed))
        if not self.state.should_quit:
            events.extend(self._turn_footer())
        return events

    def _handle_confirmation(self, raw: str) -> list[GameEvent]:
        """Resolve an active Y/N confirmation prompt."""
        pending = self.state.pending_confirmation
        assert pending is not None
        answer = raw.strip().lower()
        events: list[GameEvent] = []

        if answer in ("n", "no"):
            self.state.pending_confirmation = None
            events.append(SystemEvent(self.content.messages["confirmation_cancelled"], tone="dim"))
            events.extend(self._turn_footer())
            return events

        if answer not in ("y", "yes"):
            events.append(SystemEvent(self.content.messages["confirmation_invalid"], tone="warning"))
            events.append(PromptEvent(symbol=">>", context="Confirm (Y/N)"))
            return events

        self.state.pending_confirmation = None
        if pending.action == "QUIT":
            self.state.should_quit = True
            events.append(SystemEvent(self.content.messages["goodbye"], tone="dim"))
            return events

        if pending.action == "SEND":
            obj = self.content.objects.get(pending.target_id)
            item_name = obj.name if obj else pending.target_id
            if pending.watch_cost > 0:
                self.state.advance_watch(pending.watch_cost)
            record = self.state.add_record(
                ledger="disclosures",
                prefix="D",
                summary=f"Dummy transmission logged for {item_name} (narrow channel).",
            )
            events.append(
                NarrationEvent(
                    f"Confirmed. The dummy shell logs transmission of the {item_name}. "
                    f"One watch passes."
                )
            )
            events.append(
                RecordTagEvent(
                    record_id=record.record_id,
                    ledger_key="disclosures",
                    summary=record.summary,
                )
            )
            events.extend(self._turn_footer())
            return events

        events.extend(self._turn_footer())
        return events

    def _dispatch(self, cmd: ParsedCommand) -> list[GameEvent]:
        """Route a canonical verb command to its handler."""
        verb = cmd.verb
        if verb == "LOOK":
            return [self._build_room_event(force_verbose=True)]
        if verb == "EXAMINE":
            return self._cmd_examine(cmd.direct, exclude=cmd.exclude)
        if verb == "READ":
            return self._cmd_read(cmd.direct, exclude=cmd.exclude)
        if verb == "INVENTORY":
            return self._cmd_inventory()
        if verb == "TAKE":
            return self._cmd_take(cmd.direct, exclude=cmd.exclude)
        if verb == "DROP":
            return self._cmd_drop(cmd.direct, exclude=cmd.exclude)
        if verb == "GO":
            return self._cmd_go(cmd.direct)
        if verb == "ASK":
            return self._cmd_ask(cmd.direct, cmd.indirect)
        if verb == "SHOW":
            return self._cmd_show(cmd.direct, cmd.indirect, exclude=cmd.exclude)
        if verb == "COMPARE":
            return self._cmd_compare(cmd.direct, cmd.indirect, exclude=cmd.exclude)
        if verb == "SEND":
            return self._cmd_send(cmd.direct)
        if verb == "WAIT":
            self.state.advance_watch(1)
            return [NarrationEvent(self.content.messages["wait_message"])]
        if verb == "REFLECT":
            return [NarrationEvent(self.content.messages["reflect_empty"])]
        if verb == "STATUS":
            return [self._build_status_overlay()]
        if verb == "CLOCK":
            return [self._build_clock_overlay()]
        if verb == "STATS":
            return [self._build_stats_overlay()]
        if verb == "RECORDS":
            return [self._build_records_overlay(ledger_filter=None)]
        if verb in ("EVIDENCE", "CONSENT", "DISCLOSURES", "PROMISES", "MEMORIES"):
            return [self._build_records_overlay(ledger_filter=verb.lower())]
        if verb == "HELP":
            return [self._build_help_overlay(cmd.direct)]
        if verb == "COMMANDS":
            return [self._build_commands_overlay()]
        if verb == "GLYPHS":
            return [self._build_glyphs_overlay()]
        if verb == "INTRO":
            return [
                OverlayEvent(
                    title=self.content.intro_title,
                    lines=tuple(self.content.intro_body.splitlines()),
                )
            ]
        if verb == "ABOUT":
            return [
                OverlayEvent(
                    title=self.content.about_title,
                    lines=tuple(self.content.about_body.splitlines()),
                )
            ]
        if verb == "BRIEF":
            self.state.brief_mode = True
            return [SystemEvent(self.content.messages["brief_enabled"], tone="dim")]
        if verb == "VERBOSE":
            self.state.brief_mode = False
            return [SystemEvent(self.content.messages["verbose_enabled"], tone="dim")]
        if verb == "DISPLAY":
            return self._cmd_display(cmd.direct)
        if verb == "WIDTH":
            return self._cmd_width(cmd.direct)
        if verb == "HANZI":
            return self._cmd_hanzi(cmd.direct)
        if verb == "SCRIPT":
            return self._cmd_script(cmd.direct)
        if verb == "QUIT":
            self.state.pending_confirmation = PendingConfirmation(
                action="QUIT",
                target_id="",
                watch_cost=0,
                irreversible=False,
            )
            return [SystemEvent(self.content.messages["quit_prompt"], tone="warning")]

        # Recognized game verb not yet implemented in the dummy shell.
        msg = self.content.messages["not_implemented_verb"].format(verb=verb)
        return [SystemEvent(msg, tone="dim")]

    # --- Helpers for finding objects, NPCs, and rooms ---

    def _current_room(self) -> RoomContent:
        return self.content.rooms[self.state.current_room]

    def _visible_object_ids(self) -> list[str]:
        room_ids = self.state.room_objects.get(self.state.current_room, [])
        return list(self.state.inventory) + list(room_ids)

    def _listed_room_object_ids(self) -> list[str]:
        """Return object IDs explicitly listed in the current room, preserving order."""
        return list(self.state.room_objects.get(self.state.current_room, []))

    def _listed_accessible_object_ids(self) -> list[str]:
        """Return explicitly listed object IDs in the room followed by carried items."""
        room_ids = self._listed_room_object_ids()
        carried_ids = [oid for oid in self.state.inventory if oid not in room_ids]
        return room_ids + carried_ids

    def _resolve_all_objects(
        self,
        pool_ids: list[str],
        exclude: str,
        empty_message: str,
    ) -> tuple[list[ObjectContent], list[GameEvent]]:
        """Resolve an 'all' selector (and optional exclusion) over an ordered object ID pool."""
        if not pool_ids:
            return [], [SystemEvent(empty_message, tone="warning")]
        filtered_ids = list(pool_ids)
        if exclude:
            excluded_obj = self._find_object(exclude, pool=filtered_ids)
            if excluded_obj is None:
                # If the excluded item is visible elsewhere (e.g. already carried), allow excluding it as a no-op;
                # otherwise report the unrecognized target rather than acting on everything after a typo.
                if self._find_object(exclude) is None:
                    msg = self.content.messages["object_not_found"].format(target=exclude)
                    return [], [SystemEvent(msg, tone="warning")]
            else:
                filtered_ids = [oid for oid in filtered_ids if oid != excluded_obj.id]
                if not filtered_ids:
                    return [], [SystemEvent(empty_message, tone="warning")]
        return [self.content.objects[oid] for oid in filtered_ids], []

    def _visible_npcs(self) -> list[NpcContent]:
        return [
            npc
            for npc in self.content.npcs.values()
            if npc.location == self.state.current_room
        ]

    def _find_object(self, query: str, pool: list[str] | None = None) -> ObjectContent | None:
        if not query:
            return None
        q = query.strip().lower()
        search_ids = pool if pool is not None else self._visible_object_ids()
        for obj_id in search_ids:
            obj = self.content.objects[obj_id]
            if q == obj.name.lower() or q in obj.aliases:
                return obj
        # Partial substring fallback for player convenience.
        for obj_id in search_ids:
            obj = self.content.objects[obj_id]
            if q in obj.name.lower() or any(q in alias for alias in obj.aliases):
                return obj
        return None

    def _find_npc(self, query: str) -> NpcContent | None:
        if not query:
            return None
        q = query.strip().lower()
        for npc in self._visible_npcs():
            if q == npc.name.lower() or q in npc.aliases or q in npc.name.lower():
                return npc
        return None

    # --- Verb implementations ---

    def _examine_object(self, obj: ObjectContent) -> list[GameEvent]:
        return [
            NarrationEvent(obj.examine),
            SystemEvent(f"Provenance: {obj.provenance} · {obj.permission}", tone="dim"),
        ]

    def _cmd_examine(self, target: str, exclude: str = "") -> list[GameEvent]:
        if not target:
            return [SystemEvent(self.content.messages["missing_object"].format(verb="EXAMINE"), tone="warning")]
        if is_all_target(target):
            objs, err = self._resolve_all_objects(
                self._listed_accessible_object_ids(),
                exclude=exclude,
                empty_message="There is nothing here to examine. No time passed.",
            )
            if err:
                return err
            events: list[GameEvent] = []
            for obj in objs:
                events.append(SystemEvent(f"[{obj.name}]", tone="dim"))
                events.extend(self._examine_object(obj))
            return events
        obj = self._find_object(target)
        if obj is not None:
            return self._examine_object(obj)
        npc = self._find_npc(target)
        if npc is not None:
            return [NarrationEvent(npc.examine)]
        return [SystemEvent(self.content.messages["object_not_found"].format(target=target), tone="warning")]

    def _read_object(self, obj: ObjectContent) -> DocumentEvent:
        return DocumentEvent(
            title=obj.name.upper(),
            doc_class=obj.doc_class,
            seal=obj.seal,
            provenance=obj.provenance,
            permission=obj.permission,
            language=obj.language,
            body=obj.body,
            gloss=obj.gloss,
            footer_verbs=obj.footer_verbs,
        )

    def _cmd_read(self, target: str, exclude: str = "") -> list[GameEvent]:
        if not target:
            return [SystemEvent(self.content.messages["missing_object"].format(verb="READ"), tone="warning")]
        if is_all_target(target):
            objs, err = self._resolve_all_objects(
                self._listed_accessible_object_ids(),
                exclude=exclude,
                empty_message="There is nothing here to read. No time passed.",
            )
            if err:
                return err
            return [self._read_object(obj) for obj in objs]
        obj = self._find_object(target)
        if obj is None:
            return [SystemEvent(self.content.messages["object_not_found"].format(target=target), tone="warning")]
        return [self._read_object(obj)]

    def _cmd_inventory(self) -> list[GameEvent]:
        if not self.state.inventory:
            return [NarrationEvent(self.content.messages["nothing_carried"])]
        lines = ["Carried items:"]
        for obj_id in self.state.inventory:
            obj = self.content.objects[obj_id]
            lines.append(f"  - {obj.name} ({obj.provenance})")
        return [NarrationEvent("\n".join(lines))]

    def _take_object(self, obj: ObjectContent) -> list[GameEvent]:
        if not obj.portable:
            return [SystemEvent(self.content.messages["cannot_take"].format(name=obj.name), tone="warning")]
        room_ids = self.state.room_objects.get(self.state.current_room, [])
        room_ids.remove(obj.id)
        self.state.inventory.append(obj.id)
        return [SystemEvent(self.content.messages["taken"].format(name=obj.name), tone="normal")]

    def _cmd_take(self, target: str, exclude: str = "") -> list[GameEvent]:
        if not target:
            return [SystemEvent(self.content.messages["missing_object"].format(verb="TAKE"), tone="warning")]
        if is_all_target(target):
            objs, err = self._resolve_all_objects(
                self._listed_room_object_ids(),
                exclude=exclude,
                empty_message="There is nothing here to take. No time passed.",
            )
            if err:
                return err
            events: list[GameEvent] = []
            for obj in objs:
                events.extend(self._take_object(obj))
            return events
        inv_obj = self._find_object(target, pool=self.state.inventory)
        if inv_obj is not None:
            return [SystemEvent(self.content.messages["already_carrying"].format(name=inv_obj.name), tone="dim")]
        room_ids = self.state.room_objects.get(self.state.current_room, [])
        obj = self._find_object(target, pool=room_ids)
        if obj is None:
            return [SystemEvent(self.content.messages["object_not_found"].format(target=target), tone="warning")]
        return self._take_object(obj)

    def _drop_object(self, obj: ObjectContent) -> list[GameEvent]:
        self.state.inventory.remove(obj.id)
        self.state.room_objects.setdefault(self.state.current_room, []).append(obj.id)
        return [SystemEvent(self.content.messages["dropped"].format(name=obj.name), tone="normal")]

    def _cmd_drop(self, target: str, exclude: str = "") -> list[GameEvent]:
        if not target:
            return [SystemEvent(self.content.messages["missing_object"].format(verb="DROP"), tone="warning")]
        if is_all_target(target):
            objs, err = self._resolve_all_objects(
                list(self.state.inventory),
                exclude=exclude,
                empty_message=self.content.messages["nothing_carried"],
            )
            if err:
                return err
            events: list[GameEvent] = []
            for obj in objs:
                events.extend(self._drop_object(obj))
            return events
        obj = self._find_object(target, pool=self.state.inventory)
        if obj is None:
            return [SystemEvent(self.content.messages["not_carrying"].format(name=target), tone="warning")]
        return self._drop_object(obj)

    def _cmd_go(self, destination: str) -> list[GameEvent]:
        if not destination:
            return [SystemEvent(self.content.messages["missing_object"].format(verb="GO to"), tone="warning")]
        room = self._current_room()
        dest_query = destination.strip().lower()
        target_room_id: str | None = None
        for dest_id, aliases in room.exits.items():
            if dest_query == dest_id or dest_query in aliases:
                target_room_id = dest_id
                break
        if target_room_id is None:
            available = ", ".join(
                self.content.rooms[dest_id].name for dest_id in room.exits
            )
            return [
                SystemEvent(
                    f'No route to "{destination}" from here. Available: {available or "none"}. No time passed.',
                    tone="warning",
                )
            ]
        self.state.current_room = target_room_id
        self.state.active_choices.clear()
        already_visited = target_room_id in self.state.visited_rooms
        self.state.visited_rooms.add(target_room_id)
        return [self._build_room_event(force_verbose=not already_visited)]

    def _cmd_ask(self, npc_query: str, topic_query: str) -> list[GameEvent]:
        if not npc_query:
            return [SystemEvent(self.content.messages["missing_object"].format(verb="ASK"), tone="warning")]
        npc = self._find_npc(npc_query)
        if npc is None:
            return [SystemEvent(self.content.messages["npc_not_found"].format(target=npc_query), tone="warning")]
        topic = topic_query.strip().lower()
        events: list[GameEvent] = []
        if topic and topic in npc.topics:
            events.append(DialogueEvent(speaker=npc.name, text=npc.topics[topic]))
            if topic in npc.choice_triggers:
                self.state.active_choices = [
                    ChoiceOption(number=idx + 1, label=choice.label, command=choice.command)
                    for idx, choice in enumerate(npc.choice_triggers[topic])
                ]
        else:
            events.append(DialogueEvent(speaker=npc.name, text=npc.default_reply))
        return events

    def _show_object_to_npc(
        self,
        obj: ObjectContent,
        npc: NpcContent,
        announce_default_audience: bool,
    ) -> list[GameEvent]:
        events: list[GameEvent] = []
        if announce_default_audience:
            default_cmd = f"SHOW {obj.name.upper()} TO {npc.name.upper()}"
            note = self.content.messages["default_audience_note"].format(command=default_cmd)
            events.append(SystemEvent(f"[{note}]", tone="dim"))
        reply = npc.show_default.format(item=obj.name)
        events.append(DialogueEvent(speaker=npc.name, text=reply))
        record = self.state.add_record(
            ledger="memories",
            prefix="M",
            summary=f"{npc.name} saw {obj.name} · Watch {self.state.watch_number()}",
        )
        events.append(
            RecordTagEvent(
                record_id=record.record_id,
                ledger_key="memories",
                summary=record.summary,
            )
        )
        return events

    def _resolve_show_audience(self, npc_query: str) -> tuple[NpcContent | None, list[GameEvent]]:
        if npc_query:
            npc = self._find_npc(npc_query)
            if npc is None:
                return None, [SystemEvent(self.content.messages["npc_not_found"].format(target=npc_query), tone="warning")]
            return npc, []
        # Context-sensitive default audience (§1, §29), announced in dim text.
        visible = self._visible_npcs()
        if not visible:
            return None, [SystemEvent("There is no one here to show that to. No time passed.", tone="warning")]
        return visible[0], []

    def _cmd_show(self, obj_query: str, npc_query: str, exclude: str = "") -> list[GameEvent]:
        if not obj_query:
            return [SystemEvent(self.content.messages["missing_object"].format(verb="SHOW"), tone="warning")]
        if is_all_target(obj_query):
            objs, err = self._resolve_all_objects(
                self._listed_accessible_object_ids(),
                exclude=exclude,
                empty_message="There is nothing here to show. No time passed.",
            )
            if err:
                return err
            npc, npc_err = self._resolve_show_audience(npc_query)
            if npc_err or npc is None:
                return npc_err
            events: list[GameEvent] = []
            for obj in objs:
                events.extend(
                    self._show_object_to_npc(
                        obj,
                        npc,
                        announce_default_audience=not npc_query,
                    )
                )
            return events
        obj = self._find_object(obj_query)
        if obj is None:
            return [SystemEvent(self.content.messages["object_not_found"].format(target=obj_query), tone="warning")]
        npc, npc_err = self._resolve_show_audience(npc_query)
        if npc_err or npc is None:
            return npc_err
        return self._show_object_to_npc(
            obj,
            npc,
            announce_default_audience=not npc_query,
        )

    def _build_compare_panel(self, first: ObjectContent, second: ObjectContent) -> PanelEvent:
        lines = [
            f"- {first.name} [{first.doc_class} / {first.provenance}]",
            f"+ {second.name} [{second.doc_class} / {second.provenance}]",
            "",
            "Dummy comparison output: both documents are loaded from content/objects.toml.",
        ]
        return PanelEvent(
            heading=f"COMPARE: {first.name.upper()} vs {second.name.upper()}",
            glyph_key="evidence",
            lines=tuple(lines),
        )

    def _cmd_compare(self, first_query: str, second_query: str, exclude: str = "") -> list[GameEvent]:
        if not first_query or not second_query:
            return [SystemEvent("Usage: COMPARE <first document> WITH <second document>.", tone="warning")]
        first_is_all = is_all_target(first_query)
        second_is_all = is_all_target(second_query)
        if first_is_all or second_is_all:
            accessible_ids = self._listed_accessible_object_ids()
            objs, err = self._resolve_all_objects(
                accessible_ids,
                exclude=exclude,
                empty_message="There are no documents here to compare. No time passed.",
            )
            if err:
                return err
            if first_is_all and second_is_all:
                if len(objs) < 2:
                    return [SystemEvent("You need at least two documents to compare. No time passed.", tone="warning")]
                return [
                    self._build_compare_panel(objs[i], objs[j])
                    for i in range(len(objs))
                    for j in range(i + 1, len(objs))
                ]
            if first_is_all:
                second = self._find_object(second_query)
                if second is None:
                    return [SystemEvent(self.content.messages["object_not_found"].format(target=second_query), tone="warning")]
                others = [obj for obj in objs if obj.id != second.id]
                if not others:
                    return [SystemEvent(f"There are no other documents here to compare with {second.name}. No time passed.", tone="warning")]
                return [self._build_compare_panel(obj, second) for obj in others]
            first = self._find_object(first_query)
            if first is None:
                return [SystemEvent(self.content.messages["object_not_found"].format(target=first_query), tone="warning")]
            others = [obj for obj in objs if obj.id != first.id]
            if not others:
                return [SystemEvent(f"There are no other documents here to compare with {first.name}. No time passed.", tone="warning")]
            return [self._build_compare_panel(first, obj) for obj in others]

        first = self._find_object(first_query)
        second = self._find_object(second_query)
        if first is None or second is None:
            missing = first_query if first is None else second_query
            return [SystemEvent(self.content.messages["object_not_found"].format(target=missing), tone="warning")]
        return [self._build_compare_panel(first, second)]

    def _cmd_send(self, target_query: str) -> list[GameEvent]:
        if target_query and is_all_target(target_query):
            return [
                SystemEvent(
                    "SEND requires a single specific document so each transmission can be confirmed. No time passed.",
                    tone="warning",
                )
            ]
        query = target_query or self.state.active_draft_id
        obj = self._find_object(query)
        if obj is None:
            return [SystemEvent(self.content.messages["object_not_found"].format(target=query), tone="warning")]
        self.state.pending_confirmation = PendingConfirmation(
            action="SEND",
            target_id=obj.id,
            watch_cost=1,
            irreversible=True,
        )
        return [
            PanelEvent(
                heading="CONFIRM TRANSMISSION",
                glyph_key="stop",
                lines=(
                    f"Document: {obj.name}",
                    "Channel:  Narrow observatory channel (dummy)",
                    "Identity: 位 (by rank)",
                    "Cost:     1 watch (4 hours)",
                    "Reversible: NO",
                ),
                warning="Confirm transmission? (Y/N)",
                irreversible=True,
            )
        ]

    def _cmd_display(self, mode_query: str) -> list[GameEvent]:
        mode = mode_query.strip().lower()
        if mode not in ("stream", "ascii", "plain"):
            return [SystemEvent("Usage: DISPLAY STREAM | ASCII | PLAIN.", tone="warning")]
        self.state.prefs.mode = mode
        if mode == "plain":
            self.state.prefs.hanzi = "off"
        return [SystemEvent(self.content.messages["display_changed"].format(mode=mode.upper()), tone="dim")]

    def _cmd_width(self, width_query: str) -> list[GameEvent]:
        if not width_query.isdigit():
            return [SystemEvent(self.content.messages["width_invalid"], tone="warning")]
        width = int(width_query)
        if width < 40 or width > 100:
            return [SystemEvent(self.content.messages["width_invalid"], tone="warning")]
        self.state.prefs.width = width
        return [SystemEvent(self.content.messages["width_changed"].format(width=width), tone="dim")]

    def _cmd_hanzi(self, mode_query: str) -> list[GameEvent]:
        mode = mode_query.strip().lower()
        if mode not in ("gloss", "bare", "off"):
            return [SystemEvent("Usage: HANZI GLOSS | BARE | OFF.", tone="warning")]
        self.state.prefs.hanzi = mode
        return [SystemEvent(self.content.messages["hanzi_changed"].format(mode=mode.upper()), tone="dim")]

    def _cmd_script(self, target_query: str) -> list[GameEvent]:
        cleaned = target_query.strip()
        tokens = cleaned.split() if cleaned else []
        first = tokens[0].lower() if tokens else ""

        if first in ("off", "stop", "close", "end"):
            if not self.state.is_scripting:
                msg = self.content.messages.get(
                    "script_already_off",
                    "Transcript logging is not currently active.",
                )
                return [SystemEvent(msg, tone="dim")]
            curr_path = self.state.script_path
            self.state.is_scripting = False
            self.state.script_path = ""
            msg = self.content.messages.get(
                "script_stopped",
                "Transcript logging stopped. Saved to {path}.",
            ).format(path=curr_path)
            return [
                TranscriptControlEvent(action="stop", filepath=curr_path),
                SystemEvent(msg, tone="dim"),
            ]

        # Starting / turning transcript on
        filename_arg = ""
        if first in ("on", "start"):
            filename_arg = " ".join(tokens[1:]).strip()
        else:
            filename_arg = cleaned

        if self.state.is_scripting:
            msg = self.content.messages.get(
                "script_already_on",
                "Transcript logging is already active (saving to {path}). Use SCRIPT OFF first to stop.",
            ).format(path=self.state.script_path)
            return [SystemEvent(msg, tone="warning")]

        if filename_arg:
            dest_path = filename_arg
            # If overridden filename has no extension, ensure default .log extension
            if not Path(dest_path).suffix:
                dest_path = f"{dest_path}.log"
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest_path = f"zhengming_{stamp}.log"

        self.state.is_scripting = True
        self.state.script_path = dest_path
        msg = self.content.messages.get(
            "script_started",
            "Transcript logging started. Output will be saved to {path}.",
        ).format(path=dest_path)
        return [
            TranscriptControlEvent(action="start", filepath=dest_path),
            SystemEvent(msg, tone="dim"),
        ]

    # --- Event builders ---

    def _build_title_overlay(self) -> OverlayEvent:
        meta = self.content.meta
        lines = (
            meta.get("subtitle", ""),
            "",
            "  +-------+",
            f"  | {meta.get('title_seal_top', '之 不')} |",
            f"  | {meta.get('title_seal_bottom', '约 渝')} |",
            "  +-------+",
            "",
            meta.get("glyph_check_note", ""),
        )
        return OverlayEvent(
            title=meta.get("title", "ZHENGMING"),
            lines=lines,
            footer="INTRO · ABOUT · COMMANDS · GLYPHS · HELP",
        )

    def _build_room_event(self, force_verbose: bool = False) -> RoomEvent:
        room = self._current_room()
        use_brief = self.state.brief_mode and not force_verbose
        desc = room.brief if use_brief else room.description
        room_obj_ids = self.state.room_objects.get(room.id, [])
        visible_items = tuple(self.content.objects[oid].name for oid in room_obj_ids)
        visible_npcs = tuple(npc.name for npc in self._visible_npcs())
        return RoomEvent(
            name=room.name,
            local_sign=room.local_sign,
            local_sign_gloss=room.local_sign_gloss,
            description=desc,
            visible_items=visible_items,
            visible_npcs=visible_npcs,
        )

    def _build_band_event(self) -> BandEvent:
        room = self._current_room()
        watch_num = self.state.watch_number()
        watch_name = self.content.watch_names[(watch_num - 1) % len(self.content.watch_names)]
        watch_label = f"{watch_name} ({watch_num}/{self.state.total_watches})"
        flag = ""
        if self.state.active_draft_id in self._visible_object_ids():
            flag = "Draft: observatory invitation"
        return BandEvent(
            location=room.name,
            local_sign=room.local_sign,
            local_time=room.local_time,
            watch_label=watch_label,
            mission_hour=self.state.mission_hour,
            composure=self.state.composure.value,
            centeredness=self.state.centeredness.value,
            standing=self.state.standing.value,
            flag=flag,
        )

    def _turn_footer(self, hint: str = "") -> list[GameEvent]:
        """Emit the status band, optional advisory choices/hint, and prompt."""
        events: list[GameEvent] = [self._build_band_event()]
        if self.state.active_choices or hint:
            events.append(
                AdvisoryEvent(
                    choices=tuple(self.state.active_choices),
                    hint=hint,
                )
            )
        if self.state.pending_confirmation is not None:
            events.append(PromptEvent(symbol=">>", context="Confirm (Y/N)"))
        else:
            events.append(PromptEvent(symbol=">"))
        return events

    def _build_status_overlay(self) -> OverlayEvent:
        room = self._current_room()
        watch_num = self.state.watch_number()
        watch_name = self.content.watch_names[(watch_num - 1) % len(self.content.watch_names)]
        lines = (
            f"Location:      {room.name}",
            f"Watch:         {watch_name} (Watch {watch_num} of {self.state.total_watches})",
            f"Mission time:  Hour {self.state.mission_hour}",
            "",
            f"Composure:     {self.state.composure.value}/4 — {self.state.composure.last_reason}",
            f"Centeredness:  {self.state.centeredness.value}/4 — {self.state.centeredness.last_reason}",
            f"Standing:      {self.state.standing.value}/4 — {self.state.standing.last_reason}",
            "",
            f"Records logged: {len(self.state.records)} (type RECORDS for ledger summary)",
            f"Display:        {self.state.prefs.mode.upper()} · {self.state.prefs.width} cols · HANZI {self.state.prefs.hanzi.upper()}",
        )
        return OverlayEvent(title="STATUS", lines=lines)

    def _build_clock_overlay(self) -> OverlayEvent:
        watch_num = self.state.watch_number()
        cells: list[str] = []
        for idx in range(1, self.state.total_watches + 1):
            if idx < watch_num:
                marker = "[x]"
            elif idx == watch_num:
                marker = "[^]"
            elif idx == self.state.total_watches:
                marker = "[R]"  # Auto-reserved return watch (§3, §27)
            else:
                marker = "[ ]"
            cells.append(f"W{idx}{marker}")
        strip = "  ".join(cells)
        lines = (
            f"Watch strip:  {strip}",
            "Legend: [x] elapsed   [^] current   [ ] open   [R] reserved return",
            "",
            f"Mission elapsed: {self.state.mission_hour} hours",
            "Parser exploration and overlays never move the [^] caret.",
        )
        return OverlayEvent(title="CLOCK — WATCH STRIP", lines=lines)

    def _build_stats_overlay(self) -> OverlayEvent:
        lines = (
            f"Composure (静):     {self.state.composure.value}/4 — {self.state.composure.last_reason}",
            f"Centeredness (定):  {self.state.centeredness.value}/4 — {self.state.centeredness.last_reason}",
            f"Standing (位):      {self.state.standing.value}/4 — {self.state.standing.last_reason}",
        )
        return OverlayEvent(title="STATS", lines=lines)

    def _build_records_overlay(self, ledger_filter: str | None) -> OverlayEvent:
        if ledger_filter is None:
            ledgers = ("evidence", "consent", "disclosures", "promises", "memories")
            lines = [
                f"{name.title():13} {sum(1 for r in self.state.records if r.ledger == name)} entries"
                for name in ledgers
            ]
            lines.append("")
            lines.append("Type EVIDENCE, CONSENT, DISCLOSURES, PROMISES, or MEMORIES to inspect a ledger.")
            return OverlayEvent(title="RECORDS — PERSISTENT LEDGERS", lines=tuple(lines))

        matching = [r for r in self.state.records if r.ledger == ledger_filter]
        if not matching:
            lines = [f"No entries recorded in the {ledger_filter} ledger yet."]
        else:
            lines = [
                f"[{r.record_id}] (W{r.watch_index} / H{r.mission_hour}) {r.summary}"
                for r in matching
            ]
        return OverlayEvent(title=f"{ledger_filter.upper()} LEDGER", lines=tuple(lines))

    def _build_help_overlay(self, topic: str) -> OverlayEvent:
        key = topic.strip().lower()
        if key and key in self.content.help_topics:
            return OverlayEvent(
                title=f"HELP — {key.upper()}",
                lines=tuple(self.content.help_topics[key].splitlines()),
            )
        return OverlayEvent(
            title="HELP",
            lines=tuple(self.content.help_default.splitlines()),
        )

    def _build_commands_overlay(self) -> OverlayEvent:
        lines: list[str] = []
        for group in self.content.command_groups:
            lines.append(f"{group.name.upper()}:")
            lines.append(f"  {group.verbs}")
        return OverlayEvent(title=self.content.commands_title, lines=tuple(lines))

    def _build_glyphs_overlay(self) -> OverlayEvent:
        lines: list[str] = ["Group     Glyph  Pinyin   Plain        Function"]
        lines.append("-" * 64)
        for entry in GLYPH_REGISTRY:
            lines.append(
                f"{entry.group:<9} {entry.glyph}     {entry.pinyin:<8} {entry.plain:<12} {entry.function}"
            )
        return OverlayEvent(title="GLYPHS — CLOSED 16-CHARACTER REGISTRY", lines=tuple(lines))
