"""Two-word and preposition CLI parser with synonym and nearest-verb support.

Follows interface.md §1 and §29:
- Normalizes input to NFC UTF-8 and tolerates full-width punctuation.
- Accepts numbered choices alongside verb-driven commands.
- Recognizes the full planned verb library and common IF synonyms.
- Reports the nearest known verb on failure without consuming game time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import difflib
import unicodedata

from zhengming.nlp import (
    NLP_MODE_AUGMENT,
    NLP_MODE_OFF,
    PRIMARY_NLP_MODES,
    NlpParseResult,
    contains_registered_radical,
    evaluate_nlp,
)


# Signature for pluggable deterministic NLP evaluator hooks:
#   (raw_input, normalized_input, active_nlp_mode) -> NlpParseResult
NlpParserHook = Callable[[str, str, str], NlpParseResult]


# Map every accepted verb or synonym to its canonical uppercase verb.
VERB_SYNONYMS: dict[str, str] = {
    # Observation
    "look": "LOOK",
    "l": "LOOK",
    "examine": "EXAMINE",
    "x": "EXAMINE",
    "inspect": "EXAMINE",
    "read": "READ",
    "inventory": "INVENTORY",
    "inv": "INVENTORY",
    "i": "INVENTORY",
    # Objects
    "take": "TAKE",
    "get": "TAKE",
    "pick": "TAKE",
    "drop": "DROP",
    "open": "OPEN",
    "close": "CLOSE",
    # Information
    "ask": "ASK",
    "tell": "TELL",
    "show": "SHOW",
    "compare": "COMPARE",
    "reflect": "REFLECT",
    # Production
    "draft": "DRAFT",
    "revise": "REVISE",
    "give": "GIVE",
    "send": "SEND",
    "book": "BOOK",
    "choose": "CHOOSE",
    "plan": "PLAN",
    # Speech
    "say": "SAY",
    "speak": "SPEAK",
    "listen": "LISTEN",
    "defer": "DEFER",
    "answer": "ANSWER",
    "question": "QUESTION",
    # Navigation & time
    "go": "GO",
    "visit": "GO",
    "move": "GO",
    "wait": "WAIT",
    "z": "WAIT",
    # Help & meta
    "help": "HELP",
    "?": "HELP",
    "commands": "COMMANDS",
    "verbs": "COMMANDS",
    "verb": "COMMANDS",
    "words": "COMMANDS",
    "syntax": "HELP",
    "glyphs": "GLYPHS",
    "intro": "INTRO",
    "about": "ABOUT",
    "brief": "BRIEF",
    "verbose": "VERBOSE",
    "recap": "RECAP",
    "display": "DISPLAY",
    "plain": "PLAIN",
    "width": "WIDTH",
    "hanzi": "HANZI",
    "cjk": "HANZI",
    "quit": "QUIT",
    "exit": "QUIT",
    "q": "QUIT",
    "script": "SCRIPT",
    "transcript": "SCRIPT",
    "log": "SCRIPT",
    # Queries & records
    "status": "STATUS",
    "score": "STATUS",
    "time": "CLOCK",
    "clock": "CLOCK",
    "calendar": "CALENDAR",
    "stats": "STATS",
    "composure": "STATS",
    "centeredness": "STATS",
    "standing": "STATS",
    "records": "RECORDS",
    "evidence": "EVIDENCE",
    "consent": "CONSENT",
    "disclosures": "DISCLOSURES",
    "promises": "PROMISES",
    "memories": "MEMORIES",
}

# Prepositions used to split indirect objects (e.g., ASK <npc> ABOUT <topic>).
PREPOSITIONS: frozenset[str] = frozenset({"about", "to", "with", "for", "at", "on", "in", "from"})

# Articles stripped from noun phrases to improve matching.
STOP_ARTICLES: frozenset[str] = frozenset({"the", "a", "an", "my"})

# Universal object phrases normalized to the canonical "all" selector.
ALL_PHRASES: frozenset[str] = frozenset(
    {
        "all",
        "everything",
        "all items",
        "all of items",
        "all objects",
        "all of objects",
        "all things",
        "all of things",
        "all of them",
        "them all",
    }
)

# Words introducing an excluded object after an "all" target (e.g., TAKE ALL EXCEPT DRAFT).
EXCLUSION_WORDS: frozenset[str] = frozenset({"except", "but"})

# Full-width punctuation normalized to ASCII spaces or equivalents (§30).
FULLWIDTH_TRANSLATION = str.maketrans(
    {
        "，": " ",
        "。": " ",
        "！": " ",
        "？": "?",
        "：": " ",
        "；": " ",
        "　": " ",
        ",": " ",
        ".": " ",
        "!": " ",
        ";": " ",
        ":": " ",
    }
)


def is_all_target(phrase: str) -> bool:
    """Return True if a cleaned noun phrase targets all explicitly listed items."""
    return phrase.strip().lower() in ALL_PHRASES


@dataclass(frozen=True)
class ParsedCommand:
    """Normalized result of parsing one player input line."""

    raw: str
    kind: str  # "empty", "choice", "command", "nlp", or "unknown"
    verb: str = ""
    direct: str = ""
    preposition: str = ""
    indirect: str = ""
    choice_number: int | None = None
    unknown_word: str = ""
    suggestion: str = ""
    exclude: str = ""
    # Optional payload populated whenever the extended deterministic NLP hook
    # runs (either resolving the input or attaching token/radical diagnostics).
    nlp: NlpParseResult | None = None

    @property
    def is_all(self) -> bool:
        """Return True when the direct object targets all explicitly listed items."""
        return is_all_target(self.direct)

    @property
    def is_indirect_all(self) -> bool:
        """Return True when the indirect object targets all explicitly listed items."""
        return is_all_target(self.indirect)


def normalize_input(raw: str) -> str:
    """Normalize input to NFC UTF-8 and clean full-width punctuation."""
    normalized = unicodedata.normalize("NFC", raw)
    cleaned = normalized.translate(FULLWIDTH_TRANSLATION)
    return " ".join(cleaned.strip().split())


def _clean_phrase(tokens: list[str]) -> str:
    """Drop leading articles from a noun phrase and join with single spaces."""
    filtered = [tok for tok in tokens if tok.lower() not in STOP_ARTICLES]
    if not filtered:
        return " ".join(tokens).lower()
    return " ".join(filtered).lower()


def _normalize_target_phrase(tokens: list[str]) -> str:
    """Clean a noun phrase and collapse universal selectors to 'all'."""
    cleaned = _clean_phrase(tokens)
    if cleaned in ALL_PHRASES:
        return "all"
    return cleaned


def _parse_direct_phrase(tokens: list[str]) -> tuple[str, str]:
    """Parse direct-object tokens into (target, excluded_target)."""
    for idx, tok in enumerate(tokens):
        if idx > 0 and tok.lower() in EXCLUSION_WORDS:
            head = _normalize_target_phrase(tokens[:idx])
            tail_tokens = tokens[idx + 1 :]
            if head == "all" and tail_tokens:
                if tail_tokens[0].lower() == "for" and len(tail_tokens) > 1:
                    tail_tokens = tail_tokens[1:]
                excluded = _clean_phrase(tail_tokens)
                if excluded:
                    return "all", excluded
    return _normalize_target_phrase(tokens), ""


def suggest_nearest_verb(word: str) -> str:
    """Return the closest canonical verb for an unrecognized first word."""
    lowered = word.lower()
    # Check explicit domain-semantic hints before edit-distance fallback.
    domain_guesses = {
        "transmit": "SEND",
        "broadcast": "SEND",
        "reply": "ANSWER",
        "talk": "ASK",
        "chat": "ASK",
        "check": "EXAMINE",
        "grab": "TAKE",
        "leave": "GO",
        "travel": "GO",
        "walk": "GO",
    }
    if lowered in domain_guesses:
        return domain_guesses[lowered]
    candidates = sorted(set(VERB_SYNONYMS.keys()))
    matches = difflib.get_close_matches(lowered, candidates, n=1, cutoff=0.6)
    if matches:
        return VERB_SYNONYMS[matches[0]]
    return ""


def _default_nlp_hook(raw: str, cleaned: str, mode: str) -> NlpParseResult:
    """Invoke the built-in deterministic token/radical NLP evaluator."""
    return evaluate_nlp(raw, normalized=cleaned, mode=mode)


def should_invoke_nlp(
    cleaned: str,
    *,
    nlp_mode: str = NLP_MODE_OFF,
    has_custom_hook: bool = False,
) -> bool:
    """Decide whether `parse_command` should consult the extended NLP parser.

    Triggers when:
    1. An explicit `nlp_mode` is active (`"conversation"`, `"thought"`,
       `"document"`, or `"augment"`), e.g. set by `GameEngine` during an NPC
       exchange, an internal reflection sequence, or a document puzzle.
    2. A caller explicitly injected a custom `nlp_hook`.
    3. The player typed an unrecognized command containing at least one
       registered Chinese radical glyph (e.g. `辶`, `目`, `手`/`扌`, `言`/`讠`).

    FUTURE EXTENSION POINTS:
    - Also trigger when input contains composite Hanzi registered in
      `zhengming.nlp.COMPOSITE_RADICAL_MAP` during active investigations.
    - Allow specific rooms, active documents, or low-Composure thought states in
      `GameState` to pass contextual modes automatically from `GameEngine`.
    """
    if nlp_mode != NLP_MODE_OFF or has_custom_hook:
        return True
    return contains_registered_radical(cleaned)


def _command_from_nlp_result(raw: str, result: NlpParseResult) -> ParsedCommand:
    """Convert an actionable (`handled=True`) `NlpParseResult` into a `ParsedCommand`.

    Supports two future integration styles:
    - Drop-in IF parser augmentation: when the NLP layer populates
      `result.resolved_verb`, emit a normal `kind="command"` so existing verb
      handlers in `GameEngine._dispatch` can execute without special casing.
    - Dedicated sub-system routing: when `result.resolved_verb` is empty, emit
      `kind="nlp"` so future NPC conversation, thought-pattern, or Unicode
      document puzzle sub-systems can consume `result.top_intent`,
      `result.scores`, and `result.matched_radicals` directly.
    """
    if result.resolved_verb:
        return ParsedCommand(
            raw=raw,
            kind="command",
            verb=result.resolved_verb,
            direct=result.resolved_direct,
            preposition=result.resolved_preposition,
            indirect=result.resolved_indirect,
            nlp=result,
        )
    return ParsedCommand(
        raw=raw,
        kind="nlp",
        nlp=result,
    )


def parse_command(
    raw: str,
    *,
    nlp_mode: str = NLP_MODE_OFF,
    nlp_hook: NlpParserHook | None = None,
) -> ParsedCommand:
    """Parse raw player text into a structured ParsedCommand.

    By default (`nlp_mode=""`), behaves identically to the traditional two-word
    and preposition IF parser, consulting `zhengming.nlp` only on fallback if an
    unrecognized line contains registered Chinese radicals.

    FUTURE INTEGRATION IN `GameEngine.handle_input`:
    - Pass `nlp_mode="conversation"` when an NPC dialogue state is open for
      freeform / radical-assisted replies.
    - Pass `nlp_mode="thought"` during internal thought-pattern sequences so
      associative phrasing and radicals (`心`/`忄`, `比`, `立`, etc.) can augment
      or stand in for strict verb-first syntax.
    - Pass `nlp_mode="document"` when a Unicode document or seal puzzle invokes
      its specialized parser sub-system.
    """
    cleaned = normalize_input(raw)
    if not cleaned:
        return ParsedCommand(raw=raw, kind="empty")

    # Pure integer selects an active numbered wording choice.
    # FUTURE: If a document-radical puzzle ever accepts bare numerals as token
    # weights rather than menu indices, gate this check on `nlp_mode`.
    if cleaned.isdigit():
        return ParsedCommand(raw=raw, kind="choice", choice_number=int(cleaned))

    active_hook: NlpParserHook = nlp_hook if nlp_hook is not None else _default_nlp_hook
    pending_nlp: NlpParseResult | None = None

    # HOOK POINT 1 (Primary NLP Modes: conversation / thought / document):
    # Evaluate the full utterance deterministically before splitting on a leading
    # IF verb, because freeform sentences may begin with non-verbs (or with an
    # English word like "open" or "stand" used conversationally rather than as
    # an object-manipulation command). If `handled` is False (as it is while
    # sub-systems remain unimplemented), fall through so standard IF/meta verbs
    # like LOOK, HELP, STATUS, and QUIT still work seamlessly.
    if nlp_mode in PRIMARY_NLP_MODES:
        # FUTURE: Allow fast-path bypass for meta/system verbs (QUIT, SCRIPT,
        # HELP, DISPLAY) if a future thought or conversation weight table ever
        # assigns weights that could shadow system commands.
        pending_nlp = active_hook(raw, cleaned, nlp_mode)
        if pending_nlp.handled:
            return _command_from_nlp_result(raw, pending_nlp)

    tokens = cleaned.split(" ")
    first_lower = tokens[0].lower()

    # Shorthand "PLAIN" maps cleanly to DISPLAY PLAIN.
    if first_lower == "plain" and len(tokens) == 1:
        return ParsedCommand(
            raw=raw,
            kind="command",
            verb="DISPLAY",
            direct="plain",
            nlp=pending_nlp,
        )

    canonical = VERB_SYNONYMS.get(first_lower)
    if not canonical:
        # HOOK POINT 2 (Fallback / Augmentation on Unrecognized Leading Verb):
        # When traditional IF verb lookup fails, invoke the deterministic NLP
        # hook if requested (`nlp_mode="augment"`, custom `nlp_hook`, or input
        # containing registered Chinese radicals).
        if pending_nlp is None and should_invoke_nlp(
            cleaned,
            nlp_mode=nlp_mode,
            has_custom_hook=nlp_hook is not None,
        ):
            effective_mode = nlp_mode or NLP_MODE_AUGMENT
            pending_nlp = active_hook(raw, cleaned, effective_mode)
            if pending_nlp.handled:
                return _command_from_nlp_result(raw, pending_nlp)

        return ParsedCommand(
            raw=raw,
            kind="unknown",
            unknown_word=tokens[0].upper(),
            suggestion=suggest_nearest_verb(first_lower),
            nlp=pending_nlp,
        )

    # File-path-bearing meta commands (SCRIPT/TRANSCRIPT/LOG) preserve literal raw filename
    # without stripping periods or changing case.
    if canonical == "SCRIPT":
        raw_stripped = raw.strip()
        first_token = raw_stripped.split(None, 1)[0]
        arg = raw_stripped[len(first_token):].strip()
        return ParsedCommand(
            raw=raw,
            kind="command",
            verb="SCRIPT",
            direct=arg,
            nlp=pending_nlp,
        )

    rest = tokens[1:]
    # Strip optional "up" in "pick up <obj>" or "at" in "look at <obj>".
    if canonical == "TAKE" and rest and rest[0].lower() == "up":
        rest = rest[1:]
    elif canonical == "LOOK" and rest and rest[0].lower() == "at":
        canonical = "EXAMINE"
        rest = rest[1:]

    if not rest:
        return ParsedCommand(raw=raw, kind="command", verb=canonical, nlp=pending_nlp)

    # Split direct and indirect phrases around the first recognized preposition.
    prep_index = None
    for idx, tok in enumerate(rest):
        lower_tok = tok.lower()
        if lower_tok in PREPOSITIONS and idx > 0:
            # Keep "except for <item>" together as an exclusion rather than splitting on "for".
            if lower_tok == "for" and rest[idx - 1].lower() == "except":
                continue
            prep_index = idx
            break

    if prep_index is not None:
        direct_phrase, exclude_phrase = _parse_direct_phrase(rest[:prep_index])
        prep_word = rest[prep_index].lower()
        indirect_phrase = _clean_phrase(rest[prep_index + 1 :])
        return ParsedCommand(
            raw=raw,
            kind="command",
            verb=canonical,
            direct=direct_phrase,
            preposition=prep_word,
            indirect=indirect_phrase,
            exclude=exclude_phrase,
            nlp=pending_nlp,
        )

    direct_phrase, exclude_phrase = _parse_direct_phrase(rest)
    return ParsedCommand(
        raw=raw,
        kind="command",
        verb=canonical,
        direct=direct_phrase,
        exclude=exclude_phrase,
        nlp=pending_nlp,
    )
