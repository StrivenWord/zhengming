"""Two-word and preposition CLI parser with synonym and nearest-verb support.

Follows interface.md §1 and §29:
- Normalizes input to NFC UTF-8 and tolerates full-width punctuation.
- Accepts numbered choices alongside verb-driven commands.
- Recognizes the full planned verb library and common IF synonyms.
- Reports the nearest known verb on failure without consuming game time.
"""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import unicodedata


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
    kind: str  # "empty", "choice", "command", or "unknown"
    verb: str = ""
    direct: str = ""
    preposition: str = ""
    indirect: str = ""
    choice_number: int | None = None
    unknown_word: str = ""
    suggestion: str = ""
    exclude: str = ""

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


def parse_command(raw: str) -> ParsedCommand:
    """Parse raw player text into a structured ParsedCommand."""
    cleaned = normalize_input(raw)
    if not cleaned:
        return ParsedCommand(raw=raw, kind="empty")

    # Pure integer selects an active numbered wording choice.
    if cleaned.isdigit():
        return ParsedCommand(raw=raw, kind="choice", choice_number=int(cleaned))

    tokens = cleaned.split(" ")
    first_lower = tokens[0].lower()

    # Shorthand "PLAIN" maps cleanly to DISPLAY PLAIN.
    if first_lower == "plain" and len(tokens) == 1:
        return ParsedCommand(raw=raw, kind="command", verb="DISPLAY", direct="plain")

    canonical = VERB_SYNONYMS.get(first_lower)
    if not canonical:
        return ParsedCommand(
            raw=raw,
            kind="unknown",
            unknown_word=tokens[0].upper(),
            suggestion=suggest_nearest_verb(first_lower),
        )

    # File-path-bearing meta commands (SCRIPT/TRANSCRIPT/LOG) preserve literal raw filename
    # without stripping periods or changing case.
    if canonical == "SCRIPT":
        raw_stripped = raw.strip()
        first_token = raw_stripped.split(None, 1)[0]
        arg = raw_stripped[len(first_token):].strip()
        return ParsedCommand(raw=raw, kind="command", verb="SCRIPT", direct=arg)

    rest = tokens[1:]
    # Strip optional "up" in "pick up <obj>" or "at" in "look at <obj>".
    if canonical == "TAKE" and rest and rest[0].lower() == "up":
        rest = rest[1:]
    elif canonical == "LOOK" and rest and rest[0].lower() == "at":
        canonical = "EXAMINE"
        rest = rest[1:]

    if not rest:
        return ParsedCommand(raw=raw, kind="command", verb=canonical)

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
        )

    direct_phrase, exclude_phrase = _parse_direct_phrase(rest)
    return ParsedCommand(
        raw=raw,
        kind="command",
        verb=canonical,
        direct=direct_phrase,
        exclude=exclude_phrase,
    )
