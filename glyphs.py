"""Closed 16-character Hanzi glyph registry and display-width text utilities.

Implements the interface glyph table and East Asian display-width wrapping
rules from sources/interface.md (§30–31).
"""

from __future__ import annotations

from dataclasses import dataclass
import unicodedata


@dataclass(frozen=True)
class GlyphEntry:
    """Single entry in the closed interface glyph registry."""

    key: str
    group: str
    glyph: str
    pinyin: str
    function: str
    plain: str


# Closed 16-character registry from interface.md §30.
GLYPH_REGISTRY: tuple[GlyphEntry, ...] = (
    # Stats
    GlyphEntry("composure", "Stats", "静", "jìng", "Composure", "COM"),
    GlyphEntry("centeredness", "Stats", "定", "dìng", "Centeredness", "CTR"),
    GlyphEntry("standing", "Stats", "位", "wèi", "Starfleet Standing; named by rank", "STD"),
    # Ledgers
    GlyphEntry("evidence", "Ledgers", "证", "zhèng", "Evidence ledger", "[E]"),
    GlyphEntry("consent", "Ledgers", "许", "xǔ", "Consent ledger", "[C]"),
    GlyphEntry("promises", "Ledgers", "诺", "nuò", "Promises ledger", "[P]"),
    GlyphEntry("disclosures", "Ledgers", "告", "gào", "Disclosures ledger", "[D]"),
    GlyphEntry("memories", "Ledgers", "忆", "yì", "NPC memories ledger", "[M]"),
    # Seals
    GlyphEntry("official", "Seals", "公", "gōng", "Official: Starfleet vouches for it", "[OFFICIAL]"),
    GlyphEntry("private", "Seals", "私", "sī", "Private: a person's or family's own", "[PRIVATE]"),
    # Identity
    GlyphEntry("anonymous", "Identity", "无", "wú", "Anonymous transmission", "anonymous"),
    GlyphEntry("named", "Identity", "名", "míng", "Named personally", "named"),
    # Marks and ending seals
    GlyphEntry("stop", "Marks", "止", "zhǐ", "Confirmation; noncontact ending seal", "[STOP]"),
    GlyphEntry("bounded", "Marks", "中", "zhōng", "Ending seal: bounded cooperation", "[BOUNDED]"),
    GlyphEntry("unresolved", "Marks", "未", "wèi", "Ending seal: unresolved withdrawal", "[UNRESOLVED]"),
    GlyphEntry("overreach", "Marks", "过", "guò", "Ending seal: damaging overreach", "[OVERREACH]"),
)

# Fast lookup table by semantic key.
GLYPHS_BY_KEY: dict[str, GlyphEntry] = {entry.key: entry for entry in GLYPH_REGISTRY}

# Punctuation that must not start a wrapped line (§31).
NO_BREAK_BEFORE: frozenset[str] = frozenset("，。！？；：」』）,.!?;:)]")
# Opening punctuation that must not sit alone at the end of a wrapped line (§31).
NO_BREAK_AFTER: frozenset[str] = frozenset("「『（([")


def glyph_label(key: str, plain: bool = False) -> str:
    """Return the Hanzi glyph or its plain-ASCII fallback for a registry key."""
    entry = GLYPHS_BY_KEY[key]
    return entry.plain if plain else entry.glyph


def char_width(ch: str) -> int:
    """Compute terminal column width of a single Unicode character.

    Fullwidth and wide characters take 2 columns, combining marks take 0,
    and narrow/ambiguous/neutral characters take 1 column (per interface.md §31).
    """
    if not ch:
        return 0
    if unicodedata.combining(ch) or unicodedata.category(ch) in ("Cc", "Cf"):
        return 0
    eaw = unicodedata.east_asian_width(ch)
    if eaw in ("W", "F"):
        return 2
    return 1


def display_width(text: str) -> int:
    """Return total terminal display width of a string (ignoring ANSI escapes)."""
    total = 0
    in_escape = False
    for ch in text:
        if in_escape:
            if ch == "m":
                in_escape = False
            continue
        if ch == "\x1b":
            in_escape = True
            continue
        total += char_width(ch)
    return total


def pad_right(text: str, target_width: int) -> str:
    """Pad a string on the right with spaces to reach target display width."""
    deficit = target_width - display_width(text)
    if deficit <= 0:
        return text
    return text + (" " * deficit)


def _is_cjk(ch: str) -> bool:
    """Return True if ch is a wide East Asian character suitable for char-level breaks."""
    return unicodedata.east_asian_width(ch) in ("W", "F")


def _tokenize_for_wrap(line: str) -> list[str]:
    """Split a paragraph line into wrap tokens respecting English words and Hanzi."""
    tokens: list[str] = []
    buffer: list[str] = []
    for ch in line:
        if ch == " ":
            if buffer:
                tokens.append("".join(buffer))
                buffer.clear()
            tokens.append(" ")
        elif _is_cjk(ch):
            if buffer:
                tokens.append("".join(buffer))
                buffer.clear()
            tokens.append(ch)
        else:
            buffer.append(ch)
    if buffer:
        tokens.append("".join(buffer))
    return tokens


def wrap_line(text: str, width: int) -> list[str]:
    """Wrap a single line of text to display width, respecting Hanzi break rules."""
    if width < 8:
        width = 8
    if not text:
        return [""]
    tokens = _tokenize_for_wrap(text)
    lines: list[str] = []
    current = ""
    current_width = 0
    for token in tokens:
        tok_width = display_width(token)
        # Skip leading spaces at the start of a new wrapped line.
        if token == " " and current_width == 0:
            continue
        # Keep closing punctuation attached to the preceding token even if tight.
        if token in NO_BREAK_BEFORE and current:
            current += token
            current_width += tok_width
            continue
        if current_width + tok_width <= width:
            current += token
            current_width += tok_width
        else:
            # Avoid stranding opening punctuation at the end of a line.
            carry = ""
            if current and current[-1] in NO_BREAK_AFTER:
                carry = current[-1]
                current = current[:-1]
            lines.append(current.rstrip(" "))
            if token == " ":
                current = carry
                current_width = display_width(carry)
            else:
                current = carry + token
                current_width = display_width(current)
    if current or not lines:
        lines.append(current.rstrip(" "))
    return lines


def wrap_text(text: str, width: int) -> list[str]:
    """Wrap multi-line text while preserving explicit paragraph breaks."""
    output: list[str] = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            output.append("")
        else:
            output.extend(wrap_line(raw_line, width))
    return output or [""]
