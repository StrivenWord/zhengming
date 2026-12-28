"""Deterministic, manually-weighted token and Chinese-radical NLP framework.

Provides the foundational data structures, 11-family Chinese radical registry,
mixed English/CJK tokenizer, and stubbed evaluation pipeline for non-LLM,
non-ML natural language handling.

Design constraints:
- Strictly deterministic: zero machine learning, zero LLM calls, zero external
  NLP libraries, and zero stochastic tie-breaking.
- Manually weighted: all semantic scores will come from hand-authored weight
  tables mapping English tokens and Chinese radical families onto domain axes,
  conversational moves, puzzle states, or canonical IF verbs.
- Multi-modal role:
  1. Advancing NPC conversations (`mode="conversation"`), where freeform or
     semi-freeform wording and radical motifs weigh against dialogue topics,
     promises, disclosures, consent, and NPC memories.
  2. Augmenting or temporarily standing in for the traditional verb-noun IF
     parser during internal thought-pattern sequences (`mode="thought"`),
     modulated by Composure and Centeredness.
  3. Driving Unicode document, seal, and philological analysis puzzles
     (`mode="document"`) or serving as a fallback augmentation on mixed-script
     input (`mode="augment"`).

NOTE: Sub-systems are intentionally NOT implemented yet. This module lays down
the internal types, radical inventory, tokenization primitives, and extension
seams with comments marking where future functionality will be fleshed out.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import unicodedata


# --- Operational Modes ---

NLP_MODE_OFF = ""
NLP_MODE_CONVERSATION = "conversation"
NLP_MODE_THOUGHT = "thought"
NLP_MODE_DOCUMENT = "document"
NLP_MODE_AUGMENT = "augment"

# Modes in which the NLP pass evaluates full-line input BEFORE traditional
# two-word IF verb lookup (falling back to IF verbs if unhandled).
PRIMARY_NLP_MODES: frozenset[str] = frozenset(
    {
        NLP_MODE_CONVERSATION,
        NLP_MODE_THOUGHT,
        NLP_MODE_DOCUMENT,
    }
)

VALID_NLP_MODES: frozenset[str] = frozenset(
    {
        NLP_MODE_OFF,
        NLP_MODE_CONVERSATION,
        NLP_MODE_THOUGHT,
        NLP_MODE_DOCUMENT,
        NLP_MODE_AUGMENT,
    }
)


# --- Chinese Radical Family Registry ---


@dataclass(frozen=True)
class RadicalFamily:
    """Single Chinese radical family and its mechanical semantics in zhengming."""

    key: str
    primary: str
    forms: tuple[str, ...]
    meaning: str
    mechanical_role: str
    # Reference-only canonical IF verbs aligned with this radical's domain.
    # FUTURE: Manual weight tables may use these as default verb priors or
    # tie-breakers during thought-pattern and document-puzzle sequences.
    associated_verbs: tuple[str, ...] = ()


# Curated 11-radical inventory for deterministic token weighting.
# Each entry includes primary and positional/simplified/traditional CJK forms.
RADICAL_REGISTRY: tuple[RadicalFamily, ...] = (
    RadicalFamily(
        key="walk",
        primary="辶",
        forms=("辶", "辵", "⻌", "⻍", "⻎"),
        meaning="Walking, movement",
        mechanical_role=(
            "Exploration, movement between spaces, and the routing or "
            "transmission involved in SEND."
        ),
        associated_verbs=("GO", "SEND"),
    ),
    RadicalFamily(
        key="eye",
        primary="目",
        forms=("目",),
        meaning="Eye, sight",
        mechanical_role=(
            "LOOK and INSPECT; observation, visual evidence, and noticing "
            "discrepancies."
        ),
        associated_verbs=("LOOK", "EXAMINE"),
    ),
    RadicalFamily(
        key="hand",
        primary="手",
        forms=("手", "扌", "⺘"),
        meaning="Hand",
        mechanical_role=(
            "Handling objects, SHOW, GIVE, and other deliberate actions "
            "performed by the player or a delegate."
        ),
        associated_verbs=("TAKE", "DROP", "OPEN", "CLOSE", "SHOW", "GIVE"),
    ),
    RadicalFamily(
        key="person",
        primary="人",
        forms=("人", "亻", "⺅"),
        meaning="Person",
        mechanical_role=(
            "Speakers, consent holders, NPCs, delegation, and the person to "
            "whom a memory or promise belongs."
        ),
        associated_verbs=("ASK", "TELL", "SHOW", "GIVE", "CONSENT"),
    ),
    RadicalFamily(
        key="speech",
        primary="言",
        forms=("言", "讠", "訁", "⻈"),
        meaning="Speech, language",
        mechanical_role=(
            "ASK, replies, dialogue, promises, disclosures, and the wording "
            "of communications."
        ),
        associated_verbs=("ASK", "ANSWER", "SAY", "SPEAK", "PROMISES", "DISCLOSURES"),
    ),
    RadicalFamily(
        key="writing",
        primary="文",
        forms=("文",),
        meaning="Writing, text",
        mechanical_role=(
            "Records, recordings as stored information, sources, drafts, "
            "recommendations, findings, and REVISE."
        ),
        associated_verbs=("READ", "DRAFT", "REVISE", "RECORDS"),
    ),
    RadicalFamily(
        key="heart",
        primary="心",
        forms=("心", "忄", "⺗", "㣺"),
        meaning="Heart, mind",
        mechanical_role=(
            "REFLECT, interpretation, Composure, Centeredness, intentions, "
            "and NPC memory."
        ),
        associated_verbs=("REFLECT", "STATS", "MEMORIES"),
    ),
    RadicalFamily(
        key="compare",
        primary="比",
        forms=("比",),
        meaning="Compare",
        mechanical_role=(
            "COMPARE; corroboration, contradiction, and differences between "
            "accounts or drafts."
        ),
        associated_verbs=("COMPARE",),
    ),
    RadicalFamily(
        key="gate",
        primary="门",
        forms=("门", "門"),
        meaning="Door, gate",
        mechanical_role=(
            "Access and boundaries: scope of permission, blocked routes, "
            "prerequisites, and stat-gated alternatives."
        ),
        associated_verbs=("OPEN", "CLOSE", "GO", "CONSENT"),
    ),
    RadicalFamily(
        key="sun",
        primary="日",
        forms=("日",),
        meaning="Sun, day",
        mechanical_role=(
            "Time, sequence, deadlines, elapsed time, and institutional "
            "extensions."
        ),
        associated_verbs=("WAIT", "CLOCK", "CALENDAR"),
    ),
    RadicalFamily(
        key="stand",
        primary="立",
        forms=("立",),
        meaning="Stand, establish",
        mechanical_role=(
            "Starfleet Standing, institutional position, discretion, and "
            "sponsorship."
        ),
        associated_verbs=("STATUS", "STATS", "DEFER"),
    ),
)

RADICALS_BY_KEY: dict[str, RadicalFamily] = {
    family.key: family for family in RADICAL_REGISTRY
}

RADICALS_BY_GLYPH: dict[str, RadicalFamily] = {
    glyph: family
    for family in RADICAL_REGISTRY
    for glyph in family.forms
}

# FUTURE EXTENSION POINT (Composite Hanzi -> Radical Decomposition):
# Full Hanzi characters encountered in in-world documents, seals, or interface
# glyphs can be deterministically decomposed into one or more RADICAL_REGISTRY
# keys here without any ML or external Unihan dependency.
#
# Example future entries connecting `zhengming.glyphs.GLYPH_REGISTRY` & puzzle text:
#   "证": ("speech",),          # 讠 + 正 -> Evidence ledger / speech & verification
#   "许": ("speech",),          # 讠 + 午 -> Consent ledger
#   "诺": ("speech",),          # 讠 + 若 -> Promises ledger
#   "忆": ("heart",),           # 忄 + 乙 -> NPC memories ledger
#   "位": ("person", "stand"),  # 亻 + 立 -> Starfleet Standing
#   "过": ("walk",),            # 辶 + 寸 -> Overreach / crossing boundaries
COMPOSITE_RADICAL_MAP: dict[str, tuple[str, ...]] = {}


# --- Token, Weight, and Result Structures ---


@dataclass(frozen=True)
class NlpToken:
    """Single normalized unit extracted by the mixed English/radical tokenizer.

    `kind` is one of:
    - "english": Latin/ASCII word or number token (lowercased in `canonical`).
    - "radical": Direct match against a registered Chinese radical family
      (`canonical` is formatted as `"radical:<key>"`, e.g. `"radical:eye"`).
    - "hanzi": Any other wide CJK character not directly in `RADICAL_REGISTRY`
      (preserved so future composite-character decomposition or puzzle lexicons
      can weight it directly).
    """

    surface: str
    kind: str
    canonical: str
    radical_key: str = ""
    index: int = 0


# Manually authored baseline weight table:
#   token_key -> {semantic_axis_or_intent: float_weight}
#
# Accepted `token_key` conventions when authoring weights manually:
#   - Lowercase English word:        "discrepancy", "promise", "transmit"
#   - Canonical radical identifier:  "radical:eye", "radical:speech"
#   - Literal primary/variant glyph: "目", "言", "讠"
#
# Intentionally empty until conversation, thought-pattern, and document-puzzle
# sub-systems are designed and tuned by hand.
DEFAULT_TOKEN_WEIGHTS: dict[str, dict[str, float]] = {
    # FUTURE: Populate global baseline weights or load per-scene TOML tables, e.g.:
    # "radical:eye": {"inspect_discrepancy": 0.75, "VERB:EXAMINE": 0.5},
    # "discrepancy": {"inspect_discrepancy": 0.85, "VERB:COMPARE": 0.4},
}


@dataclass(frozen=True)
class NlpParseResult:
    """Deterministic output of an extended NLP evaluation pass.

    When `handled` is False (the default while sub-systems are unimplemented),
    the traditional IF parser retains full control, though it may still attach
    this `NlpParseResult` to `ParsedCommand.nlp` for inspection and tracing.

    When `handled` is True:
    - If `resolved_verb` is non-empty, `parser.parse_command` treats the result
      as a drop-in augmentation and emits a standard `kind="command"`
      `ParsedCommand` populated with `resolved_verb` and the resolved object
      slots.
    - Otherwise, `parser.parse_command` emits `kind="nlp"` so a future dialogue,
      thought-sequence, or Unicode document sub-system in `GameEngine` can act
      on `top_intent`, `scores`, and `matched_radicals`.
    """

    raw: str
    normalized: str
    mode: str
    tokens: tuple[NlpToken, ...]
    matched_radicals: tuple[str, ...] = ()
    scores: tuple[tuple[str, float], ...] = ()
    top_intent: str = ""
    top_score: float = 0.0
    handled: bool = False
    resolved_verb: str = ""
    resolved_direct: str = ""
    resolved_preposition: str = ""
    resolved_indirect: str = ""


# --- Radical Lookup & Mixed-Script Tokenization ---


def lookup_radical(ch: str) -> RadicalFamily | None:
    """Resolve a single character to its `RadicalFamily`, if registered.

    Checks direct surface forms first, then folds compatibility codepoints via
    NFKC so Kangxi Radical block characters (U+2F00..U+2FD5, e.g. '⽬' -> '目',
    '⾡' -> '辵', '⾨' -> '門') match their canonical family deterministically.
    """
    if len(ch) != 1:
        return None
    direct = RADICALS_BY_GLYPH.get(ch)
    if direct is not None:
        return direct
    folded = unicodedata.normalize("NFKC", ch)
    if len(folded) == 1:
        return RADICALS_BY_GLYPH.get(folded)
    return None


def contains_registered_radical(text: str) -> bool:
    """Return True if `text` contains at least one registered Chinese radical."""
    if not text or text.isascii():
        return False
    return any(lookup_radical(ch) is not None for ch in text)


def _is_cjk_ideograph_or_radical(ch: str) -> bool:
    """Return True if `ch` is a CJK character or radical that tokenizes per-glyph."""
    if ch.isascii():
        return False
    if lookup_radical(ch) is not None:
        return True
    # Wide East Asian characters (Hanzi) split into individual glyph tokens even
    # when written without surrounding spaces.
    return unicodedata.east_asian_width(ch) in ("W", "F")


def tokenize_mixed_input(cleaned: str) -> tuple[NlpToken, ...]:
    """Deterministically tokenize normalized text into English words and CJK glyphs.

    Assumes `cleaned` has already passed through `parser.normalize_input` (NFC
    normalization + full-width punctuation folding), though it remains safe on
    arbitrary strings.

    FUTURE EXTENSION POINTS:
    - Multi-character CJK compound preservation (e.g., keeping a 2-character
      proper noun or seal phrase together alongside its constituent tokens).
    - Emitting secondary `"radical"` shadow tokens for characters listed in
      `COMPOSITE_RADICAL_MAP` so e.g. '证' contributes both its own glyph token
      and a discounted `"radical:speech"` weight.
    - Attaching morphological or negation tags without non-deterministic POS
      taggers (via a small closed English suffix/particle list).
    """
    if not cleaned:
        return ()

    tokens: list[NlpToken] = []
    latin_buffer: list[str] = []

    def flush_latin() -> None:
        if not latin_buffer:
            return
        word = "".join(latin_buffer)
        latin_buffer.clear()
        lowered = word.lower()
        tokens.append(
            NlpToken(
                surface=word,
                kind="english",
                canonical=lowered,
                radical_key="",
                index=len(tokens),
            )
        )

    for ch in cleaned:
        if ch.isspace():
            flush_latin()
            continue
        if _is_cjk_ideograph_or_radical(ch):
            flush_latin()
            family = lookup_radical(ch)
            if family is not None:
                tokens.append(
                    NlpToken(
                        surface=ch,
                        kind="radical",
                        canonical=f"radical:{family.key}",
                        radical_key=family.key,
                        index=len(tokens),
                    )
                )
            else:
                tokens.append(
                    NlpToken(
                        surface=ch,
                        kind="hanzi",
                        canonical=ch,
                        radical_key="",
                        index=len(tokens),
                    )
                )
        else:
            latin_buffer.append(ch)

    flush_latin()
    return tuple(tokens)


# --- Deterministic Weight Accumulation & Stubbed Evaluation Pipeline ---


def score_tokens(
    tokens: tuple[NlpToken, ...],
    weights: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[tuple[str, float], ...]:
    """Sum manually authored weights across `tokens` with deterministic ordering.

    For ergonomic manual authoring, a radical token matches keys written either
    as `"radical:<key>"` (canonical), its exact surface glyph (e.g. `"讠"`), or
    its family's primary glyph (e.g. `"言"`), without double-counting if the
    surface glyph equals the primary glyph.

    Returns `(intent_or_axis, total_score)` pairs sorted by descending score
    and then ascending intent key so ties break identically on every run.

    FUTURE EXTENSION POINTS:
    - Positional decay or clause-head emphasis weights.
    - Negation window inversion (e.g., `"not"`, `"never"`, `"without"`, `"无"`
      flipping or dampening weights within the next N tokens).
    - Pairwise co-occurrence / synergy bonuses when specific radical families
      and English domain words appear in the same utterance (e.g. `目` + `比`
      reinforcing contradiction detection).
    - Diminishing returns / saturation caps on repeated tokens so spamming a
      word or radical cannot artificially clear a threshold.
    """
    active_weights = DEFAULT_TOKEN_WEIGHTS if weights is None else weights
    if not tokens or not active_weights:
        return ()

    totals: dict[str, float] = {}

    for tok in tokens:
        lookup_keys: list[str] = [tok.canonical]
        if tok.kind == "radical":
            lookup_keys.append(tok.surface)
            family = RADICALS_BY_KEY.get(tok.radical_key)
            if family is not None and family.primary != tok.surface:
                lookup_keys.append(family.primary)
        elif tok.surface != tok.canonical:
            lookup_keys.append(tok.surface)

        for key in lookup_keys:
            deltas = active_weights.get(key)
            if not deltas:
                continue
            for axis, delta in deltas.items():
                totals[axis] = totals.get(axis, 0.0) + float(delta)

    # Round to 6 decimal places to eliminate floating-point representation jitter
    # before sorting deterministically by (-score, axis_name).
    rounded = [
        (axis, round(score, 6))
        for axis, score in totals.items()
        if round(score, 6) != 0.0
    ]
    rounded.sort(key=lambda pair: (-pair[1], pair[0]))
    return tuple(rounded)


def evaluate_nlp(
    raw: str,
    *,
    normalized: str = "",
    mode: str = NLP_MODE_AUGMENT,
    weights: Mapping[str, Mapping[str, float]] | None = None,
    threshold: float = 1.0,
) -> NlpParseResult:
    """Run the deterministic NLP framework over one player input line.

    Currently acts as a non-intrusive skeleton (`handled=False` under the empty
    `DEFAULT_TOKEN_WEIGHTS` table) ready for future sub-systems to plug into.

    FUTURE PIPELINE STAGES TO FLESH OUT:
    1. Context Selection:
       Select or merge manual weight tables based on `mode` and live game context:
       - `mode == "conversation"`: merge active NPC's topic/stance lexicon,
         active ledger tags (consent/promises/memories), and conversational beat.
       - `mode == "thought"`: merge protagonist reflection weights modulated by
         current Composure (静) and Centeredness (定) stat bands.
       - `mode == "document"`: merge the active Unicode document / seal puzzle's
         radical-combination table.
    2. Composite Character Expansion:
       Expand `kind == "hanzi"` tokens through `COMPOSITE_RADICAL_MAP` so whole
       Hanzi characters contribute fractional weights to their radical families.
    3. Modifier & Bigram Pass:
       Apply negation windows, intensity particles, and radical+word synergy
       rules inside `score_tokens(...)`.
    4. Thresholding & Disambiguation:
       Compare `top_score` against `threshold` AND require a minimum margin over
       the runner-up intent (or emit an ambiguity/clarification prompt in dialogue
       when two competing readings tie closely).
    5. Action / Slot Resolution:
       - If the winning intent maps to a canonical IF command (e.g. a `"VERB:..."`
         prefix or verb-mapping table during thought sequences), extract direct
         and indirect entity phrases from the remaining English noun tokens and
         populate `resolved_verb`, `resolved_direct`, `resolved_preposition`,
         and `resolved_indirect`.
       - Otherwise set `handled=True` with `top_intent` so `GameEngine` routes
         the `ParsedCommand(kind="nlp", nlp=result)` to the active NPC dialogue
         or document-puzzle handler.
    """
    cleaned = normalized if normalized else unicodedata.normalize("NFC", raw).strip()
    tokens = tokenize_mixed_input(cleaned)
    matched_radicals = tuple(
        dict.fromkeys(tok.radical_key for tok in tokens if tok.radical_key)
    )
    scores = score_tokens(tokens, weights=weights)

    top_intent = ""
    top_score = 0.0
    if scores:
        top_intent, top_score = scores[0]

    # NOTE: Until individual sub-systems and their manual weight tables are
    # implemented, `evaluate_nlp` only marks `handled=True` when explicit caller-
    # supplied weights meet `threshold`. With `DEFAULT_TOKEN_WEIGHTS` empty,
    # `scores` is `()` and `handled` is always `False`.
    handled = bool(scores and top_score >= threshold)

    resolved_verb = ""
    if handled and top_intent.startswith("VERB:"):
        # Minimal convention reserved for future drop-in IF parser augmentation:
        # an intent key named "VERB:<CANONICAL>" (e.g. "VERB:REFLECT" or
        # "VERB:COMPARE") signals that the NLP pass resolved to an existing
        # canonical engine verb. Object-slot extraction will be added later.
        resolved_verb = top_intent.removeprefix("VERB:").strip().upper()

    return NlpParseResult(
        raw=raw,
        normalized=cleaned,
        mode=mode,
        tokens=tokens,
        matched_radicals=matched_radicals,
        scores=scores,
        top_intent=top_intent,
        top_score=top_score,
        handled=handled,
        resolved_verb=resolved_verb,
    )
