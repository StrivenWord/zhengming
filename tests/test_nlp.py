"""Pure-subsystem unit tests for `zhengming.nlp` and the `zhengming.parser` NLP hook."""

from __future__ import annotations

import unittest

from zhengming.nlp import (
    NLP_MODE_CONVERSATION,
    NLP_MODE_DOCUMENT,
    NLP_MODE_THOUGHT,
    NlpParseResult,
    RADICALS_BY_GLYPH,
    RADICALS_BY_KEY,
    RADICAL_REGISTRY,
    contains_registered_radical,
    evaluate_nlp,
    lookup_radical,
    score_tokens,
    tokenize_mixed_input,
)
from zhengming.parser import parse_command, should_invoke_nlp
from tests.runner import subsystem, targets


@subsystem("nlp")
class TestDeterministicNlpFramework(unittest.TestCase):
    """Verify the 11-family radical registry, mixed tokenizer, scoring skeleton, and parser hooks."""

    @targets(
        "zhengming.nlp.RADICAL_REGISTRY",
        "zhengming.nlp.RADICALS_BY_KEY",
        "zhengming.nlp.RADICALS_BY_GLYPH",
        "zhengming.nlp.lookup_radical",
    )
    def test_eleven_radical_families_and_variant_forms(self) -> None:
        """All 11 radical families, their variant forms, and Kangxi codepoints resolve cleanly."""
        self.assertEqual(len(RADICAL_REGISTRY), 11)
        self.assertEqual(len(RADICALS_BY_KEY), 11)

        expected_pairs = (
            ("辶", "walk"),
            ("辵", "walk"),
            ("目", "eye"),
            ("手", "hand"),
            ("扌", "hand"),
            ("人", "person"),
            ("亻", "person"),
            ("言", "speech"),
            ("讠", "speech"),
            ("文", "writing"),
            ("心", "heart"),
            ("忄", "heart"),
            ("比", "compare"),
            ("门", "gate"),
            ("門", "gate"),
            ("日", "sun"),
            ("立", "stand"),
        )
        for glyph, expected_key in expected_pairs:
            self.assertIn(glyph, RADICALS_BY_GLYPH)
            fam = lookup_radical(glyph)
            self.assertIsNotNone(fam, glyph)
            assert fam is not None
            self.assertEqual(fam.key, expected_key)
            self.assertTrue(fam.meaning)
            self.assertTrue(fam.mechanical_role)

        # Kangxi Radical block U+2F6C ('⽬') folds via NFKC to '目' ("eye").
        kangxi_eye = lookup_radical("\u2f6c")
        self.assertIsNotNone(kangxi_eye)
        assert kangxi_eye is not None
        self.assertEqual(kangxi_eye.key, "eye")
        self.assertIsNone(lookup_radical("A"))
        self.assertIsNone(lookup_radical("ab"))

    @targets(
        "zhengming.nlp.tokenize_mixed_input",
        "zhengming.nlp.contains_registered_radical",
    )
    def test_mixed_english_radical_and_hanzi_tokenization(self) -> None:
        """tokenize_mixed_input isolates English words, registered radicals, and other Hanzi."""
        self.assertFalse(contains_registered_radical("ask lin about accord"))
        self.assertTrue(contains_registered_radical("check 目证 discrepancy"))

        tokens = tokenize_mixed_input("Compare 目证 with 讠 draft")
        self.assertEqual(
            [(t.surface, t.kind, t.canonical, t.radical_key, t.index) for t in tokens],
            [
                ("Compare", "english", "compare", "", 0),
                ("目", "radical", "radical:eye", "eye", 1),
                ("证", "hanzi", "证", "", 2),
                ("with", "english", "with", "", 3),
                ("讠", "radical", "radical:speech", "speech", 4),
                ("draft", "english", "draft", "", 5),
            ],
        )

    @targets("zhengming.nlp.score_tokens", "zhengming.nlp.evaluate_nlp")
    def test_stubbed_default_and_deterministic_manual_weights(self) -> None:
        """Default evaluation stays unhandled; manual weights sum and tie-break deterministically."""
        stub_res = evaluate_nlp("心 reflect on composure 立", mode=NLP_MODE_THOUGHT)
        self.assertFalse(stub_res.handled)
        self.assertEqual(stub_res.scores, ())
        self.assertEqual(stub_res.matched_radicals, ("heart", "stand"))

        manual_weights = {
            "radical:eye": {"corroborate": 0.6, "alpha_tie": 0.5},
            "比": {"corroborate": 0.6, "beta_tie": 0.5},
            "discrepancy": {"VERB:COMPARE": 1.25},
        }
        tokens = tokenize_mixed_input("目 比 discrepancy")
        scores = score_tokens(tokens, weights=manual_weights)
        self.assertEqual(
            scores,
            (
                ("VERB:COMPARE", 1.25),
                ("corroborate", 1.2),
                ("alpha_tie", 0.5),
                ("beta_tie", 0.5),
            ),
        )

        weighted_res = evaluate_nlp(
            "目 比 discrepancy",
            mode=NLP_MODE_DOCUMENT,
            weights=manual_weights,
            threshold=1.0,
        )
        self.assertTrue(weighted_res.handled)
        self.assertEqual(weighted_res.top_intent, "VERB:COMPARE")
        self.assertEqual(weighted_res.resolved_verb, "COMPARE")

    @targets(
        "zhengming.parser.parse_command",
        "zhengming.parser.should_invoke_nlp",
    )
    def test_parser_hooks_fallback_and_drop_in_augmentation(self) -> None:
        """parse_command delegates to NLP only when triggered and preserves IF fallback."""
        self.assertFalse(should_invoke_nlp("broadcast draft"))
        self.assertTrue(should_invoke_nlp("目 discrepancy"))
        self.assertTrue(should_invoke_nlp("broadcast draft", nlp_mode=NLP_MODE_CONVERSATION))

        # Pure ASCII unknown command does not invoke NLP when nlp_mode is off.
        ascii_unknown = parse_command("broadcast draft")
        self.assertEqual(ascii_unknown.kind, "unknown")
        self.assertIsNone(ascii_unknown.nlp)

        # Unrecognized input containing a registered radical invokes fallback hook (stubbed -> unhandled).
        radical_unknown = parse_command("目 discrepancy")
        self.assertEqual(radical_unknown.kind, "unknown")
        self.assertIsNotNone(radical_unknown.nlp)
        assert radical_unknown.nlp is not None
        self.assertFalse(radical_unknown.nlp.handled)
        self.assertEqual(radical_unknown.nlp.matched_radicals, ("eye",))

        # Primary NLP mode falls back cleanly to standard IF commands while stubbed.
        thought_fallback = parse_command("look at the notebook", nlp_mode=NLP_MODE_THOUGHT)
        self.assertEqual(thought_fallback.kind, "command")
        self.assertEqual(thought_fallback.verb, "EXAMINE")
        self.assertEqual(thought_fallback.direct, "notebook")
        self.assertIsNotNone(thought_fallback.nlp)

        # Custom hook returning a non-verb conversational intent emits kind="nlp".
        def dialogue_hook(raw: str, cleaned: str, mode: str) -> NlpParseResult:
            base = evaluate_nlp(raw, normalized=cleaned, mode=mode)
            return NlpParseResult(
                raw=base.raw,
                normalized=base.normalized,
                mode=base.mode,
                tokens=base.tokens,
                matched_radicals=base.matched_radicals,
                scores=(("press_on_promise", 1.5),),
                top_intent="press_on_promise",
                top_score=1.5,
                handled=True,
            )

        conv_cmd = parse_command(
            "Remind her of the 讠 promise",
            nlp_mode=NLP_MODE_CONVERSATION,
            nlp_hook=dialogue_hook,
        )
        self.assertEqual(conv_cmd.kind, "nlp")
        self.assertIsNotNone(conv_cmd.nlp)
        assert conv_cmd.nlp is not None
        self.assertEqual(conv_cmd.nlp.top_intent, "press_on_promise")
        self.assertEqual(conv_cmd.nlp.matched_radicals, ("speech",))

        # Custom hook populating resolved_verb acts as a drop-in IF command augmentation.
        def drop_in_verb_hook(raw: str, cleaned: str, mode: str) -> NlpParseResult:
            base = evaluate_nlp(raw, normalized=cleaned, mode=mode)
            return NlpParseResult(
                raw=base.raw,
                normalized=base.normalized,
                mode=base.mode,
                tokens=base.tokens,
                matched_radicals=base.matched_radicals,
                scores=(("VERB:REFLECT", 1.4),),
                top_intent="VERB:REFLECT",
                top_score=1.4,
                handled=True,
                resolved_verb="REFLECT",
            )

        thought_cmd = parse_command(
            "steady my 忄 breathing",
            nlp_mode=NLP_MODE_THOUGHT,
            nlp_hook=drop_in_verb_hook,
        )
        self.assertEqual(thought_cmd.kind, "command")
        self.assertEqual(thought_cmd.verb, "REFLECT")
        self.assertIsNotNone(thought_cmd.nlp)


if __name__ == "__main__":
    unittest.main()
