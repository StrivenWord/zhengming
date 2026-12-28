"""Pure-subsystem unit tests for `zhengming.parser`."""

from __future__ import annotations

import unittest

from zhengming.parser import (
    ParsedCommand,
    is_all_target,
    normalize_input,
    parse_command,
    suggest_nearest_verb,
)
from tests.runner import subsystem, targets


@subsystem("parser")
class TestCommandParser(unittest.TestCase):
    """Verify Unicode normalization, grammar splitting, 'all/except', and verb suggestions."""

    @targets("zhengming.parser.normalize_input", "zhengming.parser.parse_command")
    def test_unicode_nfc_and_fullwidth_punctuation_normalization(self) -> None:
        """normalize_input folds decomposed Unicode to NFC and strips full-width punctuation."""
        raw = "  examine\u3000café，notebook！  "
        decomposed = "  examine\u3000cafe\u0301，notebook！  "
        self.assertEqual(normalize_input(decomposed), normalize_input(raw))
        self.assertEqual(normalize_input(decomposed), "examine café notebook")

        # Full-width question mark '？' maps to '?' which resolves to HELP.
        cmd = parse_command("  ？  ")
        self.assertEqual(cmd.kind, "command")
        self.assertEqual(cmd.verb, "HELP")

    @targets("zhengming.parser.parse_command")
    def test_empty_and_numbered_choice_inputs(self) -> None:
        """Blank or punctuation-only lines yield 'empty'; pure integers yield 'choice'."""
        self.assertEqual(parse_command("").kind, "empty")
        self.assertEqual(parse_command("   ，。！ ; : ").kind, "empty")

        choice = parse_command(" 2 ")
        self.assertEqual(choice.kind, "choice")
        self.assertEqual(choice.choice_number, 2)

    @targets("zhengming.parser.parse_command")
    def test_synonyms_shorthands_and_phrasal_verbs(self) -> None:
        """Single-letter IF shorthands, 'PLAIN', 'LOOK AT', and 'PICK UP' map cleanly."""
        self.assertEqual(parse_command("l").verb, "LOOK")
        self.assertEqual(parse_command("i").verb, "INVENTORY")
        self.assertEqual(parse_command("z").verb, "WAIT")

        plain_cmd = parse_command("plain")
        self.assertEqual(plain_cmd.verb, "DISPLAY")
        self.assertEqual(plain_cmd.direct, "plain")

        look_at = parse_command("look at the sealed survey excerpt")
        self.assertEqual(look_at.verb, "EXAMINE")
        self.assertEqual(look_at.direct, "sealed survey excerpt")

        pick_up = parse_command("pick up my drafting notebook")
        self.assertEqual(pick_up.verb, "TAKE")
        self.assertEqual(pick_up.direct, "drafting notebook")

    @targets("zhengming.parser.parse_command")
    def test_preposition_splitting_and_article_stripping(self) -> None:
        """Direct and indirect objects split at the first preposition with articles stripped."""
        ask = parse_command("ask Archivist Lin about the inviolable accord")
        self.assertEqual(ask.verb, "ASK")
        self.assertEqual(ask.direct, "archivist lin")
        self.assertEqual(ask.preposition, "about")
        self.assertEqual(ask.indirect, "inviolable accord")

        compare = parse_command("compare a notebook with my survey excerpt")
        self.assertEqual(compare.verb, "COMPARE")
        self.assertEqual(compare.direct, "notebook")
        self.assertEqual(compare.preposition, "with")
        self.assertEqual(compare.indirect, "survey excerpt")

        # Degenerate all-article object phrase does not collapse to an empty string.
        only_articles = parse_command("examine the a")
        self.assertEqual(only_articles.direct, "the a")

    @targets(
        "zhengming.parser.is_all_target",
        "zhengming.parser.parse_command",
        "zhengming.parser.ParsedCommand",
    )
    def test_all_selectors_and_except_for_exclusions(self) -> None:
        """Universal 'all' phrases normalize to 'all' and keep 'except [for]' intact."""
        for phrase in ("all", "everything", "all items", "all of them", "them all"):
            self.assertTrue(is_all_target(phrase), phrase)

        take_all = parse_command("take everything")
        self.assertTrue(take_all.is_all)
        self.assertEqual(take_all.direct, "all")
        self.assertEqual(take_all.exclude, "")

        # 'except for' must not split 'for' as an indirect preposition.
        take_except = parse_command("take all items except for the invitation draft")
        self.assertTrue(take_except.is_all)
        self.assertEqual(take_except.direct, "all")
        self.assertEqual(take_except.exclude, "invitation draft")
        self.assertEqual(take_except.preposition, "")
        self.assertEqual(take_except.indirect, "")

        # Combined 'except for <item>' plus a trailing indirect preposition ('to <npc>').
        show_except = parse_command("show all except for the draft to Archivist Lin")
        self.assertTrue(show_except.is_all)
        self.assertEqual(show_except.exclude, "draft")
        self.assertEqual(show_except.preposition, "to")
        self.assertEqual(show_except.indirect, "archivist lin")

        # Indirect universal target ('compare X with everything').
        cmp_indirect_all = parse_command("compare notebook with everything")
        self.assertFalse(cmp_indirect_all.is_all)
        self.assertTrue(cmp_indirect_all.is_indirect_all)
        self.assertTrue(is_all_target(cmp_indirect_all.indirect))

    @targets("zhengming.parser.parse_command")
    def test_script_command_preserves_literal_file_paths(self) -> None:
        """SCRIPT/TRANSCRIPT/LOG preserve case, dots, and path separators in filenames."""
        cmd = parse_command("transcript logs/Playtest_Run.01.log")
        self.assertEqual(cmd.verb, "SCRIPT")
        self.assertEqual(cmd.direct, "logs/Playtest_Run.01.log")

        bare = parse_command("script")
        self.assertEqual(bare.verb, "SCRIPT")
        self.assertEqual(bare.direct, "")

    @targets("zhengming.parser.suggest_nearest_verb", "zhengming.parser.parse_command")
    def test_unknown_verbs_report_semantic_and_fuzzy_suggestions(self) -> None:
        """Unrecognized verbs check domain-semantic guesses first, then difflib edit distance."""
        self.assertEqual(suggest_nearest_verb("transmit"), "SEND")
        self.assertEqual(suggest_nearest_verb("talk"), "ASK")
        self.assertEqual(suggest_nearest_verb("examin"), "EXAMINE")
        self.assertEqual(suggest_nearest_verb("zzzzqqqq"), "")

        unknown: ParsedCommand = parse_command("broadcast draft")
        self.assertEqual(unknown.kind, "unknown")
        self.assertEqual(unknown.unknown_word, "BROADCAST")
        self.assertEqual(unknown.suggestion, "SEND")


if __name__ == "__main__":
    unittest.main()
