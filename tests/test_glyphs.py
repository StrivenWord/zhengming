"""Pure-subsystem unit tests for `zhengming.glyphs`."""

from __future__ import annotations

import unittest

from zhengming.glyphs import (
    GLYPHS_BY_KEY,
    GLYPH_REGISTRY,
    char_width,
    display_width,
    glyph_label,
    pad_right,
    wrap_line,
    wrap_text,
)
from tests.runner import subsystem, targets


@subsystem("glyphs")
class TestGlyphsAndWrapping(unittest.TestCase):
    """Verify the closed 16-glyph registry, East Asian column math, and line wrapping."""

    @targets(
        "zhengming.glyphs.GLYPH_REGISTRY",
        "zhengming.glyphs.GLYPHS_BY_KEY",
        "zhengming.glyphs.glyph_label",
        "zhengming.glyphs.char_width",
    )
    def test_closed_16_glyph_registry_invariants(self) -> None:
        """All 16 registered Hanzi glyphs are 2-column characters with pure-ASCII fallbacks."""
        self.assertEqual(len(GLYPH_REGISTRY), 16)
        self.assertEqual(len(GLYPHS_BY_KEY), 16)
        for entry in GLYPH_REGISTRY:
            self.assertEqual(len(entry.glyph), 1, entry.key)
            self.assertEqual(char_width(entry.glyph), 2, entry.key)
            self.assertTrue(entry.plain.isascii(), entry.key)
            self.assertTrue(entry.plain, entry.key)
            self.assertEqual(glyph_label(entry.key, plain=False), entry.glyph)
            self.assertEqual(glyph_label(entry.key, plain=True), entry.plain)

    @targets("zhengming.glyphs.glyph_label")
    def test_glyph_label_unknown_key_raises_key_error(self) -> None:
        """Querying an unregistered glyph key fails loudly rather than inventing glyphs."""
        with self.assertRaises(KeyError):
            glyph_label("not_in_closed_registry")

    @targets("zhengming.glyphs.char_width")
    def test_char_width_unicode_categories(self) -> None:
        """char_width returns 0 for empty/combining/control, 1 for narrow/box, and 2 for CJK/fullwidth."""
        self.assertEqual(char_width(""), 0)
        self.assertEqual(char_width("\u0301"), 0)  # Combining acute accent
        self.assertEqual(char_width("\u200b"), 0)  # Zero-width space (Cf)
        self.assertEqual(char_width("\n"), 0)      # Control char (Cc)
        self.assertEqual(char_width("A"), 1)
        self.assertEqual(char_width("─"), 1)       # Ambiguous East Asian width treated as 1 col
        self.assertEqual(char_width("▮"), 1)
        self.assertEqual(char_width("静"), 2)
        self.assertEqual(char_width("，"), 2)      # Fullwidth comma

    @targets("zhengming.glyphs.display_width", "zhengming.glyphs.pad_right")
    def test_display_width_ignores_ansi_and_pads_accurately(self) -> None:
        """display_width ignores ANSI SGR codes and pad_right aligns mixed CJK+ANSI strings."""
        styled = "\x1b[38;5;223m公 Official\x1b[0m"
        # '公' (2) + ' Official' (9) = 11 terminal columns
        self.assertEqual(display_width(styled), 11)

        padded = pad_right(styled, 16)
        self.assertEqual(display_width(padded), 16)
        self.assertTrue(padded.endswith(" " * 5))

        # Strings already at or above target width are returned unchanged.
        self.assertEqual(pad_right(styled, 8), styled)

    @targets("zhengming.glyphs.wrap_line")
    def test_wrap_line_mixed_english_and_hanzi(self) -> None:
        """wrap_line breaks cleanly on English spaces and individual Hanzi characters."""
        sample = "Shuangqu 双渠书房 morning light crosses a cedar desk"
        lines = wrap_line(sample, width=18)
        self.assertGreater(len(lines), 2)
        for line in lines:
            self.assertFalse(line.startswith(" "), f"Leading space in {line!r}")
            self.assertFalse(line.endswith(" "), f"Trailing space in {line!r}")
            self.assertLessEqual(display_width(line), 18, f"Overflow in {line!r}")

    @targets("zhengming.glyphs.wrap_line")
    def test_wrap_line_no_break_before_and_after_cjk_punctuation(self) -> None:
        """Closing punctuation never starts a wrapped line; opening quotes never dangle at line end."""
        closing_case = "双渠书房静定位公私。"
        # 9 Hanzi (18 cols) + '。' (2 cols): at width 18, '。' stays attached instead of starting line 2.
        wrapped_closing = wrap_line(closing_case, width=18)
        for line in wrapped_closing:
            self.assertFalse(line.startswith("。"))

        # At width 10: "See "(4) + "「"(2) + "双"(2) + "渠"(2) fits, so test when '「' hits exact boundary:
        # "Note "(5) + "here "(5) -> 10; place '「' right at column 9-10 so next char overflows:
        opening_case = "Read now 「双渠」"
        # "Read now " is 9 cols, '「' brings it to 11 (>10); test 8 cols + '「' = 10 cols followed by '双':
        opening_exact = "1234567 「双渠」"
        wrapped_opening = wrap_line(opening_exact, width=10)
        for line in wrapped_opening:
            self.assertFalse(line.endswith("「"), f"Stranded opening quote in {line!r}")
        self.assertTrue(any("「双" in line for line in wrapped_opening))

    @targets("zhengming.glyphs.wrap_line", "zhengming.glyphs.wrap_text")
    def test_wrap_text_preserves_paragraph_breaks_and_empty_lines(self) -> None:
        """wrap_text preserves blank lines between paragraphs and clamps narrow widths safely."""
        self.assertEqual(wrap_line("", width=20), [""])
        # Width < 8 is safely clamped to 8 rather than looping infinitely.
        clamped = wrap_line("alpha beta", width=2)
        self.assertEqual(clamped, ["alpha", "beta"])

        multi = "First paragraph here.\n\nSecond paragraph here."
        wrapped = wrap_text(multi, width=14)
        self.assertIn("", wrapped)
        blank_idx = wrapped.index("")
        self.assertTrue(" ".join(wrapped[:blank_idx]).startswith("First"))
        self.assertTrue(" ".join(wrapped[blank_idx + 1 :]).startswith("Second"))


if __name__ == "__main__":
    unittest.main()
