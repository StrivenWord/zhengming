"""Unit tests for the TUI-ready Python/stdlib inspector and structured test runner."""

from __future__ import annotations

import unittest

from zhengming.glyphs import display_width
from zhengming.renderer import TerminalRenderer
from zhengming.state import DisplayPreferences
from tests.inspector import inspect_symbol
from tests.runner import (
    build_suite_overlay,
    build_symbol_overlay,
    build_test_detail_overlay,
    build_trace_overlay,
    find_tests_for_symbol,
    run_test_suite,
    subsystem,
    targets,
    trace_command_parse,
)


@subsystem("inspector")
class TestPythonProvenanceAndTuiBridge(unittest.TestCase):
    """Verify Python standard-library lineage discovery, live call tracing, and TUI overlays."""

    @targets("zhengming.parser.normalize_input", "zhengming.parser.suggest_nearest_verb")
    def test_inspect_symbol_maps_stdlib_and_project_origins(self) -> None:
        """inspect_symbol resolves exact stdlib origins (unicodedata, difflib) and line ranges."""
        norm_info = inspect_symbol("parser.normalize_input")
        self.assertEqual(norm_info.target_path, "zhengming.parser.normalize_input")
        self.assertEqual(norm_info.kind, "function")
        self.assertEqual(norm_info.source_file, "parser.py")
        stdlib_syms = {ref.symbol for ref in norm_info.stdlib_origins}
        self.assertIn("unicodedata.normalize", stdlib_syms)

        guess_info = inspect_symbol("parser.suggest_nearest_verb")
        guess_stdlib = {ref.symbol for ref in guess_info.stdlib_origins}
        self.assertIn("difflib.get_close_matches", guess_stdlib)

        # Module-level inspection discovers dataclass & stdlib imports across the module.
        parser_mod = inspect_symbol("zhengming.parser")
        mod_stdlib = {ref.symbol for ref in parser_mod.stdlib_origins}
        self.assertIn("dataclasses.dataclass", mod_stdlib)

    @targets("zhengming.parser.parse_command")
    def test_reverse_lookup_links_symbols_to_covering_unit_tests(self) -> None:
        """find_tests_for_symbol locates unit tests linked via @targets(...)."""
        covering = find_tests_for_symbol("zhengming.parser.parse_command")
        self.assertGreaterEqual(len(covering), 4)
        self.assertTrue(any("TestCommandParser" in meta.short_name for meta in covering))

    @targets("zhengming.parser.parse_command")
    def test_trace_command_parse_records_project_and_stdlib_calls(self) -> None:
        """trace_command_parse captures the ordered runtime call chain via sys.setprofile."""
        trace = trace_command_parse("take all except for the draft")
        self.assertEqual(trace.return_type, "ParsedCommand")
        self.assertIn("zhengming.parser", trace.project_modules_touched)
        self.assertIn("unicodedata", trace.stdlib_modules_touched)

        step_names = [step.qualified_name for step in trace.steps]
        self.assertIn("zhengming.parser.parse_command", step_names)
        self.assertIn("zhengming.parser.normalize_input", step_names)
        self.assertIn("unicodedata.normalize", step_names)

    @targets("zhengming.renderer.TerminalRenderer.render_event", "zhengming.events.OverlayEvent")
    def test_all_debug_overlays_render_within_tui_width_bounds(self) -> None:
        """Suite, test-detail, symbol-lineage, and call-trace overlays fit inside TUI frames."""
        parser_report = run_test_suite(subsystem_filter="parser")
        self.assertTrue(parser_report.all_passed)
        self.assertGreater(parser_report.total, 0)

        symbol_info = inspect_symbol("glyphs.wrap_line")
        trace_info = trace_command_parse("examin the notebook")

        for mode in ("stream", "plain"):
            for width in (44, 78):
                overlays = [
                    build_suite_overlay(parser_report, include_tests=True, width=width),
                    build_test_detail_overlay(parser_report.results[0], width=width),
                    build_symbol_overlay(symbol_info, width=width),
                    build_trace_overlay(trace_info, width=width),
                ]
                renderer = TerminalRenderer(
                    DisplayPreferences(
                        mode=mode,
                        width=width,
                        hanzi="off" if mode == "plain" else "gloss",
                    ),
                    use_color=False,
                )
                for overlay in overlays:
                    rendered = renderer.render_event(overlay)
                    if mode == "plain":
                        self.assertTrue(rendered.isascii())
                    for line in rendered.splitlines():
                        self.assertLessEqual(
                            display_width(line),
                            width,
                            f"TUI debug overlay overflowed ({display_width(line)} > {width}): {line!r}",
                        )


if __name__ == "__main__":
    unittest.main()
