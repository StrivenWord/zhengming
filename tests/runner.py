"""Structured, TUI-ready unit test runner and `OverlayEvent` formatters.

Runs standard `unittest.TestCase` suites completely in memory (without dumping
unstructured text to `stderr`) and returns pure dataclasses plus `OverlayEvent`
builders ready to be rendered by `TerminalRenderer` in a future TUI debug menu.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
import time
import traceback
from types import TracebackType
from typing import Any, Callable, TypeVar
import unittest

from zhengming.events import OverlayEvent
from zhengming.glyphs import display_width
from zhengming.parser import parse_command
from tests.inspector import (
    CallTraceReport,
    REPO_ROOT,
    SymbolInspection,
    inspect_symbol,
    trace_callable,
)

F = TypeVar("F", bound=Callable[..., Any])
C = TypeVar("C", bound=type)


def subsystem(name: str) -> Callable[[C], C]:
    """Class decorator tagging a `TestCase` with its logical subsystem name."""

    def decorator(cls: C) -> C:
        setattr(cls, "_subsystem", name)
        return cls

    return decorator


def targets(*symbol_paths: str) -> Callable[[Any], Any]:
    """Class or method decorator linking a unit test to specific `zhengming` symbols."""

    def decorator(obj: Any) -> Any:
        existing = tuple(getattr(obj, "_targets", ()))
        combined = tuple(dict.fromkeys((*existing, *symbol_paths)))
        setattr(obj, "_targets", combined)
        return obj

    return decorator


@dataclass(frozen=True)
class TestCaseMetadata:
    """Static metadata describing a single unit test and its code/stdlib lineage."""

    test_id: str
    short_name: str
    subsystem: str
    summary: str
    source_location: str
    targets: tuple[str, ...]
    stdlib_origins: tuple[str, ...]


@dataclass(frozen=True)
class TestExecutionResult:
    """Structured outcome of executing one `unittest.TestCase` method."""

    metadata: TestCaseMetadata
    status: str  # "PASS", "FAIL", "ERROR", or "SKIP"
    duration_ms: float
    failure_headline: str = ""
    traceback_lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class SuiteExecutionReport:
    """Aggregated, side-effect-free report for a test run."""

    results: tuple[TestExecutionResult, ...]
    passed: int
    failed: int
    errored: int
    skipped: int
    total_duration_ms: float

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def all_passed(self) -> bool:
        return self.failed == 0 and self.errored == 0 and self.total > 0

    def by_subsystem(self) -> dict[str, tuple[TestExecutionResult, ...]]:
        grouped: dict[str, list[TestExecutionResult]] = {}
        for res in self.results:
            grouped.setdefault(res.metadata.subsystem, []).append(res)
        return {key: tuple(items) for key, items in grouped.items()}


def _iter_test_cases(suite: unittest.TestSuite) -> list[unittest.TestCase]:
    """Flatten nested `unittest.TestSuite` trees into individual `TestCase` instances."""
    cases: list[unittest.TestCase] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            cases.extend(_iter_test_cases(item))
        elif isinstance(item, unittest.TestCase):
            cases.append(item)
    return cases


_METADATA_CACHE: dict[str, TestCaseMetadata] = {}


def extract_test_metadata(case: unittest.TestCase) -> TestCaseMetadata:
    """Build `TestCaseMetadata` (including stdlib lineage) for a `TestCase` instance."""
    case_id = case.id()
    cached = _METADATA_CACHE.get(case_id)
    if cached is not None:
        return cached

    cls = type(case)
    method_name = case._testMethodName
    method = getattr(cls, method_name, None)

    sub_name = str(getattr(cls, "_subsystem", cls.__module__.split(".")[-1]))
    cls_targets = tuple(getattr(cls, "_targets", ()))
    method_targets = tuple(getattr(method, "_targets", ())) if method else ()
    all_targets = tuple(dict.fromkeys((*method_targets, *cls_targets)))

    doc = inspect.getdoc(method) if method else ""
    summary = doc.splitlines()[0].strip() if doc else method_name

    source_location = cls.__module__
    if method is not None:
        unwrapped = inspect.unwrap(method)
        try:
            src_file = inspect.getsourcefile(unwrapped)
            _, lineno = inspect.getsourcelines(unwrapped)
            if src_file:
                rel = Path(src_file).resolve().relative_to(REPO_ROOT).as_posix()
                source_location = f"{rel}:{lineno}"
        except (OSError, TypeError, ValueError):
            pass

    stdlib_symbols: set[str] = set()
    for target_sym in all_targets:
        try:
            info = inspect_symbol(target_sym)
            for ref in info.stdlib_origins:
                stdlib_symbols.add(ref.symbol)
            for ref in info.inherited_stdlib_origins:
                stdlib_symbols.add(ref.symbol)
        except Exception:
            continue

    meta = TestCaseMetadata(
        test_id=case_id,
        short_name=f"{cls.__name__}.{method_name}",
        subsystem=sub_name,
        summary=summary,
        source_location=source_location,
        targets=all_targets,
        stdlib_origins=tuple(sorted(stdlib_symbols)),
    )
    _METADATA_CACHE[case_id] = meta
    return meta


class _StructuredTestResult(unittest.TestResult):
    """In-memory `unittest.TestResult` collector with per-test timing."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[TestExecutionResult] = []
        self._started_at: float = 0.0

    def startTest(self, test: unittest.TestCase) -> None:
        super().startTest(test)
        self._started_at = time.perf_counter()

    def _elapsed_ms(self) -> float:
        return (time.perf_counter() - self._started_at) * 1000.0

    @staticmethod
    def _format_exc(
        err: tuple[type[BaseException] | None, BaseException | None, TracebackType | None],
    ) -> tuple[str, tuple[str, ...]]:
        exc_type, exc_val, exc_tb = err
        if exc_type is None or exc_val is None:
            return "Unknown failure", ()
        headline = f"{exc_type.__name__}: {exc_val}".splitlines()[0]
        raw_lines = traceback.format_exception(exc_type, exc_val, exc_tb)
        split_lines = tuple(
            line.rstrip()
            for chunk in raw_lines
            for line in chunk.splitlines()
            if line.strip()
        )
        return headline, split_lines

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        self.records.append(
            TestExecutionResult(
                metadata=extract_test_metadata(test),
                status="PASS",
                duration_ms=self._elapsed_ms(),
            )
        )

    def addFailure(self, test: unittest.TestCase, err: Any) -> None:
        super().addFailure(test, err)
        headline, tb_lines = self._format_exc(err)
        self.records.append(
            TestExecutionResult(
                metadata=extract_test_metadata(test),
                status="FAIL",
                duration_ms=self._elapsed_ms(),
                failure_headline=headline,
                traceback_lines=tb_lines,
            )
        )

    def addError(self, test: unittest.TestCase, err: Any) -> None:
        super().addError(test, err)
        headline, tb_lines = self._format_exc(err)
        self.records.append(
            TestExecutionResult(
                metadata=extract_test_metadata(test),
                status="ERROR",
                duration_ms=self._elapsed_ms(),
                failure_headline=headline,
                traceback_lines=tb_lines,
            )
        )

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        self.records.append(
            TestExecutionResult(
                metadata=extract_test_metadata(test),
                status="SKIP",
                duration_ms=self._elapsed_ms(),
                failure_headline=reason,
            )
        )


def _load_filtered_cases(
    subsystem_filter: str = "",
    query: str = "",
) -> list[unittest.TestCase]:
    """Discover all unit tests in `tests/` matching optional subsystem or name filters."""
    tests_dir = Path(__file__).resolve().parent
    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=str(tests_dir),
        pattern="test_*.py",
        top_level_dir=str(REPO_ROOT),
    )
    all_cases = _iter_test_cases(suite)
    sub_norm = subsystem_filter.strip().lower()
    q_norm = query.strip().lower()

    filtered: list[unittest.TestCase] = []
    for case in all_cases:
        meta = extract_test_metadata(case)
        if sub_norm and meta.subsystem.lower() != sub_norm:
            continue
        if q_norm and (
            q_norm not in meta.test_id.lower()
            and q_norm not in meta.short_name.lower()
            and q_norm not in meta.summary.lower()
            and not any(q_norm in t.lower() for t in meta.targets)
        ):
            continue
        filtered.append(case)
    return filtered


def discover_test_catalogue(
    subsystem_filter: str = "",
    query: str = "",
) -> tuple[TestCaseMetadata, ...]:
    """Return metadata for all matching unit tests without running them."""
    cases = _load_filtered_cases(subsystem_filter=subsystem_filter, query=query)
    return tuple(extract_test_metadata(case) for case in cases)


def find_tests_for_symbol(target_path: str) -> tuple[TestCaseMetadata, ...]:
    """Find all unit tests whose `@targets(...)` cover `target_path` (or its module)."""
    info = inspect_symbol(target_path)
    canonical = info.target_path
    matches: list[TestCaseMetadata] = []
    for meta in discover_test_catalogue():
        if any(
            t == canonical
            or t.startswith(f"{canonical}.")
            or canonical.startswith(f"{t}.")
            for t in meta.targets
        ):
            matches.append(meta)
    return tuple(matches)


def run_test_suite(
    subsystem_filter: str = "",
    query: str = "",
) -> SuiteExecutionReport:
    """Execute matching unit tests in memory and return a `SuiteExecutionReport`."""
    cases = _load_filtered_cases(subsystem_filter=subsystem_filter, query=query)
    suite = unittest.TestSuite(cases)
    collector = _StructuredTestResult()
    t0 = time.perf_counter()
    suite.run(collector)
    total_ms = (time.perf_counter() - t0) * 1000.0

    results = tuple(collector.records)
    passed = sum(1 for r in results if r.status == "PASS")
    failed = sum(1 for r in results if r.status == "FAIL")
    errored = sum(1 for r in results if r.status == "ERROR")
    skipped = sum(1 for r in results if r.status == "SKIP")

    return SuiteExecutionReport(
        results=results,
        passed=passed,
        failed=failed,
        errored=errored,
        skipped=skipped,
        total_duration_ms=total_ms,
    )


def trace_command_parse(raw_command: str) -> CallTraceReport:
    """Trace `parse_command(raw_command)` to expose its Python & stdlib workings."""
    return trace_callable(
        parse_command,
        raw_command,
        label=f'parse_command({raw_command!r})',
    )


# --- TUI-Ready OverlayEvent Builders (consumable directly by TerminalRenderer) ---


def _truncate_to_width(text: str, max_cols: int) -> str:
    """Truncate `text` with '...' if its terminal display width exceeds `max_cols`."""
    if display_width(text) <= max_cols:
        return text
    if max_cols <= 3:
        return "." * max(0, max_cols)
    limit = max_cols - 3
    out: list[str] = []
    used = 0
    for ch in text:
        w = display_width(ch)
        if used + w > limit:
            break
        out.append(ch)
        used += w
    return "".join(out) + "..."


def _split_overlong_token(token: str, max_tok_width: int) -> list[str]:
    """Break a single space-free identifier token (on '.'/'_'/'(' or hard width) to fit TUI boxes."""
    if display_width(token) <= max_tok_width:
        return [token]
    parts: list[str] = []
    remaining = token
    while display_width(remaining) > max_tok_width:
        # Prefer breaking right after '.', '_', '(', or '/' within max_tok_width.
        best_idx = 0
        cols = 0
        limit_idx = 0
        for idx, ch in enumerate(remaining):
            w = display_width(ch)
            if cols + w > max_tok_width:
                break
            cols += w
            limit_idx = idx + 1
            if ch in (".", "_", "(", "/", ":"):
                best_idx = idx + 1
        cut = best_idx if best_idx >= max(4, limit_idx // 3) else max(1, limit_idx)
        parts.append(remaining[:cut])
        remaining = remaining[cut:]
    if remaining:
        parts.append(remaining)
    return parts


def _fit_line_tokens(line: str, inner_width: int) -> str:
    """Ensure no single unbroken identifier token exceeds `inner_width` inside a TUI frame."""
    if display_width(line) <= inner_width:
        return line
    max_tok = max(8, inner_width - 2)
    leading = len(line) - len(line.lstrip(" "))
    prefix = " " * min(leading, max(0, inner_width // 4))
    words = line.strip().split(" ")
    rebuilt: list[str] = []
    for word in words:
        rebuilt.extend(_split_overlong_token(word, max_tok))
    return prefix + " ".join(rebuilt)


def _make_tui_overlay(
    title: str,
    lines: list[str],
    footer: str,
    width: int = 78,
) -> OverlayEvent:
    """Build an `OverlayEvent` guaranteed not to overflow `TerminalRenderer` at `width`."""
    clamped = max(40, min(100, width))
    inner_width = clamped - 4
    safe_title = _truncate_to_width(title, clamped - 8)
    safe_footer = _truncate_to_width(footer, inner_width)
    safe_lines = tuple(_fit_line_tokens(line, inner_width) for line in lines)
    return OverlayEvent(title=safe_title, lines=safe_lines, footer=safe_footer)


def build_suite_overlay(
    report: SuiteExecutionReport,
    include_tests: bool = False,
    width: int = 78,
) -> OverlayEvent:
    """Format a `SuiteExecutionReport` as a `zhengming.events.OverlayEvent`."""
    verdict = "ALL PASSED" if report.all_passed else "ISSUES DETECTED"
    lines: list[str] = [
        f"Status:   {verdict} ({report.passed}/{report.total} passed, "
        f"{report.failed} failed, {report.errored} errors)",
        f"Duration: {report.total_duration_ms:.1f} ms",
        "",
        "SUBSYSTEM SUMMARY:",
    ]

    for sub_name, items in report.by_subsystem().items():
        sub_pass = sum(1 for r in items if r.status == "PASS")
        stdlib_mods = sorted(
            {
                sym.split(".")[0]
                for r in items
                for sym in r.metadata.stdlib_origins
            }
        )
        stdlib_tag = ", ".join(stdlib_mods) if stdlib_mods else "builtins only"
        badge = "[OK]" if sub_pass == len(items) else "[!!]"
        lines.append(
            f"  {badge} {sub_name:<10} {sub_pass}/{len(items)} passed | stdlib: {stdlib_tag}"
        )

    failures = [r for r in report.results if r.status in ("FAIL", "ERROR")]
    if failures:
        lines.append("")
        lines.append("FAILURES / ERRORS:")
        for res in failures:
            lines.append(f"  [{res.status}] {res.metadata.short_name} ({res.metadata.source_location})")
            lines.append(f"    {res.failure_headline}")

    if include_tests:
        lines.append("")
        lines.append("TEST CASES:")
        for res in report.results:
            lines.append(
                f"  [{res.status}] {res.metadata.short_name} - {res.metadata.summary}"
            )

    return _make_tui_overlay(
        title="DEBUG - UNIT TEST SUITE",
        lines=lines,
        footer="Structured report (tests.runner.SuiteExecutionReport)",
        width=width,
    )


def build_test_detail_overlay(
    result: TestExecutionResult,
    width: int = 78,
) -> OverlayEvent:
    """Format a single `TestExecutionResult` with its code & stdlib lineage."""
    meta = result.metadata
    lines: list[str] = [
        f"Test:      {meta.short_name}",
        f"Subsystem: {meta.subsystem}",
        f"Status:    {result.status} ({result.duration_ms:.2f} ms)",
        f"Location:  {meta.source_location}",
        f"Purpose:   {meta.summary}",
    ]
    if result.failure_headline:
        lines.append(f"Failure:   {result.failure_headline}")

    lines.append("")
    lines.append("TESTED PROJECT TARGETS:")
    if meta.targets:
        for target_sym in meta.targets:
            try:
                info = inspect_symbol(target_sym)
                lines.append(
                    f"  - {info.target_path}{info.signature} [{info.source_file}:{info.start_line}]"
                )
            except Exception:
                lines.append(f"  - {target_sym}")
    else:
        lines.append("  (none annotated)")

    lines.append("")
    lines.append("DERIVED PYTHON STANDARD LIBRARY SYMBOLS:")
    if meta.stdlib_origins:
        for sym in meta.stdlib_origins:
            lines.append(f"  - {sym}")
    else:
        lines.append("  - (pure Python syntax / builtins only)")

    return _make_tui_overlay(
        title=f"DEBUG - TEST: {meta.short_name}",
        lines=lines,
        footer="TUI-ready test inspection card",
        width=width,
    )


def build_symbol_overlay(
    info: SymbolInspection,
    width: int = 78,
) -> OverlayEvent:
    """Format a `SymbolInspection` showing exact Python stdlib & project lineage."""
    header_sig = f"{info.target_path}{info.signature}"
    lines: list[str] = [
        f"Symbol:   {header_sig}",
        f"Kind:     {info.kind}",
        f"Source:   {info.source_file}:{info.start_line}-{info.end_line}",
    ]
    if info.base_classes:
        lines.append(f"Inherits: {' -> '.join(info.base_classes)}")
    if info.docstring:
        first_para = info.docstring.split("\n\n")[0].replace("\n", " ")
        lines.append(f"Summary:  {first_para}")

    if info.dataclass_fields:
        lines.append("")
        lines.append("DATACLASS FIELDS:")
        for fld in info.dataclass_fields:
            lines.append(f"  - {fld}")

    lines.append("")
    lines.append("PYTHON STANDARD LIBRARY ORIGINS:")
    if info.stdlib_origins or info.inherited_stdlib_origins:
        for ref in info.stdlib_origins:
            lines.append(f"  - {ref.symbol} [{ref.source_location}]")
        for ref in info.inherited_stdlib_origins:
            lines.append(f"  - {ref.symbol} [{ref.source_location}]")
    else:
        lines.append("  - (none - uses Python builtins / project code only)")

    lines.append("")
    lines.append("PROJECT MODULE DEPENDENCIES:")
    if info.project_origins:
        for ref in info.project_origins:
            lines.append(f"  - {ref.symbol} [{ref.source_location}]")
    else:
        lines.append("  - (leaf symbol - no internal project dependencies)")

    if info.builtin_names:
        lines.append("")
        lines.append(f"PYTHON BUILTINS USED: {', '.join(info.builtin_names)}")

    linked_tests = find_tests_for_symbol(info.target_path)
    lines.append("")
    lines.append(f"COVERING UNIT TESTS ({len(linked_tests)}):")
    for meta in linked_tests[:8]:
        lines.append(f"  - {meta.short_name} ({meta.source_location})")
    if len(linked_tests) > 8:
        lines.append(f"  ... and {len(linked_tests) - 8} more")

    return _make_tui_overlay(
        title=f"PYTHON LINEAGE - {info.target_path.upper()}",
        lines=lines,
        footer="Derived via stdlib inspect + ast + sys.stdlib_module_names",
        width=width,
    )


def build_trace_overlay(
    trace: CallTraceReport,
    width: int = 78,
) -> OverlayEvent:
    """Format a runtime `CallTraceReport` as a TUI-framed `OverlayEvent`."""
    stdlib_list = ", ".join(trace.stdlib_modules_touched) or "none"
    proj_list = ", ".join(trace.project_modules_touched) or "none"
    lines: list[str] = [
        f"Invocation: {trace.label}",
        f"Return ({trace.return_type}): {trace.return_repr}",
        f"Project modules: {proj_list}",
        f"Stdlib modules:  {stdlib_list}",
        "",
        "RUNTIME CALL TREE:",
    ]
    for step in trace.steps:
        prefix = "* " if step.depth == 0 else ("|  " * (step.depth - 1)) + "|-> "
        repeat = f" x{step.repeat_count}" if step.repeat_count > 1 else ""
        tag = step.source_location
        lines.append(f"{prefix}{step.qualified_name} [{tag}]{repeat}")

    return _make_tui_overlay(
        title="PYTHON CALL TRACE",
        lines=lines,
        footer="Captured via stdlib sys.setprofile",
        width=width,
    )
