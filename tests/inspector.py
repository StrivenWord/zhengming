"""Python module, standard-library lineage, and runtime call-chain inspector.

Provides pure, structured dataclasses (no direct terminal I/O) so both CLI
developer tools and a future in-game TUI `--debug` menu can inspect:
1. Where any `zhengming` module, class, or function lives and what it does.
2. Which Python standard-library modules/functions, Python builtins, and
   internal project helpers it derives from (via `inspect` + `ast`).
3. The live step-by-step Python & stdlib call tree of any game command or
   subsystem call (via `sys.setprofile`).
"""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, fields, is_dataclass
import importlib
import inspect
from pathlib import Path
import sys
import types
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parent.parent
STDLIB_NAMES: frozenset[str] = frozenset(sys.stdlib_module_names)
IGNORED_BUILTINS: frozenset[str] = frozenset({"True", "False", "None"})


@dataclass(frozen=True)
class OriginReference:
    """Single external or internal dependency referenced by a code target."""

    symbol: str
    origin_kind: str  # "stdlib", "stdlib-builtin", "project", or "python-builtin"
    module_name: str
    source_location: str
    summary: str = ""


@dataclass(frozen=True)
class SymbolInspection:
    """Structured static analysis of a project module, class, or callable."""

    target_path: str
    kind: str  # "module", "dataclass", "class", "function", "method", "property", "object"
    signature: str
    source_file: str
    start_line: int
    end_line: int
    docstring: str
    base_classes: tuple[str, ...] = ()
    dataclass_fields: tuple[str, ...] = ()
    stdlib_origins: tuple[OriginReference, ...] = ()
    inherited_stdlib_origins: tuple[OriginReference, ...] = ()
    project_origins: tuple[OriginReference, ...] = ()
    builtin_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class CallStep:
    """Single node in a runtime execution trace, with consecutive repeats folded."""

    depth: int
    qualified_name: str
    origin_kind: str  # "project", "stdlib", "stdlib-builtin", or "method/builtin"
    module_name: str
    source_location: str
    repeat_count: int = 1


@dataclass(frozen=True)
class CallTraceReport:
    """Structured result and folded call tree from tracing a callable."""

    label: str
    return_repr: str
    return_type: str
    steps: tuple[CallStep, ...]
    stdlib_modules_touched: tuple[str, ...]
    project_modules_touched: tuple[str, ...]


@dataclass
class _ModuleAstIndex:
    """Cached AST and import symbol table for a project source file."""

    tree: ast.Module
    imports: dict[str, tuple[str, str | None]]  # local_name -> (module_name, imported_attr)
    local_defs: dict[str, int]  # local_name -> lineno


_AST_CACHE: dict[Path, _ModuleAstIndex] = {}
_SYMBOL_CACHE: dict[str, SymbolInspection] = {}


def _first_doc_line(obj: Any) -> str:
    """Return the clean one-line summary from an object's docstring, if any."""
    if obj is None:
        return ""
    doc = inspect.getdoc(obj)
    if not doc:
        return ""
    return doc.splitlines()[0].strip()


def _format_repo_path(path_str: str | None, lineno: int = 0) -> str:
    """Format a file path relative to the `zhengming` repo root when possible."""
    if not path_str:
        return "built-in"
    try:
        rel = Path(path_str).resolve().relative_to(REPO_ROOT)
        base = rel.as_posix()
    except ValueError:
        base = Path(path_str).name
    return f"{base}:{lineno}" if lineno > 0 else base


def _classify_module(module_name: str) -> tuple[str, str]:
    """Return `(origin_kind, source_location)` for a dotted module name."""
    if not module_name or module_name == "builtins":
        return "python-builtin", "Python builtins"
    root = module_name.split(".")[0]
    if root == "zhengming":
        mod = sys.modules.get(module_name)
        if mod is None:
            try:
                mod = importlib.import_module(module_name)
            except Exception:
                mod = None
        mod_file = getattr(mod, "__file__", None) if mod else None
        return "project", _format_repo_path(mod_file)
    if root in STDLIB_NAMES:
        mod = sys.modules.get(module_name)
        if mod is None:
            try:
                mod = importlib.import_module(module_name)
            except Exception:
                mod = None
        mod_file = getattr(mod, "__file__", None) if mod else None
        if mod_file and mod_file.endswith(".py"):
            return "stdlib", f"stdlib/{Path(mod_file).name}"
        return "stdlib-builtin", f"stdlib (C/builtin: {root})"
    return "external", module_name


def _resolve_live_symbol(module_name: str, attr_name: str | None) -> tuple[Any, str]:
    """Attempt to resolve `(live_obj, location_override)` for an imported symbol."""
    try:
        mod = importlib.import_module(module_name)
    except Exception:
        return None, ""
    if not attr_name:
        return mod, ""
    target = getattr(mod, attr_name, None)
    if target is None:
        return mod, ""
    unwrapped = inspect.unwrap(target) if callable(target) else target
    if isinstance(unwrapped, property) and unwrapped.fget is not None:
        unwrapped = unwrapped.fget
    try:
        src_file = inspect.getsourcefile(unwrapped)
        _, lineno = inspect.getsourcelines(unwrapped)
        if module_name.split(".")[0] == "zhengming" and src_file:
            return target, _format_repo_path(src_file, lineno)
    except (OSError, TypeError):
        pass
    return target, ""


def _get_module_ast_index(path: Path) -> _ModuleAstIndex:
    """Parse and cache import mappings and top-level definitions for a file."""
    resolved = path.resolve()
    cached = _AST_CACHE.get(resolved)
    if cached is not None:
        return cached

    source = resolved.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(resolved))
    imports: dict[str, tuple[str, str | None]] = {}
    local_defs: dict[str, int] = {}

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                taught_mod = alias.name if alias.asname else alias.name.split(".")[0]
                imports[bound] = (taught_mod, None)
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            if node.level > 0 and not mod_name:
                mod_name = "zhengming"
            elif node.level > 0 and mod_name:
                mod_name = f"zhengming.{mod_name}"
            if mod_name == "__future__":
                continue
            for alias in node.names:
                bound = alias.asname or alias.name
                imports[bound] = (mod_name, alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local_defs[node.name] = node.lineno
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    local_defs[target.id] = node.lineno
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            local_defs[node.target.id] = node.lineno

    index = _ModuleAstIndex(tree=tree, imports=imports, local_defs=local_defs)
    _AST_CACHE[resolved] = index
    return index


def _find_ast_node_at_line(tree: ast.AST, start_line: int, name: str) -> ast.AST | None:
    """Locate a function or class AST node matching `name` near `start_line`."""
    candidates: list[tuple[int, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                first_line = node.lineno
                if node.decorator_list:
                    first_line = min(first_line, *(d.lineno for d in node.decorator_list))
                candidates.append((abs(first_line - start_line), node))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[0][1]


def resolve_target(target: str | Any) -> tuple[str, Any]:
    """Resolve a dotted string path (or live Python object) to `(canonical_path, obj)`."""
    if not isinstance(target, str):
        mod = inspect.getmodule(target)
        mod_name = mod.__name__ if mod else ""
        qual = getattr(target, "__qualname__", getattr(target, "__name__", type(target).__name__))
        if isinstance(target, types.ModuleType):
            return target.__name__, target
        canonical = f"{mod_name}.{qual}" if mod_name else qual
        return canonical, target

    cleaned = target.strip()
    if not cleaned:
        raise ValueError("Target symbol path cannot be empty.")

    # Allow shorthand like "parser.parse_command" -> "zhengming.parser.parse_command".
    candidates = [cleaned]
    if not cleaned.startswith("zhengming") and not cleaned.startswith("tests"):
        candidates.insert(0, f"zhengming.{cleaned}")

    for candidate in candidates:
        parts = candidate.split(".")
        for split_idx in range(len(parts), 0, -1):
            mod_part = ".".join(parts[:split_idx])
            try:
                obj: Any = importlib.import_module(mod_part)
            except ImportError:
                continue
            valid = True
            for attr in parts[split_idx:]:
                if hasattr(obj, attr):
                    obj = getattr(obj, attr)
                else:
                    valid = False
                    break
            if valid:
                return candidate, obj

    raise LookupError(f"Could not resolve symbol '{target}'.")


def inspect_symbol(target: str | Any, _depth: int = 0) -> SymbolInspection:
    """Inspect a `zhengming` module, class, method, or function and its stdlib lineage."""
    canonical_path, obj = resolve_target(target)
    if _depth == 0 and canonical_path in _SYMBOL_CACHE:
        return _SYMBOL_CACHE[canonical_path]

    # Unwrap properties or decorated functions when locating source lines.
    inspect_obj = obj
    if isinstance(obj, property) and obj.fget is not None:
        kind = "property"
        inspect_obj = obj.fget
    elif isinstance(obj, types.ModuleType):
        kind = "module"
    elif isinstance(obj, type):
        kind = "dataclass" if is_dataclass(obj) else "class"
    elif inspect.ismethod(obj) or (
        inspect.isfunction(obj) and "." in getattr(obj, "__qualname__", "")
    ):
        kind = "method"
    elif inspect.isfunction(obj):
        kind = "function"
    else:
        kind = "object"

    unwrapped = inspect.unwrap(inspect_obj) if callable(inspect_obj) else inspect_obj
    mod = obj if isinstance(obj, types.ModuleType) else inspect.getmodule(unwrapped)
    mod_name = mod.__name__ if mod else ""

    signature = ""
    if callable(inspect_obj) and not isinstance(obj, types.ModuleType):
        try:
            signature = str(inspect.signature(inspect_obj))
        except (TypeError, ValueError):
            signature = ""

    src_file_raw = None
    start_line = 1
    end_line = 1
    try:
        src_file_raw = inspect.getsourcefile(unwrapped)
        if isinstance(obj, types.ModuleType) and src_file_raw:
            line_count = len(Path(src_file_raw).read_text(encoding="utf-8").splitlines())
            start_line = 1
            end_line = max(1, line_count)
        else:
            src_lines, start_line = inspect.getsourcelines(unwrapped)
            end_line = start_line + max(0, len(src_lines) - 1)
    except (OSError, TypeError):
        pass

    base_classes: tuple[str, ...] = ()
    dc_fields: tuple[str, ...] = ()
    if isinstance(obj, type):
        base_classes = tuple(
            f"{cls.__module__}.{cls.__qualname__}"
            if cls.__module__ != "builtins"
            else cls.__qualname__
            for cls in obj.__mro__[1:]
        )
        if is_dataclass(obj):
            dc_fields = tuple(f"{f.name}: {f.type}" for f in fields(obj))

    stdlib_refs: dict[str, OriginReference] = {}
    project_refs: dict[str, OriginReference] = {}
    used_builtins: set[str] = set()

    if is_dataclass(obj):
        stdlib_refs["dataclasses.dataclass"] = OriginReference(
            symbol="dataclasses.dataclass",
            origin_kind="stdlib",
            module_name="dataclasses",
            source_location="stdlib/dataclasses.py",
            summary="Synthesizes __init__, __repr__, and __eq__ on decorated classes.",
        )

    if src_file_raw and Path(src_file_raw).exists():
        src_path = Path(src_file_raw)
        ast_index = _get_module_ast_index(src_path)
        if isinstance(obj, types.ModuleType):
            subtree: ast.AST = ast_index.tree
            own_name = ""
        else:
            node_name = getattr(unwrapped, "__name__", "")
            found_node = _find_ast_node_at_line(ast_index.tree, start_line, node_name)
            subtree = found_node if found_node is not None else ast_index.tree
            own_name = node_name

        def record_ref(mod_target: str, attr_target: str | None) -> None:
            origin_kind, loc = _classify_module(mod_target)
            live_sym, precise_loc = _resolve_live_symbol(mod_target, attr_target)
            full_sym = f"{mod_target}.{attr_target}" if attr_target else mod_target
            if full_sym == canonical_path:
                return
            ref = OriginReference(
                symbol=full_sym,
                origin_kind=origin_kind,
                module_name=mod_target,
                source_location=precise_loc or loc,
                summary=_first_doc_line(live_sym),
            )
            if origin_kind in ("stdlib", "stdlib-builtin"):
                stdlib_refs[full_sym] = ref
            elif origin_kind == "project":
                project_refs[full_sym] = ref

        # When inspecting a whole module, include all of its explicit imports directly.
        if isinstance(obj, types.ModuleType):
            for imp_mod, imp_attr in ast_index.imports.values():
                record_ref(imp_mod, imp_attr)

        # Walk the target AST node for module.attr accesses and direct name uses.
        attr_bound_roots: set[int] = set()
        for node in ast.walk(subtree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                root_name = node.value.id
                if root_name in ast_index.imports:
                    imp_mod, imp_attr = ast_index.imports[root_name]
                    attr_bound_roots.add(id(node.value))
                    if imp_attr is None:
                        record_ref(imp_mod, node.attr)
                    else:
                        record_ref(imp_mod, imp_attr)

        for node in ast.walk(subtree):
            if isinstance(node, ast.Name) and id(node) not in attr_bound_roots:
                ident = node.id
                if ident == own_name:
                    continue
                if ident in ast_index.imports:
                    imp_mod, imp_attr = ast_index.imports[ident]
                    record_ref(imp_mod, imp_attr)
                elif (
                    not isinstance(obj, types.ModuleType)
                    and mod_name
                    and ident in ast_index.local_defs
                ):
                    def_line = ast_index.local_defs[ident]
                    live_local = getattr(mod, ident, None) if mod else None
                    full_local = f"{mod_name}.{ident}"
                    project_refs[full_local] = OriginReference(
                        symbol=full_local,
                        origin_kind="project",
                        module_name=mod_name,
                        source_location=_format_repo_path(src_file_raw, def_line),
                        summary=_first_doc_line(live_local),
                    )
                elif ident not in IGNORED_BUILTINS and hasattr(builtins, ident):
                    used_builtins.add(ident)

    inherited_stdlib: dict[str, OriginReference] = {}
    if _depth == 0 and not isinstance(obj, types.ModuleType):
        for proj_ref in project_refs.values():
            try:
                sub_info = inspect_symbol(proj_ref.symbol, _depth=1)
                for sref in sub_info.stdlib_origins:
                    if sref.symbol not in stdlib_refs and sref.symbol not in inherited_stdlib:
                        via_short = proj_ref.symbol.split(".")[-1]
                        inherited_stdlib[sref.symbol] = OriginReference(
                            symbol=sref.symbol,
                            origin_kind=sref.origin_kind,
                            module_name=sref.module_name,
                            source_location=f"{sref.source_location} via {via_short}",
                            summary=sref.summary,
                        )
            except Exception:
                continue

    result = SymbolInspection(
        target_path=canonical_path,
        kind=kind,
        signature=signature,
        source_file=_format_repo_path(src_file_raw),
        start_line=start_line,
        end_line=end_line,
        docstring=inspect.getdoc(inspect_obj) or "",
        base_classes=base_classes,
        dataclass_fields=dc_fields,
        stdlib_origins=tuple(sorted(stdlib_refs.values(), key=lambda r: r.symbol)),
        inherited_stdlib_origins=tuple(
            sorted(inherited_stdlib.values(), key=lambda r: r.symbol)
        ),
        project_origins=tuple(sorted(project_refs.values(), key=lambda r: r.symbol)),
        builtin_names=tuple(sorted(used_builtins)),
    )
    if _depth == 0:
        _SYMBOL_CACHE[canonical_path] = result
    return result


def trace_callable(
    func: Callable[..., Any],
    *args: Any,
    label: str = "",
    max_steps: int = 80,
    **kwargs: Any,
) -> CallTraceReport:
    """Execute `func(*args, **kwargs)` under `sys.setprofile` and record its call tree.

    Captures every internal `zhengming.*` function call alongside boundary calls
    into Python's standard library and C builtins, folding consecutive identical
    leaf calls (such as per-character width checks) so traces fit cleanly in a TUI.
    """
    raw_steps: list[CallStep] = []
    stdlib_touched: set[str] = set()
    project_touched: set[str] = set()
    active_project_frames: list[types.FrameType] = []

    def append_step(
        depth: int,
        qual: str,
        origin_kind: str,
        mod_name: str,
        location: str,
    ) -> None:
        if raw_steps:
            prev = raw_steps[-1]
            if (
                prev.depth == depth
                and prev.qualified_name == qual
                and prev.source_location == location
            ):
                raw_steps[-1] = CallStep(
                    depth=prev.depth,
                    qualified_name=prev.qualified_name,
                    origin_kind=prev.origin_kind,
                    module_name=prev.module_name,
                    source_location=prev.source_location,
                    repeat_count=prev.repeat_count + 1,
                )
                return
        if len(raw_steps) < max_steps:
            raw_steps.append(
                CallStep(
                    depth=depth,
                    qualified_name=qual,
                    origin_kind=origin_kind,
                    module_name=mod_name,
                    source_location=location,
                )
            )

    def profiler(frame: types.FrameType, event: str, arg: Any) -> None:
        if event == "call":
            mod_name = str(frame.f_globals.get("__name__", ""))
            root = mod_name.split(".")[0] if mod_name else ""
            if root == "zhengming":
                depth = len(active_project_frames)
                active_project_frames.append(frame)
                project_touched.add(mod_name)
                code = frame.f_code
                qual = getattr(code, "co_qualname", code.co_name)
                if code.co_filename == "<string>" and "__create_fn__" in qual:
                    self_obj = frame.f_locals.get("self")
                    cls_name = type(self_obj).__qualname__ if self_obj is not None else "dataclass"
                    fn_name = code.co_name
                    stdlib_touched.add("dataclasses")
                    append_step(
                        depth,
                        f"{mod_name}.{cls_name}.{fn_name}",
                        "stdlib",
                        "dataclasses",
                        "stdlib dataclasses (@dataclass synthesized)",
                    )
                else:
                    loc = _format_repo_path(code.co_filename, code.co_firstlineno)
                    append_step(depth, f"{mod_name}.{qual}", "project", mod_name, loc)
            elif active_project_frames and root in STDLIB_NAMES:
                # Record the boundary entry from project code into a stdlib module.
                caller_mod = str(
                    frame.f_back.f_globals.get("__name__", "") if frame.f_back else ""
                )
                if caller_mod.startswith("zhengming"):
                    stdlib_touched.add(root)
                    code = frame.f_code
                    qual = getattr(code, "co_qualname", code.co_name)
                    origin_kind, loc = _classify_module(mod_name)
                    append_step(
                        len(active_project_frames),
                        f"{mod_name}.{qual}",
                        origin_kind,
                        mod_name,
                        loc,
                    )
        elif event == "return":
            if active_project_frames and active_project_frames[-1] is frame:
                active_project_frames.pop()
        elif event == "c_call" and active_project_frames:
            caller_mod = str(frame.f_globals.get("__name__", ""))
            if caller_mod.startswith("zhengming"):
                c_mod = getattr(arg, "__module__", "") or ""
                c_qual = getattr(arg, "__qualname__", getattr(arg, "__name__", ""))
                if c_mod and c_mod != "builtins" and c_mod.split(".")[0] in STDLIB_NAMES:
                    root = c_mod.split(".")[0]
                    stdlib_touched.add(root)
                    append_step(
                        len(active_project_frames),
                        f"{c_mod}.{c_qual}",
                        "stdlib-builtin",
                        c_mod,
                        f"stdlib (C/builtin: {root})",
                    )
                elif c_qual.startswith(("str.translate", "dict.", "set.", "list.")) and c_qual == "str.translate":
                    append_step(
                        len(active_project_frames),
                        c_qual,
                        "python-builtin",
                        "builtins",
                        "Python builtins (str)",
                    )

    previous_profiler = sys.getprofile()
    sys.setprofile(profiler)
    try:
        result = func(*args, **kwargs)
    finally:
        sys.setprofile(previous_profiler)

    call_label = label or getattr(func, "__qualname__", getattr(func, "__name__", "callable"))
    return CallTraceReport(
        label=call_label,
        return_repr=repr(result),
        return_type=type(result).__qualname__,
        steps=tuple(raw_steps),
        stdlib_modules_touched=tuple(sorted(stdlib_touched)),
        project_modules_touched=tuple(sorted(project_touched)),
    )
