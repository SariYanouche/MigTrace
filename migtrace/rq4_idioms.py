"""Kotlin idiomaticity, J2K mechanical smell, structural, and bugfix-diff analyzer for RQ4.

Uses `tree-sitter` (`tree-sitter-kotlin` + `tree-sitter-java`) when available to extract
syntax-accurate AST counts (ignoring comments and string literals), with a deterministic
nested-comment & string-aware fallback tokenizer so offline unit tests and environments
without native tree-sitter wheels produce consistent metrics.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Optional tree-sitter acceleration (enabled on Colab)
_TS_KOTLIN_PARSER = None
_TS_JAVA_PARSER = None
try:
    import tree_sitter  # type: ignore
    import tree_sitter_kotlin  # type: ignore
    import tree_sitter_java  # type: ignore

    _TS_KOTLIN_PARSER = tree_sitter.Parser(tree_sitter.Language(tree_sitter_kotlin.language()))
    _TS_JAVA_PARSER = tree_sitter.Parser(tree_sitter.Language(tree_sitter_java.language()))
except Exception:
    _TS_KOTLIN_PARSER = None
    _TS_JAVA_PARSER = None


def has_tree_sitter() -> bool:
    return _TS_KOTLIN_PARSER is not None and _TS_JAVA_PARSER is not None


def _strip_comments_and_strings(src: str, is_kotlin: bool = True) -> Tuple[str, int]:
    """Strip comments (supporting Kotlin nested /* /* */ */) and string/char literals.

    Returns (cleaned_code, string_template_count).
    String literals are replaced with empty quotes "" so surrounding syntax stays valid,
    and Kotlin string interpolations ($ident / ${expr}) are counted accurately before stripping.
    """
    out: List[str] = []
    n = len(src)
    i = 0
    tpl_count = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        # Line comment //
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue

        # Block comment /* ... */ (nested in Kotlin)
        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if is_kotlin and src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
            continue

        # Kotlin triple-quoted raw string """..."""
        if is_kotlin and src[i : i + 3] == '"""':
            i += 3
            start = i
            while i < n and src[i : i + 3] != '"""':
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            lit = src[start:i]
            tpl_count += len(re.findall(r"(?<!\$)\$(?:\{|[A-Za-z_]\w*)", lit))
            i = min(n, i + 3)
            out.append('""')
            continue

        # Normal double-quoted string
        if ch == '"':
            i += 1
            buf: List[str] = []
            while i < n and src[i] != '"':
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == "\n":
                    out.append("\n")
                    break
                buf.append(src[i])
                i += 1
            if is_kotlin and buf:
                lit = "".join(buf)
                tpl_count += len(re.findall(r"\$(?:\{|[A-Za-z_]\w*)", lit))
            if i < n and src[i] == '"':
                i += 1
            out.append('""')
            continue

        # Char literal
        if ch == "'":
            i += 1
            while i < n and src[i] != "'":
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == "\n":
                    out.append("\n")
                    break
                i += 1
            if i < n and src[i] == "'":
                i += 1
            out.append("''")
            continue

        out.append(ch)
        i += 1
    return "".join(out), tpl_count


def _count_sloc(cleaned_code: str) -> int:
    return sum(1 for ln in cleaned_code.splitlines() if ln.strip())


def _walk_ts_types(root) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        t = node.type
        counts[t] = counts.get(t, 0) + 1
        stack.extend(node.children)
    return counts


ASSERTION_RE = re.compile(
    r"\b(assert[A-Z]\w*|assertThat|assertEquals|assertNotEquals|assertTrue|assertFalse|"
    r"assertNull|assertNotNull|assertThrows|assertFailsWith|assertIs|verify|coVerify|"
    r"expect|shouldBe|shouldEqual|shouldNotBe|shouldThrow|fail)\s*\(",
)

JAVA_CLASS_RE = re.compile(r"\b(class|interface|enum|record)\s+[A-Z]\w*")
JAVA_METHOD_RE = re.compile(
    r"(?:^|\n)\s*(?:@\w+(?:\([^)]*\))?\s*)*(?:(?:public|protected|private|static|final|abstract|synchronized|native|default)\s+)*"
    r"(?:<[^>]+>\s+)?[\w<>\[\]?.,\s]+\s+([a-z_]\w*)\s*\([^;{}]*\)\s*(?:throws\s+[\w.,\s]+)?\{",
)


def analyze_java_source(src: str) -> Dict[str, Any]:
    """Extract structural & test-assertion baseline metrics from a Java file."""
    cleaned, _ = _strip_comments_and_strings(src or "", is_kotlin=False)
    sloc = _count_sloc(cleaned)
    assertions = len(ASSERTION_RE.findall(cleaned))

    if _TS_JAVA_PARSER is not None:
        tree = _TS_JAVA_PARSER.parse((src or "").encode("utf-8", errors="replace"))
        tc = _walk_ts_types(tree.root_node)
        class_cnt = (
            tc.get("class_declaration", 0)
            + tc.get("interface_declaration", 0)
            + tc.get("enum_declaration", 0)
            + tc.get("record_declaration", 0)
        )
        method_cnt = tc.get("method_declaration", 0) + tc.get("constructor_declaration", 0)
        parse_errors = tc.get("ERROR", 0)
    else:
        class_cnt = len(JAVA_CLASS_RE.findall(cleaned))
        method_cnt = len(JAVA_METHOD_RE.findall(cleaned))
        parse_errors = 0

    return {
        "java_sloc": int(sloc),
        "java_class_count": int(class_cnt),
        "java_method_count": int(method_cnt),
        "java_test_assertion_count": int(assertions),
        "java_parse_errors": int(parse_errors),
    }


# --- Kotlin J2K Smell & Idiom Patterns (applied to comment/string-stripped code) ---
KT_NOT_NULL_RE = re.compile(r"!!")
KT_LATEINIT_RE = re.compile(r"\blateinit\s+var\b")
KT_VAL_RE = re.compile(r"\bval\b")
KT_VAR_RE = re.compile(r"\bvar\b")
KT_GETTER_SETTER_RE = re.compile(r"\bfun\s+(?:get[A-Z]\w*\s*\(\s*\)|set[A-Z]\w*\s*\([^,)]+\))")
KT_JAVA_REMNANT_RE = re.compile(
    r"\b(ArrayList|HashMap|HashSet|LinkedList|TreeMap|TreeSet|ConcurrentHashMap|Vector|Hashtable|"
    r"Collections\.\w+|Arrays\.\w+|Objects\.equals|Objects\.requireNonNull|String\.format)\b"
)
KT_EXPLICIT_NULL_RE = re.compile(r"[!=]=\s*null\b|\bnull\s*[!=]=")
KT_JVM_INTEROP_RE = re.compile(r"@Jvm(?:Static|Field|Overloads|Name|Synthetic|Wildcard|SuppressWildcards)|@Throws\b")
KT_REDUNDANT_SEMI_RE = re.compile(r";\s*(?:$|\n)")
KT_UNSAFE_CAST_RE = re.compile(r"(?<!import\s)\bas\s+(?!\?)[A-Z]\w*")

KT_DATA_CLASS_RE = re.compile(r"\bdata\s+class\b")
KT_SEALED_RE = re.compile(r"\bsealed\s+(?:class|interface)\b")
KT_COMPANION_RE = re.compile(r"\bcompanion\s+object\b")
KT_NAMED_OBJECT_RE = re.compile(r"(?<!companion\s)\bobject\s+[A-Z]\w*")
KT_WHEN_RE = re.compile(r"\bwhen\s*(?:\(|\{)")
KT_SAFE_CALL_RE = re.compile(r"\?\.")
KT_ELVIS_RE = re.compile(r"\?:")
KT_SAFE_CAST_RE = re.compile(r"\bas\?")
KT_SCOPE_FN_RE = re.compile(r"(?:\.(?:let|apply|also|run)\s*[\{\(]|\bwith\s*\()")
KT_PIPELINE_RE = re.compile(
    r"\.(?:map|mapNotNull|mapIndexed|filter|filterNot|filterNotNull|flatMap|forEach|forEachIndexed|"
    r"any|all|none|firstOrNull|lastOrNull|find|singleOrNull|associate|associateBy|associateWith|"
    r"groupBy|fold|reduce|partition|sortedBy|sortedByDescending|takeIf|takeUnless|joinToString)\s*[\{\(]"
)
KT_EXT_FN_RE = re.compile(r"\bfun\s+(?:<[^>]+>\s+)?[A-Z][\w<>?,\s]*\.[a-z_]\w*\s*\(")
KT_SUSPEND_RE = re.compile(r"\bsuspend\s+fun\b")
KT_NULLABLE_TYPE_RE = re.compile(r":\s*[A-Z]\w*(?:<[^>\n]+>)?\?")
KT_EXPR_BODY_RE = re.compile(r"\bfun\s+(?:<[^>]+>\s+)?[\w.]+\s*\([^)\n]*\)\s*(?::\s*[^=\n{]+)?=\s*(?!=)")
KT_PRIMARY_CTOR_RE = re.compile(r"\bclass\s+[A-Z]\w*(?:<[^>]+>)?\s*(?:private\s+|internal\s+|protected\s+)?(?:constructor\s*)?\(([^)]*)\)", re.DOTALL)
KT_DEFAULT_PARAM_RE = re.compile(r"\b(?:fun\s+[\w.<>]+\s*|class\s+[A-Z]\w*(?:<[^>]+>)?\s*(?:constructor\s*)?)\(([^)]*)\)", re.DOTALL)
KT_CLASS_RE = re.compile(r"\b(?:class|interface|object)\s+[A-Z]\w*")
KT_FUN_RE = re.compile(r"\bfun\s+(?:<[^>]+>\s+)?[\w.]+\s*\(")


def analyze_kotlin_source(src: str) -> Dict[str, Any]:
    """Extract Kotlin idiomaticity, J2K mechanical smells, and structural metrics."""
    cleaned, string_tpl_count = _strip_comments_and_strings(src or "", is_kotlin=True)
    sloc = _count_sloc(cleaned)
    kloc = max(sloc / 1000.0, 0.001)

    # AST counts from tree-sitter-kotlin when available
    parse_errors = 0
    if _TS_KOTLIN_PARSER is not None:
        tree = _TS_KOTLIN_PARSER.parse((src or "").encode("utf-8", errors="replace"))
        tc = _walk_ts_types(tree.root_node)
        class_cnt = tc.get("class_declaration", 0) + tc.get("object_declaration", 0)
        fn_cnt = tc.get("function_declaration", 0)
        when_cnt = tc.get("when_expression", 0)
        parse_errors = tc.get("ERROR", 0)
    else:
        class_cnt = len(KT_CLASS_RE.findall(cleaned))
        fn_cnt = len(KT_FUN_RE.findall(cleaned))
        when_cnt = len(KT_WHEN_RE.findall(cleaned))

    # J2K / Java-in-Kotlin mechanical smells
    not_null = len(KT_NOT_NULL_RE.findall(cleaned))
    lateinit = len(KT_LATEINIT_RE.findall(cleaned))
    val_cnt = len(KT_VAL_RE.findall(cleaned))
    var_cnt = len(KT_VAR_RE.findall(cleaned))
    mut_ratio = round(var_cnt / (val_cnt + var_cnt), 4) if (val_cnt + var_cnt) > 0 else 0.0
    getter_setter = len(KT_GETTER_SETTER_RE.findall(cleaned))
    java_remnant = len(KT_JAVA_REMNANT_RE.findall(cleaned))
    explicit_null = len(KT_EXPLICIT_NULL_RE.findall(cleaned))
    jvm_interop = len(KT_JVM_INTEROP_RE.findall(cleaned))
    # Exclude lines inside enum declarations before first semicolon cleanly via simple count
    redundant_semi = len(KT_REDUNDANT_SEMI_RE.findall(cleaned))
    # Avoid counting import alias `import foo.Bar as Baz`
    non_import_lines = "\n".join(ln for ln in cleaned.splitlines() if not ln.lstrip().startswith("import "))
    unsafe_cast = len(KT_UNSAFE_CAST_RE.findall(non_import_lines))

    # Idiomatic Kotlin constructs
    data_cls = len(KT_DATA_CLASS_RE.findall(cleaned))
    sealed_cnt = len(KT_SEALED_RE.findall(cleaned))
    companion_cnt = len(KT_COMPANION_RE.findall(cleaned))
    named_obj = len(KT_NAMED_OBJECT_RE.findall(cleaned))
    safe_call = len(KT_SAFE_CALL_RE.findall(cleaned))
    elvis = len(KT_ELVIS_RE.findall(cleaned))
    safe_cast = len(KT_SAFE_CAST_RE.findall(cleaned))
    scope_fn = len(KT_SCOPE_FN_RE.findall(cleaned))
    pipeline = len(KT_PIPELINE_RE.findall(cleaned))
    ext_fn = len(KT_EXT_FN_RE.findall(cleaned))
    suspend_fn = len(KT_SUSPEND_RE.findall(cleaned))
    nullable_type = len(KT_NULLABLE_TYPE_RE.findall(cleaned))
    expr_body = len(KT_EXPR_BODY_RE.findall(cleaned))
    assertions = len(ASSERTION_RE.findall(cleaned))

    primary_ctor_props = 0
    for m in KT_PRIMARY_CTOR_RE.finditer(cleaned):
        primary_ctor_props += len(re.findall(r"\b(?:val|var)\b", m.group(1)))

    default_params = 0
    for m in KT_DEFAULT_PARAM_RE.finditer(cleaned):
        # Count `=` assignments inside parameter lists (excluding `==`, `!=`, `<=`, `>=`)
        default_params += len(re.findall(r"(?<![=!<>])=(?!=)", m.group(1)))

    # Composite smell & idiom totals
    smell_total = not_null + lateinit + getter_setter + java_remnant + explicit_null + unsafe_cast
    idiom_total = (
        data_cls + sealed_cnt + named_obj + when_cnt + safe_call + elvis + safe_cast
        + scope_fn + pipeline + ext_fn + suspend_fn + expr_body + primary_ctor_props
        + default_params + string_tpl_count
    )
    # 12 distinct idiomatic families (file-level adoption breadth)
    idiom_families = sum(
        1 for v in [
            data_cls, sealed_cnt, named_obj, when_cnt, (safe_call + elvis + safe_cast),
            scope_fn, pipeline, ext_fn, suspend_fn, expr_body, primary_ctor_props,
            (default_params + string_tpl_count),
        ]
        if v > 0
    )

    return {
        "kotlin_sloc": int(sloc),
        "kotlin_class_count": int(class_cnt),
        "kotlin_fn_count": int(fn_cnt),
        "kotlin_test_assertion_count": int(assertions),
        "kotlin_parse_errors": int(parse_errors),
        # J2K / Java-in-Kotlin smells
        "not_null_assertion_count": int(not_null),
        "lateinit_var_count": int(lateinit),
        "val_count": int(val_cnt),
        "var_count": int(var_cnt),
        "mutable_var_ratio": float(mut_ratio),
        "java_getter_setter_count": int(getter_setter),
        "java_collection_remnant_count": int(java_remnant),
        "explicit_null_check_count": int(explicit_null),
        "jvm_interop_annotation_count": int(jvm_interop),
        "redundant_semicolon_count": int(redundant_semi),
        "unsafe_cast_count": int(unsafe_cast),
        # Kotlin idioms
        "data_class_count": int(data_cls),
        "sealed_type_count": int(sealed_cnt),
        "object_decl_count": int(named_obj),
        "companion_object_count": int(companion_cnt),
        "when_expr_count": int(when_cnt),
        "safe_call_count": int(safe_call),
        "elvis_count": int(elvis),
        "safe_cast_count": int(safe_cast),
        "scope_fn_count": int(scope_fn),
        "collection_pipeline_count": int(pipeline),
        "extension_fn_count": int(ext_fn),
        "default_param_count": int(default_params),
        "string_template_count": int(string_tpl_count),
        "primary_ctor_prop_count": int(primary_ctor_props),
        "suspend_fn_count": int(suspend_fn),
        "expression_body_fn_count": int(expr_body),
        "nullable_type_count": int(nullable_type),
        # Composites
        "smell_total": int(smell_total),
        "smell_per_kloc": round(smell_total / kloc, 2) if sloc > 0 else 0.0,
        "not_null_per_kloc": round(not_null / kloc, 2) if sloc > 0 else 0.0,
        "idiom_total": int(idiom_total),
        "idiom_per_kloc": round(idiom_total / kloc, 2) if sloc > 0 else 0.0,
        "idiom_variety_count": int(idiom_families),
    }


def analyze_file_pair(
    java_src: Optional[str],
    kt_day0_src: Optional[str],
    kt_day60_src: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute paired Java->Kotlin Day-0 metrics plus optional Day-0->Day-60 deltas."""
    j = analyze_java_source(java_src or "")
    k0 = analyze_kotlin_source(kt_day0_src or "")
    out: Dict[str, Any] = {**j, **k0}
    out["loc_compression_ratio"] = round(k0["kotlin_sloc"] / j["java_sloc"], 4) if j["java_sloc"] > 0 else 0.0
    out["method_preservation_ratio"] = round(k0["kotlin_fn_count"] / j["java_method_count"], 4) if j["java_method_count"] > 0 else 0.0
    out["test_assertion_delta"] = int(k0["kotlin_test_assertion_count"] - j["java_test_assertion_count"])

    if kt_day60_src is not None:
        k60 = analyze_kotlin_source(kt_day60_src)
        out["day60_analyzed"] = 1
        out["day60_kotlin_sloc"] = k60["kotlin_sloc"]
        out["day60_not_null_assertion_count"] = k60["not_null_assertion_count"]
        out["day60_not_null_per_kloc"] = k60["not_null_per_kloc"]
        out["day60_smell_per_kloc"] = k60["smell_per_kloc"]
        out["day60_idiom_per_kloc"] = k60["idiom_per_kloc"]
        out["day60_idiom_variety_count"] = k60["idiom_variety_count"]
        out["day60_mutable_var_ratio"] = k60["mutable_var_ratio"]
        out["delta_not_null_per_kloc"] = round(k60["not_null_per_kloc"] - k0["not_null_per_kloc"], 2)
        out["delta_smell_per_kloc"] = round(k60["smell_per_kloc"] - k0["smell_per_kloc"], 2)
        out["delta_idiom_per_kloc"] = round(k60["idiom_per_kloc"] - k0["idiom_per_kloc"], 2)
    else:
        out["day60_analyzed"] = 0
        out["day60_kotlin_sloc"] = None
        out["day60_not_null_assertion_count"] = None
        out["day60_not_null_per_kloc"] = None
        out["day60_smell_per_kloc"] = None
        out["day60_idiom_per_kloc"] = None
        out["day60_idiom_variety_count"] = None
        out["day60_mutable_var_ratio"] = None
        out["delta_not_null_per_kloc"] = None
        out["delta_smell_per_kloc"] = None
        out["delta_idiom_per_kloc"] = None
    return out


# --- Pillar 4C: 60-Day Bugfix Diff Root-Cause Classifier ---
NULL_SUBJ_RE = re.compile(r"\b(npe|nullpointer|null\s*safety|nullable|nullability|lateinit|uninitialized|!!)\b", re.I)
INTEROP_SUBJ_RE = re.compile(r"\b(jvmstatic|jvmfield|jvmoverloads|jvmname|interop|visibility|open\s+class|companion|sam|getter|setter|java\s+caller)\b", re.I)
TYPE_SUBJ_RE = re.compile(r"\b(type\s*mismatch|cast|classcast|generic|variance|signature|override|return\s*type)\b", re.I)
BUILD_SUBJ_RE = re.compile(r"\b(compile|compilation|build\s*fix|import|kapt|ksp|gradle|annotation|missing\s+import|unresolved)\b", re.I)
IDIOM_SUBJ_RE = re.compile(r"\b(idiom|idiomatic|detekt|ktlint|lint|cleanup|clean\s*up|style|format|simplify|data\s+class|elvis)\b", re.I)


def classify_bugfix_diff(
    subject: str,
    diff_text: str,
    rf_types: Optional[Sequence[str]] = None,
    is_revert: bool = False,
    reintroduces_source_lang: bool = False,
) -> Dict[str, Any]:
    """Classify a 60d post-migration bugfix diff into 6 auditable root-cause categories."""
    subj = subject or ""
    rfs = set(rf_types or [])
    added_lines: List[str] = []
    removed_lines: List[str] = []
    for ln in (diff_text or "").splitlines():
        if ln.startswith("+++") or ln.startswith("---"):
            continue
        if ln.startswith("+"):
            added_lines.append(ln[1:])
        elif ln.startswith("-"):
            removed_lines.append(ln[1:])

    add_blob = "\n".join(added_lines)
    rem_blob = "\n".join(removed_lines)
    both_blob = f"{rem_blob}\n{add_blob}"

    # 1. Null-safety / NPE repair
    removed_not_null = "!!" in rem_blob and add_blob.count("!!") < rem_blob.count("!!")
    added_safe_ops = (add_blob.count("?.") > rem_blob.count("?.")) or (add_blob.count("?:") > rem_blob.count("?:"))
    lateinit_fix = ("lateinit" in rem_blob and "lateinit" not in add_blob) or ("isInitialized" in add_blob)
    cause_null_safety = int(bool(NULL_SUBJ_RE.search(subj) or removed_not_null or added_safe_ops or lateinit_fix))

    # 2. Java-Kotlin interop / visibility repair
    added_jvm = bool(KT_JVM_INTEROP_RE.search(add_blob)) and not bool(KT_JVM_INTEROP_RE.search(rem_blob))
    mod_rf = any("Access Modifier" in t or "Modifier" in t for t in rfs)
    vis_diff = bool(re.search(r"\b(open|internal|public|protected|override)\b", add_blob)) and (
        re.findall(r"\b(open|internal|public|protected|override)\b", add_blob)
        != re.findall(r"\b(open|internal|public|protected|override)\b", rem_blob)
    )
    cause_interop = int(bool(INTEROP_SUBJ_RE.search(subj) or added_jvm or mod_rf or vis_diff))

    # 3. Type / generic / signature mismatch
    type_rf = any(t.startswith("Change ") and "Type" in t for t in rfs) or any("Parameter" in t for t in rfs)
    cast_diff = (" as " in both_blob or " as?" in both_blob) and (add_blob.count(" as") != rem_blob.count(" as"))
    cause_type_signature = int(bool(TYPE_SUBJ_RE.search(subj) or type_rf or cast_diff))

    # 4. Build / import / annotation-processor repair
    only_or_heavy_imports = (
        len(added_lines) + len(removed_lines) > 0
        and sum(1 for l in added_lines + removed_lines if l.lstrip().startswith(("import ", "package ", "@")))
        >= 0.5 * (len(added_lines) + len(removed_lines))
    )
    cause_build_import = int(bool(BUILD_SUBJ_RE.search(subj) or only_or_heavy_imports))

    # 5. Post-hoc idiomatization / style cleanup
    idiom_rf = any(t in rfs for t in ("Replace Loop With Pipeline", "Replace Anonymous With Lambda", "Extract Method", "Inline Method"))
    var_to_val = rem_blob.count("var ") > add_blob.count("var ") and add_blob.count("val ") > rem_blob.count("val ")
    added_idiom = any(
        (rx.search(add_blob) and not rx.search(rem_blob))
        for rx in (KT_DATA_CLASS_RE, KT_WHEN_RE, KT_SCOPE_FN_RE, KT_PIPELINE_RE)
    )
    cause_idiomatization = int(bool(IDIOM_SUBJ_RE.search(subj) or idiom_rf or var_to_val or added_idiom))

    # 6. Functional / behavioral regression (revert, Java reintro, or logic/control-flow diff not purely import/idiom)
    logic_tokens = re.compile(r"\b(if|else|for|while|return|throw|try|catch)\b")
    has_logic_edit = bool(logic_tokens.search(add_blob) or logic_tokens.search(rem_blob))
    cause_functional = int(
        bool(
            is_revert
            or reintroduces_source_lang
            or (has_logic_edit and not only_or_heavy_imports and not (cause_idiomatization and not cause_null_safety))
        )
    )

    return {
        "lines_added": len(added_lines),
        "lines_removed": len(removed_lines),
        "cause_null_safety": cause_null_safety,
        "cause_interop": cause_interop,
        "cause_type_signature": cause_type_signature,
        "cause_build_import": cause_build_import,
        "cause_functional_regression": cause_functional,
        "cause_idiomatization": cause_idiomatization,
    }
