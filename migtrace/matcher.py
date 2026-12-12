"""Advanced cross-language file matching and Code DNA extraction engine.

Provides multi-tier name canonicalization (resolving CamelCase, snake_case,
kebab-case disparities), sub-token morphological analysis, and code DNA
invariant extraction (string literals, numeric constants, and domain vocabulary).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from migtrace.models import DecompositionBundle
from migtrace.config import is_ignored_source_path, is_vendored_or_dependency_path


# Universal regex for CamelCase, PascalCase, snake_case, and acronym splitting:
# e.g. "XMLParser" -> ["XML", "Parser"], "ClientFetcher" -> ["Client", "Fetcher"], "client_fetcher" -> ["client", "fetcher"]
SUBTOKEN_REGEX = re.compile(
    r"[A-Z]+(?=[A-Z][a-z0-9])|[A-Z][a-z0-9]+|[a-z0-9]+|[A-Z]+"
)

# Common programming keywords and syntax tokens to exclude from domain token bags
COMMON_SYNTAX_STOPWORDS: Set[str] = {
    # Control flow & declarations
    "if", "else", "for", "while", "do", "switch", "case", "default", "break",
    "continue", "return", "throw", "try", "catch", "finally", "yield", "await",
    "async", "function", "func", "def", "fn", "var", "let", "const", "val",
    "class", "struct", "interface", "enum", "trait", "impl", "type", "typedef",
    "public", "private", "protected", "internal", "static", "final", "const",
    "abstract", "virtual", "override", "native", "synchronized", "transient",
    "volatile", "strictfp", "package", "import", "export", "from", "as", "use",
    "include", "require", "module", "namespace", "crate", "mut", "ref", "self",
    "this", "super", "base", "new", "delete", "sizeof", "typeof", "instanceof",
    # Types & primitives
    "int", "integer", "float", "double", "bool", "boolean", "string", "char",
    "byte", "short", "long", "void", "null", "nil", "none", "true", "false",
    "any", "unknown", "never", "object", "array", "map", "set", "list", "dict",
    "tuple", "option", "result", "error", "err", "ok", "some", "panic", "defer",
    # Generic programming nouns
    "get", "set", "to", "is", "has", "can", "with", "by", "of", "in", "on", "at",
    "temp", "tmp", "val", "var", "obj", "item", "items", "data", "elem", "element",
    "args", "argv", "argc", "param", "params", "req", "res", "ret", "ctx",
    # Framework & runtime prefixes / suffixes (Apple Cocoa, Android, Web)
    "ns", "ui", "cg", "ca", "cf", "cl", "wk", "sk", "av", "mk",
    # Extension / category / helper boilerplate
    "additions", "addition", "category", "categories", "extension", "extensions",
    "ext", "compat", "compatibility", "helper", "helpers", "bridge", "bridging",
    # Language tokens & extensions
    "js", "ts", "py", "rb", "rs", "go", "cpp", "kt", "cs", "swift", "objc",
}

# Stopwords for filename stem subtoken extraction (keeps domain/action/type words like delete, set, get, new, string, byte, int, list, map, error, async, base, abstract)
STEM_STOPWORDS: Set[str] = {
    # Pure control-flow & declaration syntax keywords
    "if", "else", "for", "while", "do", "switch", "break",
    "continue", "throw", "try", "catch", "finally", "yield", "await",
    "function", "func", "def", "fn", "var", "let", "const", "val",
    "class", "struct", "enum", "trait", "impl", "typedef",
    "public", "private", "protected", "internal", "static", "final",
    "virtual", "override", "native", "synchronized", "transient",
    "volatile", "strictfp", "package", "from", "as", "use",
    "include", "require", "namespace", "crate", "mut", "ref", "self",
    "this", "super", "sizeof", "typeof", "instanceof",
    "void", "null", "nil", "none", "true", "false",
    "any", "unknown", "never", "ok", "some", "panic", "defer",
    # Prepositions & connectors
    "to", "is", "has", "can", "with", "by", "of", "in", "on", "at",
    # Framework & runtime 2-letter prefixes (Apple Cocoa)
    "ns", "ui", "cg", "ca", "cf", "cl", "wk", "sk", "av", "mk",
    # Extension / category / helper boilerplate
    "additions", "addition", "category", "categories", "extension", "extensions",
    "ext", "compat", "compatibility", "helper", "helpers", "bridge", "bridging",
    # Language tokens & extensions
    "js", "ts", "py", "rb", "rs", "go", "cpp", "kt", "cs", "swift", "objc",
}

ROLE_SUFFIX_TOKENS: Set[str] = {
    "test", "tests", "testcase", "spec", "specs",
    "impl", "implementation",
    "util", "utils", "utility", "utilities", "helper", "helpers", "ext", "extension", "extensions", "compat",
    "activity", "fragment", "view", "views", "screen", "screens", "page", "pages", "dialog", "dialogs",
    "adapter", "adapters", "holder", "viewholder", "binder", "viewbinder", "listener", "listeners", "callback", "callbacks",
    "viewmodel", "presenter", "controller", "controllers", "interactor", "reducer", "store", "bloc",
    "service", "services", "manager", "managers", "provider", "providers", "factory", "factories",
    "repository", "repositories", "repo", "dao", "database", "datasource", "db", "model", "models", "entity", "entities", "dto", "dtos",
    "task", "tasks", "asynctask", "backgroundtask", "async", "background", "sync", "job", "jobs", "worker", "workers", "runner", "runners", "loader", "loaders",
    "client", "clients", "api", "endpoint", "endpoints", "handler", "handlers", "processor", "processors",
    "decorator", "decorators", "interceptor", "interceptors", "receiver", "receivers",
}

# Regex to safely extract single and double quoted string literals from code
STRING_LITERAL_REGEX = re.compile(
    r'(?:[ruRUbBfF]{0,2})'  # Optional prefix like r, b, f
    r'(?:'
    r'"""[\s\S]*?"""|'     # Triple double quotes
    r"'''[\s\S]*?'''|"     # Triple single quotes
    r'"(?:\\.|[^"\\])*"|'  # Standard double quotes
    r"'(?:\\.|[^'\\])*'"   # Standard single quotes
    r')'
)

# Common noise patterns in string literals to exclude
STRING_NOISE_PATTERNS = {
    "", " ", "\n", "\r", "\t", "\r\n", "%s", "%d", "%v", "%+v", "%f", "{0}", "{1}",
    "{}", "[]", "()", "/", "\\", ",", ";", ":", "=", "-", "_", "*", "+", "utf-8",
    "true", "false", "null", "none", "0", "1", "application/json", "text/plain",
}


def normalize_stem(stem: str) -> str:
    """
    Canonicalize a file stem by removing all delimiters (underscores, hyphens,
    periods, spaces) and converting to lowercase.
    
    Examples:
        'ClientFetcher'  -> 'clientfetcher'
        'client_fetcher' -> 'clientfetcher'
        'client-fetcher' -> 'clientfetcher'
        'client.fetcher' -> 'clientfetcher'
    """
    if not stem:
        return ""
    return re.sub(r"[\W_]+", "", stem).lower()


def get_utility_root(stem: str) -> str:
    """Extract the base domain concept from a utility/extension class stem.
    
    Examples:
        'DrawableUtils'      -> 'drawable'
        'DrawableExtensions' -> 'drawable'
        'ColorUtils'         -> 'color'
        'PinyinUtil'         -> 'pinyin'
        'ActivityUtils'      -> 'activity'
    """
    if not stem:
        return ""
    s = stem.lower()
    for suffix in ("extensions", "extension", "utils", "util", "helpers", "helper", "compat", "ktx", "ext"):
        if s.endswith(suffix) and len(s) > len(suffix):
            s = s[:-len(suffix)]
            break
    return re.sub(r"[\W_]+", "", s)


def extract_subtokens(text: str, custom_stopwords: Optional[Set[str]] = None) -> Set[str]:
    """
    Decompose a compound identifier or filename stem into individual normalized sub-tokens.
    
    Examples:
        'ClientFetcher'               -> {'client', 'fetcher'}
        'user_session_manager'        -> {'user', 'session', 'manager'}
        'XMLParserUtil'               -> {'xml', 'parser', 'util'}
        'OrderProcessorFactory.java'  -> {'order', 'processor', 'factory', 'java'}
    """
    if not text:
        return set()
    raw_tokens = SUBTOKEN_REGEX.findall(text)
    tokens = set()
    stopwords = STEM_STOPWORDS | custom_stopwords if custom_stopwords else STEM_STOPWORDS
    for t in raw_tokens:
        t_low = t.lower()
        if len(t_low) >= 2 and t_low not in stopwords:
            tokens.add(t_low)
    return tokens


# Recognized directories and naming patterns denoting test infrastructure
TEST_DIR_PATTERNS: Set[str] = {
    "test", "tests", "spec", "specs", "__tests__", "testing",
    "androidtest", "androidtestmock", "testmock", "unittest", "sharedtest"
}

INSTRUMENTED_TEST_DIR_PATTERNS: Set[str] = {
    "androidtest", "androidtestmock", "sharedtest", "integrationtest", "it", "instrumented"
}
E2E_TEST_DIR_PATTERNS: Set[str] = {
    "e2e", "cypress", "playwright"
}

PLATFORM_DIRS: Set[str] = {
    "ios", "android", "darwin", "linux", "windows", "macos", "win32", "posix",
    "apple", "cocoa", "wasm", "web"
}

HEADER_EXTS: Set[str] = {".h", ".hpp", ".hxx", ".hh", ".h++", ".tpp", ".inl"}
C_IMPL_EXTS: Set[str] = {".c", ".m", ".mm", ".cpp", ".cc", ".cxx", ".c++"}

WEB_ASSET_DIR_PATTERNS: Set[str] = {
    "www", "public", "static", "assets", "dist", "build", "web", "html", "dist_web",
}

NATIVE_SYSTEMS_EXTS: Set[str] = {
    ".c", ".cpp", ".cc", ".cxx", ".c++", ".rs", ".go", ".m", ".mm", ".swift",
}

NON_C_IMPL_EXTS: Set[str] = {
    ".py", ".js", ".ts", ".mjs", ".cjs", ".rb", ".php", ".go", ".rs", ".kt",
    ".java", ".swift", ".scala", ".dart", ".cs", ".sh", ".bash",
}


def is_web_asset_path(path: Union[str, Path, PurePosixPath]) -> bool:
    """Check if file resides within a client web asset directory (www, public, static, assets, etc.)."""
    posix = PurePosixPath(str(path).replace("\\", "/"))
    dir_parts = {p.lower() for p in posix.parts[:-1]}
    return bool(dir_parts & WEB_ASSET_DIR_PATTERNS)


def are_tiers_compatible(del_path: str, add_path: str) -> bool:
    """Enforce boundary isolation between client web assets and native compiled engine backends."""
    del_ext = Path(del_path).suffix.lower()
    add_ext = Path(add_path).suffix.lower()
    del_web = is_web_asset_path(del_path)
    add_web = is_web_asset_path(add_path)
    if (del_web and add_ext in NATIVE_SYSTEMS_EXTS) or (add_web and del_ext in NATIVE_SYSTEMS_EXTS):
        return False
    return True


_STEP_DIR_REGEX = re.compile(
    r"^(project|day|step|exercise|task|chapter|tutorial|lesson|lab)[_\s-]*(\d+)",
    re.IGNORECASE,
)
_APPLE_DIRS: Set[str] = {"ios", "macos", "darwin", "apple", "cocoa"}
_JVM_ANDROID_LANGS: Set[str] = {"Java", "Kotlin", "Groovy", "Scala"}
_APPLE_LANGS: Set[str] = {"Objective-C", "Objective-C++", "Swift"}
_EXAMPLE_CONTAINERS: Set[str] = {"example", "examples", "sample", "samples", "demo", "demos"}
_LANG_SUBFOLDER_TOKENS: Set[str] = {
    "objc", "objective", "swift", "java", "kotlin", "kt", "js", "ts",
    "typescript", "javascript", "rust", "go", "golang", "py", "python",
    "cpp", "csharp", "dart", "zig", "scala", "ruby",
}


def are_platform_dirs_compatible(
    del_path: str,
    add_path: str,
    del_lang: Optional[str] = None,
    add_lang: Optional[str] = None,
) -> bool:
    """Enforce platform directory, tutorial step, and multi-app example isolation."""
    d_posix = PurePosixPath(str(del_path).replace("\\", "/"))
    a_posix = PurePosixPath(str(add_path).replace("\\", "/"))
    d_parts = [p.lower() for p in d_posix.parts[:-1]]
    a_parts = [p.lower() for p in a_posix.parts[:-1]]

    del_plats = PLATFORM_DIRS.intersection(d_parts)
    add_plats = PLATFORM_DIRS.intersection(a_parts)
    if del_plats and add_plats and del_plats != add_plats:
        return False

    # One-sided Apple mobile directory vs JVM/Android ecosystem (e.g. uber/RIBs ios/tutorials vs tutorials/.../java)
    if (del_plats & _APPLE_DIRS) and (add_lang in _JVM_ANDROID_LANGS or "android" in a_parts or "java" in a_parts or "kotlin" in a_parts):
        return False
    if (add_plats & _APPLE_DIRS) and (del_lang in _JVM_ANDROID_LANGS or "android" in d_parts or "java" in d_parts or "kotlin" in d_parts):
        return False
    if ("android" in del_plats) and (add_lang in _APPLE_LANGS):
        return False
    if ("android" in add_plats) and (del_lang in _APPLE_LANGS):
        return False

    # Numbered tutorial / step directory isolation anywhere in path hierarchy (e.g. tutorial3 vs tutorial4, stepped-solutions/27 vs stepped-solutions/14)
    d_steps = {(m.group(1).lower(), m.group(2)) for p in d_parts if (m := _STEP_DIR_REGEX.match(p))}
    a_steps = {(m.group(1).lower(), m.group(2)) for p in a_parts if (m := _STEP_DIR_REGEX.match(p))}
    if d_steps and a_steps and d_steps != a_steps:
        return False
    d_nums = {p for p in d_parts if p.isdigit()}
    a_nums = {p for p in a_parts if p.isdigit()}
    if d_nums and a_nums and d_nums != a_nums:
        return False

    # Frontend vs Backend tier isolation anywhere in directory hierarchy (e.g. finished-application/frontend vs finished-application/backend)
    d_front = "frontend" in d_parts and "backend" not in d_parts
    a_front = "frontend" in a_parts and "backend" not in a_parts
    d_back = "backend" in d_parts and "frontend" not in d_parts
    a_back = "backend" in a_parts and "frontend" not in a_parts
    if (d_front and a_back) or (d_back and a_front):
        return False

    # Distinct example/sample sub-applications (e.g. examples/flutter_firebase_login vs examples/flutter_firestore_todos)
    for container in _EXAMPLE_CONTAINERS:
        if container in d_parts and container in a_parts:
            d_idx = d_parts.index(container)
            a_idx = a_parts.index(container)
            if d_idx + 1 < len(d_parts) and a_idx + 1 < len(a_parts):
                d_sub = d_parts[d_idx + 1]
                a_sub = a_parts[a_idx + 1]
                if d_sub != a_sub:
                    d_toks = extract_subtokens(d_sub)
                    a_toks = extract_subtokens(a_sub)
                    if not (d_toks & _LANG_SUBFOLDER_TOKENS) and not (a_toks & _LANG_SUBFOLDER_TOKENS):
                        return False

    return True


SCRIPT_EXTS: Set[str] = {
    ".py", ".js", ".mjs", ".cjs", ".rb", ".php", ".sh", ".bash",
}


def is_header_impl_mismatch_1to1(del_path: str, add_path: str) -> bool:
    """Determine if a 1-to-1 candidate pair is an invalid interface header vs script mismatch.

    C/C++ interface headers (.h, .hpp) cannot match interpreted scripting languages (.py, .js, .mjs, etc.).
    Genuine header migrations to compiled languages (.swift, .rs) require exact stems or Pass 4c consolidation.
    """
    del_p = Path(del_path)
    add_p = Path(add_path)
    del_ext = del_p.suffix.lower()
    add_ext = add_p.suffix.lower()

    del_is_header = del_ext in HEADER_EXTS
    add_is_header = add_ext in HEADER_EXTS

    if (del_is_header and add_ext in SCRIPT_EXTS) or (add_is_header and del_ext in SCRIPT_EXTS):
        return True
    return False


def get_test_tier(path: str) -> str:
    """Classify the test execution scope/tier of a test file."""
    posix = PurePosixPath(path.replace("\\", "/"))
    parts = [p.lower() for p in posix.parts]
    if any(p in INSTRUMENTED_TEST_DIR_PATTERNS for p in parts):
        return "INSTRUMENTED"
    if any(p in E2E_TEST_DIR_PATTERNS for p in parts):
        return "E2E"
    return "UNIT"


def are_test_tiers_compatible(path1: str, path2: str) -> bool:
    """Ensure test files belong to compatible execution scopes (e.g. Unit cannot pair with Instrumented/E2E)."""
    return get_test_tier(path1) == get_test_tier(path2)


def is_test_file_path(path: str, stem: Optional[str] = None) -> bool:
    """Determine if a file path corresponds to a test or test-infrastructure file.

    Rules:
      1. Check stem: if stem ends with test, tests, testcase, spec, or starts with test_,
         it is unconditionally a test file.
      2. If 'main' appears in directory parts (e.g. src/main/java) and the stem is NOT
         explicitly a test, then it is a production file (even if package directory contains 'testing').
      3. For languages with package path structures (java, kotlin, groovy, scala), only inspect
         directory components preceding the language root (e.g. src/test, src/androidTest),
         avoiding collisions with package namespaces named 'testing'.
      4. Otherwise, if any directory component contains 'test' or 'spec' or matches
         TEST_DIR_PATTERNS (e.g. src/androidTest, tests/, testMock/), it is a test file.
    """
    posix = Path(path.replace("\\", "/"))
    parts = [p.lower() for p in posix.parts]
    s = (stem or posix.stem).lower()

    if (
        s.endswith("test")
        or s.endswith("tests")
        or s.endswith("testcase")
        or s.endswith("spec")
        or s.startswith("test_")
    ):
        return True

    if "main" in parts:
        return False

    dirs_to_check = parts[:-1]
    for lang_root in ("java", "kotlin", "groovy", "scala"):
        if lang_root in dirs_to_check:
            idx = dirs_to_check.index(lang_root)
            dirs_to_check = dirs_to_check[:idx]
            break

    for part in dirs_to_check:
        if (
            part in TEST_DIR_PATTERNS
            or part.startswith(("test_", "test-", "spec_", "spec-", "tests_", "tests-", "testing_"))
            or part.endswith(("_test", "-test", "_tests", "-tests", ".test", "_spec", "-spec", ".spec", "_testing"))
        ):
            return True

    return False


def get_architectural_role(stem: str, path: Optional[str] = None) -> str:
    """Classify a class or file stem into an architectural layer / role.

    Canonical Roles:
      - 'UI_ACTIVITY': Activity (Android / Desktop activity entry point)
      - 'UI_FRAGMENT': Fragment (Android / Modular UI fragment)
      - 'UI_COMPONENT': View, Screen, Page, Dialog, Sheet, Navigator
      - 'LISTENER': Listener, Callback
      - 'ADAPTER': Adapter, ViewBinder, ViewHolder
      - 'BINDING': Binding, ViewBinding
      - 'UI_SCREEN': Generic UI container (backward compatibility)
      - 'STATE_LOGIC': ViewModel, Presenter, Store, Bloc, Reducer, Interactor
      - 'DATA_LAYER': Dao, Database, DataSource, Repository, Repo, Entity, DB
      - 'NETWORK_SERVICE': Api, Client, Controller, Endpoint, Service
      - 'CONCURRENCY': Executor, Executors, Thread, Dispatcher, Worker, Coroutine, Task, Job, Runner, Loader
      - 'CONTRACT': Contract, Interface
      - 'TEST_INFRA': Matcher, Action, Actions, Rule, TestRule, Fake, Mock, Stub
      - 'UTILITY': Util, Utils, Helper, Helpers, Ext, Extension
      - 'OTHER': General domain entity or uncategorized
    """
    s = stem.lower()
    # Strip generic test suffixes only, preserving the underlying component stem
    for test_suffix in ("testcase", "tests", "test", "spec"):
        if s.endswith(test_suffix) and len(s) > len(test_suffix):
            s = s[:-len(test_suffix)]
            break

    # Strip trailing numbers, version tags, and digits (e.g. ViewModel2 -> ViewModel, PresenterV2 -> Presenter)
    s = re.sub(r'(_?v?\d+)$', '', s)

    # Strip implementation suffixes (e.g. TasksDaoImpl -> TasksDao, NotesServiceApiImpl -> NotesServiceApi)
    if s.endswith("impl") and len(s) > 4:
        s = s[:-4]

    # Category / Extension support (e.g. UIAlertView+AnyPromise -> base UIAlertView)
    if "+" in s:
        target_class = s.split("+")[0]
        if target_class:
            base_role = get_architectural_role(target_class, path)
            if base_role != "OTHER":
                return base_role

    if any(s.endswith(x) for x in ("viewmodel", "presenter", "store", "bloc", "reducer", "interactor")):
        return "STATE_LOGIC"
    if s.endswith("activity"):
        return "UI_ACTIVITY"
    if s.endswith("fragment"):
        return "UI_FRAGMENT"
    if any(s.endswith(x) for x in ("listener", "listeners", "callback", "callbacks")):
        return "LISTENER"
    if any(s.endswith(x) for x in ("adapter", "adapters", "viewbinder", "viewbinders", "viewholder", "viewholders")):
        return "ADAPTER"
    if any(s.endswith(x) for x in ("binding", "bindings")):
        return "BINDING"
    if any(s.endswith(x) for x in ("screen", "screens", "view", "views", "page", "pages", "dialog", "dialogs", "sheet", "sheets", "navigator", "navigators", "scene", "scenes")):
        return "UI_COMPONENT"
    if any(s.endswith(x) for x in ("dao", "database", "datasource", "datasources", "repository", "repositories", "repo", "entity", "entities", "db")):
        return "DATA_LAYER"
    if any(s.endswith(x) for x in ("api", "apis", "client", "clients", "controller", "controllers", "endpoint", "endpoints", "service", "services")):
        return "NETWORK_SERVICE"
    if any(s.endswith(x) for x in ("promise", "promises", "future", "futures", "executor", "executors", "thread", "threads", "dispatcher", "dispatchers", "worker", "workers", "coroutine", "coroutines", "runner", "runners", "loader", "loaders")):
        return "CONCURRENCY"
    if any(s.endswith(x) for x in ("task", "tasks", "job", "jobs")) and s not in ("task", "tasks", "job", "jobs"):
        return "CONCURRENCY"
    if any(s.endswith(x) for x in ("contract", "interface")):
        return "CONTRACT"
    if any(s.endswith(x) for x in ("matcher", "matchers", "action", "actions", "rule", "rules", "fake", "fakes", "mock", "mocks", "stub", "stubs", "fixture", "fixtures")):
        return "TEST_INFRA"
    if any(s.endswith(x) for x in ("util", "utils", "helper", "helpers", "ext", "extension", "extensions")):
        return "UTILITY"
    if any(s.endswith(x) for x in ("receiver", "receivers")):
        return "RECEIVER"
    if any(s.endswith(x) for x in ("provider", "providers")):
        return "PROVIDER"
    if any(s.endswith(x) for x in ("factory", "factories")):
        return "FACTORY"

    # Contextual directory-based fallback if stem itself is uncategorized
    if path:
        posix = PurePosixPath(path.replace("\\", "/"))
        parts = {p.lower() for p in posix.parts[:-1]}
        if parts.intersection({"util", "utils", "helper", "helpers", "tools"}):
            return "UTILITY"
        if parts.intersection({"data", "local", "remote", "repository", "db", "database", "datasource"}):
            return "DATA_LAYER"
        if parts.intersection({"service", "services", "api", "network", "client"}):
            return "NETWORK_SERVICE"
        if parts.intersection({"ui", "views", "components", "pages", "screens", "uikit", "appkit"}):
            return "UI_COMPONENT"

    return "OTHER"


STRICT_INFRASTRUCTURE_ROLES = {"CONCURRENCY", "TEST_INFRA", "CONTRACT", "RECEIVER", "NETWORK_SERVICE"}

ALL_UI_ROLES = {"UI_ACTIVITY", "UI_FRAGMENT", "UI_COMPONENT", "UI_SCREEN", "LISTENER", "BINDING", "ADAPTER"}

INCOMPATIBLE_ROLE_PAIRS = {
    # Data Layer cannot pair with UI, State, Concurrency, Test Infra, Utility
    ("DATA_LAYER", "UI_SCREEN"),
    ("DATA_LAYER", "UI_ACTIVITY"),
    ("DATA_LAYER", "UI_FRAGMENT"),
    ("DATA_LAYER", "UI_COMPONENT"),
    ("DATA_LAYER", "LISTENER"),
    ("DATA_LAYER", "BINDING"),
    ("DATA_LAYER", "ADAPTER"),
    ("DATA_LAYER", "STATE_LOGIC"),
    ("DATA_LAYER", "CONCURRENCY"),
    ("DATA_LAYER", "TEST_INFRA"),
    ("DATA_LAYER", "UTILITY"),

    # Concurrency cannot pair with UI, State, Data, Contract, Utility, Test Infra, Network
    ("CONCURRENCY", "UI_SCREEN"),
    ("CONCURRENCY", "UI_ACTIVITY"),
    ("CONCURRENCY", "UI_FRAGMENT"),
    ("CONCURRENCY", "UI_COMPONENT"),
    ("CONCURRENCY", "LISTENER"),
    ("CONCURRENCY", "BINDING"),
    ("CONCURRENCY", "ADAPTER"),
    ("CONCURRENCY", "STATE_LOGIC"),
    ("CONCURRENCY", "TEST_INFRA"),
    ("CONCURRENCY", "CONTRACT"),
    ("CONCURRENCY", "UTILITY"),
    ("CONCURRENCY", "NETWORK_SERVICE"),

    # Test Infra cannot pair with UI, State, Data, Contract, Utility, Network
    ("TEST_INFRA", "UI_SCREEN"),
    ("TEST_INFRA", "UI_ACTIVITY"),
    ("TEST_INFRA", "UI_FRAGMENT"),
    ("TEST_INFRA", "UI_COMPONENT"),
    ("TEST_INFRA", "LISTENER"),
    ("TEST_INFRA", "BINDING"),
    ("TEST_INFRA", "ADAPTER"),
    ("TEST_INFRA", "STATE_LOGIC"),
    ("TEST_INFRA", "CONTRACT"),
    ("TEST_INFRA", "UTILITY"),
    ("TEST_INFRA", "NETWORK_SERVICE"),

    # Contract cannot pair with UI, Concurrency, Test Infra, Utility
    ("CONTRACT", "UI_SCREEN"),
    ("CONTRACT", "UI_ACTIVITY"),
    ("CONTRACT", "UI_FRAGMENT"),
    ("CONTRACT", "UI_COMPONENT"),
    ("CONTRACT", "LISTENER"),
    ("CONTRACT", "BINDING"),
    ("CONTRACT", "ADAPTER"),
    ("CONTRACT", "UTILITY"),

    # Network Service cannot pair with UI, Concurrency, Test Infra, Utility
    ("NETWORK_SERVICE", "UI_SCREEN"),
    ("NETWORK_SERVICE", "UI_ACTIVITY"),
    ("NETWORK_SERVICE", "UI_FRAGMENT"),
    ("NETWORK_SERVICE", "UI_COMPONENT"),
    ("NETWORK_SERVICE", "LISTENER"),
    ("NETWORK_SERVICE", "BINDING"),
    ("NETWORK_SERVICE", "ADAPTER"),
    ("NETWORK_SERVICE", "UTILITY"),

    # Utility cannot pair with UI
    ("UTILITY", "UI_SCREEN"),
    ("UTILITY", "UI_ACTIVITY"),
    ("UTILITY", "UI_FRAGMENT"),
    ("UTILITY", "UI_COMPONENT"),
    ("UTILITY", "LISTENER"),
    ("UTILITY", "BINDING"),
    ("UTILITY", "ADAPTER"),

    # Receiver cannot pair with UI, State, Data, Contract, Utility
    ("RECEIVER", "UI_SCREEN"),
    ("RECEIVER", "UI_ACTIVITY"),
    ("RECEIVER", "UI_FRAGMENT"),
    ("RECEIVER", "UI_COMPONENT"),
    ("RECEIVER", "LISTENER"),
    ("RECEIVER", "BINDING"),
    ("RECEIVER", "ADAPTER"),
    ("RECEIVER", "STATE_LOGIC"),
    ("RECEIVER", "DATA_LAYER"),
    ("RECEIVER", "CONTRACT"),
    ("RECEIVER", "UTILITY"),

    # Factory cannot pair with interactive UI activities or fragments
    ("FACTORY", "UI_ACTIVITY"),
    ("FACTORY", "UI_FRAGMENT"),

    # Provider cannot pair with interactive UI activities or fragments
    ("PROVIDER", "UI_ACTIVITY"),
    ("PROVIDER", "UI_FRAGMENT"),

    # Intra-UI tier incompatibilities
    ("UI_ACTIVITY", "UI_FRAGMENT"),
    ("UI_ACTIVITY", "LISTENER"),
    ("UI_ACTIVITY", "ADAPTER"),
    ("UI_ACTIVITY", "BINDING"),
    ("UI_FRAGMENT", "LISTENER"),
    ("UI_FRAGMENT", "ADAPTER"),
    ("UI_FRAGMENT", "BINDING"),
    ("UI_COMPONENT", "LISTENER"),
    ("UI_COMPONENT", "ADAPTER"),
}


def are_roles_compatible(
    role1: str,
    role2: str,
    stem1: Optional[str] = None,
    stem2: Optional[str] = None,
) -> bool:
    """Determine whether two architectural roles are compatible for migration.

    Rules:
      - Same role is always compatible (e.g. UI_ACTIVITY <-> UI_ACTIVITY, STATE_LOGIC <-> STATE_LOGIC).
      - Technical infrastructure roles (CONCURRENCY, TEST_INFRA, CONTRACT, NETWORK_SERVICE)
        must never pair with unrelated layers or OTHER.
      - Incompatible cross-layer and cross-tier combinations are strictly rejected.
      - Espresso Matcher vs Action test utilities are mutually incompatible.
      - 'OTHER' (domain entities like Task, Note) is compatible with general domain layers.
    """
    if role1 == role2:
        if role1 == "TEST_INFRA" and stem1 and stem2:
            s1 = stem1.lower()
            s2 = stem2.lower()
            if (s1.endswith(("matcher", "matchers")) and s2.endswith(("action", "actions"))) or (
                s2.endswith(("matcher", "matchers")) and s1.endswith(("action", "actions"))
            ):
                return False
        return True

    # Generic UI_SCREEN compatibility with sub-roles
    if (role1 == "UI_SCREEN" and role2 in ALL_UI_ROLES) or (role2 == "UI_SCREEN" and role1 in ALL_UI_ROLES):
        return True

    if role1 in STRICT_INFRASTRUCTURE_ROLES or role2 in STRICT_INFRASTRUCTURE_ROLES:
        return False
    if (role1, role2) in INCOMPATIBLE_ROLE_PAIRS or (role2, role1) in INCOMPATIBLE_ROLE_PAIRS:
        return False
    if role1 == "OTHER" or role2 == "OTHER":
        return True
    return False


def are_roles_compatible_consolidation(del_role: str, add_role: str) -> bool:
    """Determine whether a deleted file's architectural role is compatible with a consolidated target role.

    In N-to-1 consolidations, complementary non-conflicting roles (e.g. Contract + Impl,
    DTO/Model + DAO + Service, Helper + Core, Activity/Fragment + Screen/ViewModel)
    are frequently merged into a single modern module.
    """
    if del_role == "OTHER" or add_role == "OTHER":
        return True
    if del_role == add_role:
        return True

    # Reject test infra merging with production code
    if del_role == "TEST_INFRA" or add_role == "TEST_INFRA":
        return False

    UI_ROLES = {"UI_ACTIVITY", "UI_FRAGMENT", "UI_COMPONENT", "UI_SCREEN", "BINDING", "ADAPTER", "LISTENER"}
    BACKEND_DOMAIN_ROLES = {"CONTRACT", "DATA_LAYER", "NETWORK_SERVICE", "STATE_LOGIC", "UTILITY", "FACTORY", "PROVIDER", "CONCURRENCY"}

    # UI tiers can consolidate with UI components, adapters, state logic (ViewModel), and utilities
    if del_role in UI_ROLES:
        return add_role in (UI_ROLES | {"STATE_LOGIC", "UTILITY"})
    if add_role in UI_ROLES:
        return del_role in (UI_ROLES | {"STATE_LOGIC", "UTILITY"})

    # Backend and domain layers can consolidate with each other
    if del_role in BACKEND_DOMAIN_ROLES and add_role in BACKEND_DOMAIN_ROLES:
        return True

    return False


def are_tokens_equivalent(t1: str, t2: str) -> bool:
    """
    Check if two tokens are identical or prefix abbreviations
    (e.g., 'auth' and 'authentication', 'config' and 'configuration').
    """
    if t1 == t2:
        return True
    # If one is a prefix of the other, both are purely alphabetic (not version10 vs version107), and shorter >= 4 chars
    if len(t1) >= 4 and len(t2) >= 4 and t1.isalpha() and t2.isalpha():
        if t1.startswith(t2) or t2.startswith(t1):
            return True
    return False


def has_conflicting_stem_numbers(stem_a: str, stem_b: str) -> bool:
    """Return True if either stem contains version/step numbers that conflict with the other stem."""
    if not stem_a or not stem_b:
        return False
    nums_a = set(re.findall(r"\d+", stem_a))
    nums_b = set(re.findall(r"\d+", stem_b))
    if nums_a or nums_b:
        return nums_a != nums_b
    return False


def are_subtokens_domain_compatible(
    tokens_a: Set[str],
    tokens_b: Set[str],
    stem_a: str = "",
    stem_b: str = "",
) -> bool:
    """Ensure subtoken matches share a containment relationship on core domain tokens without conflicting numbers or exception mismatches."""
    if not tokens_a or not tokens_b:
        return False
    if stem_a and stem_b:
        if has_conflicting_stem_numbers(stem_a, stem_b):
            return False
        sa_low = stem_a.lower()
        sb_low = stem_b.lower()
        sa_exc = sa_low.endswith(("exception", "exceptions", "error", "errors"))
        sb_exc = sb_low.endswith(("exception", "exceptions", "error", "errors"))
        if sa_exc != sb_exc:
            return False
    ovlp = calculate_subtoken_overlap(tokens_a, tokens_b)
    jacc = calculate_subtoken_jaccard(tokens_a, tokens_b)
    if ovlp < 1.0 and jacc < 0.75:
        return False
    core_a = tokens_a - ROLE_SUFFIX_TOKENS
    core_b = tokens_b - ROLE_SUFFIX_TOKENS
    if core_a and core_b:
        if count_matching_tokens(core_a, core_b) == 0:
            return False
        if calculate_subtoken_overlap(core_a, core_b) < 1.0:
            return False
    return True


def count_matching_tokens(tokens_a: Set[str], tokens_b: Set[str]) -> int:
    """Count how many tokens in tokens_a have an equivalent in tokens_b."""
    matched_b = set()
    matches = 0
    for a in tokens_a:
        for b in tokens_b:
            if b not in matched_b and are_tokens_equivalent(a, b):
                matches += 1
                matched_b.add(b)
                break
    return matches


def calculate_subtoken_jaccard(tokens_a: Set[str], tokens_b: Set[str]) -> float:
    """
    Compute Jaccard similarity between two sets of sub-tokens with abbreviation awareness:
        J(A, B) = |Matches(A, B)| / (|A| + |B| - |Matches(A, B)|)
    """
    if not tokens_a or not tokens_b:
        return 0.0
    matches = count_matching_tokens(tokens_a, tokens_b)
    union_len = len(tokens_a) + len(tokens_b) - matches
    if union_len <= 0:
        return 0.0
    return matches / union_len


def calculate_subtoken_overlap(tokens_a: Set[str], tokens_b: Set[str]) -> float:
    """
    Compute overlap (containment) coefficient between two sets of sub-tokens:
        Overlap(A, B) = |Matches(A, B)| / min(|A|, |B|)
    Useful for catching truncated or expanded names (e.g. 'UserAuthManager' -> 'auth_manager').
    """
    if not tokens_a or not tokens_b:
        return 0.0
    min_len = min(len(tokens_a), len(tokens_b))
    if min_len == 0:
        return 0.0
    matches = count_matching_tokens(tokens_a, tokens_b)
    return matches / min_len


def extract_string_literals(code_text: str) -> Set[str]:
    """
    Extract meaningful string literals and error messages from source code.
    Filters out short trivial strings, format specifiers, and whitespace.
    """
    if not code_text:
        return set()
    raw_matches = STRING_LITERAL_REGEX.findall(code_text)
    meaningful_strings = set()
    for raw in raw_matches:
        # Strip quotes and prefixes
        cleaned = raw.strip()
        if cleaned.startswith(('"""', "'''")):
            cleaned = cleaned[3:-3]
        elif cleaned.startswith(('"', "'")):
            cleaned = cleaned[1:-1]
        elif len(cleaned) >= 2 and cleaned[1] in ('"', "'"):
            cleaned = cleaned[2:-1]

        cleaned_norm = cleaned.strip()
        # Filter out noisy or trivial strings
        if len(cleaned_norm) >= 4 and cleaned_norm.lower() not in STRING_NOISE_PATTERNS:
            # Strip excessive escapes
            if not all(c in "\\n\\r\\t% " for c in cleaned_norm):
                meaningful_strings.add(cleaned_norm)

    return meaningful_strings


@dataclass
class ContractInvariants:
    """External API routes, database tables, and environment contracts."""
    routes: Set[str] = field(default_factory=set)
    db_tables: Set[str] = field(default_factory=set)
    env_vars: Set[str] = field(default_factory=set)
    grpc_services: Set[str] = field(default_factory=set)


SPECIFIC_SINGLE_SEGMENT_ROUTES: Set[str] = {
    "health", "healthz", "ready", "readyz", "live", "livez", "metrics",
    "status", "ping", "pong", "webhook", "webhooks", "graphql", "swagger",
    "openapi", "login", "logout", "auth", "oauth", "token", "signup", "register"
}

SQL_NOISE_TABLES: Set[str] = {
    "select", "where", "from", "join", "table", "into", "set", "values",
    "dual", "null", "true", "false", "temp", "tmp", "dummy", "sys",
    "information_schema", "pg_catalog", "sqlite_master", "schema_migrations",
    "ar_internal_metadata", "flyway_schema_history", "alembic_version",
    "order", "group", "user", "case", "when", "then", "else", "end",
    "and", "not", "exists", "limit", "offset", "having", "count", "sum",
    "avg", "min", "max", "index", "view", "database", "schema",
    # Common English stopwords & sentence words that appear in comments near "from/into/join/update"
    "the", "one", "two", "all", "any", "some", "each", "every", "other", "another",
    "this", "that", "these", "those", "here", "there", "which", "what", "who", "whom",
    "when", "why", "how", "more", "most", "less", "least", "new", "old", "first", "last",
    "next", "prev", "previous", "same", "different", "such", "only", "own", "than", "too",
    "very", "can", "will", "just", "should", "now", "well", "also", "then", "them", "they",
    # Common JS / Python package & file structural terms
    "path", "file", "module", "node", "common", "utils", "types", "styles",
    "client", "server", "test", "tests", "spec", "specs", "index", "main", "app",
    "core", "base", "shared", "components", "react", "gatsby", "graphql", "lodash",
    "express", "axios", "redux", "vue", "angular", "webpack", "vite", "babel", "eslint"
}

GENERIC_ENV_VARS: Set[str] = {
    "PATH", "HOME", "USER", "SHELL", "PWD", "TERM", "PORT", "HOST", "ENV",
    "NODE_ENV", "PYTHONPATH", "DEBUG", "LOG_LEVEL", "STAGE", "TEMP", "TMP",
    "DISPLAY", "LANG", "TZ", "CI", "PYTHONUNBUFFERED"
}

ROUTE_CALL_REGEX = re.compile(
    r'(?:@(?:app|router|api|blueprint|bp)\.(?:route|get|post|put|delete|patch|options|head)'
    r'|@(?:GetMapping|PostMapping|PutMapping|DeleteMapping|PatchMapping|RequestMapping)'
    r'|(?:\b(?:r|router|app|api|mux|e|v1|v2|grp|group)\.(?:GET|POST|PUT|DELETE|PATCH|OPTIONS|HEAD|Handle|HandleFunc|Route))'
    r'|\b(?:app|router)\.(?:get|post|put|delete|patch|use|route)'
    r'|\bpath|\bget|\bpost)'
    r'\s*\(\s*(?:value\s*=\s*)?[\'"]([/a-zA-Z0-9_\-\.:{}<>]+)[\'"]',
    re.IGNORECASE
)

ORM_TABLE_REGEX = re.compile(
    r'(?:__tablename__|table_name|tableName)\s*[:=]\s*[\'"]([a-zA-Z0-9_]{3,})[\'"]'
    r'|self\.table_name\s*=\s*[\'"]([a-zA-Z0-9_]{3,})[\'"]'
    r'|@Table\s*\(\s*(?:name\s*=\s*)?[\'"]([a-zA-Z0-9_]{3,})[\'"]'
    r'|@Entity\s*\(\s*(?:name\s*=\s*)?[\'"]([a-zA-Z0-9_]{3,})[\'"]'
    r'|func\s+\([^)]+\)\s+TableName\s*\(\s*\)\s*string\s*\{\s*return\s*[\'"]([a-zA-Z0-9_]{3,})[\'"]'
    r'|\.(?:Table|Model)\s*\(\s*[\'"]([a-zA-Z0-9_]{3,})[\'"]'
    r'|#\[table_name\s*=\s*[\'"]([a-zA-Z0-9_]{3,})[\'"]\]'
    r'|diesel::table!\s*\{\s*([a-zA-Z0-9_]{3,})',
    re.IGNORECASE
)

SQL_QUERY_TABLE_REGEX = re.compile(
    r'\b(?:SELECT\s+[\s\S]*?\s+FROM|DELETE\s+FROM|INSERT\s+INTO)\s+[`"\'\[]?([a-zA-Z0-9_]{3,})[`"\'\]]?'
    r'|\bUPDATE\s+[`"\'\[]?([a-zA-Z0-9_]{3,})[`"\'\]]?\s+SET\b'
    r'|\b(?:INNER|LEFT|RIGHT|FULL|CROSS)?\s*JOIN\s+[`"\'\[]?([a-zA-Z0-9_]{3,})[`"\'\]]?\s+(?:ON|USING)\b',
    re.IGNORECASE
)

ENV_VAR_REGEX = re.compile(
    r'\b(?:os\.environ(?:\.get)?|os\.getenv|os\.Getenv|System\.getenv|env::var)\s*\(\s*[\'"]([A-Z][A-Z0-9_]{3,})[\'"]'
    r'|\bprocess\.env(?:\.([A-Z][A-Z0-9_]{3,})|\[\s*[\'"]([A-Z][A-Z0-9_]{3,})[\'"]\s*\])'
    r'|\bENV\[\s*[\'"]([A-Z][A-Z0-9_]{3,})[\'"]\s*\]'
)

GRPC_SERVICE_REGEX = re.compile(
    r'\b(?:service|rpc)\s+([A-Z][a-zA-Z0-9_]{2,})'
    r'|package\s+([a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)+);'
)


def normalize_route_path(raw_path: str) -> Optional[str]:
    """Canonicalize a REST API route across frameworks into standard param tokens."""
    if not raw_path:
        return None
    p = raw_path.strip().strip("'\"`")
    if not p.startswith("/"):
        return None
    if p.startswith("//") or "\\" in p or " " in p or "%" in p:
        return None
    if p in {"/", "/g", "/i", "/s", "/m", "/u"}:
        return None
    if len(p) > 1 and p.endswith("/"):
        p = p.rstrip("/")
    p_lower = p.lower()
    if any(p_lower.startswith(prefix) for prefix in (
        "/etc/", "/tmp/", "/var/", "/usr/", "/bin/", "/dev/", "/proc/", "/sys/", "/opt/",
        "/application/", "/text/", "/image/", "/video/", "/audio/", "/multipart/",
        "/node_modules/", "/vendor/"
    )):
        return None

    # Django / Flask: <int:id>, <id>
    p_canon = re.sub(r"<[^>]+>", "{param}", p)
    # Spring / FastAPI / OpenAPI: {id}, {userId:[0-9]+}
    p_canon = re.sub(r"\{[^\}]+\}", "{param}", p_canon)
    # Express / Gin: :id, :user_id (preceded by /)
    p_canon = re.sub(r"(?<=/):[a-zA-Z0-9_]+", "{param}", p_canon)

    segments = [s for s in p_canon.split("/") if s]
    if len(segments) >= 2:
        normalized_segments = ["{param}" if s == "{param}" else s.lower() for s in segments]
        return "/" + "/".join(normalized_segments)
    elif len(segments) == 1:
        s = segments[0].lower()
        if s in SPECIFIC_SINGLE_SEGMENT_ROUTES:
            return "/" + s
    return None


def extract_contract_invariants(code_text: str) -> ContractInvariants:
    """Extract API routes, database tables, environment variables, and RPC service definitions."""
    if not code_text:
        return ContractInvariants()

    routes: Set[str] = set()
    db_tables: Set[str] = set()
    env_vars: Set[str] = set()
    grpc_services: Set[str] = set()

    # 1. Routes via routing declarations
    for m in ROUTE_CALL_REGEX.finditer(code_text):
        raw_r = m.group(1)
        norm_r = normalize_route_path(raw_r)
        if norm_r:
            routes.add(norm_r)

    # 1b. Routes via general string literals
    for s in extract_string_literals(code_text):
        if s.startswith("/"):
            norm_r = normalize_route_path(s)
            if norm_r:
                routes.add(norm_r)

    # 2. Database tables via ORM declarations
    for m in ORM_TABLE_REGEX.finditer(code_text):
        for g in m.groups():
            if g and g.lower() not in SQL_NOISE_TABLES:
                db_tables.add(g.lower())

    # 2b. Database tables via raw SQL queries
    # First strip single-line comments, block comments, and JS/Python import lines
    # so phrases like "from the base class" or "import ... from 'react'" are never misparsed.
    sql_candidate_text = re.sub(r'//.*$', '', code_text, flags=re.MULTILINE)
    sql_candidate_text = re.sub(r'/\*[\s\S]*?\*/', '', sql_candidate_text)
    sql_candidate_text = re.sub(r'^\s*#.*$', '', sql_candidate_text, flags=re.MULTILINE)
    sql_candidate_text = re.sub(r'\b(?:import|export)\b[\s\S]*?\bfrom\s+[\'"][^\'"]+[\'"]', '', sql_candidate_text)
    sql_candidate_text = re.sub(r'^\s*from\s+[a-zA-Z0-9_\.]+\s+import\b.*$', '', sql_candidate_text, flags=re.MULTILINE)

    for m in SQL_QUERY_TABLE_REGEX.finditer(sql_candidate_text):
        for g in m.groups():
            if g and g.lower() not in SQL_NOISE_TABLES and len(g) >= 3:
                db_tables.add(g.lower())

    # 3. Environment variables
    for m in ENV_VAR_REGEX.finditer(code_text):
        for g in m.groups():
            if g and g not in GENERIC_ENV_VARS:
                env_vars.add(g)

    # 4. gRPC / Protobuf service contracts
    for m in GRPC_SERVICE_REGEX.finditer(code_text):
        for g in m.groups():
            if g:
                grpc_services.add(g)

    return ContractInvariants(
        routes=routes,
        db_tables=db_tables,
        env_vars=env_vars,
        grpc_services=grpc_services,
    )


@dataclass
class CodeDNA:
    """Extracted lightweight lexical, constant, and contract invariants from code text."""
    subtokens: Set[str] = field(default_factory=set)
    string_literals: Set[str] = field(default_factory=set)
    numeric_constants: Set[int] = field(default_factory=set)
    contract_invariants: ContractInvariants = field(default_factory=ContractInvariants)
    loc: int = 0


def extract_code_dna(code_text: str, filepath: Optional[str] = None) -> CodeDNA:
    """
    Extract the lightweight Code DNA (sub-tokens, string invariants, constants,
    and external contract invariants) from source code without constructing an AST.
    """
    stem_tokens: Set[str] = set()
    if filepath:
        posix_p = PurePosixPath(str(filepath).replace("\\", "/"))
        stem_tokens = {t for t in extract_subtokens(posix_p.stem) if len(t) >= 3}

    if not code_text:
        return CodeDNA(subtokens=stem_tokens)

    lines = code_text.splitlines()
    loc = len(lines)

    # 1. Extract string literals
    string_literals = extract_string_literals(code_text)

    # 2. Extract numeric constants (distinct values >= 10, e.g. ports, error codes, limits)
    raw_numbers = re.findall(r"\b([1-9][0-9]{1,6})\b", code_text)
    numeric_constants = {int(n) for n in raw_numbers if int(n) not in {10, 100, 1000}}

    # 3. Extract sub-tokens from all word identifiers
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", code_text)
    subtokens: Set[str] = set(stem_tokens)
    for w in words:
        parts = SUBTOKEN_REGEX.findall(w)
        for p in parts:
            p_low = p.lower()
            if len(p_low) >= 3 and p_low not in COMMON_SYNTAX_STOPWORDS:
                subtokens.add(p_low)

    # 4. Extract external contract invariants (routes, tables, env vars, grpc)
    contract_invariants = extract_contract_invariants(code_text)

    return CodeDNA(
        subtokens=subtokens,
        string_literals=string_literals,
        numeric_constants=numeric_constants,
        contract_invariants=contract_invariants,
        loc=loc,
    )


def _run_cat_file_batch(
    cmd: List[str],
    shas: List[str],
    env: Dict[str, str],
    max_bytes_per_file: int,
    timeout: float,
) -> Tuple[Dict[str, str], List[str]]:
    """Execute git cat-file --batch and return (resolved_blobs, missing_shas)."""
    resolved: Dict[str, str] = {}
    missing: List[str] = []
    if not shas:
        return resolved, missing
    payload = "\n".join(shas) + "\n"
    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        out, _ = proc.communicate(input=payload.encode("ascii", errors="replace"), timeout=timeout)

        idx = 0
        n = len(out)
        while idx < n:
            nl = out.find(b"\n", idx)
            if nl == -1:
                break
            header = out[idx:nl].decode("ascii", errors="replace").strip()
            idx = nl + 1
            parts = header.split()
            if len(parts) >= 3 and parts[1] == "blob":
                sha = parts[0]
                try:
                    size = int(parts[2])
                except ValueError:
                    size = 0
                read_size = min(size, max_bytes_per_file)
                raw_slice = out[idx:idx + read_size]
                text = raw_slice.decode("utf-8", errors="replace")
                resolved[sha] = text
                idx += size
                if idx < n and out[idx:idx + 1] == b"\n":
                    idx += 1
            elif len(parts) >= 2 and parts[1] == "missing":
                missing.append(parts[0])
    except Exception:
        pass
    finally:
        if proc and proc.poll() is None:
            try:
                proc.kill()
                proc.communicate()
            except Exception:
                pass
    return resolved, missing


def batch_get_blob_contents(
    repo_dir: Union[str, Path],
    blob_shas: List[str],
    max_bytes_per_file: int = 150_000,
) -> Dict[str, str]:
    """
    Retrieve raw text contents for git blob SHAs in sub-second time
    using git cat-file --batch with communicate() to prevent pipe deadlocks.
    In blobless clones (--filter=blob:none), performs a fast local pass first,
    then lazy-fetches up to 30 missing candidate blobs in a single bounded batch.
    """
    if not blob_shas:
        return {}
    repo_path = Path(repo_dir).resolve()
    unique_shas = [s for s in dict.fromkeys(blob_shas) if s and len(s) >= 8]
    if not unique_shas:
        return {}

    cmd = ["git", "--no-pager", "-C", str(repo_path)]
    try:
        from migtrace.scanner import get_github_auth_token, format_git_auth_header
        token = get_github_auth_token()
        if token:
            cmd.extend(["-c", f"http.extraHeader={format_git_auth_header(token)}"])
    except Exception:
        pass
    cmd.extend(["cat-file", "--batch"])

    env_local = dict(os.environ)
    env_local["GIT_TERMINAL_PROMPT"] = "0"
    env_local["GIT_ASKPASS"] = ""
    env_local["GIT_NO_LAZY_FETCH"] = "1"

    results, missing_shas = _run_cat_file_batch(cmd, unique_shas, env_local, max_bytes_per_file, timeout=10.0)

    if missing_shas:
        if len(missing_shas) <= 30:
            env_fetch = dict(os.environ)
            env_fetch["GIT_TERMINAL_PROMPT"] = "0"
            env_fetch["GIT_ASKPASS"] = ""
            env_fetch.pop("GIT_NO_LAZY_FETCH", None)
            fetched, still_missing = _run_cat_file_batch(cmd, missing_shas, env_fetch, max_bytes_per_file, timeout=8.0)
            results.update(fetched)
            for s in still_missing:
                results.setdefault(s, "")
        else:
            for s in missing_shas:
                results.setdefault(s, "")

    return results


def solve_one_to_n(
    deleted_candidates: List[Tuple[str, str, int, CodeDNA]],
    added_candidates: List[Tuple[str, str, int, CodeDNA]],
    min_coverage: float = 0.50,
    max_contamination: float = 0.55,
) -> List[DecompositionBundle]:
    """
    Identifies 1-to-N file decomposition refactorings where 1 source file
    is modularized/split across multiple target files.
    
    deleted_candidates: list of (path, language, loc, code_dna)
    added_candidates:   list of (path, language, loc, code_dna)
    """
    bundles: List[DecompositionBundle] = []
    used_add_paths: Set[str] = set()

    for del_p, del_lang, del_loc, del_dna in deleted_candidates:
        if is_ignored_source_path(del_p) or "bridging-header" in del_p.lower():
            continue
        if del_dna.loc > 0 and del_loc <= 1:
            del_loc = del_dna.loc
        has_del_loc = del_dna.loc > 0 or del_loc > 1
        # Require minimal mass to avoid noisy 1-line helpers when actual LOC is available
        if (has_del_loc and del_loc < 5) or len(del_dna.subtokens) < (3 if has_del_loc else 2):
            continue

        del_tokens = del_dna.subtokens
        del_strings = del_dna.string_literals

        # Find and score potential added files
        candidate_scores: List[Tuple[float, Tuple[str, str, int, CodeDNA]]] = []
        for a_item in added_candidates:
            add_p, add_lang, add_loc, add_dna = a_item
            if add_p in used_add_paths:
                continue
            if is_ignored_source_path(add_p) or "bridging-header" in add_p.lower():
                continue
            if del_lang == add_lang:
                continue
            if is_test_file_path(del_p) != is_test_file_path(add_p):
                continue
            if not are_platform_dirs_compatible(del_p, add_p, del_lang, add_lang):
                continue
            if not are_roles_compatible_consolidation(get_architectural_role(Path(del_p).stem), get_architectural_role(Path(add_p).stem)):
                continue

            shared_toks = count_matching_tokens(del_tokens, add_dna.subtokens)
            shared_strs = len(del_strings & add_dna.string_literals)

            if shared_toks >= 1 or shared_strs >= 1:
                eff_add_loc = add_dna.loc if (add_dna.loc > 0 and add_loc <= 1) else add_loc
                score = shared_toks + (shared_strs * 3.0)
                candidate_scores.append((score, (add_p, add_lang, eff_add_loc, add_dna)))

        if len(candidate_scores) < 2:
            continue

        # Sort candidates by affinity descending
        candidate_scores.sort(key=lambda x: x[0], reverse=True)

        current_cluster: List[Tuple[str, str, int, CodeDNA]] = []
        covered_tokens: Set[str] = set()
        cluster_all_tokens: Set[str] = set()
        cluster_loc = 0

        for score, a_item in candidate_scores:
            add_p, add_lang, add_loc, add_dna = a_item
            if add_p in used_add_paths:
                continue

            matching_with_del = {t for t in del_tokens if any(are_tokens_equivalent(t, at) for at in add_dna.subtokens)}
            novel = matching_with_del - covered_tokens

            has_shared_str = bool(del_strings & add_dna.string_literals)
            file_match_ratio = len(matching_with_del) / max(1, len(add_dna.subtokens))
            is_high_affinity = len(matching_with_del) >= 2 and file_match_ratio >= 0.40

            if not novel and not has_shared_str and not is_high_affinity and len(current_cluster) >= 1:
                continue

            # Mass safety check: don't let cluster balloon beyond 4.0x source LOC
            if has_del_loc and cluster_loc + add_loc > max(50, del_loc * 4.0):
                continue

            current_cluster.append(a_item)
            covered_tokens.update(novel)
            cluster_all_tokens.update(add_dna.subtokens)
            cluster_loc += add_loc

        if len(current_cluster) >= 2:
            coverage = len(covered_tokens) / max(1, len(del_tokens))
            # Contamination in 1-to-N: tokens across target cluster not explained by the constituent source file
            if has_del_loc:
                foreign = {t for t in cluster_all_tokens if not any(are_tokens_equivalent(t, dt) for dt in del_tokens)}
                contamination = len(foreign) / max(1, len(cluster_all_tokens))
            else:
                per_file_contam = []
                for a in current_cluster:
                    a_toks = a[3].subtokens
                    a_foreign = {t for t in a_toks if not any(are_tokens_equivalent(t, dt) for dt in del_tokens)}
                    per_file_contam.append(len(a_foreign) / max(1, len(a_toks)))
                contamination = sum(per_file_contam) / len(per_file_contam)

            cluster_strings = set().union(*[set(a[3].string_literals) for a in current_cluster])
            matched_strings = sorted(list(del_strings & cluster_strings))

            mass_ratio = cluster_loc / max(1, del_loc)

            is_valid = (
                coverage >= min_coverage
                and contamination <= max_contamination
                and (not has_del_loc or (0.15 <= mass_ratio <= 4.0))
                and (bool(matched_strings) or coverage >= 0.50)
            )

            if is_valid:
                str_bonus = min(20.0, len(matched_strings) * 10.0)
                conf = min(98.0, (coverage * 60.0) + ((1.0 - contamination) * 20.0) + str_bonus)

                tgt_paths = list(dict.fromkeys(a[0] for a in current_cluster))
                if len(tgt_paths) < 2:
                    continue
                bundle = DecompositionBundle(
                    bundle_type="1_TO_N",
                    source_files=[del_p],
                    target_files=tgt_paths,
                    source_language=del_lang,
                    target_language=current_cluster[0][1],
                    source_loc=del_loc,
                    target_loc=cluster_loc,
                    token_coverage=round(coverage, 2),
                    contamination=round(contamination, 2),
                    matched_string_literals=matched_strings,
                    confidence_score=round(conf, 1),
                )
                bundles.append(bundle)
                used_add_paths.update(tgt_paths)

    return bundles


def solve_n_to_one(
    deleted_candidates: List[Tuple[str, str, int, CodeDNA]],
    added_candidates: List[Tuple[str, str, int, CodeDNA]],
    min_coverage: float = 0.50,
    max_contamination: float = 0.55,
) -> List[DecompositionBundle]:
    """
    Identifies N-to-1 file consolidation refactorings where multiple source files
    are aggregated/consolidated into 1 target file.
    """
    bundles: List[DecompositionBundle] = []
    used_del_paths: Set[str] = set()

    for add_p, add_lang, add_loc, add_dna in added_candidates:
        if is_ignored_source_path(add_p) or "bridging-header" in add_p.lower():
            continue
        if add_dna.loc > 0 and add_loc <= 1:
            add_loc = add_dna.loc
        has_add_loc = add_dna.loc > 0 or add_loc > 1
        if (has_add_loc and add_loc < 5) or len(add_dna.subtokens) < (3 if has_add_loc else 2):
            continue

        add_tokens = add_dna.subtokens
        add_strings = add_dna.string_literals

        candidate_scores: List[Tuple[float, Tuple[str, str, int, CodeDNA]]] = []
        for d_item in deleted_candidates:
            del_p, del_lang, del_loc, del_dna = d_item
            if del_p in used_del_paths:
                continue
            if is_ignored_source_path(del_p) or "bridging-header" in del_p.lower():
                continue
            if del_lang == add_lang:
                continue
            if is_test_file_path(del_p) != is_test_file_path(add_p):
                continue
            if not are_platform_dirs_compatible(del_p, add_p, del_lang, add_lang):
                continue
            if not are_roles_compatible_consolidation(get_architectural_role(Path(del_p).stem), get_architectural_role(Path(add_p).stem)):
                continue

            shared_toks = count_matching_tokens(add_tokens, del_dna.subtokens)
            shared_strs = len(add_strings & del_dna.string_literals)

            if shared_toks >= 1 or shared_strs >= 1:
                eff_del_loc = del_dna.loc if (del_dna.loc > 0 and del_loc <= 1) else del_loc
                score = shared_toks + (shared_strs * 3.0)
                candidate_scores.append((score, (del_p, del_lang, eff_del_loc, del_dna)))

        if len(candidate_scores) < 2:
            continue

        candidate_scores.sort(key=lambda x: x[0], reverse=True)

        current_cluster: List[Tuple[str, str, int, CodeDNA]] = []
        covered_tokens: Set[str] = set()
        cluster_all_tokens: Set[str] = set()
        cluster_loc = 0

        for score, d_item in candidate_scores:
            del_p, del_lang, del_loc, del_dna = d_item
            if del_p in used_del_paths:
                continue

            matching_with_add = {t for t in add_tokens if any(are_tokens_equivalent(t, dt) for dt in del_dna.subtokens)}
            novel = matching_with_add - covered_tokens

            has_shared_str = bool(add_strings & del_dna.string_literals)
            file_match_ratio = len(matching_with_add) / max(1, len(del_dna.subtokens))
            is_high_affinity = len(matching_with_add) >= 2 and file_match_ratio >= 0.40

            if not novel and not has_shared_str and not is_high_affinity and len(current_cluster) >= 1:
                continue

            if has_add_loc and cluster_loc + del_loc > max(60, int(add_loc * 5.0)):
                continue

            current_cluster.append(d_item)
            covered_tokens.update(novel)
            cluster_all_tokens.update(del_dna.subtokens)
            cluster_loc += del_loc

        if len(current_cluster) >= 2:
            coverage = len(covered_tokens) / max(1, len(add_tokens))
            # Contamination in N-to-1: tokens in the target file that are NOT explained by any constituent source file
            target_foreign = {t for t in add_tokens if not any(are_tokens_equivalent(t, ct) for ct in cluster_all_tokens)}
            contamination = len(target_foreign) / max(1, len(add_tokens))

            cluster_strings = set().union(*[set(d[3].string_literals) for d in current_cluster])
            matched_strings = sorted(list(add_strings & cluster_strings))

            mass_ratio = add_loc / max(1, cluster_loc)

            is_valid = (
                coverage >= min_coverage
                and contamination <= max_contamination
                and (not has_add_loc or (0.15 <= mass_ratio <= 4.5))
                and (bool(matched_strings) or coverage >= 0.50)
            )

            if is_valid:
                str_bonus = min(20.0, len(matched_strings) * 10.0)
                conf = min(98.0, (coverage * 60.0) + ((1.0 - contamination) * 20.0) + str_bonus)

                src_paths = list(dict.fromkeys(d[0] for d in current_cluster))
                if len(src_paths) < 2:
                    continue
                bundle = DecompositionBundle(
                    bundle_type="N_TO_1",
                    source_files=src_paths,
                    target_files=[add_p],
                    source_language=current_cluster[0][1],
                    target_language=add_lang,
                    source_loc=cluster_loc,
                    target_loc=add_loc,
                    token_coverage=round(coverage, 2),
                    contamination=round(contamination, 2),
                    matched_string_literals=matched_strings,
                    confidence_score=round(conf, 1),
                )
                bundles.append(bundle)
                used_del_paths.update(src_paths)

    return bundles


HEADER_EXTS = {".h", ".hpp", ".hxx", ".hh", ".h++", ".tpp", ".inl"}
C_IMPL_EXTS = {".c", ".m", ".mm", ".cpp", ".cc", ".cxx", ".c++"}


def detect_header_impl_consolidation(
    deleted_candidates: List[Tuple[str, str, int, CodeDNA]],
    added_candidates: List[Tuple[str, str, int, CodeDNA]],
) -> List[DecompositionBundle]:
    """
    Identifies C/C++ header + implementation consolidation refactorings where
    both header file(s) (*.h, *.hpp) and implementation file(s) (*.c, *.cpp)
    sharing the same stem or directory are consolidated into a single target file
    in a modern language (Go, Rust, Kotlin, Python, Swift, TypeScript, etc.).
    """
    bundles: List[DecompositionBundle] = []
    used_del_paths: Set[str] = set()

    for add_p, add_lang, add_loc, add_dna in added_candidates:
        if is_ignored_source_path(add_p) or "bridging-header" in add_p.lower():
            continue
        add_ext = Path(add_p).suffix.lower()
        if add_ext in HEADER_EXTS or add_ext in C_IMPL_EXTS:
            continue
        add_stem = Path(add_p).stem.lower()
        add_stem_norm = normalize_stem(add_stem)
        add_subtokens = add_dna.subtokens

        matching_headers: List[Tuple[str, str, int, CodeDNA]] = []
        matching_impls: List[Tuple[str, str, int, CodeDNA]] = []

        for d_item in deleted_candidates:
            del_p, del_lang, del_loc, del_dna = d_item
            if del_p in used_del_paths:
                continue
            if is_ignored_source_path(del_p) or "bridging-header" in del_p.lower():
                continue
            if del_lang == add_lang:
                continue
            if is_test_file_path(del_p) != is_test_file_path(add_p):
                continue
            if not are_tiers_compatible(del_p, add_p):
                continue
            if not are_platform_dirs_compatible(del_p, add_p, del_lang, add_lang):
                continue
            del_ext = Path(del_p).suffix.lower()
            if del_ext not in HEADER_EXTS and del_ext not in C_IMPL_EXTS:
                continue

            del_stem = Path(del_p).stem.lower()
            del_stem_norm = normalize_stem(del_stem)

            is_stem_match = (del_stem == add_stem) or (del_stem_norm == add_stem_norm)
            overlap = calculate_subtoken_overlap(del_dna.subtokens, add_subtokens)
            matched_tok_count = count_matching_tokens(del_dna.subtokens, add_subtokens)
            is_subtoken_match = (
                (matched_tok_count >= 2 and overlap >= 0.70)
                or (matched_tok_count >= 1 and len(del_dna.subtokens) <= 2 and overlap >= 0.50)
            )

            if is_stem_match or is_subtoken_match:
                if del_ext in HEADER_EXTS:
                    matching_headers.append(d_item)
                elif del_ext in C_IMPL_EXTS:
                    matching_impls.append(d_item)

        cluster = matching_headers + matching_impls
        if len(cluster) >= 2 and matching_headers and matching_impls:
            # Prevent merging identical helper headers from unrelated top-level subprojects (e.g. MoreTeapots vs Teapot)
            generic_roots = {"src", "include", "inc", "headers", "lib", "pkg", "core", "source", "app", "main"}
            top_roots = {
                PurePosixPath(d[0].replace("\\", "/")).parts[0].lower()
                for d in cluster
                if len(PurePosixPath(d[0].replace("\\", "/")).parts) >= 2
                and PurePosixPath(d[0].replace("\\", "/")).parts[0].lower() not in generic_roots
            }
            if len(top_roots) > 1:
                continue
            src_paths = list(dict.fromkeys(d[0] for d in cluster))
            if len(src_paths) < 2:
                continue
            cluster_loc = sum(d[2] for d in cluster)
            cluster_tokens = set().union(*[d[3].subtokens for d in cluster])
            cluster_strings = set().union(*[d[3].string_literals for d in cluster])
            matched_strings = sorted(list(add_dna.string_literals & cluster_strings))

            covered_tokens = {t for t in add_subtokens if any(are_tokens_equivalent(t, ct) for ct in cluster_tokens)}
            coverage = round(len(covered_tokens) / max(1, len(add_subtokens)), 2) if add_subtokens else None
            target_foreign = {t for t in add_subtokens if not any(are_tokens_equivalent(t, ct) for ct in cluster_tokens)}
            contamination = round(len(target_foreign) / max(1, len(add_subtokens)), 2) if add_subtokens else None

            bundle = DecompositionBundle(
                bundle_type="N_TO_1",
                source_files=src_paths,
                target_files=[add_p],
                source_language=cluster[0][1],
                target_language=add_lang,
                source_loc=cluster_loc,
                target_loc=add_loc,
                token_coverage=coverage,
                contamination=contamination,
                matched_string_literals=matched_strings,
                confidence_score=100.0 if coverage is None else 95.0,
            )
            bundles.append(bundle)
            used_del_paths.update(src_paths)

    return bundles


def match_contract_invariants(
    deleted_candidates: List[Tuple[str, str, int, CodeDNA]],
    added_candidates: List[Tuple[str, str, int, CodeDNA]],
    min_confidence: float = 85.0,
) -> List[Dict[str, Any]]:
    """
    Match deleted source files to added target files based on external contract invariants:
    API routes, database tables, environment variables, and RPC service definitions.

    deleted_candidates: list of (path, language, loc, code_dna)
    added_candidates:   list of (path, language, loc, code_dna)
    """
    potential_matches: List[Tuple[float, int, Tuple[str, str, int, CodeDNA], Tuple[str, str, int, CodeDNA], List[str]]] = []

    for d_item in deleted_candidates:
        del_p, del_lang, del_loc, del_dna = d_item
        del_inv = del_dna.contract_invariants

        for a_item in added_candidates:
            add_p, add_lang, add_loc, add_dna = a_item
            add_inv = add_dna.contract_invariants

            if del_lang == add_lang:
                continue
            if is_test_file_path(del_p) != is_test_file_path(add_p):
                continue
            if not are_tiers_compatible(del_p, add_p):
                continue
            if is_header_impl_mismatch_1to1(del_p, add_p):
                continue
            if not are_roles_compatible(get_architectural_role(Path(del_p).stem), get_architectural_role(Path(add_p).stem)):
                continue

            routes = del_inv.routes & add_inv.routes
            tables = del_inv.db_tables & add_inv.db_tables
            env_vars = del_inv.env_vars & add_inv.env_vars
            grpc = del_inv.grpc_services & add_inv.grpc_services

            # Contract Validation Gates:
            # 1. At least 2 matching API routes
            # 2. At least 1 API route AND (at least 1 table OR 1 env var)
            # 3. At least 2 database tables
            # 4. At least 1 gRPC service AND (1 route OR 1 table)
            is_valid = (
                len(routes) >= 2
                or (len(routes) >= 1 and (len(tables) >= 1 or len(env_vars) >= 1))
                or len(tables) >= 2
                or (len(grpc) >= 1 and (len(routes) >= 1 or len(tables) >= 1))
            )
            if not is_valid:
                continue

            # Confidence scoring
            base_conf = 85.0
            route_bonus = min(8.0, max(0, len(routes) - 1) * 3.0)
            table_bonus = min(6.0, len(tables) * 2.0)
            env_bonus = min(4.0, len(env_vars) * 1.5)
            grpc_bonus = min(4.0, len(grpc) * 2.0)
            conf = min(98.0, base_conf + route_bonus + table_bonus + env_bonus + grpc_bonus)

            if conf < min_confidence:
                continue

            matched_invariants = (
                [f"Route: {r}" for r in sorted(routes)]
                + [f"Table: {t}" for t in sorted(tables)]
                + [f"Env: {e}" for e in sorted(env_vars)]
                + [f"gRPC: {g}" for g in sorted(grpc)]
            )

            total_inv_count = len(routes) + len(tables) + len(env_vars) + len(grpc)
            potential_matches.append((conf, total_inv_count, d_item, a_item, matched_invariants))

    # Greedy 1-to-1 assignment by highest confidence and highest invariant count
    potential_matches.sort(key=lambda x: (x[0], x[1]), reverse=True)

    matched_pairs: List[Dict[str, Any]] = []
    used_del_paths: Set[str] = set()
    used_add_paths: Set[str] = set()

    for conf, _, d_item, a_item, matched_invariants in potential_matches:
        del_p, del_lang, del_loc, _ = d_item
        add_p, add_lang, add_loc, _ = a_item

        if del_p in used_del_paths or add_p in used_add_paths:
            continue

        matched_pairs.append({
            "deleted_file": del_p,
            "added_file": add_p,
            "source_lang": del_lang,
            "target_lang": add_lang,
            "source_loc": del_loc,
            "target_loc": add_loc,
            "is_sample": False,
            "is_test": is_test_file_path(del_p),
            "match_type": "contract_invariant",
            "similarity_score": round(conf / 100.0, 2),
            "matched_invariants": matched_invariants,
        })
        used_del_paths.add(del_p)
        used_add_paths.add(add_p)

    return matched_pairs
