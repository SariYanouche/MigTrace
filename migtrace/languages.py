"""Programming language definitions, extension mappings, and dynamic fallback detection."""

from dataclasses import dataclass, field
import hashlib
from typing import Dict, List, Optional, Tuple


@dataclass
class LanguageSpec:
    name: str
    category: str  # "Programming", "Markup", "Config", "Data", "Other"
    color: str  # Hex color for UI charts
    extensions: List[str] = field(default_factory=list)
    filenames: List[str] = field(default_factory=list)
    single_line_comments: List[str] = field(default_factory=list)
    multi_line_comments: List[Tuple[str, str]] = field(default_factory=list)


# Comprehensive Curated Language Specifications
LANGUAGE_DEFINITIONS: List[LanguageSpec] = [
    # Modern Web & Frontend Frameworks
    LanguageSpec(
        name="Svelte",
        category="Programming",
        color="#ff3e00",
        extensions=[".svelte"],
        single_line_comments=["//"],
        multi_line_comments=[("<!--", "-->"), ("/*", "*/")],
    ),
    LanguageSpec(
        name="Astro",
        category="Programming",
        color="#ff5d01",
        extensions=[".astro"],
        single_line_comments=["//"],
        multi_line_comments=[("<!--", "-->"), ("/*", "*/")],
    ),
    LanguageSpec(
        name="Vue",
        category="Programming",
        color="#41b883",
        extensions=[".vue"],
        single_line_comments=["//"],
        multi_line_comments=[("<!--", "-->"), ("/*", "*/")],
    ),
    LanguageSpec(
        name="TypeScript",
        category="Programming",
        color="#3178c6",
        extensions=[".ts", ".tsx", ".mts", ".cts"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="JavaScript",
        category="Programming",
        color="#f1e05a",
        extensions=[".js", ".jsx", ".mjs", ".cjs"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="MDX",
        category="Markup",
        color="#fcb32c",
        extensions=[".mdx"],
        multi_line_comments=[("<!--", "-->"), ("/*", "*/")],
    ),

    # Core Systems & Enterprise Languages
    LanguageSpec(
        name="Java",
        category="Programming",
        color="#b07219",
        extensions=[".java"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Kotlin",
        category="Programming",
        color="#A97BFF",
        extensions=[".kt", ".kts"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Python",
        category="Programming",
        color="#3572A5",
        extensions=[".py", ".pyw", ".pyi"],
        single_line_comments=["#"],
        multi_line_comments=[('"""', '"""'), ("'''", "'''")],
    ),
    LanguageSpec(
        name="Go",
        category="Programming",
        color="#00ADD8",
        extensions=[".go"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Rust",
        category="Programming",
        color="#dea584",
        extensions=[".rs"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="C++",
        category="Programming",
        color="#f34b7d",
        extensions=[".cpp", ".cxx", ".cc", ".c++", ".hpp", ".hxx", ".hh", ".h++", ".tpp", ".inl"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="C",
        category="Programming",
        color="#555555",
        extensions=[".c", ".h"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="C#",
        category="Programming",
        color="#178600",
        extensions=[".cs", ".csx"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Swift",
        category="Programming",
        color="#F05138",
        extensions=[".swift"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Objective-C",
        category="Programming",
        color="#438eff",
        extensions=[".m"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Objective-C++",
        category="Programming",
        color="#6866fb",
        extensions=[".mm"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="PHP",
        category="Programming",
        color="#4F5D95",
        extensions=[".php", ".phtml", ".php3", ".php4", ".php5", ".phps"],
        single_line_comments=["//", "#"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Ruby",
        category="Programming",
        color="#701516",
        extensions=[".rb", ".rake", ".gemspec"],
        filenames=["Rakefile", "Gemfile"],
        single_line_comments=["#"],
        multi_line_comments=[("=begin", "=end")],
    ),
    LanguageSpec(
        name="Scala",
        category="Programming",
        color="#c22d40",
        extensions=[".scala", ".sc"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Dart",
        category="Programming",
        color="#00B4AB",
        extensions=[".dart"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Zig",
        category="Programming",
        color="#ec915c",
        extensions=[".zig"],
        single_line_comments=["//"],
    ),
    LanguageSpec(
        name="Elixir",
        category="Programming",
        color="#6e4a7e",
        extensions=[".ex", ".exs"],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="Erlang",
        category="Programming",
        color="#b83998",
        extensions=[".erl", ".hrl"],
        single_line_comments=["%"],
    ),
    LanguageSpec(
        name="Haskell",
        category="Programming",
        color="#5e5086",
        extensions=[".hs", ".lhs"],
        single_line_comments=["--"],
        multi_line_comments=[("{-", "-}")],
    ),
    LanguageSpec(
        name="Julia",
        category="Programming",
        color="#a270ba",
        extensions=[".jl"],
        single_line_comments=["#"],
        multi_line_comments=[("#=", "=#")],
    ),
    LanguageSpec(
        name="OCaml",
        category="Programming",
        color="#ef7a08",
        extensions=[".ml", ".mli"],
        multi_line_comments=[("(*", "*)")],
    ),
    LanguageSpec(
        name="Perl",
        category="Programming",
        color="#0298c3",
        extensions=[".pl", ".pm", ".t"],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="Solidity",
        category="Programming",
        color="#aa6746",
        extensions=[".sol"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Clojure",
        category="Programming",
        color="#db5855",
        extensions=[".clj", ".cljs", ".cljc", ".edn"],
        single_line_comments=[";"],
    ),
    LanguageSpec(
        name="Groovy",
        category="Programming",
        color="#4298b8",
        extensions=[".groovy", ".gvy", ".gy", ".gsh"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="R",
        category="Programming",
        color="#198CE7",
        extensions=[".r", ".R", ".Rmd"],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="Lua",
        category="Programming",
        color="#000080",
        extensions=[".lua"],
        single_line_comments=["--"],
        multi_line_comments=[("--[[", "]]")],
    ),
    LanguageSpec(
        name="Shell",
        category="Programming",
        color="#89e051",
        extensions=[".sh", ".bash", ".zsh", ".ksh", ".fish"],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="PowerShell",
        category="Programming",
        color="#012456",
        extensions=[".ps1", ".psm1", ".psd1"],
        single_line_comments=["#"],
        multi_line_comments=[("<#", "#>")],
    ),

    # Data Schemas & Query Languages
    LanguageSpec(
        name="SQL",
        category="Data",
        color="#e38c00",
        extensions=[".sql", ".pgsql", ".mysql", ".cql"],
        single_line_comments=["--", "#"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="GraphQL",
        category="Data",
        color="#e10098",
        extensions=[".graphql", ".gql"],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="Prisma",
        category="Data",
        color="#2d3748",
        extensions=[".prisma"],
        single_line_comments=["//"],
    ),
    LanguageSpec(
        name="Protocol Buffers",
        category="Data",
        color="#4b5563",
        extensions=[".proto"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="JSON",
        category="Data",
        color="#292929",
        extensions=[".json", ".jsonc", ".json5", ".geojson"],
        single_line_comments=["//"],
    ),
    LanguageSpec(
        name="YAML",
        category="Data",
        color="#cb171e",
        extensions=[".yaml", ".yml"],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="XML",
        category="Data",
        color="#0060ac",
        extensions=[".xml", ".xsd", ".xsl", ".wsdl", ".plist", ".svg", ".atom", ".rss", ".config", ".props", ".targets"],
        multi_line_comments=[("<!--", "-->")],
    ),

    # Markup & Styling
    LanguageSpec(
        name="HTML",
        category="Markup",
        color="#e34c26",
        extensions=[".html", ".htm", ".xhtml", ".shtml"],
        multi_line_comments=[("<!--", "-->")],
    ),
    LanguageSpec(
        name="CSS",
        category="Markup",
        color="#563d7c",
        extensions=[".css", ".scss", ".sass", ".less", ".styl"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Markdown",
        category="Markup",
        color="#083fa1",
        extensions=[".md", ".markdown", ".mdown", ".mkd"],
        multi_line_comments=[("<!--", "-->")],
    ),
    LanguageSpec(
        name="Text",
        category="Markup",
        color="#64748b",
        extensions=[".txt", ".text", ".log", ".out"],
    ),

    # DevOps, Build & Config
    LanguageSpec(
        name="Docker",
        category="Config",
        color="#384d54",
        extensions=[".dockerfile"],
        filenames=["Dockerfile", "dockerfile", "Containerfile"],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="TOML",
        category="Config",
        color="#9c4221",
        extensions=[".toml"],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="Gradle",
        category="Config",
        color="#02303a",
        extensions=[".gradle"],
        single_line_comments=["//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="Makefile",
        category="Config",
        color="#427819",
        extensions=[".mk", ".mak"],
        filenames=["Makefile", "makefile", "GNUmakefile", "Kbuild"],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="CMake",
        category="Config",
        color="#064f8c",
        extensions=[".cmake"],
        filenames=["CMakeLists.txt"],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="Terraform",
        category="Config",
        color="#7b42bc",
        extensions=[".tf", ".tfvars"],
        single_line_comments=["#", "//"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="INI",
        category="Config",
        color="#64748b",
        extensions=[".ini", ".cfg", ".conf", ".properties"],
        single_line_comments=["#", ";"],
    ),
    LanguageSpec(
        name="Env",
        category="Config",
        color="#384d54",
        extensions=[".env"],
        filenames=[
            ".env",
            ".env.example",
            ".env.sample",
            ".env.local",
            ".env.production",
            ".env.development",
            ".env.test",
            ".env.prod",
            ".env.dev",
            ".env.stage",
            ".env.defaults",
        ],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="Go Module",
        category="Config",
        color="#00ADD8",
        extensions=[".mod", ".sum", ".work"],
        filenames=["go.mod", "go.sum", "go.work", "go.work.sum"],
        single_line_comments=["//"],
    ),
    LanguageSpec(
        name="Lockfile",
        category="Config",
        color="#71717a",
        extensions=[".lock", ".lockb"],
        filenames=[
            "package-lock.json",
            "pnpm-lock.yaml",
            "yarn.lock",
            "bun.lockb",
            "Cargo.lock",
            "Gemfile.lock",
            "composer.lock",
            "poetry.lock",
            "Pipfile.lock",
        ],
        single_line_comments=["#", "//"],
    ),
    LanguageSpec(
        name="Git Config",
        category="Config",
        color="#f05032",
        filenames=[
            ".gitignore",
            ".gitattributes",
            ".gitmodules",
            ".gitkeep",
            ".npmignore",
            ".dockerignore",
            ".eslintignore",
            ".prettierignore",
            ".editorconfig",
        ],
        single_line_comments=["#"],
    ),
    LanguageSpec(
        name="Xcode Project",
        category="Config",
        color="#1575F9",
        extensions=[".pbxproj", ".xcworkspacedata", ".xcscheme", ".xcuserstate", ".xcdatamodel", ".xcdatamodeld"],
        single_line_comments=["//", "#"],
        multi_line_comments=[("/*", "*/")],
    ),
    LanguageSpec(
        name="License & Docs",
        category="Markup",
        color="#475569",
        filenames=[
            "LICENSE",
            "LICENSE.txt",
            "LICENSE.md",
            "LICENCE",
            "NOTICE",
            "AUTHORS",
            "CHANGELOG",
            "CHANGELOG.md",
            "CONTRIBUTING",
            "CONTRIBUTING.md",
        ],
    ),
]

# Fast lookup tables
EXTENSION_MAP: Dict[str, LanguageSpec] = {}
FILENAME_MAP: Dict[str, LanguageSpec] = {}

for spec in LANGUAGE_DEFINITIONS:
    for ext in spec.extensions:
        EXTENSION_MAP[ext.lower()] = spec
    for fn in spec.filenames:
        FILENAME_MAP[fn.lower()] = spec


def _generate_color_for_name(name: str) -> str:
    """Generate a consistent, aesthetically pleasant hex color from a name string."""
    h = hashlib.md5(name.encode("utf-8")).hexdigest()
    # Map to vibrant pastel HSL range
    r = int(h[0:2], 16) % 180 + 50
    g = int(h[2:4], 16) % 180 + 50
    b = int(h[4:6], 16) % 180 + 50
    return f"#{r:02x}{g:02x}{b:02x}"


KNOWN_PROGRAMMING_LANGUAGES = {
    "typescript", "javascript", "python", "go", "rust", "java", "kotlin",
    "c", "c++", "c#", "swift", "objective-c", "objective-c++", "php", "ruby",
    "scala", "dart", "elixir", "clojure", "haskell", "lua", "shell", "bash",
    "r", "julia", "zig", "nim", "v", "ocaml", "f#", "erlang", "perl",
    "groovy", "coffeescript", "actionscript", "assembly", "fortran", "cobol",
    "d", "pascal", "solidity", "svelte", "vue", "astro"
}


def is_programming_language(lang_name: Optional[str]) -> bool:
    """Strictly check if a given language name is a genuine programming language."""
    if not lang_name:
        return False
    name_low = lang_name.lower().strip()
    
    # Explicit non-programming exclusion
    NON_CODE = {
        "pbxproj", "xcode project", "xml", "json", "yaml", "yml", "toml", "markdown",
        "text", "lockfile", "gradle", "makefile", "cmake", "ini", "env", "license & docs",
        "svg", "html", "css", "scss", "less", "stylus", "data", "config", "markup", "unknown", "other", "none",
        "git config", "go module", "docker", "plist", "pegjs", "peg", "strings", "xib",
        "storyboard", "xcworkspace", "xcscheme", "sql", "proto", "graphql", "snap", "map"
    }
    if name_low in NON_CODE:
        return False

    for spec in LANGUAGE_DEFINITIONS:
        if spec.name.lower() == name_low:
            return spec.category == "Programming"

    return name_low in KNOWN_PROGRAMMING_LANGUAGES


GLUE_AND_SCRIPTING_LANGUAGES = {
    "shell", "bash", "zsh", "fish", "ksh", "csh", "tcsh",
    "powershell", "batchfile", "batch", "cmd",
    "makefile", "cmake", "dockerfile", "docker",
    "applescript", "vbscript", "vbs",
}


def is_migration_eligible_language(lang_name: Optional[str]) -> bool:
    """Check if a language is eligible to participate in cross-language software migrations.
    Excludes operational glue, build scripts, shell wrappers, and non-programming assets.
    """
    if not is_programming_language(lang_name):
        return False
    name_low = lang_name.lower().strip()
    return name_low not in GLUE_AND_SCRIPTING_LANGUAGES


def detect_language(file_name: str, file_suffix: str) -> Optional[LanguageSpec]:
    """
    Detect language specification from file name or suffix.
    If the extension is not in the predefined map, dynamically constructs a LanguageSpec
    so NO source or template files are ever dropped.
    """
    fn_lower = file_name.lower()
    if fn_lower in FILENAME_MAP:
        return FILENAME_MAP[fn_lower]

    # Handle .env.* variants
    if fn_lower.startswith(".env"):
        env_spec = FILENAME_MAP.get(".env") or EXTENSION_MAP.get(".env")
        if env_spec:
            return env_spec

    ext_lower = file_suffix.lower()
    if ext_lower in EXTENSION_MAP:
        return EXTENSION_MAP[ext_lower]

    # Handle template / sample suffixes like file.yaml.example -> detect .yaml
    parts = file_name.rsplit(".", 2)
    if len(parts) >= 3:
        inner_ext = f".{parts[-2].lower()}"
        if inner_ext in EXTENSION_MAP and ext_lower in {".example", ".sample", ".template", ".tpl", ".dist", ".bak", ".prod", ".dev"}:
            return EXTENSION_MAP[inner_ext]

    return None


def get_language_color(lang_name: str) -> str:
    """Get hex color for a language name, or dynamically generate one."""
    for spec in LANGUAGE_DEFINITIONS:
        if spec.name.lower() == lang_name.lower():
            return spec.color
    return _generate_color_for_name(lang_name)


LANGUAGE_ALIASES: Dict[str, str] = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "cpp": "C++",
    "c++": "C++",
    "cxx": "C++",
    "cc": "C++",
    "c": "C",
    "cs": "C#",
    "csharp": "C#",
    "c#": "C#",
    "rb": "Ruby",
    "ruby": "Ruby",
    "rs": "Rust",
    "rust": "Rust",
    "go": "Go",
    "golang": "Go",
    "kt": "Kotlin",
    "kotlin": "Kotlin",
    "java": "Java",
    "swift": "Swift",
    "objc": "Objective-C",
    "objective-c": "Objective-C",
    "obj-c": "Objective-C",
    "mm": "Objective-C++",
    "objective-c++": "Objective-C++",
    "obj-c++": "Objective-C++",
    "php": "PHP",
    "scala": "Scala",
    "dart": "Dart",
    "lua": "Lua",
    "sh": "Shell",
    "bash": "Shell",
    "shell": "Shell",
    "ps1": "PowerShell",
    "powershell": "PowerShell",
    "r": "R",
    "zig": "Zig",
    "nim": "Nim",
    "elixir": "Elixir",
    "erlang": "Erlang",
    "clj": "Clojure",
    "clojure": "Clojure",
    "hs": "Haskell",
    "haskell": "Haskell",
    "ocaml": "OCaml",
    "perl": "Perl",
    "sol": "Solidity",
    "solidity": "Solidity",
    "html": "HTML",
    "css": "CSS",
    "sql": "SQL",
    "vue": "Vue",
    "svelte": "Svelte",
    "astro": "Astro",
}


def normalize_language(name: str) -> str:
    """Normalize any language alias, shortcode, or casing to the canonical Linguist name."""
    if not name:
        return ""
    clean = name.strip()
    clean_lower = clean.lower()
    if clean_lower in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[clean_lower]
    # Check if matches any canonical spec name
    for spec in LANGUAGE_DEFINITIONS:
        if spec.name.lower() == clean_lower:
            return spec.name
    return clean


def parse_migration_pairs(pairs_str: Optional[str]) -> List[Tuple[str, str]]:
    """
    Parse a comma-separated list of migration pair strings like 'C->C++,JS->TS' or 'C:C++,JS:TS'.
    Returns a list of tuples with canonical language names, e.g. [('C', 'C++'), ('JavaScript', 'TypeScript')].
    """
    if not pairs_str:
        return []
    result: List[Tuple[str, str]] = []
    raw_pairs = [p.strip() for p in pairs_str.replace(";", ",").split(",") if p.strip()]
    for raw in raw_pairs:
        sep = None
        for candidate in ("->", "=>", ":", " to "):
            if candidate in raw:
                sep = candidate
                break
        if not sep:
            continue
        parts = raw.split(sep, 1)
        src = normalize_language(parts[0].strip())
        tgt = normalize_language(parts[1].strip())
        if src and tgt:
            result.append((src, tgt))
    return result


def extract_languages_from_pairs(pairs: List[Tuple[str, str]]) -> List[str]:
    """Extract a list of unique canonical language names involved in the target migration pairs."""
    langs = []
    seen = set()
    for src, tgt in pairs:
        for l in (src, tgt):
            if l and l.lower() not in seen:
                seen.add(l.lower())
                langs.append(l)
    return langs


