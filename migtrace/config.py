import fnmatch
from pathlib import Path
from typing import Optional, Set, Union

# Directory names that should typically be ignored in research scans
DEFAULT_IGNORE_DIRS: Set[str] = {
    ".git",
    ".github",
    ".svn",
    ".hg",
    ".venv",
    "venv",
    "node_modules",
    "bower_components",
    "pods",
    "carthage",
    "target",
    "build",
    "dist",
    "bin",
    "obj",
    "out",
    "tmp",
    "temp",
    ".tmp",
    ".temp",
    "tmp_server",
    "coverage",
    ".nyc_output",
    ".turbo",
    ".next",
    ".nuxt",
    ".output",
    "generated",
    ".idea",
    ".vscode",
    "vendor",
    "vendors",
    "third_party",
    "third-party",
    "thirdparty",
    "3rdparty",
    "3rd_party",
    "3rd-party",
    "external",
    "externals",
    "deps",
    "dependencies",
    "libraries",
    "submodules",
    "submodule",
    "frameworks",
    "xctemplate",
    "__pycache__",
    ".gradle",
    ".mvn",
    "reports",
    "results",
    "results_new",
    "results_old",
    ".cache",
    ".agents",
    "repos",
    "other",
    "uncompressed_results",
    ".eggs",
    "wheels",
    ".bundle",
    ".snapshots",
    "__snapshots__",
}

SNAPSHOT_OR_FIXTURE_DIR_NAMES: Set[str] = {
    ".snapshots",
    "__snapshots__",
    "snapshots",
    "testdata",
    "test_data",
    "testfiles",
    "test_files",
    "fixtures",
    "__fixtures__",
    "fixture",
    "golden",
    "goldens",
    "expectations",
}

VENDORED_DEPENDENCY_DIR_NAMES: Set[str] = {
    "vendor",
    "vendors",
    "third_party",
    "third-party",
    "thirdparty",
    "3rdparty",
    "3rd_party",
    "3rd-party",
    "submodules",
    "submodule",
    "external",
    "externals",
    "deps",
    "dependencies",
    "libraries",
    "library",
    "pods",
    "carthage",
    "frameworks",
    "node_modules",
    "bower_components",
    "xctemplate",
    ".bundle",
    "patches",
    "patch",
}


BUILD_ARTIFACT_DIR_NAMES: Set[str] = {
    "build",
    "builds",
    "oldbuild",
    "old_build",
    "old-build",
    "dist",
    "dists",
    "out",
    "output",
    ".output",
    "target",
    "targets",
    "bin",
    "obj",
    "intermediate",
    "intermediates",
    "artifacts",
    "artifact",
    "bundle",
    "bundles",
    "compiled",
    "backup",
    "backups",
    "archive",
    "archives",
    "coverage",
    ".nyc_output",
    ".turbo",
    ".next",
    ".nuxt",
}


def is_snapshot_or_fixture_path(file_path: Union[str, Path]) -> bool:
    """Return True if any directory segment in file_path is a test snapshot, golden, or testdata fixture directory."""
    p_str = str(file_path).replace("\\", "/").lower()
    parts = [p for p in p_str.split("/") if p]
    if not parts:
        return False
    dir_parts = set(parts[:-1])
    return bool(dir_parts & SNAPSHOT_OR_FIXTURE_DIR_NAMES)


def is_vendored_or_dependency_path(file_path: Union[str, Path]) -> bool:
    """Return True if any directory segment in file_path is a known vendored or dependency directory."""
    p_str = str(file_path).replace("\\", "/").lower()
    parts = [p for p in p_str.split("/") if p]
    if not parts:
        return False
    dir_parts = set(parts[:-1])
    if dir_parts & VENDORED_DEPENDENCY_DIR_NAMES:
        return True
    for d in dir_parts:
        if d in {"patches", "patch"} or d.endswith((".patches", "-patches", "_patches")) or d.startswith("patch-"):
            return True
        if d.startswith(("thirdparty", "third_party", "third-party", "3rdparty", "3rd_party", "3rd-party")):
            return True
    return False


def is_build_or_artifact_path(file_path: Union[str, Path]) -> bool:
    """Return True if any directory segment in file_path is a build output, compiled artifact, or legacy backup directory."""
    p_str = str(file_path).replace("\\", "/").lower()
    parts = [p for p in p_str.split("/") if p]
    if not parts:
        return False
    fname = parts[-1]
    stem = fname.rsplit(".", 1)[0] if "." in fname else fname
    if stem in {"generated_plugin_registrant", "generatedpluginregistrant"}:
        return True
    dir_parts = set(parts[:-1])
    if dir_parts & BUILD_ARTIFACT_DIR_NAMES:
        return True
    for d in dir_parts:
        if d.startswith(("oldbuild", "old_build", "old-build", "legacy_build", "legacy-build", "backup_", "archive_")):
            return True
        if d.endswith(("_build", "-build", "_dist", "-dist", "_out", "-out", "_output", "-output")):
            return True
    return False


def is_ignored_source_path(file_path: Union[str, Path]) -> bool:
    """Return True if file_path is inside a vendored, third-party, dependency, build/artifact, or snapshot/fixture directory."""
    return (
        is_vendored_or_dependency_path(file_path)
        or is_build_or_artifact_path(file_path)
        or is_snapshot_or_fixture_path(file_path)
    )


# File extensions that are strictly binary or non-source assets
IGNORED_EXTENSIONS: Set[str] = {
    # Images & icons
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".webp", ".bmp", ".tiff", ".psd",
    # Audio & Video
    ".mp3", ".mp4", ".wav", ".avi", ".mov", ".flv", ".webm", ".mkv",
    # Documents & Office
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    # Archives & Compressed
    ".zip", ".tar", ".gz", ".7z", ".rar", ".bz2", ".xz", ".tgz",
    # Compiled binaries / bytecode / native packages
    ".exe", ".dll", ".so", ".dylib", ".class", ".jar", ".war", ".ear", ".pyc", ".pyo", ".o", ".a",
    ".wasm", ".wat", ".dex", ".apk", ".aab", ".ipa", ".node",
    # Security, Keys & Certificates
    ".pem", ".crt", ".cer", ".der", ".p12", ".pfx", ".key", ".pub", ".keystore", ".jks",
    # Database stores & dumps
    ".sqlite", ".sqlite3", ".db", ".rdb", ".sqlitedb", ".mdb", ".ldb", ".dump",
    # Large data serialization & analytics dumps
    ".parquet", ".arrow", ".avro", ".orc", ".h5", ".hdf5", ".mat", ".feather",
    # Notebooks, profiling & diff artifacts
    ".ipynb", ".prof", ".profdata", ".profraw", ".trace", ".tlog", ".lcov", ".patch", ".diff",
    # Localization & translations
    ".po", ".pot", ".mo", ".strings", ".xlf", ".xliff",
    # 3D, CAD & design exports
    ".blend", ".obj", ".fbx", ".3ds", ".stl", ".dae", ".sketch", ".fig",
    # Fonts
    ".woff", ".woff2", ".ttf", ".eot", ".otf",
    # Lockfiles / minified bundles (often skewed line counts)
    ".min.js", ".min.css", ".map",
}

# Max file size in bytes to analyze for line counts (e.g. 5 MB to prevent freezing on large dump files)
MAX_FILE_SIZE_BYTES: int = 5 * 1024 * 1024


def is_ignored_dir(dir_name: str, custom_ignores: Optional[Set[str]] = None) -> bool:
    """Check if a directory should be skipped during repository scanning."""
    if dir_name.lower() in {d.lower() for d in DEFAULT_IGNORE_DIRS}:
        return True
    if custom_ignores:
        for pat in custom_ignores:
            clean_pat = pat.strip()
            if clean_pat and (fnmatch.fnmatch(dir_name, clean_pat) or fnmatch.fnmatch(dir_name.lower(), clean_pat.lower())):
                return True
    return False


def is_ignored_file(file_path: Union[str, Path], custom_ignores: Optional[Set[str]] = None) -> bool:
    """Check if a file should be ignored based on path components, name, extension, or pattern."""
    if isinstance(file_path, str):
        file_path = Path(file_path)

    # Check if any parent directory is in DEFAULT_IGNORE_DIRS (e.g. Pods/Quick/...)
    # Only evaluate directory segments if the path is relative to avoid matching
    # system-level directories (e.g. /tmp, AppData/Local/Temp, /repos) in absolute paths.
    parent_parts = () if file_path.is_absolute() else file_path.parts[:-1]
    for part in parent_parts:
        if part.lower() in {d.lower() for d in DEFAULT_IGNORE_DIRS}:
            return True

    file_name = file_path.name
    # Ignore hidden files starting with dot unless explicitly recognized
    ALLOWED_DOTFILES = {
        ".gitignore", ".gitattributes", ".dockerignore", ".npmignore",
        ".eslintignore", ".prettierignore", ".editorconfig",
    }
    if file_name.startswith(".") and not file_name.startswith(".env"):
        if file_name not in ALLOWED_DOTFILES:
            return True

    suffix = file_path.suffix.lower()
    # Check composite extensions like .min.js
    if file_name.lower().endswith(".min.js") or file_name.lower().endswith(".min.css"):
        return True

    if suffix in IGNORED_EXTENSIONS:
        return True

    if custom_ignores:
        posix_str = file_path.as_posix()
        for pat in custom_ignores:
            clean_pat = pat.strip()
            if not clean_pat:
                continue
            if (
                fnmatch.fnmatch(file_name, clean_pat)
                or fnmatch.fnmatch(file_name.lower(), clean_pat.lower())
                or fnmatch.fnmatch(posix_str, clean_pat)
                or fnmatch.fnmatch(posix_str, f"*/{clean_pat}")
                or fnmatch.fnmatch(posix_str, f"*{clean_pat}*")
            ):
                return True

    return False
