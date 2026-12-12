<p align="center">
  <img src="logo.png" alt="MigTrace logo" width="420">
</p>

<p align="center">
  <strong>Cross-language software migration mining, actor attribution, and AST-level analysis pipeline.</strong>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25130280"><img src="https://img.shields.io/badge/Dataset%20DOI-10.5281%2Fzenodo.25130280-blue" alt="Dataset DOI: 10.5281/zenodo.25130280"></a>
</p>

---

**MigTrace** is a Python and Java research pipeline for mining real-world cross-language software migrations from Git repositories, attributing migration commits and pull requests across AI coding agents, deterministic IDE converters (such as JetBrains J2K), and historical human baselines, and inspecting post-migration evolution at both the file and AST levels.

It was built to support our empirical study comparing autonomous AI coding agents, mixed human-agent workflows, deterministic JetBrains J2K conversion, and pre-ChatGPT historical migrations across 1,754 Java-to-Kotlin GitHub repositories (with deep AST, static-analysis, and follow-up diff inspection on 180 repositories).

## Repository Layout

```text
MigTrace/
├── migtrace/           # Core mining, matching, attribution, PR enrichment, and RQ4 runner
├── rq4_java/           # Java driver wrapping RefactoringMiner 3.2.0 (JavaToKotlinDiff & Kt->Kt)
├── analysis/           # Deterministic cohort cleaning, statistical tests (RQ1-RQ4), and figure scripts
├── notebooks/          # Reproducible Google Colab notebooks for mining and RQ4 AST runs
├── manifests/          # Stratified 180-repo RQ4 target manifest (rq4_manifest.json.gz)
└── tests/              # Unit test suite (pytest)
```

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/SariYanouche/MigTrace.git
cd MigTrace

# Core mining CLI only (lightweight; requests + tqdm)
pip install -e .

# Full local reproduction of statistical analyses and publication figures
pip install -e ".[analysis]"

# Optional: Tree-sitter bindings for running RQ4 extraction locally
pip install -e ".[rq4]"

# Development and unit tests
pip install -e ".[dev]"
```

## Reproducing the Empirical Study from the Zenodo Dataset

The accompanying empirical dataset (SQLite databases, canonical CSV tables, and manual validation sheet) is archived separately on Zenodo under **Dataset DOI [10.5281/zenodo.25130280](https://doi.org/10.5281/zenodo.25130280)** rather than stored in Git.

1. Download the Zenodo archives (`migtrace_clean_locked.tar.xz`, `migtrace_rq4_deep_analysis.tar.xz`, and `migtrace_raw_screened_db.tar.xz`) and extract them into `data/` inside this repository:

```bash
mkdir -p data
tar -xJf migtrace_clean_locked.tar.xz -C data
tar -xJf migtrace_rq4_deep_analysis.tar.xz -C data
tar -xJf migtrace_raw_screened_db.tar.xz -C data
```

2. Run the statistical analysis and figure generation scripts directly against `data/`:

```bash
# Recompute RQ1-RQ3 tables, confounder controls, and bootstrap CIs
python analysis/analyze_rq1_rq3.py --data-dir data

# Recompute RQ4 idiom, Detekt, RefactoringMiner, and follow-up diff analyses
python analysis/analyze_rq4.py --data-dir data

# Regenerate all 6 vector PDF and 300-DPI PNG figures into figures/
python analysis/generate_figures.py --data-dir data --out-dir figures
```

To rebuild the locked canonical CSVs (`data/clean_locked/`) from the raw screened database (`data/migtrace_screened.db`):

```bash
python analysis/build_clean_cohort.py --db data/migtrace_screened.db --out-dir data/clean_locked
```

## Mining CLI Usage

Set a GitHub personal access token (`GITHUB_TOKEN` or `GH_TOKEN`) before running GitHub API discovery or PR enrichment.

```bash
# Stream harvesting and parallel repository mining into SQLite
migtrace run \
  --db /tmp/migtrace.db \
  --pairs "Java->Kotlin" \
  --workers 8 \
  --min-stars 5 \
  --min-commits 30 \
  --max-commits 50000 \
  --min-files 25 \
  --min-lang-files 15 \
  --min-pairs 5

# Enrich confirmed episodes with linked GitHub pull requests
migtrace enrich-prs --db /tmp/migtrace.db

# Merge multiple sharded databases into one authoritative SQLite file
migtrace merge --out /tmp/migtrace_merged.db shard1.db shard2.db

# Inspect database counts and cohort breakdown
migtrace stats --db /tmp/migtrace_merged.db
```

Ready-to-run Colab workflows for repository mining and RQ4 AST/Detekt extraction are provided in `notebooks/`:
- `notebooks/01_mining_colab_runner.ipynb`
- `notebooks/02_rq4_ast_analysis_colab.ipynb`

## Deep Code Analysis (RQ4) Stack

The RQ4 extraction pipeline (`migtrace/rq4_runner.py` and `rq4_java/src/main/java/RQ4RefactoringRunner.java`) combines three tools on historical Git blobs without leaving cloned repositories on disk:

- **RefactoringMiner 3.2.0** for cross-language Java-to-Kotlin AST diffs and 60-day Kotlin-to-Kotlin stabilization refactorings.
- **Tree-sitter** (`tree-sitter-kotlin` and `tree-sitter-java`) for Day-0 and Day-60 Kotlin idiom density and mechanical J2K pattern extraction.
- **Detekt 1.23.7** for static analysis warnings across migrated Kotlin files.

## Running Tests

```bash
pytest -q
```

## License

This project is released under the [MIT License](LICENSE).
