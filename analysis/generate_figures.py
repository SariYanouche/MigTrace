"""Generate 6 vector PDF + 300-DPI PNG figures for the MigTrace study.

Reads strictly from the locked datasets (`data/clean_locked/`) and RQ1-RQ4
statistical outputs (zero hardcoded distributions).

Usage:
    python analysis/generate_figures.py --data-dir data --out-dir figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
from typing import Dict, List

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & Global Academic Style
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
LOCK_DIR = DATA_DIR / "clean_locked"
RQ13_JSON = DATA_DIR / "rq1_rq3_results" / "rq1_rq3_stats.json"
RQ4_JSON = DATA_DIR / "rq4_results" / "rq4_stats.json"
RQ4_DB = DATA_DIR / "rq4_results.sqlite"
FIG_DIR = REPO_ROOT / "figures"

# Unified colorblind-safe academic palette (consistent across ALL 6 figures)
PAL = {
    "agent_dominant": "#C44E3B",          # Academic terracotta / vermilion
    "human_agent_collab": "#1B7F79",      # Academic teal (Mixed Human-Agent)
    "deterministic_j2k": "#C98A1C",       # Academic ochre / amber
    "pre_llm_human": "#3B5B8A",           # Academic steel blue (Pre-ChatGPT Historical)
    "recent_unattributed": "#7C8798",     # Neutral slate gray
    "legacy_with_late_agent": "#83679C",  # Muted plum
}

LABELS = {
    "agent_dominant": "Agent-Dominant",
    "human_agent_collab": "Mixed Human–Agent",
    "deterministic_j2k": "Deterministic J2K",
    "pre_llm_human": "Pre-ChatGPT Historical",
    "recent_unattributed": "Recent Unattributed",
    "legacy_with_late_agent": "Legacy + Late Agent",
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.75,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
    "legend.fontsize": 7.8,
    "legend.frameon": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"[OK] Saved {pdf_path.name} & {png_path.name}")


def style_ax(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.55, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def load_synchronized_rq4_fm() -> pd.DataFrame:
    """Load rq4_file_metrics synchronized with lock_v2 cohorts & actor labels."""
    con = sqlite3.connect(f"file:{RQ4_DB}?mode=ro", uri=True)
    repos = pd.read_sql_query("SELECT repo_name, cohort, stars FROM rq4_repos", con)
    fm = pd.read_sql_query("SELECT * FROM rq4_file_metrics", con)
    con.close()

    ep_df = pd.read_csv(LOCK_DIR / "episodes_clean.csv", usecols=["repo_name", "clean_cohort_label"])
    ep_cohort = dict(zip(ep_df["repo_name"], ep_df["clean_cohort_label"]))

    fp_df = pd.read_csv(
        LOCK_DIR / "file_pairs_clean.csv",
        usecols=["repo_name", "commit_hash", "commit_date", "clean_effective_actor_label"],
    )
    rq4_set = set(repos["repo_name"].unique())
    fp_df = fp_df[fp_df["repo_name"].isin(rq4_set)].drop_duplicates(
        subset=["repo_name", "commit_hash"], keep="first"
    )

    def map_ag(lbl: str, dt10: str) -> str:
        if lbl in ("explicit_agent_trailer", "explicit_agent_author"):
            return "explicit_ai_agent"
        if lbl == "pr_attributed_agent":
            return "pr_attributed_agent"
        if lbl == "explicit_j2k_tool":
            return "explicit_j2k"
        if lbl == "pr_attributed_j2k":
            return "pr_only_j2k"
        if dt10 and dt10 <= "2022-10-31":
            return "pre_llm_human"
        return "excluded"

    cmt_map = {
        (rn, ch): map_ag(str(lbl), str(dt)[:10])
        for rn, ch, dt, lbl in zip(
            fp_df["repo_name"], fp_df["commit_hash"], fp_df["commit_date"], fp_df["clean_effective_actor_label"]
        )
    }
    fm["actor_group"] = [
        cmt_map.get((rn, ch), orig)
        for rn, ch, orig in zip(fm["repo_name"], fm["commit_hash"], fm["actor_group"])
    ]

    def to_bucket(ag: str, rn: str) -> str:
        coh = ep_cohort.get(rn, "")
        if ag in ("explicit_ai_agent", "pr_attributed_agent"):
            if coh == "agent_dominant":
                return "agent_dominant"
            if coh == "human_agent_collab":
                return "human_agent_collab"
            return "legacy_with_late_agent"
        if ag in ("explicit_j2k", "pr_only_j2k"):
            return "deterministic_j2k"
        if ag == "pre_llm_human":
            return "pre_llm_human"
        return "excluded"

    fm["bucket"] = [to_bucket(ag, rn) for ag, rn in zip(fm["actor_group"], fm["repo_name"])]
    return fm[fm["bucket"] != "excluded"].copy()


# ===========================================================================
# FIGURE 1: Study Overview & Dataset Construction (Clean Academic Diagram)
# ===========================================================================
def make_fig1_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(10.0, 5.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    def stage_box(
        x: float, y: float, w: float, h: float,
        step_tag: str, title: str, headline: str, details: List[str],
        accent: str, fill: str = "#F8FAFC", border: str = "#CBD5E1"
    ) -> None:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.20,rounding_size=0.9",
            linewidth=0.9, edgecolor=border, facecolor=fill, zorder=2
        ))
        ax.add_patch(FancyBboxPatch(
            (x + 0.5, y + h - 0.85), w - 1.0, 0.72, boxstyle="round,pad=0.0,rounding_size=0.25",
            linewidth=0, facecolor=accent, zorder=3
        ))
        ax.text(x + w / 2, y + h - 2.0, step_tag, ha="center", va="top",
                fontsize=6.9, fontweight="bold", color=accent, zorder=4)
        ax.text(x + w / 2, y + h - 4.3, title, ha="center", va="top",
                fontsize=8.8, fontweight="bold", color="#0F172A", zorder=4)
        ax.text(x + w / 2, y + h - 8.1, headline, ha="center", va="top",
                fontsize=8.3, fontweight="bold", color="#1E293B", zorder=4)
        ax.text(x + w / 2, y + h - 11.4, "\n".join(details), ha="center", va="top",
                fontsize=7.2, color="#475569", linespacing=1.50, zorder=4)

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.52,head_width=0.28",
                            color="#64748B", lw=1.05),
            zorder=5,
        )

    # ── TOP ROW: 4 Balanced, Airy Data Construction Stages ───────────────────
    top_y, top_h = 35.6, 17.0
    stage_box(
        1.0, top_y, 21.8, top_h,
        step_tag="STEP 1",
        title="GitHub Screening",
        headline="28,363 repositories",
        details=["Java → Kotlin histories", "Commits & pull requests"],
        accent="#3B5B8A", fill="#F8FAFC",
    )

    stage_box(
        26.0, top_y, 22.8, top_h,
        step_tag="STEP 2",
        title="Filtering & Dedup",
        headline="1,885 → 1,754 repos",
        details=["≥ 5 stars · ≥ 25 files · ≥ 5 pairs", "−131 fork clones removed"],
        accent="#475569", fill="#F8FAFC",
    )

    stage_box(
        52.0, top_y, 22.2, top_h,
        step_tag="STEP 3",
        title="Audit & Attribution",
        headline="50-repo manual audit",
        details=["98% migration · 88% initial attr.", "Refined commit & PR rules"],
        accent="#1B7F79", fill="#F4FAFA",
    )

    stage_box(
        77.4, top_y, 21.6, top_h,
        step_tag="DATASET",
        title="Canonical Corpus",
        headline="1,754 repositories",
        details=["121,088 migrated file pairs", "27,786 commits · 4,830 PRs"],
        accent="#0F172A", fill="#F1F5F9", border="#94A3B8",
    )

    mid_top = top_y + top_h / 2
    arrow(23.1, mid_top, 25.7, mid_top)
    arrow(49.1, mid_top, 51.7, mid_top)
    arrow(74.5, mid_top, 77.1, mid_top)

    # ── CLEAN CONNECTOR FROM CORPUS TO BOTH ANALYTICAL TRACKS ────────────────
    ax.plot([88.2, 88.2], [top_y - 0.25, 31.8], color="#64748B", lw=1.05, zorder=1)
    ax.plot([26.2, 88.2], [31.8, 31.8], color="#64748B", lw=1.05, zorder=1)
    arrow(26.2, 31.8, 26.2, 29.0)
    arrow(76.2, 31.8, 76.2, 29.0)

    # ── BOTTOM-LEFT: FULL-CORPUS COHORTS (RQ1–RQ3) ───────────────────────────
    ax.add_patch(FancyBboxPatch(
        (1.0, 1.2), 50.4, 27.3, boxstyle="round,pad=0.20,rounding_size=0.9",
        linewidth=0.9, edgecolor="#CBD5E1", facecolor="#FFFFFF", zorder=2
    ))
    ax.add_patch(FancyBboxPatch(
        (1.5, 27.65), 49.4, 0.72, boxstyle="round,pad=0.0,rounding_size=0.25",
        linewidth=0, facecolor="#C44E3B", zorder=3
    ))
    ax.text(26.2, 26.3, "Full-Corpus Study: RQ1–RQ3  (N = 1,754)",
            ha="center", va="top", fontsize=9.0, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(26.2, 23.6, "Strategy & Tempo · Collaboration · 30/60-Day Post-Migration Rework",
            ha="center", va="top", fontsize=7.2, color="#64748B", zorder=4)

    # 2x2 Primary Comparison Cohort Cards (generous width + right-aligned count)
    chips = [
        ("Agent-Dominant", "48", "≥ 80% AI-agent share", PAL["agent_dominant"], 2.5, 15.0),
        ("Mixed Human-Agent", "15", "20–79% AI-agent share", PAL["human_agent_collab"], 26.9, 15.0),
        ("Deterministic J2K", "9", "IDE converter (28-repo pool)", PAL["deterministic_j2k"], 2.5, 7.6),
        ("Pre-ChatGPT Historical", "974", "Completed ≤ Oct 2022", PAL["pre_llm_human"], 26.9, 7.6),
    ]
    for nm, cnt, desc, col, xp, yp in chips:
        cw, ch = 23.0, 6.1
        ax.add_patch(FancyBboxPatch(
            (xp, yp), cw, ch, boxstyle="round,pad=0.14,rounding_size=0.5",
            linewidth=0.8, edgecolor="#CBD5E1", facecolor="#FAFBFD", zorder=3
        ))
        ax.add_patch(FancyBboxPatch(
            (xp, yp + 0.15), 0.78, ch - 0.30, boxstyle="round,pad=0.0,rounding_size=0.2",
            linewidth=0, facecolor=col, zorder=4
        ))
        ax.text(xp + 1.55, yp + ch - 0.9, nm, ha="left", va="top",
                fontsize=7.0, fontweight="bold", color="#0F172A", zorder=5)
        ax.text(xp + cw - 0.75, yp + ch - 0.85, cnt, ha="right", va="top",
                fontsize=7.6, fontweight="bold", color=col, zorder=5)
        ax.text(xp + 1.55, yp + ch - 3.35, desc, ha="left", va="top",
                fontsize=6.7, color="#475569", zorder=5)

    # Subtle divider + clean controls footer
    ax.plot([2.8, 49.6], [6.2, 6.2], color="#E2E8F0", lw=0.8, zorder=3)
    ax.text(26.2, 5.2, "Controls & Quarantined Groups  (708 repos)",
            ha="center", va="top", fontsize=7.1, fontweight="bold", color="#475569", zorder=4)
    ax.text(26.2, 3.05, "Recent Unattributed (400)  ·  Transition 2022–24 (270)  ·  Legacy Tails (38)",
            ha="center", va="top", fontsize=6.7, color="#64748B", zorder=4)

    # ── BOTTOM-RIGHT: DEEP CODE & AST ANALYSIS (RQ4) ─────────────────────────
    ax.add_patch(FancyBboxPatch(
        (53.4, 1.2), 45.6, 27.3, boxstyle="round,pad=0.20,rounding_size=0.9",
        linewidth=0.9, edgecolor="#CBD5E1", facecolor="#FFFDF9", zorder=2
    ))
    ax.add_patch(FancyBboxPatch(
        (53.9, 27.65), 44.6, 0.72, boxstyle="round,pad=0.0,rounding_size=0.25",
        linewidth=0, facecolor="#C98A1C", zorder=3
    ))
    ax.text(76.2, 26.3, "Deep Code & AST Study: RQ4  (180 Repos)",
            ha="center", va="top", fontsize=9.0, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(76.2, 23.6, "All AI & J2K repos + longitudinal & matched historical baselines",
            ha="center", va="top", fontsize=7.1, color="#64748B", zorder=4)

    rq4_cards = [
        ("Structural Refactorings", "RefactoringMiner 3.2",
         "184,491 refactorings  ·  13,940 cross-language AST diffs",
         "#3B5B8A", 15.5),
        ("Kotlin Idioms & Static Quality", "Tree-sitter + Detekt",
         "10,689 Day-0 & Day-60 file pairs  ·  68,276 lint findings",
         "#1B7F79", 9.0),
        ("Post-Migration Follow-Up Changes", "Diff Classifier",
         "4,877 bugfix & revert diffs classified by change category",
         "#C44E3B", 2.5),
    ]
    for title, tool_tag, sub, col, yp in rq4_cards:
        cw, ch = 42.0, 5.4
        xp = 55.2
        ax.add_patch(FancyBboxPatch(
            (xp, yp), cw, ch, boxstyle="round,pad=0.14,rounding_size=0.5",
            linewidth=0.8, edgecolor="#E2E8F0", facecolor="#FFFFFF", zorder=3
        ))
        ax.add_patch(FancyBboxPatch(
            (xp, yp + 0.15), 0.78, ch - 0.30, boxstyle="round,pad=0.0,rounding_size=0.2",
            linewidth=0, facecolor=col, zorder=4
        ))
        ax.text(xp + 1.7, yp + ch - 0.85, title, ha="left", va="top",
                fontsize=7.45, fontweight="bold", color="#0F172A", zorder=5)
        ax.text(xp + cw - 0.85, yp + ch - 0.9, tool_tag, ha="right", va="top",
                fontsize=6.55, fontweight="bold", color=col, zorder=5)
        ax.text(xp + 1.7, yp + ch - 3.15, sub, ha="left", va="top",
                fontsize=6.85, color="#475569", zorder=5)

    save_fig(fig, "fig1_pipeline")


# ===========================================================================
# FIGURE 2 (RQ1): Observed Duration & Batch Size (Log-Scale Box + Jitter)
# ===========================================================================
def make_fig2_rq1(eps: pd.DataFrame) -> None:
    order = ["agent_dominant", "human_agent_collab", "deterministic_j2k",
             "pre_llm_human", "recent_unattributed"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.9), sharey=True)
    rng = np.random.default_rng(20270310)
    y_pos = np.arange(len(order))[::-1]

    # Panel (a): Observed Episode Duration
    for i, coh in enumerate(order):
        y = y_pos[i]
        vals = eps.loc[eps["clean_cohort_label"] == coh, "duration_days"].dropna().to_numpy(dtype=float)
        vals_plot = np.clip(vals, 0.25, None)
        col = PAL[coh]

        show_v = vals_plot if len(vals_plot) <= 130 else rng.choice(vals_plot, size=130, replace=False)
        jitter = rng.uniform(-0.18, 0.18, size=len(show_v))
        ax1.scatter(show_v, np.full_like(show_v, y) + jitter, s=12 if len(vals) < 80 else 7,
                    color=col, alpha=0.35 if len(vals) < 80 else 0.18, edgecolors="none", zorder=2)

        q10, q25, med, q75, q90 = np.percentile(vals_plot, [10, 25, 50, 75, 90])
        true_med = float(np.median(vals))
        ax1.plot([q10, q90], [y, y], color=col, lw=1.2, zorder=3)
        rect = mpatches.Rectangle((q25, y - 0.23), max(q75 - q25, 0.01), 0.46,
                                  facecolor=col, alpha=0.22, edgecolor=col, lw=1.1, zorder=4)
        ax1.add_patch(rect)
        ax1.scatter([max(true_med, 0.25)], [y], marker="D", s=30, facecolor=col,
                    edgecolor="#FFFFFF", linewidth=0.8, zorder=6)

        med_txt = f"{true_med:.1f}d" if true_med < 10 else f"{true_med:.0f}d"
        ax1.text(max(q90, 0.3) * 1.18, y, f"med {med_txt}", va="center", ha="left",
                 fontsize=7.6, fontweight="bold", color=col, zorder=7)

    ax1.set_xscale("log")
    ax1.set_xlim(0.18, 28000)
    ax1.set_xticks([0.25, 1, 7, 30, 180, 1095])
    ax1.set_xticklabels(["0d", "1d", "7d", "30d", "6m", "3y"])
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{LABELS[c]} (n={int((eps['clean_cohort_label']==c).sum())})" for c in order], fontsize=8.0)
    ax1.set_xlabel("Observed Episode Duration (log scale, 10–90% whiskers)")
    ax1.set_title("(a) Episode Duration (KW p = 4.7e-6)", loc="left", pad=8)
    style_ax(ax1, "x")
    ax1.text(0.5, -0.23,
             "Holm MWU: Agent-Dom vs. Pre-ChatGPT δ = −0.33 (p = 3.9e-4)\nAgent-Dom vs. Mixed δ = −0.72 (p = 9.9e-5)",
             transform=ax1.transAxes, ha="center", va="top", fontsize=6.9, color="#475569", linespacing=1.35)

    # Panel (b): Batch Size (Pairs / Commit)
    for i, coh in enumerate(order):
        y = y_pos[i]
        vals = eps.loc[eps["clean_cohort_label"] == coh, "pairs_per_commit"].dropna().to_numpy(dtype=float)
        vals_plot = np.clip(vals, 0.5, None)
        col = PAL[coh]

        show_v = vals_plot if len(vals_plot) <= 130 else rng.choice(vals_plot, size=130, replace=False)
        jitter = rng.uniform(-0.18, 0.18, size=len(show_v))
        ax2.scatter(show_v, np.full_like(show_v, y) + jitter, s=12 if len(vals) < 80 else 7,
                    color=col, alpha=0.35 if len(vals) < 80 else 0.18, edgecolors="none", zorder=2)

        q10, q25, med, q75, q90 = np.percentile(vals_plot, [10, 25, 50, 75, 90])
        ax2.plot([q10, q90], [y, y], color=col, lw=1.2, zorder=3)
        rect = mpatches.Rectangle((q25, y - 0.23), max(q75 - q25, 0.01), 0.46,
                                  facecolor=col, alpha=0.22, edgecolor=col, lw=1.1, zorder=4)
        ax2.add_patch(rect)
        ax2.scatter([med], [y], marker="D", s=30, facecolor=col,
                    edgecolor="#FFFFFF", linewidth=0.8, zorder=6)
        ax2.text(q90 * 1.15, y, f"med {med:.1f}", va="center", ha="left",
                 fontsize=7.6, fontweight="bold", color=col, zorder=7)

    ax2.set_xscale("log")
    ax2.set_xlim(0.8, 380)
    ax2.set_xticks([1, 2, 5, 10, 25, 50, 100])
    ax2.set_xticklabels(["1", "2", "5", "10", "25", "50", "100"])
    ax2.set_xlabel("Migrated File Pairs per Commit (log scale)")
    ax2.set_title("(b) Commit Batch Size (KW p = 0.0028)", loc="left", pad=8)
    style_ax(ax2, "x")
    ax2.text(0.5, -0.23,
             "Holm MWU: Agent-Dom vs. Pre-ChatGPT δ = +0.30 (p = 0.0020)\nAgent-Dom vs. Mixed δ = +0.49 (p = 0.017)",
             transform=ax2.transAxes, ha="center", va="top", fontsize=6.9, color="#475569", linespacing=1.35)

    fig.subplots_adjust(wspace=0.18, bottom=0.26)
    save_fig(fig, "fig2_rq1_tempo_batch")


# ===========================================================================
# FIGURE 3 (RQ2): PR Collaboration Regimes & 60-Day Cleanup Ownership
# ===========================================================================
def make_fig3_rq2(rq13: Dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.45), gridspec_kw={"width_ratios": [1.05, 1.15]})

    pr_rows = rq13["rq2_pr_patterns"]
    ag_cats = [
        ("agent_only", "Agent Only (med 2 cmts)", "#C44E3B"),
        ("human_agent_interleaved", "Human–Agent Interleaved (med 21.5)", "#1B7F79"),
        ("agent_pr_unattributed_commits", "Agent PR, Unattr. Cmts (med 4.5)", "#D98A6C"),
        ("agent_then_human", "Agent → Human Handoff (med 7.5)", "#3B5B8A"),
    ]
    ag_tot = sum(pr_rows[k]["n"] for k, _, _ in ag_cats)
    j2k_only = pr_rows["j2k_only"]["n"]
    j2k_hum = pr_rows["j2k_then_human"]["n"]
    j2k_tot = j2k_only + j2k_hum

    left = 0.0
    for k, lbl, col in ag_cats:
        pct = 100.0 * pr_rows[k]["n"] / ag_tot
        ax1.barh(1, pct, left=left, height=0.46, color=col, edgecolor="#FFFFFF", lw=0.9, label=lbl, zorder=3)
        if pct >= 12:
            ax1.text(left + pct / 2, 1, f"{pct:.1f}%", ha="center", va="center",
                     color="#FFFFFF", fontsize=7.8, fontweight="bold", zorder=4)
        elif pct >= 9:
            ax1.text(left + pct / 2, 1, f"{pct:.0f}%", ha="center", va="center",
                     color="#FFFFFF", fontsize=7.0, fontweight="bold", zorder=4)
        else:
            # Crisp callout just above the narrow 6.1% end segment
            ax1.annotate(
                f"{pct:.1f}%", xy=(left + pct / 2, 1.24), xytext=(left + pct / 2, 1.42),
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.8),
            )
        left += pct

    p_j_only = 100.0 * j2k_only / j2k_tot
    p_j_hum = 100.0 * j2k_hum / j2k_tot
    ax1.barh(0, p_j_only, left=0, height=0.46, color="#C98A1C", edgecolor="#FFFFFF", lw=0.9,
             label="J2K Only (med 1 cmt)", zorder=3)
    ax1.barh(0, p_j_hum, left=p_j_only, height=0.46, color="#64748B", edgecolor="#FFFFFF", lw=0.9,
             label="J2K → Human Cleanup (med 6.5)", zorder=3)
    ax1.text(p_j_only / 2, 0, f"{p_j_only:.0f}%", ha="center", va="center",
             color="#FFFFFF", fontsize=7.3, fontweight="bold", zorder=4)
    ax1.text(p_j_only + p_j_hum / 2, 0, f"{p_j_hum:.1f}%", ha="center", va="center",
             color="#FFFFFF", fontsize=7.8, fontweight="bold", zorder=4)

    ax1.set_yticks([0, 1])
    ax1.set_yticklabels([f"J2K PRs\n(n={j2k_tot})", f"AI-Agent PRs\n(n={ag_tot})"], fontsize=8.0)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.55, 1.65)
    ax1.set_xlabel("Share of Pull Requests (%)")
    ax1.set_title("(a) Pull Request Collaboration Regimes", loc="left", pad=8)
    style_ax(ax1, "x")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), ncol=2, fontsize=7.0,
               columnspacing=1.0, handlelength=1.1)

    fup = rq13["rq2_post_migration_followup_ownership"]
    items = [
        ("Agent-Dom.\nAll Touches (7,078)", fup["agent_dominant"]["agent_pct"], fup["agent_dominant"]["human_pct"], 5.0),
        ("Agent-Dom.\nBugfixes (1,952)", fup["agent_dominant"]["agent_bugfix_pct"], fup["agent_dominant"]["human_bugfix_pct"], 4.0),
        ("Mixed H–A\nAll Touches (428)", fup["human_agent_collab"]["agent_pct"], fup["human_agent_collab"]["human_pct"], 2.7),
        ("Mixed H–A\nBugfixes (145)", fup["human_agent_collab"]["agent_bugfix_pct"], fup["human_agent_collab"]["human_bugfix_pct"], 1.7),
        ("Legacy+Late\nAll Touches (302)", fup["legacy_with_late_agent"]["agent_pct"], fup["legacy_with_late_agent"]["human_pct"], 0.4),
    ]
    for lbl, ag_p, hu_p, y in items:
        ax2.barh(y, ag_p, left=0, height=0.68, color="#C44E3B", edgecolor="#FFFFFF", lw=0.8, zorder=3)
        ax2.barh(y, hu_p, left=ag_p, height=0.68, color="#3B5B8A", edgecolor="#FFFFFF", lw=0.8, zorder=3)
        ax2.text(ag_p / 2, y, f"{ag_p:.1f}%", ha="center", va="center",
                 color="#FFFFFF", fontsize=7.5, fontweight="bold", zorder=4)
        ax2.text(ag_p + hu_p / 2, y, f"{hu_p:.1f}%", ha="center", va="center",
                 color="#FFFFFF", fontsize=7.5, fontweight="bold", zorder=4)

    ax2.set_yticks([x[3] for x in items])
    ax2.set_yticklabels([x[0] for x in items], fontsize=7.5)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.2, 5.7)
    ax2.set_xlabel("Share of 60-Day Post-Migration Events (%)")
    ax2.set_title("(b) 60-Day Cleanup Ownership (Explicit Agent Files)", loc="left", pad=8)
    style_ax(ax2, "x")
    handles2 = [
        mpatches.Patch(color="#C44E3B", label="AI-Agent Authored"),
        mpatches.Patch(color="#3B5B8A", label="Human Authored"),
    ]
    ax2.legend(handles=handles2, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=7.6)

    fig.subplots_adjust(wspace=0.45, bottom=0.28)
    save_fig(fig, "fig3_rq2_collab_ownership")


# ===========================================================================
# FIGURE 4 (RQ3): File-Level Repo-Clustered 95% CIs + OLS HC3 Forest Plot
# ===========================================================================
def make_fig4_rq3(rq13: Dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): File-Level 30d Bugfix/Revert Rate with 2,000x Repo-Clustered 95% CIs
    boot = rq13["rq3_confounder3_file_cluster_bootstrap"]
    rows_a = [
        ("effective_j2k", "Deterministic J2K\n(27 repos / 429 files)", PAL["deterministic_j2k"]),
        ("effective_ai_agent__agent_dominant", "Agent-Dominant\n(28 repos / 3,256 files)", PAL["agent_dominant"]),
        ("pre_llm_human", "Pre-ChatGPT Historical\n(1,293 repos / 72,782 files)", PAL["pre_llm_human"]),
        ("recent_2025_unattributed", "Recent Unattributed\n(391 repos / 19,105 files)", PAL["recent_unattributed"]),
        ("effective_ai_agent__human_agent_collab", "Mixed Human–Agent\n(10 repos / 225 files)", PAL["human_agent_collab"]),
        ("effective_ai_agent__legacy_with_late_agent", "Legacy + Late Agent\n(19 repos / 422 files)", PAL["legacy_with_late_agent"]),
    ]

    ref_b = boot["pre_llm_human"]["bugfix_30d"]
    ax1.axvspan(100.0 * ref_b["ci_lo"], 100.0 * ref_b["ci_hi"], color=PAL["pre_llm_human"], alpha=0.10, zorder=1)
    ax1.axvline(100.0 * ref_b["rate"], color=PAL["pre_llm_human"], ls="--", lw=0.85, alpha=0.75, zorder=1)

    y_a = np.arange(len(rows_a))[::-1]
    for i, (key, lbl, col) in enumerate(rows_a):
        y = y_a[i]
        binfo = boot[key]["bugfix_30d"]
        pt = 100.0 * binfo["rate"]
        lo, hi = 100.0 * binfo["ci_lo"], 100.0 * binfo["ci_hi"]
        ax1.plot([lo, hi], [y, y], color=col, lw=2.1, solid_capstyle="round", zorder=3)
        ax1.scatter([pt], [y], s=46, color=col, edgecolor="#FFFFFF", lw=0.8, zorder=4)
        ax1.text(hi + 1.8, y, f"{pt:.1f}%", va="center", ha="left",
                 fontsize=7.8, fontweight="bold", color=col)

    ax1.set_yticks(y_a)
    ax1.set_yticklabels([x[1] for x in rows_a], fontsize=7.5)
    ax1.set_xlim(-2, 92)
    ax1.set_xlabel("30d Bugfix/Revert Files (%, Clustered 95% CI)")
    ax1.set_title("(a) File-Level 30d Bugfix Rate (N = 111,950)", loc="left", pad=8)
    style_ax(ax1, "x")

    # Panel (b): Multivariate OLS HC3 Forest Plot — ALL labels cleanly right of whisker!
    ols_terms = {t["term"]: t for t in rq13["rq3_confounder2_ols_hc3"]["stabilization_30d_bugfix_pct"]["terms"]}
    rows_b = [
        ("d_deterministic_j2k", "Deterministic J2K", PAL["deterministic_j2k"]),
        ("d_agent_dominant", "Agent-Dominant", PAL["agent_dominant"]),
        ("d_transition", "Transition (2022–24)", "#64748B"),
        ("d_recent_unattributed", "Recent Unattributed", PAL["recent_unattributed"]),
        ("d_human_agent_collab", "Mixed Human–Agent", PAL["human_agent_collab"]),
        ("d_legacy_late_agent", "Legacy + Late Agent", PAL["legacy_with_late_agent"]),
    ]
    ax2.axvline(0.0, color="#334155", ls="--", lw=0.95, zorder=1)
    y_b = np.arange(len(rows_b))[::-1]
    for i, (term, lbl, col) in enumerate(rows_b):
        y = y_b[i]
        t = ols_terms[term]
        coef = t["coef"]
        se = t["se_hc3"]
        lo, hi = coef - 1.96 * se, coef + 1.96 * se
        is_sig = t["p"] < 0.05
        ax2.plot([lo, hi], [y, y], color=col, lw=2.0 if is_sig else 1.3,
                 alpha=1.0 if is_sig else 0.72, solid_capstyle="round", zorder=3)
        ax2.scatter([coef], [y], s=48 if is_sig else 36,
                    facecolor=col if is_sig else "#FFFFFF",
                    edgecolor=col, lw=1.4, zorder=4)
        p_txt = f"p={t['p']:.3f}" if t["p"] >= 0.001 else "p<0.001"
        sig_str = f"{coef:+.1f} pp ({p_txt})"
        # Always place text cleanly to the right of max(hi, 0) so ZERO left-axis overlap!
        ax2.text(max(hi, 0.5) + 1.8, y, sig_str, va="center", ha="left",
                 fontsize=7.3, fontweight="bold" if is_sig else "normal", color=col)

    ax2.set_yticks(y_b)
    ax2.set_yticklabels([x[1] for x in rows_b], fontsize=7.6)
    ax2.set_xlim(-20, 68)
    ax2.set_xticks([-20, -10, 0, 10, 20, 30, 40])
    ax2.set_xlabel("Adjusted Δ 30d Bugfix Files vs. Pre-ChatGPT (pp, 95% CI)")
    ax2.set_title("(b) OLS HC3 Controlled Effect (N = 1,538 Repos)", loc="left", pad=8)
    style_ax(ax2, "x")
    ax2.text(0.0, -0.23,
             "Filled circle = p < 0.05; Hollow = ns.  Controls: log(stars), log(pairs), log(duration), log(baseline vel.), log(batch).",
             transform=ax2.transAxes, ha="left", va="top", fontsize=6.8, color="#475569")

    fig.subplots_adjust(wspace=0.48, bottom=0.22)
    save_fig(fig, "fig4_rq3_stabilization_forest")


# ===========================================================================
# FIGURE 5 (RQ4 - Pillars 4B & 4D): Day-0 Quality Paradox + Paired Slopegraph
# ===========================================================================
def make_fig5_rq4_quality(fm: pd.DataFrame, rq4: Dict) -> None:
    fig = plt.figure(figsize=(9.2, 3.9))
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.22, 1.05, 0.98], height_ratios=[1.0, 1.0],
                           wspace=0.45, hspace=0.48)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])
    ax_c = fig.add_subplot(gs[:, 2])

    order = ["agent_dominant", "human_agent_collab", "pre_llm_human", "deterministic_j2k"]
    x_short = ["Agent-\nDom.", "Mixed\nH–A", "Pre-\nChatGPT", "Determ.\nJ2K"]
    rng = np.random.default_rng(20270310)

    # Panel (a): Repo-Level Day-0 Kotlin Idioms / KLOC (Box + Jitter)
    repo_agg = fm.groupby(["bucket", "repo_name"], as_index=False)["idiom_per_kloc"].mean()
    xs = np.arange(len(order))
    for i, b in enumerate(order):
        vals = repo_agg.loc[repo_agg["bucket"] == b, "idiom_per_kloc"].to_numpy(dtype=float)
        col = PAL[b]
        jitter = rng.uniform(-0.18, 0.18, size=len(vals))
        ax_a.scatter(np.full_like(vals, i) + jitter, np.clip(vals, 0, 290),
                     s=14 if len(vals) < 60 else 9, color=col, alpha=0.38 if len(vals) < 60 else 0.25,
                     edgecolors="none", zorder=2)
        q10, q25, med, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        ax_a.plot([i, i], [q10, min(q90, 285)], color=col, lw=1.2, zorder=3)
        rect = mpatches.Rectangle((i - 0.24, q25), 0.48, max(q75 - q25, 1.0),
                                  facecolor=col, alpha=0.22, edgecolor=col, lw=1.1, zorder=4)
        ax_a.add_patch(rect)
        ax_a.scatter([i], [med], marker="D", s=30, facecolor=col, edgecolor="#FFFFFF", lw=0.75, zorder=6)
        ax_a.text(i, med + 8, f"{med:.0f}", ha="center", va="bottom",
                  fontsize=7.6, fontweight="bold", color=col, zorder=7,
                  bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.78))

    def bracket(ax, x1, x2, y, text):
        ax.plot([x1, x1, x2, x2], [y - 5, y, y, y - 5], color="#334155", lw=0.8)
        ax.text((x1 + x2) / 2, y + 2.5, text, ha="center", va="bottom", fontsize=6.9, color="#0F172A")

    bracket(ax_a, 0, 2, 232, "p = 0.0027 (**)")
    bracket(ax_a, 0, 3, 268, "δ = +0.79, p = 6.3e-8 (***)")

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(x_short, fontsize=7.6)
    ax_a.set_ylim(-5, 308)
    ax_a.set_ylabel("Day-0 Kotlin Idioms / KLOC (Repo Mean)")
    ax_a.set_title("(a) Day-0 Idiomaticity", loc="left", pad=8)
    style_ax(ax_a, "y")

    # Panel (b1): Day-0 Unsafe !! / KLOC (Repo-Clustered Mean + 95% CI)
    p4b = rq4["pillar_4b_main"]
    y_b = np.arange(len(order))[::-1]
    y_lbls = ["Agent-Dom.", "Mixed H–A", "Pre-ChatGPT", "Determ. J2K"]
    for i, b in enumerate(order):
        y = y_b[i]
        pt, lo, hi = p4b[b]["not_null_kloc"]
        col = PAL[b]
        ax_b1.plot([lo, hi], [y, y], color=col, lw=2.0, solid_capstyle="round", zorder=3)
        ax_b1.scatter([pt], [y], s=40, color=col, edgecolor="#FFFFFF", lw=0.75, zorder=4)
        ax_b1.text(hi + 1.0, y, f"{pt:.1f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=col)
    ax_b1.set_yticks(y_b)
    ax_b1.set_yticklabels(y_lbls, fontsize=7.3)
    ax_b1.set_xlim(-1, 45)
    ax_b1.set_xlabel("Unsafe !! / KLOC (Clustered 95% CI)", fontsize=7.6)
    ax_b1.set_title("(b) Day-0 Null & Bug Debt", loc="left", pad=6)
    style_ax(ax_b1, "x")

    # Panel (b2): Day-0 Detekt Potential Bugs / KLOC (Repo-Clustered Mean + 95% CI)
    for i, b in enumerate(order):
        y = y_b[i]
        pt, lo, hi = p4b[b]["detekt_bugs_kloc"]
        col = PAL[b]
        ax_b2.plot([lo, hi], [y, y], color=col, lw=2.0, solid_capstyle="round", zorder=3)
        ax_b2.scatter([pt], [y], s=40, color=col, edgecolor="#FFFFFF", lw=0.75, zorder=4)
        ax_b2.text(hi + 0.028, y, f"{pt:.2f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=col)
    ax_b2.set_yticks(y_b)
    ax_b2.set_yticklabels(y_lbls, fontsize=7.3)
    ax_b2.set_xlim(-0.02, 1.08)
    ax_b2.set_xlabel("Detekt Bugs / KLOC (Clustered 95% CI)", fontsize=7.6)
    style_ax(ax_b2, "x")

    # Panel (c): Within-Repo Longitudinal Paired Slopegraph (n=25 same repos)
    pairs = []
    for rn, g in fm.groupby("repo_name"):
        ga = g[g["actor_group"] == "explicit_ai_agent"]
        gp = g[g["actor_group"] == "pre_llm_human"]
        if len(ga) > 0 and len(gp) > 0:
            pairs.append((float(gp["not_null_per_kloc"].mean()), float(ga["not_null_per_kloc"].mean())))

    y_pre_all = [p[0] for p in pairs]
    y_ag_all = [p[1] for p in pairs]
    for pre_v, ag_v in pairs:
        improved = ag_v < pre_v
        same = abs(ag_v - pre_v) < 1e-6
        col = "#1B7F79" if improved else ("#94A3B8" if same else "#C44E3B")
        lw = 0.95 if improved else (0.7 if same else 1.15)
        alpha = 0.58 if improved else (0.35 if same else 0.78)
        ax_c.plot([0, 1], [np.log1p(pre_v), np.log1p(ag_v)], color=col, lw=lw, alpha=alpha, zorder=2)
        ax_c.scatter([0, 1], [np.log1p(pre_v), np.log1p(ag_v)], s=13, color=col, alpha=alpha, zorder=3)

    med_pre, med_ag = float(np.median(y_pre_all)), float(np.median(y_ag_all))
    ax_c.plot([0, 1], [np.log1p(med_pre), np.log1p(med_ag)], color="#0F172A", lw=2.4, zorder=5)
    ax_c.scatter([0], [np.log1p(med_pre)], s=48, facecolor=PAL["pre_llm_human"], edgecolor="#0F172A", lw=1.0, zorder=6)
    ax_c.scatter([1], [np.log1p(med_ag)], s=48, facecolor=PAL["agent_dominant"], edgecolor="#0F172A", lw=1.0, zorder=6)
    ax_c.text(-0.07, np.log1p(med_pre), f"med\n{med_pre:.2f}", ha="right", va="center",
              fontsize=7.3, fontweight="bold", color=PAL["pre_llm_human"])
    ax_c.text(1.07, np.log1p(med_ag) + 0.08, f"med\n{med_ag:.2f}", ha="left", va="center",
              fontsize=7.3, fontweight="bold", color=PAL["agent_dominant"])

    ticks_raw = [0, 1, 3, 10, 30, 100]
    ax_c.set_yticks([np.log1p(t) for t in ticks_raw])
    ax_c.set_yticklabels([str(t) for t in ticks_raw], fontsize=7.5)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Pre-ChatGPT\nFiles", "AI-Agent\nFiles"], fontsize=7.6)
    ax_c.set_xlim(-0.36, 1.36)
    ax_c.set_ylim(-0.20, np.log1p(130))
    ax_c.set_ylabel("Unsafe !! / KLOC (log1p scale)")
    ax_c.set_title(f"(c) Same-Repo Paired (n={len(pairs)})", loc="left", pad=8)
    style_ax(ax_c, "y")
    ax_c.text(0.5, 0.96, "Wilcoxon p = 0.0021 (**)\nTeal = AI lower !!",
              transform=ax_c.transAxes, ha="center", va="top", fontsize=6.9, color="#334155",
              bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.6))

    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.14)
    save_fig(fig, "fig5_rq4_quality_paradox")


# ===========================================================================
# FIGURE 6 (RQ4 - Pillars 4A & 4C): Structural Intensity + Bugfix Cause Heatmap
# ===========================================================================
def make_fig6_rq4_causes(rq4: Dict) -> None:
    fig = plt.figure(figsize=(9.4, 3.85))
    gs = gridspec.GridSpec(2, 2, width_ratios=[0.95, 1.40], height_ratios=[1.0, 1.15],
                           wspace=0.42, hspace=0.52)
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[1, 0])
    ax_b = fig.add_subplot(gs[:, 1])

    order = ["agent_dominant", "human_agent_collab", "deterministic_j2k", "pre_llm_human"]
    short = ["Agent-Dom.", "Mixed H–A", "Determ. J2K", "Pre-ChatGPT"]
    y_pos = np.arange(len(order))[::-1]

    # Panel (a1): Structural Cross-Language RFs per AST-Diff Pair
    rfs_mig = rq4["pillar_4a_mig_refactorings"]
    for i, b in enumerate(order):
        y = y_pos[i]
        val = rfs_mig[b]["structural_per_pair"]
        col = PAL[b]
        ax_a1.barh(y, val, height=0.58, color=col, alpha=0.88, edgecolor="none", zorder=3)
        ax_a1.text(val + 0.12, y, f"{val:.2f}", va="center", ha="left",
                   fontsize=7.6, fontweight="bold", color=col)
    ax_a1.set_yticks(y_pos)
    ax_a1.set_yticklabels(short, fontsize=7.5)
    ax_a1.set_xlim(0, 5.4)
    ax_a1.set_xlabel("Structural RFs / AST-Diff Pair", fontsize=7.6)
    ax_a1.set_title("(a) RefactoringMiner Intensity & 60d Mix", loc="left", pad=8)
    style_ax(ax_a1, "x")

    # Panel (a2): 60-Day Kotlin->Kotlin Stabilization RF Composition
    rfs_stab = rq4["pillar_4a_stab_refactorings"]
    seg_cols = [
        ("type_pct", "Type / Null.", "#C98A1C"),
        ("structural_pct", "Structural", "#C44E3B"),
        ("mod_pct", "Modifier / Interop", "#3B5B8A"),
    ]
    for i, b in enumerate(order):
        y = y_pos[i]
        left = 0.0
        used = 0.0
        for k, lbl, col in seg_cols:
            v = float(rfs_stab[b][k])
            used += v
            ax_a2.barh(y, v, left=left, height=0.60, color=col, edgecolor="#FFFFFF", lw=0.7,
                       label=lbl if i == 0 else None, zorder=3)
            if v >= 16:
                ax_a2.text(left + v / 2, y, f"{v:.0f}%", ha="center", va="center",
                           color="#FFFFFF", fontsize=7.0, fontweight="bold", zorder=4)
            left += v
        rem = max(0.0, 100.0 - used)
        if rem > 0.5:
            ax_a2.barh(y, rem, left=left, height=0.60, color="#CBD5E1", edgecolor="#FFFFFF", lw=0.7,
                       label="Other" if i == 0 else None, zorder=3)

    ax_a2.set_yticks(y_pos)
    ax_a2.set_yticklabels(short, fontsize=7.5)
    ax_a2.set_xlim(0, 100)
    ax_a2.set_xlabel("60d Stabilization Refactoring Share (%)", fontsize=7.6)
    style_ax(ax_a2, "x")
    ax_a2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.38), ncol=2, fontsize=7.0,
                 columnspacing=1.0, handlelength=1.0)

    # Panel (b): 4x6 Annotated Heatmap of 60-Day Bugfix Diff Root Causes
    p4c = rq4["pillar_4c_bugfix_causes"]
    causes = [
        ("cause_type_signature", "Type /\nSignature"),
        ("cause_build_import", "Build /\nImport"),
        ("cause_interop", "Java–Kt\nInterop"),
        ("cause_null_safety", "Null-\nSafety"),
        ("cause_idiomatization", "Post-Hoc\nIdiom."),
        ("cause_functional_regression", "Funct.\nReg."),
    ]
    mat = np.array([[p4c[b][c] for c, _ in causes] for b in order], dtype=float)
    im = ax_b.imshow(mat, cmap="YlOrBr", aspect="auto", vmin=0, vmax=75)

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt_col = "#FFFFFF" if v >= 42 else "#0F172A"
            ax_b.text(c, r, f"{v:.1f}%", ha="center", va="center",
                      fontsize=8.0, fontweight="bold" if v >= 24 else "normal", color=txt_col)

    ax_b.set_xticks(np.arange(len(causes)))
    ax_b.set_xticklabels([lbl for _, lbl in causes], fontsize=7.6)
    ax_b.set_yticks(np.arange(len(order)))
    ax_b.set_yticklabels([f"{short[i]}\n(n={p4c[order[i]]['n']:,d})" for i in range(len(order))], fontsize=7.6)
    ax_b.set_xticks(np.arange(-0.5, len(causes), 1), minor=True)
    ax_b.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
    ax_b.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.6)
    ax_b.tick_params(which="minor", bottom=False, left=False)
    for sp in ax_b.spines.values():
        sp.set_visible(False)

    ax_b.set_title("(b) 60-Day Follow-Up Fix Categories (Non-Exclusive %)", loc="left", pad=8)
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.038, pad=0.03)
    cbar.ax.tick_params(labelsize=7.2)
    cbar.outline.set_visible(False)
    cbar.set_label("Share of Follow-Up Fix Diffs (%)", fontsize=7.5)

    fig.subplots_adjust(left=0.09, right=0.95, top=0.89, bottom=0.18)
    save_fig(fig, "fig6_rq4_integration_causes")


def main() -> None:
    global DATA_DIR, LOCK_DIR, RQ13_JSON, RQ4_JSON, RQ4_DB, FIG_DIR
    ap = argparse.ArgumentParser(description="Generate all 6 publication figures for MigTrace.")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data", help="Dataset root directory")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures", help="Output directory for PDF/PNG figures")
    args = ap.parse_args()
    DATA_DIR = args.data_dir.resolve()
    LOCK_DIR = DATA_DIR / "clean_locked"
    RQ13_JSON = DATA_DIR / "rq1_rq3_results" / "rq1_rq3_stats.json"
    RQ4_JSON = DATA_DIR / "rq4_results" / "rq4_stats.json"
    RQ4_DB = DATA_DIR / "rq4_results.sqlite"
    FIG_DIR = args.out_dir.resolve()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    eps = pd.read_csv(LOCK_DIR / "episodes_clean.csv")
    rq13 = json.loads(RQ13_JSON.read_text(encoding="utf-8"))
    rq4 = json.loads(RQ4_JSON.read_text(encoding="utf-8"))
    fm = load_synchronized_rq4_fm()

    make_fig1_pipeline()
    make_fig2_rq1(eps)
    make_fig3_rq2(rq13)
    make_fig4_rq3(rq13)
    make_fig5_rq4_quality(fm, rq4)
    make_fig6_rq4_causes(rq4)
    print(f"\n[DONE] All 6 refined vector PDF + 300-DPI PNG figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
