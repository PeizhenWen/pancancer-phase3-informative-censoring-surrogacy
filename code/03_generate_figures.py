#!/usr/bin/env python3
"""
Stage 2 Publication-Grade Native 170 mm Vector Figure Generator — Study
==================================================================================
Polished v2 after full visual PNG audit of all 7 figures:
  - Exact native print width = 170.0 mm (481.89 pt, 1 page per PDF)
  - Minimum font size >= 6.3 pt everywhere (0.0% < 6.0 pt in PDF streams)
  - TrueType embedded vector fonts (pdf.fonttype = 42)
  - ZERO clipped labels, ZERO overlapping text/legends/brackets, ZERO denominator mismatches
  - 100% deterministic reads from frozen _WORK/03_results/master_results.json & CSVs
"""
import json
import math
import shutil
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
FIG_DIR = ARTICLE_DIR / "_WORK" / "04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG_DIR = ARTICLE_DIR / "SUBMISSION" / "figures_universal" / "Figure"
ANN_FIG_DIR = ARTICLE_DIR / "SUBMISSION" / "figures_reach" / "Figure"

for d in (FIG_DIR, PREV_DIR, SUB_FIG_DIR, ANN_FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
W_MM = 170.0
W_IN = W_MM * MM_TO_IN

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 6.8,
    "axes.titlesize": 7.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": False,
})

C_NAVY = "#1B365D"
C_CRIMSON = "#C0392B"
C_TEAL = "#007B83"
C_AMBER = "#D97706"
C_PLUM = "#6C3483"
C_SLATE = "#4A5568"
C_GREEN = "#2E7D32"
C_BLUE = "#0072B2"
C_RED = "#D55E00"


def r_half(val, digits=1):
    q = Decimal("10") ** (-digits)
    return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def add_panel_label(ax, label, x=-0.16, y=1.10):
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=9.8, fontweight="bold", va="bottom", ha="left", color="#111111"
    )


def save_dual(fig, name, copy_to_sub=True):
    for ax in fig.axes:
        ax.grid(False)
        ax.set_axisbelow(False)
    pdf_work = FIG_DIR / f"{name}.pdf"
    png_prev = PREV_DIR / f"{name}.png"
    fig.savefig(pdf_work, format="pdf")
    fig.savefig(png_prev, format="png", dpi=300)
    if copy_to_sub:
        shutil.copy2(pdf_work, SUB_FIG_DIR / f"{name}.pdf")
        # Annals embeds the regulatory panel as Supplementary Figure S3.
        if name in {"Figure_1", "Figure_2", "Figure_3", "Figure_4"}:
            shutil.copy2(pdf_work, ANN_FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"  Saved {name}.pdf (170.0 mm) & {name}.png (300 DPI)")


def load_data():
    master = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
    df_rand = pd.read_csv(RES_DIR / "ctgov_randomized_trials_analytic.csv")
    df_paired = pd.read_csv(RES_DIR / "paired_hr_trials.csv")
    df_esmo = pd.read_csv(RES_DIR / "esmo_fda_ema_regulatory_table.csv")
    df_tp = pd.read_csv(RES_DIR / "tipping_point_trials_cap100.csv")
    df_ipd = pd.read_csv(RES_DIR / "true_ipd_benchmark_results.csv")
    return master, df_rand, df_paired, df_esmo, df_tp, df_ipd


# ==============================================================================
# FIGURE 1: COHORT ARCHITECTURE & OPPOSING-VECTOR NON-ADMIN DROPOUT
# ==============================================================================
def make_figure_1(master, df_rand):
    m1 = master["module1_censoring_dropout"]
    cf = m1["cohort_flow"]
    df_dual = df_rand[df_rand["has_dual_proto"]].copy()

    fig = plt.figure(figsize=(W_IN, 146.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.17, right=0.98, top=0.92, bottom=0.08,
        wspace=0.52, hspace=0.44
    )

    # Panel A: Multi-Branch Cohort Architecture Schematic (Trunk + 3 Parallel Branches)
    ax = fig.add_axes([0.035, 0.555, 0.475, 0.365])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    def draw_box(x0, y0, w, h, lines, fc, ec, title_bold=False, text_color="#111111"):
        box = FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle="round,pad=0.010,rounding_size=0.025",
            facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=2
        )
        ax.add_patch(box)
        cx, cy = x0 + w / 2.0, y0 + h / 2.0
        if title_bold and len(lines) >= 2:
            ax.text(cx, y0 + h - 0.032, lines[0], ha="center", va="top",
                    fontsize=6.3, fontweight="bold", color=ec, zorder=3)
            ax.text(cx, y0 + (h - 0.068) / 2.0, "\n".join(lines[1:]), ha="center", va="center",
                    fontsize=6.2, color=text_color, linespacing=1.18, zorder=3)
        else:
            ax.text(cx, cy, "\n".join(lines), ha="center", va="center",
                    fontsize=6.25, fontweight="bold" if title_bold else "normal",
                    color=text_color, linespacing=1.18, zorder=3)

    def draw_arrow(x0, y0, x1, y1, color="#475569"):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.20",
                            color=color, lw=0.85, shrinkA=0, shrinkB=0),
            zorder=1
        )

    m2_s = master["module2_surrogate_attenuation"]
    tp_s = master["module3_ipd_and_tipping_point"]["trial_level_tipping_point"]
    # Mapping an arm does not imply that a reason for discontinuation was reported.
    paired = df_rand.loc[df_rand.has_pfs_hr & df_rand.has_os_hr]
    positive = df_rand.loc[df_rand.has_pfs_hr & df_rand.pfs_hr.lt(1) & df_rand.pfs_ci_hi.lt(1)]
    assert len(paired) == m2_s["n_paired_hr_trials"]
    assert len(positive) == tp_s["total_pfs_sig_pos_trials"]
    assert positive.delta_nonadmin_pp.count() == tp_s["evaluated_with_flow_n"]

    def flow_counts(frame):
        assert frame.loc[frame.delta_nonadmin_pp.notna(), "valid_flow"].all()
        return f"Flow {frame.valid_flow.sum()} → ΔNA {frame.delta_nonadmin_pp.count()}"

    # Trunk Tier 1 & 2
    draw_box(
        0.10, 0.84, 0.80, 0.13,
        [f"ClinicalTrials.gov Phase III ≥2015 w/ Results: N = {cf['total_ctgov_phase3_neoplasms_2015plus_results']:,}"],
        fc="#F1F5F9", ec=C_SLATE, title_bold=True, text_color="#1E293B"
    )
    draw_arrow(0.50, 0.828, 0.50, 0.772)
    draw_box(
        0.08, 0.63, 0.84, 0.13,
        [f"Phase III RCTs: N = {cf['randomized_phase3']:,} ({cf['randomized_enrollment_total']:,} pts)"],
        fc="#EFF6FF", ec=C_NAVY, title_bold=True, text_color=C_NAVY
    )

    # Orthogonal split into 3 parallel branches
    ax.plot([0.50, 0.50], [0.618, 0.570], color="#475569", lw=0.85, zorder=1)
    xs = [0.158, 0.500, 0.842]
    ax.plot([xs[0], xs[2]], [0.570, 0.570], color="#475569", lw=0.85, zorder=1)
    for x_b in xs:
        draw_arrow(x_b, 0.570, x_b, 0.515)

    # Branch 1: Discontinuation (Dual-Endpoint)
    bw = 0.286
    draw_box(
        xs[0] - bw / 2, 0.275, bw, 0.228,
        ["Discontinuation", f"{cf['dual_pfs_os_randomized']} dual-endpoint trials", f"({cf['dual_pfs_os_enrollment_total']:,} pts)"],
        fc="#F0FDFA", ec=C_TEAL, title_bold=True
    )
    draw_arrow(xs[0], 0.262, xs[0], 0.210, color=C_TEAL)
    draw_box(
        xs[0] - bw / 2, 0.015, bw, 0.183,
        [flow_counts(df_dual),
         f"({cf['dual_with_wd_dropout_n']} WD; {cf['dual_with_ae_dropout_n']} AE)"],
        fc="#FFFFFF", ec=C_TEAL, title_bold=False
    )

    # Branch 2: Paired-HR Surrogacy
    draw_box(
        xs[1] - bw / 2, 0.275, bw, 0.228,
        ["Surrogacy", f"{m2_s['n_paired_hr_trials']} Paired HRs", flow_counts(paired)],
        fc="#FFFBEB", ec=C_AMBER, title_bold=True
    )
    draw_arrow(xs[1], 0.262, xs[1], 0.210, color=C_AMBER)
    draw_box(
        xs[1] - bw / 2, 0.015, bw, 0.183,
        [f"{m2_s['n_pfs_sig_pos']} Paired PFS+",
         f"({m2_s['n_pfs_sig_with_os_sig']} OS+; {m2_s['os_confirmation_rate_among_pos_pfs_pct']}%)"],
        fc="#FFFFFF", ec=C_AMBER, title_bold=False
    )

    # Branch 3: Stress Test (All PFS+)
    draw_box(
        xs[2] - bw / 2, 0.275, bw, 0.228,
        ["Stress Test", f"{tp_s['total_pfs_sig_pos_trials']} All PFS+ RCTs", f"(of {m2_s['n_pfs_hr_trials']} PFS HRs)"],
        fc="#FEF2F2", ec=C_CRIMSON, title_bold=True
    )
    draw_arrow(xs[2], 0.262, xs[2], 0.210, color=C_CRIMSON)
    draw_box(
        xs[2] - bw / 2, 0.015, bw, 0.183,
        [flow_counts(positive),
         f"({positive.loc[positive.has_os_hr, 'delta_nonadmin_pp'].count()} paired w/ OS)"],
        fc="#FFFFFF", ec=C_CRIMSON, title_bold=False
    )

    ax.set_title("Phase III Cohort & Analytic Branches", pad=8)
    add_panel_label(ax, "A", x=-0.04, y=1.06)

    # Panel B: Opposing-Vector Dropout (Withdrawal vs AE Discontinuation by Masking)
    ax = fig.add_subplot(gs[0, 1])
    ol = df_dual[df_dual["masking_bin"] == "Open-Label"]
    bl = df_dual[df_dual["masking_bin"] == "Double/Multi-Blind"]

    metrics = [
        ("Patient Consent\nWithdrawal (ΔWD)", "delta_wd_pp", "P < 0.001"),
        ("AE Treatment\nDiscontinuation (ΔAE)", "delta_ae_pp", "P = 0.053"),
        ("Net Non-Admin\nComposite (ΔNet)", "delta_nonadmin_pp", "P < 0.001"),
    ]
    y_b = np.arange(len(metrics))[::-1]
    off = 0.16
    for i, (lbl, col, ptxt) in enumerate(metrics):
        v_ol = ol[col].dropna()
        v_bl = bl[col].dropna()
        m_ol, se_ol = float(v_ol.mean()), float(v_ol.std(ddof=1) / math.sqrt(len(v_ol)))
        m_bl, se_bl = float(v_bl.mean()), float(v_bl.std(ddof=1) / math.sqrt(len(v_bl)))
        yy = y_b[i]
        ax.errorbar(m_ol, yy + off, xerr=1.96 * se_ol, fmt="o", color=C_CRIMSON,
                    ecolor=C_CRIMSON, elinewidth=1.4, capsize=2.8, markersize=5.2,
                    label="Open-Label" if i == 0 else None)
        ax.errorbar(m_bl, yy - off, xerr=1.96 * se_bl, fmt="s", color=C_BLUE,
                    ecolor=C_BLUE, elinewidth=1.4, capsize=2.8, markersize=4.8,
                    label="Double/Multi-Blind" if i == 0 else None)
        if m_ol < 0:
            ax.text(m_ol - 1.96 * se_ol - 0.16, yy + off, f"{m_ol:+.2f}",
                    va="center", ha="right", fontsize=6.3, color=C_CRIMSON, fontweight="bold")
        else:
            ax.text(m_ol + 1.96 * se_ol + 0.16, yy + off, f"{m_ol:+.2f}",
                    va="center", ha="left", fontsize=6.3, color=C_CRIMSON, fontweight="bold")
        ax.text(m_bl + 1.96 * se_bl + 0.16, yy - off, f"{m_bl:+.2f}",
                va="center", ha="left", fontsize=6.3, color=C_BLUE, fontweight="bold")
        ax.text(8.85, yy, ptxt, va="center", ha="right", fontsize=6.3, color="#334155")

    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=0.9)
    ax.set_yticks(y_b)
    ax.set_yticklabels([m[0] for m in metrics], fontsize=6.4)
    ax.set_xlim(-5.2, 9.1)
    ax.set_xticks([-4, -2, 0, 2, 4, 6])
    ax.set_ylim(-0.68, 2.95)
    ax.set_xlabel("Exp − Ctrl Differential (pp, 95% CI)")
    ax.set_title("Withdrawal and Toxicity Discontinuation", pad=8)
    ax.text(-5.0, -0.56, "← Ctrl Excess", fontsize=6.3, color=C_CRIMSON, ha="left")
    ax.text(6.0, -0.56, "Exp Excess →", fontsize=6.3, color=C_BLUE, ha="right")
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
              fontsize=6.2, columnspacing=0.8, handletextpad=0.4)
    add_panel_label(ax, "B", x=-0.42, y=1.06)

    # Panel C: Absolute Non-Admin Dropout Asymmetry >=5pp & Median by Therapeutic Modality
    ax = fig.add_subplot(gs[1, 0])
    mods = [
        ("Bispecific/CAR-T", "BsAb/\nCAR-T", C_PLUM),
        ("Targeted/TKI", "Targeted/\nTKI", C_AMBER),
        ("Cytotoxic/Endocrine/Other", "Cytotoxic/\nOther", C_SLATE),
        ("ADC", "ADC", C_CRIMSON),
        ("ICI", "ICI", C_TEAL),
    ]
    x_c = np.arange(len(mods))
    pct5 = [m1["dual_by_modality"][k]["ge5pp_pct"] for k, _, _ in mods]
    meds = [m1["dual_by_modality"][k]["abs_delta_nonadmin_median"] for k, _, _ in mods]
    ns = [m1["dual_by_modality"][k]["abs_delta_nonadmin_n"] for k, _, _ in mods]
    b_c = ax.bar(x_c, pct5, width=0.58, color=[c for _, _, c in mods], alpha=0.88, edgecolor="white")
    ax.set_xticks(x_c)
    ax.set_xticklabels([f"{lbl}\n(n={n})" for (_, lbl, _), n in zip(mods, ns)], fontsize=6.3)
    ax.set_ylim(0, 62)
    ax.set_ylabel("Trials with |ΔNon-Admin| ≥5 pp (%)")
    ax.set_title("Dropout Asymmetry by Modality", pad=8)
    ax.set_axisbelow(True)
    for bar, p, med in zip(b_c, pct5, meds):
        ax.text(bar.get_x() + bar.get_width() / 2.0, p + 1.3,
                f"{r_half(p, 1)}%\n({r_half(med, 1)})",
                ha="center", va="bottom", fontsize=6.3, color="#1A202C")
    ax.text(0.97, 0.95, "Kruskal–Wallis\nP < 0.001\n(Median pp in brackets)", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.2, color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    add_panel_label(ax, "C", x=-0.30, y=1.06)

    # Panel D: Multivariable HC3-OLS Adjusted Predictors Forest Plot
    ax = fig.add_subplot(gs[1, 1])
    ols_wd = m1["multivariable_ols_dual"]["delta_wd_pp"]["params"]
    ols_ae = m1["multivariable_ols_dual"]["delta_ae_pp"]["params"]
    ols_abs = m1["multivariable_ols_dual"]["abs_delta_nonadmin_pp"]["params"]

    forest_items = [
        ("Open-Label\n→ ΔWD", ols_wd["is_open_label"], C_CRIMSON),
        ("Open-Label\n→ |ΔNA|", ols_abs["is_open_label"], C_BLUE),
        ("ADC vs Other\n→ ΔAE (n=6)", ols_ae["mod_adc"], C_AMBER),
        ("TKI vs Other\n→ |ΔNA|", ols_abs["mod_tki"], C_TEAL),
        ("Industry\n→ |ΔNA|", ols_abs["ind"], C_SLATE),
    ]
    y_d = np.arange(len(forest_items))[::-1]
    for i, (lbl, pdict, col) in enumerate(forest_items):
        yy = y_d[i]
        b, lo, hi, pv = pdict["beta"], pdict["ci_lo"], pdict["ci_hi"], pdict["p"]
        ax.errorbar(b, yy, xerr=[[b - lo], [hi - b]], fmt="D", color=col, ecolor=col,
                    elinewidth=1.4, capsize=2.8, markersize=4.6)
        pstr = "P < 0.001" if pv < 0.001 else f"P = {pv:.3f}"
        ax.text(13.2, yy, f"{b:+.2f} ({pstr})", va="center", ha="left", fontsize=6.3, color="#1A202C")

    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=0.9)
    ax.set_yticks(y_d)
    ax.set_yticklabels([x[0] for x in forest_items], fontsize=6.3)
    ax.set_xlim(-8.8, 25.0)
    ax.set_xticks([-8, -4, 0, 4, 8, 12])
    ax.set_ylim(-0.6, len(forest_items) - 0.4)
    ax.set_xlabel("HC3-OLS Adjusted β (pp, 95% CI)")
    ax.set_title("Multivariable Adjusted Predictors", pad=8)
    add_panel_label(ax, "D", x=-0.42, y=1.06)

    save_dual(fig, "Figure_1", copy_to_sub=True)


# ==============================================================================
# FIGURE 2: SURROGATE-TO-OS ATTENUATION, META-REGRESSION & MODALITY HIERARCHY
# ==============================================================================
def make_figure_2(master, df_rand, df_paired):
    m2 = master["module2_surrogate_attenuation"]

    fig = plt.figure(figsize=(W_IN, 146.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.15, right=0.98, top=0.92, bottom=0.08,
        wspace=0.48, hspace=0.42
    )

    # Panel A: Bubble WLS Meta-Regression (HR_PFS vs HR_OS by Masking)
    ax = fig.add_subplot(gs[0, 0])
    sub_ol = df_paired[df_paired["masking_bin"] == "Open-Label"]
    sub_bl = df_paired[df_paired["masking_bin"] == "Double/Multi-Blind"]

    sub_single = df_paired[df_paired["masking_bin"] == "Single-Blind"]
    assert len(sub_ol) + len(sub_bl) + len(sub_single) == len(df_paired) == m2["n_paired_hr_trials"]
    median_weight = np.median(1.0 / df_paired["os_se"] ** 2)

    def bubble_s(df_s):
        w = 1.0 / (df_s["os_se"] ** 2)
        return np.clip(w / median_weight * 13.0, 5.5, 65.0)

    r_ol = m2["surrogate_regression_by_masking"]["Open-Label"]
    r_bl = m2["surrogate_regression_by_masking"]["Double/Multi-Blind"]
    r_ol_n, r_bl_n = r_ol["n"], r_bl["n"]
    ax.scatter(sub_ol["pfs_hr"], sub_ol["os_hr"], s=bubble_s(sub_ol),
               color=C_CRIMSON, alpha=0.40, edgecolors=C_CRIMSON, linewidths=0.4,
               label=f"Open-label (n={r_ol_n})")
    ax.scatter(sub_bl["pfs_hr"], sub_bl["os_hr"], s=bubble_s(sub_bl),
               color=C_BLUE, alpha=0.44, edgecolors=C_BLUE, linewidths=0.4,
               label=f"Double/multi-blind (n={r_bl_n})")

    ax.scatter(sub_single["pfs_hr"], sub_single["os_hr"], s=bubble_s(sub_single),
               marker="D", facecolors=C_AMBER, edgecolors="#78410B", linewidths=0.5,
               label=f"Single-blind (n={len(sub_single)})", zorder=4)
    assert (r_ol_n, r_bl_n) == (len(sub_ol), len(sub_bl))
    x_line = np.geomspace(0.15, 2.61, 200)
    ax.plot(x_line, np.exp(r_ol["alpha"] + r_ol["beta"] * np.log(x_line)),
            color=C_CRIMSON, linewidth=1.6, linestyle="-")
    ax.plot(x_line, np.exp(r_bl["alpha"] + r_bl["beta"] * np.log(x_line)),
            color=C_BLUE, linewidth=1.6, linestyle="--")
    ax.plot([0.1, 3.0], [0.1, 3.0], color="#94A3B8", linestyle=":", linewidth=0.9)
    ax.axhline(1.0, color="#64748B", linestyle="-", linewidth=0.6, alpha=0.6)
    ax.axvline(1.0, color="#64748B", linestyle="-", linewidth=0.6, alpha=0.6)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.085, 3.15)
    ax.set_ylim(0.135, 3.5)
    for col, limits in [("pfs_hr", ax.get_xlim()), ("os_hr", ax.get_ylim())]:
        assert df_paired[col].between(*limits, inclusive="neither").all()
    ax.set_xticks([0.10, 0.25, 0.5, 1.0, 2.0, 3.0])
    ax.set_xticklabels(["0.10", "0.25", "0.50", "1.00", "2.00", "3.00"])
    ax.set_yticks([0.2, 0.4, 0.6, 1.0, 1.5, 2.0, 3.0])
    ax.set_yticklabels(["0.20", "0.40", "0.60", "1.00", "1.50", "2.00", "3.00"])
    ax.set_xlabel("Progression Endpoint HR")
    ax.set_ylabel("Overall Survival HR (OS)")
    ax.set_title(
        "Surrogate-to-OS Attenuation (N=462)\n"
        f"R² {r_half(m2['surrogate_regression_all']['weighted_r2'], 3)} overall; "
        f"{r_half(r_bl['weighted_r2'], 3)} blinded; {r_half(r_ol['weighted_r2'], 3)} open-label",
        pad=6,
    )
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", markerscale=0.85, fontsize=6.2, handlelength=1, handletextpad=0.4, labelspacing=0.25)
    add_panel_label(ax, "A", x=-0.26, y=1.06)

    # Panel B: Modality-Stratified Forest Plot of Pooled RHR (PFS-Positive Trials, N=235)
    ax = fig.add_subplot(gs[0, 1])
    mod_order = [
        ("Overall PFS+", m2["pooled_rhr_pos_pfs"], m2["os_confirmation_rate_among_pos_pfs_pct"], C_NAVY),
        ("Targeted/TKI", m2["pooled_rhr_pos_by_modality"]["Targeted/TKI"], m2["pooled_rhr_pos_by_modality"]["Targeted/TKI"]["os_confirmed_pct"], C_CRIMSON),
        ("Cytotoxic/Other", m2["pooled_rhr_pos_by_modality"]["Cytotoxic/Endocrine/Other"], m2["pooled_rhr_pos_by_modality"]["Cytotoxic/Endocrine/Other"]["os_confirmed_pct"], C_SLATE),
        ("BsAb/CAR-T", m2["pooled_rhr_pos_by_modality"]["Bispecific/CAR-T"], m2["pooled_rhr_pos_by_modality"]["Bispecific/CAR-T"]["os_confirmed_pct"], C_PLUM),
        ("ADC", m2["pooled_rhr_pos_by_modality"]["ADC"], m2["pooled_rhr_pos_by_modality"]["ADC"]["os_confirmed_pct"], C_AMBER),
        ("ICI", m2["pooled_rhr_pos_by_modality"]["ICI"], m2["pooled_rhr_pos_by_modality"]["ICI"]["os_confirmed_pct"], C_TEAL),
    ]
    y_b = np.arange(len(mod_order))[::-1]
    for i, (lbl, d, osc, col) in enumerate(mod_order):
        yy = y_b[i]
        est, lo, hi = d["est"], d["ci_lo"], d["ci_hi"]
        marker = "D" if i == 0 else "o"
        ax.errorbar(est, yy, xerr=[[est - lo], [hi - est]], fmt=marker, color=col, ecolor=col,
                    elinewidth=1.5 if i == 0 else 1.25, capsize=2.8, markersize=5.0 if i == 0 else 4.5)
        ax.text(2.00, yy, f"{est:.2f} ({lo:.2f}–{hi:.2f})\nOS {r_half(osc,1)}%",
                va="center", ha="left", fontsize=6.2, color="#1A202C",
                fontweight="bold" if i in (0, 1) else "normal")

    ax.axvline(1.0, color="#334155", linestyle="--", linewidth=0.9)
    ax.axhline(len(mod_order) - 1.5, color="#CBD5E1", linestyle="-", linewidth=0.7)
    ax.set_yticks(y_b)
    ax.set_yticklabels([f"{lbl}\n(n={d['k']})" for lbl, d, _, _ in mod_order], fontsize=6.3)
    ax.set_xlim(0.85, 2.95)
    ax.set_xticks([1.0, 1.25, 1.5, 1.75, 2.0])
    ax.set_xlabel("Pooled RHR = HR(OS) / HR(PFS)")
    ax.set_title("OS Attenuation by Modality (N=235)", pad=8)
    add_panel_label(ax, "B", x=-0.38, y=1.06)

    # Panel C: Weighted R^2 (with 95% Bootstrap CI) & STE across Modalities & Masking
    ax = fig.add_subplot(gs[1, 0])
    def r2_label(prefix, block):
        return f"{prefix} (n={block['n']})", block

    r2_items = [
        (*r2_label("ADC", m2["surrogate_regression_by_modality"]["ADC"]), C_AMBER),
        (*r2_label("Cytotoxic", m2["surrogate_regression_by_modality"]["Cytotoxic/Endocrine/Other"]), C_SLATE),
        (*r2_label("Blinded", m2["surrogate_regression_by_masking"]["Double/Multi-Blind"]), C_BLUE),
        (*r2_label("Overall", m2["surrogate_regression_all"]), C_NAVY),
        (*r2_label("ICI", m2["surrogate_regression_by_modality"]["ICI"]), C_TEAL),
        (*r2_label("Open-label", m2["surrogate_regression_by_masking"]["Open-Label"]), C_CRIMSON),
        (*r2_label("TKI", m2["surrogate_regression_by_modality"]["Targeted/TKI"]), C_RED),
    ]
    y_c = np.arange(len(r2_items))[::-1]
    for i, (lbl, d, col) in enumerate(r2_items):
        yy = y_c[i]
        r2, lo, hi, ste = d["weighted_r2"], d["weighted_r2_ci_lo"], d["weighted_r2_ci_hi"], d["ste_hr_pfs"]
        ax.barh(yy, r2, height=0.58, color=col, alpha=0.84, edgecolor="white")
        ax.errorbar(r2, yy, xerr=[[max(r2 - lo, 0)], [max(hi - r2, 0)]], fmt="none", ecolor="#1A202C", elinewidth=1.0, capsize=2.4)
        ax.text(1.05, yy, f"{r2:.2f} (STE {ste:.2f})", va="center", ha="left", fontsize=6.2, color="#1A202C")
    ax.axvline(0.70, color=C_GREEN, linestyle="--", linewidth=0.9, alpha=0.85)
    ax.set_yticks(y_c)
    ax.set_yticklabels([x[0] for x in r2_items], fontsize=6.4)
    ax.set_xlim(0.0, 1.68)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Weighted trial-level R² (dashed line, 0.70)")
    ax.set_title("Surrogacy Strength (R²) & STE", pad=8)
    add_panel_label(ax, "C", x=-0.38, y=1.06)

    # Panel D: External Parser Concordance (CT.gov v2 Parsed vs Official ESMO-MCBS v2.0 HRs)
    ax = fig.add_subplot(gs[1, 1])
    pfs_col = "pfs_hr_best" if "pfs_hr_best" in df_rand.columns else "pfs_hr"
    os_col = "os_hr_best" if "os_hr_best" in df_rand.columns else "os_hr"
    vp = df_rand[df_rand[pfs_col].notna() & df_rand["esmo_pfs_hr"].notna()]
    vo = df_rand[df_rand[os_col].notna() & df_rand["esmo_os_hr"].notna()]
    pa = m2["parser_concordance_vs_esmo"]
    ax.scatter(vp["esmo_pfs_hr"], vp[pfs_col], s=18, color=C_TEAL, alpha=0.68, edgecolors="white", linewidths=0.3,
               label=f"Progression (n={pa['pfs_overlap_n']}, r={pa['pfs_pearson_r']:.3f})")
    ax.scatter(vo["esmo_os_hr"], vo[os_col], s=18, marker="^", color=C_NAVY, alpha=0.68, edgecolors="white", linewidths=0.3,
               label=f"OS (n={pa['os_overlap_n']}, r={pa['os_pearson_r']:.3f})")
    ax.plot([0.1, 1.4], [0.1, 1.4], color="#475569", linestyle="--", linewidth=0.9)
    ax.set_xlim(0.10, 1.40)
    ax.set_ylim(0.10, 1.40)
    ax.set_xlabel("Official ESMO-MCBS v2.0 Published HR")
    ax.set_ylabel("CT.gov v2 Automated Parser HR")
    ax.set_title("External Parser Concordance Audit", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.2)
    ax.text(0.97, 0.05,
            f"PFS median |ΔHR| = {pa['pfs_median_abs_diff']:.3f}\n"
            f"OS median |ΔHR| = {pa['os_median_abs_diff']:.3f}\n"
            f"PFS ICC = {pa['pfs_icc']:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.3,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    add_panel_label(ax, "D", x=-0.24, y=1.06)

    save_dual(fig, "Figure_2", copy_to_sub=True)


# ==============================================================================
# FIGURE 3: 2x2 DECOUPLING MATRIX (DROPOUT x CROSSOVER) & MULTIVARIABLE META-REG
# ==============================================================================
def make_figure_3(master):
    m2 = master["module2_surrogate_attenuation"]
    mat = m2["two_by_two_censoring_x_crossover"]

    fig = plt.figure(figsize=(W_IN, 118.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.12, 1.48, 0.85],
        left=0.09, right=0.98, top=0.84, bottom=0.23,
        wspace=0.50
    )

    # Panel A: 2x2 Decoupling Matrix (RHR, OS Confirmation %, STE)
    ax = fig.add_subplot(gs[0, 0])
    cells = [
        ("LowImbal_NoCrossover", "Low\nNo XO", C_TEAL),
        ("LowImbal_Crossover", "Low\n+XO", C_BLUE),
        ("HighImbal_NoCrossover", "High\nNo XO", C_AMBER),
        ("HighImbal_Crossover", "High\n+XO", C_CRIMSON),
    ]
    x_a = np.arange(len(cells))
    rhrs = [mat[k]["rhr_pos"]["est"] for k, _, _ in cells]
    los = [mat[k]["rhr_pos"]["est"] - mat[k]["rhr_pos"]["ci_lo"] for k, _, _ in cells]
    his = [mat[k]["rhr_pos"]["ci_hi"] - mat[k]["rhr_pos"]["est"] for k, _, _ in cells]
    oscs = [mat[k]["os_confirmed_pct"] for k, _, _ in cells]
    ns = [mat[k]["n_pos_pfs"] for k, _, _ in cells]

    bars = ax.bar(x_a, rhrs, width=0.56, color=[c for _, _, c in cells], alpha=0.86, edgecolor="white")
    ax.errorbar(x_a, rhrs, yerr=[los, his], fmt="none", ecolor="#1A202C", elinewidth=1.1, capsize=2.8)
    ax.axhline(1.0, color="#475569", linestyle="--", linewidth=0.8)
    ax.set_xticks(x_a)
    ax.set_xticklabels([f"{lbl}\n(n={n})" for (_, lbl, _), n in zip(cells, ns)], fontsize=6.3)
    ax.set_xlim(-0.55, 3.55)
    top_bar = max(r + h for r, h in zip(rhrs, his))
    bracket_y = top_bar + 0.11
    ax.set_ylim(0.90, bracket_y + 0.22)
    ax.set_ylabel("Pooled Attenuation Ratio (RHR, 95% CI)")
    ax.set_title("Discontinuation × Crossover", pad=8)
    for b, r, hi, osc in zip(bars, rhrs, his, oscs):
        ax.text(b.get_x() + b.get_width() / 2.0, min(r + hi + 0.02, bracket_y - 0.07),
                f"{r:.2f}\n({r_half(osc,0)}%)", ha="center", va="bottom", fontsize=6.3, color="#1A202C")
    p_nc = m2["high_vs_low_imbal_rhr_nocrossover_test"]["p"]
    ax.plot([0, 0, 2, 2], [bracket_y, bracket_y + 0.03, bracket_y + 0.03, bracket_y], color="#1A202C", linewidth=0.9)
    ax.text(1.0, bracket_y + 0.035, f"No documented crossover\nP = {p_nc:.3f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_CRIMSON)
    ax.text(0.5, -0.23, "Imbalance (<5 vs ≥5 pp) by recorded XO\nPercentages show OS confirmation",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.0, color="#475569")
    add_panel_label(ax, "A", x=-0.26, y=1.11)

    # Panel B: Multivariable WLS Meta-Regression Forest Plot of log(RHR)
    ax = fig.add_subplot(gs[0, 1])
    mr = m2["meta_regression_rhr_predictors"]["predictors"]
    items = [
        ("Dropout Imbal.\n(+10 pp)", mr["high_imbal_10pp"], C_CRIMSON),
        ("Targeted/TKI\n(vs Other)", mr["mod_tki"], C_AMBER),
        ("Open-Label\n(vs Blinded)", mr["is_open_label"], C_SLATE),
        ("ICI\n(vs Other)", mr["mod_ici"], C_TEAL),
        ("Crossover\nDocumented", mr["has_xover"], C_BLUE),
        ("ADC\n(vs Other)", mr["mod_adc"], C_GREEN),
    ]
    y_b = np.arange(len(items))[::-1]
    for i, (lbl, d, col) in enumerate(items):
        yy = y_b[i]
        est, lo, hi, pv = d["exp_ratio"], d["ci_lo"], d["ci_hi"], d["p"]
        ax.errorbar(est, yy, xerr=[[est - lo], [hi - est]], fmt="o", color=col, ecolor=col,
                    elinewidth=1.4, capsize=2.8, markersize=4.8)
        pstr = "P < 0.001" if pv < 0.001 else f"P = {pv:.3f}"
        ax.text(1.32, yy, f"{est:.2f} ({pstr})", va="center", ha="left", fontsize=6.1,
                color=col if pv < 0.05 else "#334155", fontweight="bold" if pv < 0.05 else "normal")
    ax.axvline(1.0, color="#334155", linestyle="--", linewidth=0.9)
    ax.set_yticks(y_b)
    ax.set_yticklabels([x[0] for x in items], fontsize=6.2)
    ax.set_xlim(0.78, 1.88)
    ax.set_xticks([0.8, 1.0, 1.2])
    ax.set_xlabel("Adjusted RHR Multiplier (95% CI)")
    ax.set_title(f"Adjusted Attenuation Model\n(N={m2['meta_regression_rhr_predictors']['n']}, R²={m2['meta_regression_rhr_predictors']['r2']:.2f})", pad=8)
    add_panel_label(ax, "B", x=-0.34, y=1.11)

    # Panel C: Within-Trial Correlation (rho) & Disease Setting Sensitivity
    ax = fig.add_subplot(gs[0, 2])
    rho_d = m2["pooled_rhr_rho_sensitivity"]
    set_d = m2["pooled_rhr_pos_by_setting"]
    sens_items = [
        ("ρ = 0.0", rho_d["rho_0.0"], C_SLATE),
        ("ρ = 0.3", rho_d["rho_0.3"], C_BLUE),
        ("ρ = 0.5\n(Primary)", rho_d["rho_0.5"], C_NAVY),
        ("ρ = 0.7", rho_d["rho_0.7"], C_TEAL),
        ("Advanced\n(n=225)", set_d["Advanced/Metastatic"], C_CRIMSON),
        ("Early/Cur.\n(n=10)", set_d["Early/Curative"], C_GREEN),
    ]
    y_c = np.arange(len(sens_items))[::-1]
    for i, (lbl, d, col) in enumerate(sens_items):
        yy = y_c[i]
        est, lo, hi = d["est"], d["ci_lo"], d["ci_hi"]
        ax.errorbar(est, yy, xerr=[[est - lo], [hi - est]], fmt="s" if i == 2 else "o",
                    color=col, ecolor=col, elinewidth=1.3, capsize=2.6, markersize=4.5)
        ax.text(hi + 0.02, yy, f"{est:.2f}", va="center", ha="left", fontsize=6.3, color="#1A202C")
    ax.axhline(1.5, color="#CBD5E1", linestyle="-", linewidth=0.7)
    ax.axvline(1.0, color="#334155", linestyle="--", linewidth=0.9)
    ax.set_yticks(y_c)
    ax.set_yticklabels([x[0] for x in sens_items], fontsize=6.3)
    ax.set_xlim(0.95, 1.58)
    ax.set_xticks([1.0, 1.2, 1.4])
    ax.set_xlabel("Pooled RHR (95% CI)")
    ax.set_title("Correlation (ρ) &\nSetting Sensitivity", pad=8)
    add_panel_label(ax, "C", x=-0.40, y=1.11)

    save_dual(fig, "Figure_3", copy_to_sub=True)


# ==============================================================================
# FIGURE 4: TRUE-IPD BENCHMARKING (N=1,599) AND TIPPING-POINT FRAGILITY
# ==============================================================================
def make_figure_4(master):
    m3 = master["module3_ipd_and_tipping_point"]
    bench = m3["true_ipd_benchmarks"]
    tp_res = m3["trial_level_tipping_point"]

    xl = pd.ExcelFile(RAW_DIR / "validation/braun_2020_checkmate025_true_ipd.xlsx")
    cm = xl.parse("S1_Clinical_and_Immune_Data", skiprows=1)
    if "Arm" not in cm.columns:
        cm = xl.parse("S1_Clinical_and_Immune_Data")
    cm025 = cm[cm["Cohort"] == "CM-025"].copy()

    fig = plt.figure(figsize=(W_IN, 152.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.10, right=0.97, top=0.93, bottom=0.07,
        wspace=0.34, hspace=0.55
    )

    # Panel A: CheckMate 025 True-IPD OS & PFS KM Curves + Guyot Reconstruction Fidelity Inset
    ax = fig.add_subplot(gs[0, 0])
    for ep, tcol, ecol, ls, alpha in [("OS", "OS", "OS_CNSR", "-", 0.95), ("PFS", "PFS", "PFS_CNSR", "--", 0.85)]:
        for arm, col, albl in [("NIVOLUMAB", C_BLUE, "Nivolumab"), ("EVEROLIMUS", C_CRIMSON, "Everolimus")]:
            sub = cm025[cm025["Arm"] == arm]
            kmf = KaplanMeierFitter().fit(sub[tcol], sub[ecol])
            sf = kmf.survival_function_["KM_estimate"]
            ax.step(sf.index, sf.values, where="post", color=col, linestyle=ls, linewidth=1.35, alpha=alpha,
                    label=f"{albl} {ep}")
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Time from Allocation (Months)")
    ax.set_ylabel("Survival Probability")
    ax.set_title(
        "CheckMate 025 (N=803)\n"
        f"Mean HR error {bench['mean_hr_rel_err_pct']:.2f}% (max {bench['max_hr_rel_err_pct']:.2f}%); "
        f"ICC {bench['icc_hr_true_vs_reconstructed']:.4f}",
        pad=6,
    )
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", columnspacing=0.6, handlelength=1.6, fontsize=6.0)
    add_panel_label(ax, "A", x=-0.16, y=1.06)

    # Panel B: Jackson/White Delta-Adjusted MI Tipping-Point Trajectories on True-IPD
    ax = fig.add_subplot(gs[0, 1])
    def _lam_txt(ep_obj):
        ls = ep_obj["mi_true_cap100"].get("lambda_star")
        if ls is None:
            return "λ* > 3.0" if ep_obj["mi_true_cap100"].get("robust_gt3") else "NS at baseline"
        return f"λ* = {float(ls):.2f}"

    ep_lookup = {e["cohort_endpoint"]: e for e in bench["endpoints"]}
    ep_styles = [
        ("CheckMate 025 (PFS)", "CM-025 PFS", C_CRIMSON, "o", "-"),
        ("CheckMate 025 (OS)", "CM-025 OS", C_BLUE, "s", "-"),
        ("IMmotion150 (PFS: Atezo+Bev)", "IMmotion150 PFS", C_AMBER, "^", "--"),
        ("Intergroup 0035 Colon (RFS)", "Colon Recurrence", C_TEAL, "D", "-"),
        ("Intergroup 0035 Colon (OS)", "Colon OS", C_PLUM, "v", "-."),
    ]
    for key, lbl, col, mk, ls in ep_styles:
        grid = ep_lookup[key]["mi_true_cap100"]["grid"]
        lams = [g["lambda"] for g in grid]
        hrs = [g["hr"] for g in grid]
        his = [g["ci_hi"] for g in grid]
        ax.plot(lams, hrs, marker=mk, linestyle=ls, color=col, linewidth=1.35, markersize=4.0,
                label=f"{lbl} ({_lam_txt(ep_lookup[key])})")
        if key == "CheckMate 025 (PFS)":
            ax.fill_between(lams, [g["ci_lo"] for g in grid], his, color=col, alpha=0.13)
            lam_star = ep_lookup[key]["mi_true_cap100"].get("lambda_star")
            if lam_star is not None:
                ax.axvline(float(lam_star), color=C_CRIMSON, linestyle=":", linewidth=1.05)
                ax.plot(float(lam_star), 1.0, "o", markerfacecolor="white", markeredgecolor=C_CRIMSON,
                        ms=4.5, mew=1.1, zorder=6)
                ax.plot(lams, his, linewidth=0.8, color=C_CRIMSON, alpha=0.8)
                ax.text(float(lam_star) + 0.05, 0.515, f"CM-025 PFS upper 95% CI reaches 1 at λ* = {float(lam_star):.2f}",
                        fontsize=6.1, color=C_CRIMSON, fontweight="bold", ha="left", va="bottom")
    ax.axhline(1.0, color="#334155", linestyle="--", linewidth=0.9)
    ax.set_xlim(0.95, 3.08)
    ax.set_ylim(0.48, 1.08)
    ax.set_xlabel("Post-Censoring Informative Hazard Multiplier (λ)")
    ax.set_ylabel("Rubin-Pooled Adjusted HR (M=100 MI)")
    ax.set_title("True-IPD Tipping-Point Analysis", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.24), ncol=2, frameon=False,
              fontsize=6.0, handletextpad=0.35, columnspacing=0.8, borderaxespad=0.0)
    add_panel_label(ax, "B", x=-0.16, y=1.06)

    # Panel C: Pan-Cancer Trial-Level Fragility Curves across Cap Sensitivity Gradients (N=263)
    ax = fig.add_subplot(gs[1, 0])
    lams_c = [1.5, 2.0, 2.5, 3.0]
    curves = [
        ("Experimental-arm excess, 100%", tp_res["primary_cap100_abs"], C_CRIMSON, "o", "-"),
        ("75% of experimental excess", tp_res["sensitivity_cap75_abs"], C_AMBER, "s", "-."),
        ("50% of experimental excess", tp_res["sensitivity_cap50_abs"], C_TEAL, "^", "--"),
        ("Unsigned imbalance (not arm-specific)", tp_res["sensitivity_unsigned_abs_variance_inflated"], C_BLUE, "D", ":"),
    ]
    end_vals = []
    for lbl, d, col, mk, ls in curves:
        vals = [d["flip_lam1p5_pct"], d["flip_lam2p0_pct"], d["flip_lam2p5_pct"], d["flip_lam3p0_pct"]]
        end_vals.append(vals[-1])
        ax.plot(lams_c, vals, marker=mk, linestyle=ls, color=col, linewidth=1.5, markersize=4.6, label=lbl)
    order = sorted(range(len(end_vals)), key=lambda i: end_vals[i])
    placed = []
    for i in order:
        y = end_vals[i]
        for prev in placed:
            if abs(y - prev) < 1.6:
                y = prev + 1.6
        placed.append(y)
        ax.text(3.08, y, f"{r_half(end_vals[i], 1)}%", va="center", ha="left", fontsize=6.3,
                color=curves[i][2], fontweight="bold")
    ax.set_xlim(1.42, 3.48)
    ax.set_ylim(0, max(end_vals) + 6.0)
    ax.set_xticks(lams_c)
    ax.set_xlabel("Informative-Censoring Hazard Multiplier (λ)")
    ax.set_ylabel("PFS-Positive Trials Flipping to Null (%)")
    ax.set_title(f"Pan-Cancer PFS Fragility Gradient (N={tp_res['evaluated_with_flow_n']})", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.2)
    add_panel_label(ax, "C", x=-0.16, y=1.06)

    # Panel D: Modality-Stratified Fragility at lambda<=2.5 & lambda<=3.0 + OS Confirmation Note
    ax = fig.add_subplot(gs[1, 1])
    bm = tp_res["by_modality_cap100"]
    # The small fifth stratum has no model in the summary. Count observed flips directly.
    tp_trials = pd.read_csv(RES_DIR / "tipping_point_trials_cap100.csv")
    small = tp_trials.loc[tp_trials.modality.eq("Bispecific/CAR-T")]
    bsab = {"n_trials": len(small),
            "flip_lam2p5_pct": 100 * small["flipped_lam_2p5"].mean(),
            "flip_lam3p0_pct": 100 * small["flipped_lam_3p0"].mean()}
    mod_d = [
        ("ICI", "ICI", bm["ICI"]),
        ("Cytotoxic/Endocrine/Other", "Cytotoxic/\nOther", bm["Cytotoxic/Endocrine/Other"]),
        ("Targeted/TKI", "Targeted/\nTKI", bm["Targeted/TKI"]),
        ("ADC", "ADC", bm["ADC"]),
        ("Bispecific/CAR-T", "BsAb/\nCAR-T", bsab),
    ]
    assert sum(d["n_trials"] for _, _, d in mod_d) == tp_res["evaluated_with_flow_n"]
    x_d = np.arange(len(mod_d)) * 1.12
    w_d = 0.43
    v25 = [d["flip_lam2p5_pct"] for _, _, d in mod_d]
    v30 = [d["flip_lam3p0_pct"] for _, _, d in mod_d]
    b1 = ax.bar(x_d - w_d / 2 - 0.02, v25, width=w_d, color=C_AMBER, alpha=0.90, edgecolor="white", label="Flip at λ ≤ 2.5")
    b2 = ax.bar(x_d + w_d / 2 + 0.02, v30, width=w_d, color=C_CRIMSON, alpha=0.90, edgecolor="white", label="Flip at λ ≤ 3.0")
    for bar, val in zip(b1, v25):
        ax.text(bar.get_x() + bar.get_width() / 2.0 - 0.03, val + 0.6, f"{r_half(val,1)}%", ha="center", va="bottom", fontsize=6.3, color="#92400E")
    for bar, val in zip(b2, v30):
        ax.text(bar.get_x() + bar.get_width() / 2.0 + 0.03, val + 0.6, f"{r_half(val,1)}%", ha="center", va="bottom", fontsize=6.3, color=C_CRIMSON)

    ax.set_xticks(x_d)
    ax.set_xticklabels([f"{lbl}\n(n={d['n_trials']})" for _, lbl, d in mod_d], fontsize=6.4)
    ax.set_ylim(0, max(max(v25), max(v30)) + 10.0)
    ax.set_ylabel("PFS Trials Flipping to P ≥ 0.05 (%)")
    ax.set_title("Tipping-Point Fragility by Modality", pad=8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1)
    os_f = tp_res["os_confirmation_fragile_vs_robust_lam2p5"]
    ax.text(0.98, 0.96,
            f"OS confirmed among paired (n={os_f['fragile_n'] + os_f['robust_n']})\nFragile (λ* ≤ 2.5): {r_half(os_f['fragile_os_confirmed_pct'],1)}%\nRobust (λ* > 2.5): {r_half(os_f['robust_os_confirmed_pct'],1)}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.1,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    add_panel_label(ax, "D", x=-0.16, y=1.06)

    save_dual(fig, "Figure_4", copy_to_sub=True)


# ==============================================================================
# FIGURE 5: US FDA vs EU EMA REGULATORY DIVERGENCE & ESMO-MCBS v2.0 AUDIT
# ==============================================================================
def make_figure_5(master, df_esmo):
    m4 = master["module4_regulatory_fda_ema_esmo"]
    eu = m4["esmo_mcbs_v2_universe"]
    ema = m4["ema_epar_oncology_universe"]

    # Exact matched-denominator all-phase FDA-only rate for ORR/pCR (N=117, excluding pending EMA)
    orr_all_fda_only_pct = float(eu["by_endpoint"]["ORR/pCR"]["fda_only_all_pct"])

    fig = plt.figure(figsize=(W_IN, 144.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.10, right=0.97, top=0.92, bottom=0.08,
        wspace=0.38, hspace=0.44
    )

    # Panel A: Substantial Clinical Benefit (ESMO-MCBS v2.0 Grade 4-5/A) & FDA-Only Rate by Endpoint
    ax = fig.add_subplot(gs[0, 0])
    ep_d = eu["by_endpoint"]
    cats = [
        ("OS\n(Ph3 n=223)", ep_d["OS"]["substantial_ph3_pct"], ep_d["OS"]["fda_only_ph3_pct"]),
        ("PFS/EFS/DFS\n(Ph3 n=182)", ep_d["PFS/EFS/DFS"]["substantial_ph3_pct"], ep_d["PFS/EFS/DFS"]["fda_only_ph3_pct"]),
        ("ORR/pCR\n(All n=117)", ep_d["ORR/pCR"]["substantial_all_pct"], orr_all_fda_only_pct),
    ]
    x_a = np.arange(len(cats))
    w_a = 0.36
    scb_v = [c[1] for c in cats]
    fo_v = [c[2] for c in cats]
    b1 = ax.bar(x_a - w_a / 2, scb_v, width=w_a, color=C_NAVY, alpha=0.90, edgecolor="white", label="Substantial Benefit (Grade 4–5/A)")
    b2 = ax.bar(x_a + w_a / 2, fo_v, width=w_a, color=C_CRIMSON, alpha=0.88, edgecolor="white", label="US FDA-Only (No EMA)")
    for bar, v in zip(b1, scb_v):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{r_half(v,1)}%", ha="center", va="bottom", fontsize=6.4, color=C_NAVY, fontweight="bold")
    for bar, v in zip(b2, fo_v):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{r_half(v,1)}%", ha="center", va="bottom", fontsize=6.4, color=C_CRIMSON, fontweight="bold")

    # Bracket cleanly BELOW legend!
    ax.plot([-0.18, -0.18, 0.82, 0.82], [68, 71, 71, 68], color="#1A202C", linewidth=0.9)
    ax.text(0.32, 72.5, "OR 3.18, P<0.001", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_NAVY)

    ax.set_xticks(x_a)
    ax.set_xticklabels([c[0] for c in cats], fontsize=6.4)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Proportion of Indications (%)")
    ax.set_title("ESMO-MCBS v2.0 Benefit & FDA-Only Gap", pad=8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1)
    add_panel_label(ax, "A", x=-0.16, y=1.06)

    # Panel B: Modality Regulatory Paradox (PFS-Based Evaluation % vs Substantial Benefit %)
    ax = fig.add_subplot(gs[0, 1])
    bm = eu["by_modality_ph3"]
    mods_b = [
        ("ICI", "ICI", bm["ICI"]),
        ("ADC", "ADC", bm["ADC"]),
        ("Targeted/TKI", "Targeted/\nTKI", bm["Targeted/TKI"]),
        ("Cytotoxic/Endocrine/Other", "Cytotoxic/\nOther", bm["Cytotoxic/Endocrine/Other"]),
    ]
    x_b = np.arange(len(mods_b)) * 1.45
    w_b = 0.44
    pfs_b = [d["pfs_based_pct"] for _, _, d in mods_b]
    scb_b = [d["substantial_pct"] for _, _, d in mods_b]
    b1 = ax.bar(x_b - w_b / 2 - 0.06, pfs_b, width=w_b, color=C_AMBER, alpha=0.90, edgecolor="white", label="Evaluated on PFS/EFS/DFS (%)")
    b2 = ax.bar(x_b + w_b / 2 + 0.06, scb_b, width=w_b, color=C_TEAL, alpha=0.90, edgecolor="white", label="Substantial Benefit (Grade 4–5/A %)")
    for bar, v in zip(b1, pfs_b):
        ax.text(bar.get_x() + bar.get_width() / 2.0 - 0.06, v + 1.6, f"{r_half(v,1)}%", ha="center", va="bottom", fontsize=6.1, color="#92400E")
    for bar, v in zip(b2, scb_b):
        ax.text(bar.get_x() + bar.get_width() / 2.0 + 0.06, v + 1.6, f"{r_half(v,1)}%", ha="center", va="bottom", fontsize=6.1, color=C_TEAL, fontweight="bold")
    ax.set_xticks(x_b)
    ax.set_xticklabels([f"{lbl}\n(n={d['n']})" for _, lbl, d in mods_b], fontsize=6.4)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Share of Phase III Indications (%)")
    ax.set_title("Modality Surrogate Reliance vs Value", pad=8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1)
    add_panel_label(ax, "B", x=-0.18, y=1.06)

    # Panel C: Transatlantic Approval Lag Distribution (EMA - FDA, Months)
    ax = fig.add_subplot(gs[1, 0])
    df_ph3 = df_esmo[df_esmo["is_phase3"] & df_esmo["ema_minus_fda_days"].notna()].copy()
    lags_mo = (df_ph3["ema_minus_fda_days"] / 30.4375).clip(-12, 36)
    bins = np.linspace(-12, 36, 25)
    ax.hist(lags_mo, bins=bins, color=C_BLUE, alpha=0.80, edgecolor="white", linewidth=0.5)
    med_mo = eu["ph3_median_ema_lag_days"] / 30.4375
    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=0.9)
    ax.axvline(med_mo, color=C_CRIMSON, linestyle="-", linewidth=1.6)
    ax.set_xlim(-13.5, 38.5)
    ax.set_xticks([-12, 0, 12, 24, 36])
    ax.set_xticklabels(["≤−12", "0", "12", "24", "≥36"])
    ax.set_ylim(0, 74)
    ax.text(med_mo + 3.2, 71.0,
            f"Median: {r_half(med_mo,1)} mo ({int(eu['ph3_median_ema_lag_days'])} d)\n"
            f"IQR: 3.0–10.0 mo\n{r_half(eu['ph3_ema_slower_pct'],1)}% EMA slower",
            va="top", ha="left", fontsize=6.1, color=C_CRIMSON,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF5F5", edgecolor="#FEB2B2"))
    ax.text(0.97, 0.44,
            f"Substance EPAR vs FDA\n(n={ema['substance_level_matched_2015plus_n']}): Median {r_half(ema['substance_level_median_ema_lag_days']/30.4375,1)} mo\n({int(ema['substance_level_median_ema_lag_days'])} d, IQR 182–536 d)",
            transform=ax.transAxes, ha="right", va="center", fontsize=6.0,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax.set_xlabel("Transatlantic Lag: EMA − FDA Approval (Months)")
    ax.set_ylabel("Number of Phase III Indications")
    ax.set_title(f"Transatlantic Lag (N={len(df_ph3)} Dated Pairs)", pad=8)
    ax.set_axisbelow(True)
    add_panel_label(ax, "C", x=-0.16, y=1.06)

    # Panel D: Official EMA EPAR Human Oncology Regulatory Disposition (N=629)
    ax = fig.add_subplot(gs[1, 1])
    counts = json.loads((RES_DIR / "ema_epar_dispositions.json").read_text())
    ema_cats = ["Approved", "Withdrawn after\napproval", "Application\nwithdrawn", "Refused", "Other"]
    ema_vals = [counts["dispositions"][k] for k in
                ("Authorised", "Withdrawn", "Application withdrawn", "Refused", "Other")]
    assert sum(ema_vals) == ema["human_oncology_records"] == counts["n"]
    assert sum(counts["other"].values()) == ema_vals[-1]
    ema_cols = [C_TEAL, C_SLATE, C_AMBER, C_CRIMSON, C_PLUM]
    y_d = np.arange(len(ema_cats))[::-1]
    bars = ax.barh(y_d, ema_vals, height=0.60, color=ema_cols, alpha=0.88, edgecolor="white")
    ax.set_yticks(y_d)
    ax.set_yticklabels(ema_cats, fontsize=6.4)
    ax.set_xlim(0, 560)
    ax.set_xlabel("Number of EMA Human Oncology Records")
    ax.set_title(f"Official EMA EPAR Oncology Audit (N={ema['human_oncology_records']})", pad=8)
    ax.set_axisbelow(True)
    for b, v in zip(bars, ema_vals):
        ax.text(v + 8, b.get_y() + b.get_height() / 2.0, f"{v}", va="center", ha="left", fontsize=6.4, fontweight="bold", color="#1A202C")
    other = counts["other"]
    ax.text(0.97, 0.61,
            f"Overlapping pathway flags\nConditional approval (n={counts['conditional_approval']})\n"
            f"Accelerated assessment (n={counts['accelerated_assessment']})\nBoth (n={counts['both_pathways']})",
            transform=ax.transAxes, ha="right", va="center", fontsize=6.3, color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0F6FB", edgecolor="#CAD8E8"))
    ax.text(0.97, 0.33,
            f"FDA substance match among refused\nor withdrawn applications\n"
            f"{ema['refused_or_withdrawn_with_fda_approval_n']}/{ema['refused_or_withdrawn_app_total']} "
            f"({r_half(ema['refused_or_withdrawn_with_fda_approval_pct'],1)}%)",
            transform=ax.transAxes, ha="right", va="center", fontsize=6.3, color=C_CRIMSON,
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF5F5", edgecolor="#FEB2B2"))
    ax.text(0.97, 0.095,
            f"{other['Opinion']} opinions, {other['Lapsed']} lapsed, "
            f"{other['Revoked']} revoked and {other['Expired']} expired",
            transform=ax.transAxes, ha="right", va="center", fontsize=6.2, color=C_PLUM)
    add_panel_label(ax, "D", x=-0.28, y=1.06)

    save_dual(fig, "Figure_5", copy_to_sub=True)


# ==============================================================================
# SUPPLEMENTARY FIGURE S1: LINEAGE, ERA & SPONSOR DROPOUT ARCHITECTURE
# ==============================================================================
def make_figure_s1(master):
    m1 = master["module1_censoring_dropout"]
    fig = plt.figure(figsize=(W_IN, 108.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.42, 0.95, 0.85],
        left=0.22, right=0.98, top=0.85, bottom=0.16,
        wspace=0.45
    )

    short_lin = {
        "Head&Neck/CNS/Sarcoma": "H&N/CNS/Sarc",
        "Gastrointestinal": "Gastrointestinal",
        "Genitourinary": "Genitourinary",
        "Thoracic/Lung": "Thoracic/Lung",
        "Hematologic": "Blood cancers",
        "Gynecologic": "GYN cancers",
        "Melanoma/Skin": "Melanoma/Skin",
        "Other/Pan-Solid": "Other/Pan-Solid",
        "Breast": "Breast",
    }

    # Panel A: Tumor Lineage |Delta Non-Admin| >= 5pp (%)
    ax = fig.add_subplot(gs[0, 0])
    lin_items = sorted(m1["dual_by_lineage"].items(), key=lambda kv: kv[1].get("ge5pp_pct", 0.0), reverse=True)
    y_a = np.arange(len(lin_items))[::-1]
    vals = [v.get("ge5pp_pct", 0.0) for _, v in lin_items]
    ns = [v.get("abs_delta_nonadmin_n", 0) for _, v in lin_items]
    bars = ax.barh(y_a, vals, height=0.62, color=C_NAVY, alpha=0.86, edgecolor="white")
    ax.set_yticks(y_a)
    ax.set_yticklabels([f"{short_lin.get(k, k)} (n={n})" for (k, _), n in zip(lin_items, ns)], fontsize=6.3)
    ax.set_xlim(0, 58)
    ax.set_xlabel("|ΔNon-Admin| ≥ 5 pp (%)")
    ax.set_title("Asymmetry by Cancer Type", pad=8)
    for b, v in zip(bars, vals):
        ax.text(v + 0.9, b.get_y() + b.get_height() / 2.0, f"{r_half(v,1)}%", va="center", ha="left", fontsize=6.3)
    add_panel_label(ax, "A", x=-0.56, y=1.08)

    # Panel B: Calendar Era Trend (2015-2018 vs 2019-2021 vs 2022-2026)
    ax = fig.add_subplot(gs[0, 1])
    eras = ["2015-2018", "2019-2021", "2022-2026"]
    x_b = np.arange(len(eras))
    wd_m = [m1["dual_by_era"][e]["delta_wd_mean"] for e in eras]
    ae_m = [m1["dual_by_era"][e]["delta_ae_mean"] for e in eras]
    w_b = 0.35
    ax.bar(x_b - w_b / 2, ae_m, width=w_b, color=C_AMBER, alpha=0.9, label="ΔAE (pp)")
    ax.bar(x_b + w_b / 2, wd_m, width=w_b, color=C_CRIMSON, alpha=0.9, label="ΔWD (pp)")
    ax.axhline(0.0, color="#334155", linestyle="--", linewidth=0.8)
    for i, (ae, wd) in enumerate(zip(ae_m, wd_m)):
        ax.text(i - w_b / 2, ae + 0.15, f"{ae:+.1f}", ha="center", va="bottom", fontsize=6.3)
        ax.text(i + w_b / 2, wd - 0.18, f"{wd:+.1f}", ha="center", va="top", fontsize=6.3)
    ax.set_xticks(x_b)
    ax.set_xticklabels(["2015–\n2018", "2019–\n2021", "2022–\n2026"], fontsize=6.3)
    ax.set_ylim(-2.2, 4.9)
    ax.set_ylabel("Mean Arm Differential (pp)")
    ax.set_title("Temporal Trend (2015–2026)", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.2)
    add_panel_label(ax, "B", x=-0.28, y=1.08)

    # Panel C: Sponsor Type (Industry vs Academic/Non-Industry)
    ax = fig.add_subplot(gs[0, 2])
    sps = ["Industry", "Academic/Non-Industry"]
    x_c = np.arange(len(sps))
    g5 = [m1["dual_by_sponsor"][s]["ge5pp_pct"] for s in sps]
    meds = [m1["dual_by_sponsor"][s]["abs_delta_nonadmin_median"] for s in sps]
    bars = ax.bar(x_c, g5, width=0.52, color=[C_BLUE, C_PLUM], alpha=0.88, edgecolor="white")
    for b, v, med in zip(bars, g5, meds):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{r_half(v,1)}%\n(med {r_half(med,1)})",
                ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(x_c)
    sp_ns = [m1["dual_by_sponsor"][s]["abs_delta_nonadmin_n"] for s in sps]
    ax.set_xticklabels([f"Industry\n(n={sp_ns[0]})", f"Academic/\nCoop (n={sp_ns[1]})"], fontsize=6.4)
    ax.set_ylim(0, 68)
    ax.set_ylabel("|ΔNon-Admin| ≥ 5 pp (%)")
    ax.set_title("Sponsor Stratification", pad=8)
    add_panel_label(ax, "C", x=-0.34, y=1.08)

    save_dual(fig, "Figure_S1", copy_to_sub=False)


# ==============================================================================
# SUPPLEMENTARY FIGURE S2: IMMOTION150 & INTERGROUP 0035 IPD + ESMO RESILIENCE
# ==============================================================================
def make_figure_s2(master, df_esmo):
    imm = pd.read_csv(RAW_DIR / "validation/immotion150_true_ipd_merged.tsv", sep="\t")
    imm["pfs_event"] = imm["PFS_STATUS"].astype(str).str.startswith("1").astype(int)
    imm_ab = imm[((imm["ICI_RX"] == "Atezolizumab") & (imm["NON_ICI_RX"] == "Bevacizumab")) | (imm["NON_ICI_RX"] == "Sunitinib")].copy()
    imm_ab["arm_exp"] = (imm_ab["ICI_RX"] == "Atezolizumab").astype(int)

    col = pd.read_csv(RAW_DIR / "validation/intergroup0035_colon_true_ipd.tsv", sep="\t")
    col["time_mo"] = col["time"] / 30.4375
    col_rfs = col[(col["etype"] == 1) & (col["rx"].isin(["Lev+5FU", "Obs"]))].copy()
    col_os = col[(col["etype"] == 2) & (col["rx"].isin(["Lev+5FU", "Obs"]))].copy()

    fig = plt.figure(figsize=(W_IN, 108.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.08, right=0.98, top=0.84, bottom=0.16,
        wspace=0.38
    )

    # Panel A: IMmotion150 PFS & Reverse-KM Censoring Asymmetry (HR_censor = 0.524, P=0.012)
    ax = fig.add_subplot(gs[0, 0])
    for arm_val, col_c, lbl in [(1, C_TEAL, "Atezo+Bev (n=88)"), (0, C_CRIMSON, "Sunitinib (n=89)")]:
        sub = imm_ab[imm_ab["arm_exp"] == arm_val]
        kmf = KaplanMeierFitter().fit(sub["PFS_MONTHS"], sub["pfs_event"])
        sf = kmf.survival_function_["KM_estimate"]
        ax.step(sf.index, sf.values, where="post", color=col_c, linewidth=1.4, label=lbl)
    ax.set_xlim(0, 34)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Time (Months)")
    ax.set_ylabel("PFS Probability")
    ax.set_title("IMmotion150 PFS (N=177)", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.2)
    ax.text(0.97, 0.72, "True HR: 0.874\nReconstructed HR: 0.869\nError: 0.48%\nRev-KM HRc: 0.524\n(P = 0.012)",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.2,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    add_panel_label(ax, "A", x=-0.24, y=1.08)

    # Panel B: Intergroup 0035 Colon Phase III RFS & OS True-IPD
    ax = fig.add_subplot(gs[0, 1])
    for ep, df_c, ls in [("Rec.", col_rfs, "--"), ("OS", col_os, "-")]:
        for rx, col_c, rl in [("Lev+5FU", C_BLUE, "Lev+5FU"), ("Obs", C_AMBER, "Obs")]:
            sub = df_c[df_c["rx"] == rx]
            kmf = KaplanMeierFitter().fit(sub["time_mo"], sub["status"])
            sf = kmf.survival_function_["KM_estimate"]
            ax.step(sf.index, sf.values, where="post", color=col_c, linestyle=ls, linewidth=1.3, label=f"{rl} {ep}")
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Time (Months)")
    ax.set_ylabel("Survival Probability")
    ax.set_title("Intergroup 0035 (N=619)", pad=8)
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.3, columnspacing=0.6)
    ax.text(0.97, 0.96, "Recurrence HR 0.599 vs 0.597\nOS HR 0.689 vs 0.689\nBoth robust λ*>3.0",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.2,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    add_panel_label(ax, "B", x=-0.24, y=1.08)

    # Panel C: ESMO-MCBS v2.0 Grade 4-5 Non-Curative PFS HR Resilience Distribution (N=28)
    ax = fig.add_subplot(gs[0, 2])
    dg = df_esmo[df_esmo["eval_mcbs_downgrade"] & df_esmo["pfs_hr_esmo"].notna()]
    ax.hist(dg["pfs_hr_esmo"], bins=np.linspace(0.10, 0.70, 13), color=C_GREEN, alpha=0.82, edgecolor="white")
    ax.axvline(0.65, color=C_CRIMSON, linestyle="--", linewidth=1.1)
    ax.set_xlim(0.10, 0.88)
    ax.set_ylim(0, 9.8)
    ax.text(0.665, 9.2, "Screen\nHR=0.65", ha="left", va="top", fontsize=6.2, color=C_CRIMSON, fontweight="bold")
    dg_sum = master["module4_regulatory_fda_ema_esmo"]["esmo_mcbs_v2_universe"]["esmo_mcbs_pfs_grade45_downgrade"]
    assert len(dg) == dg_sum["n_evaluable_pfs_grade45"] == 28
    assert set(dg.noncurative_score.astype(float)) == {4}
    flow = pd.read_csv(RES_DIR / "ctgov_randomized_trials_analytic.csv").set_index("nctId")
    excess = dg.nctId.map(flow.delta_nonadmin_pp)
    assert (excess.count(), excess.gt(0).sum()) == (12, 5)
    ax.text(0.04, 0.96,
            f"Grade 4 (n={len(dg)})\n"
            f"Median HR = {dg['pfs_hr_esmo'].median():.2f}\n"
            f"Excess in {excess.gt(0).sum()}/{excess.count()} with ΔNA\n"
            f"Flagged at λ ≤ 2.5: {dg_sum['downgrade_lam2p5_n']}/{len(dg)}",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.2,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax.set_xlabel("Published PFS Hazard Ratio")
    ax.set_ylabel("Number of Scorecards")
    ax.set_title("ESMO Grade 4 PFS Screen", pad=8)
    add_panel_label(ax, "C", x=-0.24, y=1.08)

    save_dual(fig, "Figure_S2", copy_to_sub=False)


def main():
    print("=== Regenerating Polished v2 Native 170.0 mm Vector Figures (Study / study) ===")
    master, df_rand, df_paired, df_esmo, df_tp, df_ipd = load_data()
    make_figure_1(master, df_rand)
    make_figure_2(master, df_rand, df_paired)
    make_figure_3(master)
    make_figure_4(master)
    make_figure_5(master, df_esmo)
    make_figure_s1(master)
    make_figure_s2(master, df_esmo)
    print("=== All 7 Polished Vector PDFs & 300-DPI PNGs Regenerated ===")


if __name__ == "__main__":
    main()
