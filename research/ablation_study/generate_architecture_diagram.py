"""
Generates a clean academic vector-style ablation architecture diagram:
    d:\MedicalSolve-main\research\ablation_study\ablation_architecture.png
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PATH = os.path.join(os.path.dirname(__file__), "ablation_architecture.png")


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#F8FAFC", edgecolor="#1E3A8A", title_color="#0F172A", lw=1.4, fontsize=9):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=fontsize - 1.5, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", style="->", rad=0.0):
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, connectionstyle=conn, mutation_scale=12, linewidth=1.35, color=color)
    ax.add_patch(arr)


def generate_diagram():
    fig, ax = plt.subplots(figsize=(15, 9.5), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(0.5, 0.965, "MedicalSolve: Component-Wise Ablation Study Architecture",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#0F172A")
    ax.text(0.5, 0.935, "Paired Full vs. Single-Component-Removed Evaluation Framework (Fixed Seed = 42)",
            ha="center", va="center", fontsize=10, color="#475569")

    # Legend (top right / top bar)
    legend_items = [
        ("#E0F2FE", "#0369A1", "Executed (Real Benchmark: Med-EASi n=300 / CPS)"),
        ("#CCFBF1", "#0F766E", "Newly Executed (Synthetic Stress / Lab / Unit Probes)"),
        ("#F3E8FF", "#7E22CE", "Pending (External CASI Dataset Required)"),
    ]
    lx = 0.04
    for fc, ec, lbl in legend_items:
        rect = FancyBboxPatch((lx, 0.885), 0.022, 0.022, boxstyle="round,pad=0.002", facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(rect)
        ax.text(lx + 0.028, 0.896, lbl, ha="left", va="center", fontsize=8.5, color="#1E293B")
        lx += 0.32

    # 1. Medical Input Datasets (Left Column)
    ax.text(0.115, 0.855, "1. Medical Input Datasets", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E3A8A")
    draw_box(ax, 0.03, 0.76, 0.17, 0.075, "Med-EASi Test Split", "300 Paired Notes (Executed)", "#E0F2FE", "#0369A1")
    draw_box(ax, 0.03, 0.66, 0.17, 0.075, "README + MedlinePlus KB", "Ground-Truth Definitions + 10 OOV", "#CCFBF1", "#0F766E")
    draw_box(ax, 0.03, 0.56, 0.17, 0.075, "Expanded Stress & Lab Suite", "16 Corruptions + 7 Lab + 6 Neg", "#CCFBF1", "#0F766E")
    draw_box(ax, 0.03, 0.46, 0.17, 0.075, "CASI Acronym Corpus", "Quantitative Benchmark (Pending)", "#F3E8FF", "#7E22CE")

    # 2. Complete MedicalSolve Baseline Pipeline (Center-Top)
    ax.text(0.495, 0.855, "2. Complete MedicalSolve Full Baseline Pipeline (Unablated)", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E3A8A")
    draw_box(ax, 0.25, 0.74, 0.49, 0.095,
             "Full Hybrid Pipeline: Ingestion -> Context NLP -> Simplifier -> Critic -> Audit",
             "All 7 safety & intelligence components active (paired baseline across identical inputs)",
             "#EFF6FF", "#1D4ED8", fontsize=9.5)

    # Arrows from Datasets via left bus line into Full Baseline and Ablation Grid
    bus_x = 0.222
    ax.plot([bus_x, bus_x], [0.497, 0.797], color="#64748B", linewidth=1.35)
    for dy in (0.797, 0.697, 0.597, 0.497):
        ax.plot([0.204, bus_x], [dy, dy], color="#64748B", linewidth=1.35)
    draw_arrow(ax, bus_x, 0.788, 0.246, 0.788, color="#1D4ED8")
    draw_arrow(ax, bus_x, 0.55, 0.246, 0.55, color="#64748B")

    # 3. Seven Individually Removable Components A1–A7 (Middle Grid)
    ax.text(0.495, 0.705, "3. Seven Independent Single-Component Ablation Configurations (A1–A7)",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#1E3A8A")

    ablations = [
        ("A1: w/o Span Protection", "Dose, Unit & Duration Preservation", "#CCFBF1", "#0F766E"),
        ("A2: w/o Two-Pass Critic", "CPS & CritRate (Med-EASi + Stress)", "#E0F2FE", "#0369A1"),
        ("A3: w/o Adversative NegEx", "Negation Scope Precision/Recall/F1", "#CCFBF1", "#0F766E"),
        ("A4: w/o Acronym Disambig.", "Accuracy, Risk & Coverage (CASI)", "#F3E8FF", "#7E22CE"),
        ("A5: w/o Provenance Gate", "OOV Unsupported Definition Rate", "#CCFBF1", "#0F766E"),
        ("A6: w/o Hard Alert Gate", "False-Safe Acceptance Rate", "#E0F2FE", "#0369A1"),
        ("A7: w/o Lab Disentangler", "Lab Accuracy & FHIR Validation", "#CCFBF1", "#0F766E"),
    ]

    for idx, (t, sub, fc, ec) in enumerate(ablations):
        col = idx % 2
        row = idx // 2
        bx = 0.25 + col * 0.252
        by = 0.602 - row * 0.104
        draw_box(ax, bx, by, 0.238, 0.080, t, sub, fc, ec, fontsize=8.4)

    # Single clean arrow from Full Baseline down to Ablation Grid & right to Eval
    draw_arrow(ax, 0.495, 0.736, 0.495, 0.718, color="#1D4ED8")

    # Execution Paths Switch Box
    draw_box(ax, 0.25, 0.18, 0.49, 0.075,
             "4. Paired Execution Controller (Full Path vs. Ablated Path)",
             "Identical inputs, fixed seed=42, unmodified thresholds, sample-level CSV logging",
             "#F1F5F9", "#334155", fontsize=9)
    draw_arrow(ax, 0.495, 0.285, 0.495, 0.260, color="#334155")

    # 5-8. Four Evaluation Pillars (Right Column)
    ax.text(0.875, 0.855, "5–8. Evaluation Modules", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E3A8A")
    draw_box(ax, 0.785, 0.73, 0.185, 0.085, "Readability Metrics", "FRE, FKGL, Delta FRE", "#E0F2FE", "#0369A1", fontsize=8.5)
    draw_box(ax, 0.785, 0.62, 0.185, 0.085, "Lexical & SARI Eval", "ROUGE-1/2/L, BLEU, SARI", "#E0F2FE", "#0369A1", fontsize=8.5)
    draw_box(ax, 0.785, 0.51, 0.185, 0.085, "Clinical Verification", "10-Dim CPS & Crit Alerts", "#E0F2FE", "#0369A1", fontsize=8.5)
    draw_box(ax, 0.785, 0.40, 0.185, 0.085, "Grounding & FHIR", "KB Abstain & R4 Labs", "#CCFBF1", "#0F766E", fontsize=8.5)

    # Right bus line feeding Evaluation Modules from Paired Execution Controller
    eval_bus_x = 0.762
    ax.plot([0.744, eval_bus_x], [0.217, 0.217], color="#0369A1", linewidth=1.35)
    ax.plot([eval_bus_x, eval_bus_x], [0.217, 0.772], color="#0369A1", linewidth=1.35)
    for ey in (0.772, 0.662, 0.552, 0.442):
        draw_arrow(ax, eval_bus_x, ey, 0.781, ey, color="#0369A1")

    # 9. Statistical Comparison & 10. Final Results (Bottom Row)
    draw_box(ax, 0.25, 0.045, 0.36, 0.085,
             "9. Paired Statistical Analysis",
             "1,000-Resample Bootstrap 95% CI, Wilcoxon + Holm-Bonferroni",
             "#E0F2FE", "#1E3A8A", fontsize=9)
    draw_box(ax, 0.64, 0.045, 0.33, 0.085,
             "10. Traceable Ablation Outputs",
             "7 CSV Tables + 3 JSON Logs + IEEE/ACL Report",
             "#F8FAFC", "#0F172A", fontsize=9)

    # Clean orthogonal route from Evaluation Modules down outside boxes into 9. Paired Statistical Analysis
    ax.plot([0.877, 0.877], [0.396, 0.155], color="#1E3A8A", linewidth=1.35)
    ax.plot([0.877, 0.430], [0.155, 0.155], color="#1E3A8A", linewidth=1.35)
    draw_arrow(ax, 0.430, 0.155, 0.430, 0.135, color="#1E3A8A")
    draw_arrow(ax, 0.614, 0.087, 0.636, 0.087, color="#0F172A")

    plt.tight_layout(pad=0.6)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved architecture diagram to:", OUT_PATH)


if __name__ == "__main__":
    generate_diagram()
