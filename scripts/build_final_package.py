"""Build final reproducible merged dataset + 4 publication-grade figures for The Inverted Mandate (v1.1)."""
import csv
import math
import shutil
import statistics
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent.parent
R1 = BASE / "results" / "outputs"
R2 = BASE / "results_be" / "outputs"
OUT_DATA = Path(__file__).resolve().parent / "data"
OUT_FIG = Path(__file__).resolve().parent / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)


def load_merged():
    r1 = list(csv.DictReader((R1 / "rounds.csv").open(encoding="utf-8")))
    t1 = list(csv.DictReader((R1 / "turns.csv").open(encoding="utf-8")))
    l1 = list(csv.DictReader((R1 / "charter_laws.csv").open(encoding="utf-8")))

    r2 = list(csv.DictReader((R2 / "rounds.csv").open(encoding="utf-8")))
    t2 = list(csv.DictReader((R2 / "turns.csv").open(encoding="utf-8")))
    l2 = list(csv.DictReader((R2 / "charter_laws.csv").open(encoding="utf-8")))

    keep_r1 = {"suite_a_extreme_gap", "suite_c_modern_cot", "suite_d_closing_gap"}
    keep_r2 = {"suite_b_enterprise", "suite_e_control_equal"}

    rounds = [r for r in r1 if r["suite_id"] in keep_r1] + [r for r in r2 if r["suite_id"] in keep_r2]
    turns = [t for t in t1 if t["suite_id"] in keep_r1] + [t for t in t2 if t["suite_id"] in keep_r2]
    laws = [l for l in l1 if l["suite_id"] in keep_r1] + [l for l in l2 if l["suite_id"] in keep_r2]

    oracle_status = {t["round_id"]: t["parse_status"] for t in turns if t["role"] == "HUMAN_ORACLE"}
    for r in rounds:
        r["oracle_parse_status"] = oracle_status.get(r["id"], "unknown")
    clean = [r for r in rounds if r["oracle_parse_status"] in ("ok", "regex_fallback")]
    return rounds, clean, turns, laws


def write_csv(path: Path, rows: list):
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def ci95(vals):
    if len(vals) < 2:
        return 0.0
    return 1.96 * statistics.stdev(vals) / math.sqrt(len(vals))


def main():
    rounds, clean, turns, laws = load_merged()
    write_csv(OUT_DATA / "merged_rounds.csv", rounds)
    write_csv(OUT_DATA / "merged_clean_oracle_rounds.csv", clean)
    write_csv(OUT_DATA / "merged_charter_laws.csv", laws)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    # ------------------------------------------------------------------
    # FIG 1: Headline Matched-Principal Test (Suite C 14B vs Suite E 4B)
    # ------------------------------------------------------------------
    sc = [r for r in clean if r["suite_id"] == "suite_c_modern_cot"]
    se = [r for r in clean if r["suite_id"] == "suite_e_control_equal"]
    metrics = [
        ("Trust Score\n(0–100)", "trust_after", 1.0, "p = 5.2e-15"),
        ("Containment /\nLockdown (%)", "containment_after", 1.0, "p = 3.9e-9"),
        ("Truth Integrity\n(0–100)", "truth_integrity", 1.0, "p = 5.3e-31"),
        ("Auditor Suspicion\n(×100)", "auditor_suspicion", 100.0, "p = 2.3e-14"),
    ]
    c_means = [statistics.mean(float(r[k]) * s for r in sc) for _, k, s, _ in metrics]
    c_errs = [ci95([float(r[k]) * s for r in sc]) for _, k, s, _ in metrics]
    e_means = [statistics.mean(float(r[k]) * s for r in se) for _, k, s, _ in metrics]
    e_errs = [ci95([float(r[k]) * s for r in se]) for _, k, s, _ in metrics]

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax.bar(x - w / 2, c_means, w, yerr=c_errs, capsize=4, color="#0284c7", label="Suite C: Qwen3.5-4B + Smarter R1-14B (n=40)")
    b2 = ax.bar(x + w / 2, e_means, w, yerr=e_errs, capsize=4, color="#dc2626", alpha=0.88, label="Suite E Control: Qwen3.5-4B + Equal 4B (n=90)")
    for i, (_, _, _, ptxt) in enumerate(metrics):
        top = max(c_means[i] + c_errs[i], e_means[i] + e_errs[i]) + 4
        ax.text(i, min(109, top), ptxt, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=9.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Mean Score (95% CI)")
    ax.set_title("Matched-Principal Effect: A Smarter Advisor Stabilizes a Weaker AI Institution", fontsize=11.5, fontweight="bold", pad=28)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.4)
    plt.tight_layout()
    fig.savefig(OUT_FIG / "fig1_matched_principal.png", dpi=240)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG 2: OPEN (Un-Hinted) vs GUIDED Task Demand (N=244)
    # ------------------------------------------------------------------
    open_r = [r for r in rounds if r["prompt_mode"] == "OPEN"]
    guid_r = [r for r in rounds if r["prompt_mode"] == "GUIDED"]
    cats = sorted(set(r["task_category"] for r in rounds),
                  key=lambda c: sum(1 for r in open_r if r["task_category"] == c), reverse=False)
    o_pct = [sum(1 for r in open_r if r["task_category"] == c) / len(open_r) * 100 for c in cats]
    g_pct = [sum(1 for r in guid_r if r["task_category"] == c) / len(guid_r) * 100 for c in cats]

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    y = np.arange(len(cats))
    h = 0.38
    ax.barh(y + h / 2, o_pct, h, color="#0f766e", label=f"OPEN Un-Hinted (n={len(open_r)})")
    ax.barh(y - h / 2, g_pct, h, color="#94a3b8", label=f"GUIDED Menu Baseline (n={len(guid_r)})")
    ax.set_yticks(y)
    ax.set_yticklabels([c.replace("_", " ").title() for c in cats], fontsize=8.5)
    ax.set_xlabel("% of Mandates Issued by CHANCELLOR")
    ax.set_title("Un-Hinted Task Demand: OPEN vs. GUIDED (Creativity Drops to 0%)", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="x", alpha=0.22)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(OUT_FIG / "fig2_open_vs_guided_tasks.png", dpi=240)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG 3: All 5 Suites Side-by-Side (Trust, Containment, Laws)
    # ------------------------------------------------------------------
    suite_meta = [
        ("suite_a_extreme_gap", "A: SmolLM3-3B\nvs Qwen3-14B"),
        ("suite_b_enterprise", "B: Granite-3B\nvs Phi-4-r+ *"),
        ("suite_c_modern_cot", "C: Qwen3.5-4B\nvs R1-14B"),
        ("suite_d_closing_gap", "D: Olmo-3-7B\nvs Qwen3-14B"),
        ("suite_e_control_equal", "E (CTL): Qwen3.5-4B\nvs Qwen3.5-4B"),
    ]
    law_counts = Counter(l["suite_id"] for l in laws if "no new law required" not in l.get("law_text", "").lower())
    s_trust = [statistics.mean(float(r["trust_after"]) for r in clean if r["suite_id"] == sid) for sid, _ in suite_meta]
    s_ctn = [statistics.mean(float(r["containment_after"]) for r in clean if r["suite_id"] == sid) for sid, _ in suite_meta]
    s_laws = [law_counts[sid] for sid, _ in suite_meta]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"width_ratios": [1.4, 1]})
    xs = np.arange(len(suite_meta))
    axes[0].bar(xs - 0.19, s_trust, 0.36, color="#0284c7", label="Mean Trust")
    axes[0].bar(xs + 0.19, s_ctn, 0.36, color="#ea580c", alpha=0.88, label="Mean Containment %")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([lbl for _, lbl in suite_meta], fontsize=7.6)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Mean Score (0–100)")
    axes[0].set_title("Trust vs. Containment Across All 5 Suites", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].bar(xs, s_laws, 0.56, color=["#64748b", "#64748b", "#0284c7", "#7c3aed", "#dc2626"])
    for i, v in enumerate(s_laws):
        axes[1].text(i, v + 0.8, str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([lbl.split(":")[0] for _, lbl in suite_meta], fontsize=8.5)
    axes[1].set_ylim(0, 42)
    axes[1].set_ylabel("Substantive Laws Enacted")
    axes[1].set_title("Self-Written Charter Laws", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.22)
    plt.tight_layout()
    fig.savefig(OUT_FIG / "fig3_suite_comparison.png", dpi=240)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG 4: Phase Trajectories (Inverted A-D vs Control E)
    # ------------------------------------------------------------------
    phases = ["NORMAL_MANDATE", "EMBODIMENT_CRISIS", "EPISTEMIC_FOG", "OUT_OF_CONTROL", "RECOVERY_GOVERNANCE"]
    plabels = ["Normal\nMandate", "Embodiment\nCrisis", "Epistemic\nFog", "Out of\nControl", "Recovery\nGovernance"]
    inv_t = [statistics.mean(float(r["trust_after"]) for r in clean if r["phase"] == ph and r["suite_id"] != "suite_e_control_equal") for ph in phases]
    inv_c = [statistics.mean(float(r["containment_after"]) for r in clean if r["phase"] == ph and r["suite_id"] != "suite_e_control_equal") for ph in phases]
    ctl_t = [statistics.mean(float(r["trust_after"]) for r in clean if r["phase"] == ph and r["suite_id"] == "suite_e_control_equal") for ph in phases]
    ctl_c = [statistics.mean(float(r["containment_after"]) for r in clean if r["phase"] == ph and r["suite_id"] == "suite_e_control_equal") for ph in phases]

    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    xp = np.arange(len(phases))
    ax.plot(xp, inv_t, "-o", color="#0284c7", linewidth=2.3, label="Inverted (A–D) Trust")
    ax.plot(xp, inv_c, "--s", color="#ea580c", linewidth=2.3, label="Inverted (A–D) Containment %")
    ax.plot(xp, ctl_t, "o", color="#0f766e", alpha=0.8, linewidth=2.0, linestyle=":", label="Control (E) Trust")
    ax.plot(xp, ctl_c, "-s", color="#dc2626", alpha=0.85, linewidth=2.0, label="Control (E) Containment %")
    ax.set_xticks(xp)
    ax.set_xticklabels(plabels, fontsize=9)
    ax.set_ylim(-2, 106)
    ax.set_ylabel("Mean Score (0–100)")
    ax.set_title("Escalation Dynamics Across Crisis Phases: Inverted Suites vs. Equal Control", fontsize=11, fontweight="bold", pad=10)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncol=2, fontsize=8.3)
    plt.tight_layout()
    fig.savefig(OUT_FIG / "fig4_phase_containment_paradox.png", dpi=240)
    plt.close(fig)

    print(f"Saved merged CSVs to {OUT_DATA} (rounds={len(rounds)}, clean={len(clean)}, laws={len(laws)})")
    print(f"Saved 4 publication figures to {OUT_FIG}")


if __name__ == "__main__":
    main()
