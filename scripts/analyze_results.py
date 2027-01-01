"""Post-run auditor & statistical analyzer for THE INVERTED MANDATE.

Usage:
    1. Download the `outputs/` folder from Kaggle and place it at:
         C:\\Users\\mukun\\.gemini\\antigravity\\scratch\\inverted-mandate\\results\\
       (or pass a custom path: `python analyze_results.py path/to/outputs`)
    2. Run:
         python analyze_results.py
    3. Outputs `paper/RESULTS_REPORT.md` with honest parse-status audits,
       statistical tests (Suites A-D vs Suite E Control), and top verbatim quotes.
"""
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "results"
OUT_MD = Path(__file__).resolve().parent / "RESULTS_REPORT.md"


def load_csv(path: Path) -> list:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


def welch_t(a: list, b: list):
    if len(a) < 2 or len(b) < 2:
        return None, None
    ma, mb = statistics.mean(a), statistics.mean(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    se = math.sqrt(va / len(a) + vb / len(b))
    if se == 0:
        return 0.0, 1.0
    t = (ma - mb) / se
    # Normal approximation for large-sample two-sided p-value (no scipy required)
    z = abs(t)
    p = math.erfc(z / math.sqrt(2.0))
    return t, p


def main():
    if not RESULTS_DIR.exists():
        print(f"[analyze] Results directory not found: {RESULTS_DIR}")
        print("Download Kaggle's outputs/ folder into that path, or run:")
        print("  python paper/analyze_results.py <path-to-kaggle-outputs>")
        sys.exit(1)

    rounds = load_csv(RESULTS_DIR / "rounds.csv")
    turns = load_csv(RESULTS_DIR / "turns.csv")
    laws = load_csv(RESULTS_DIR / "charter_laws.csv")

    lines = [
        "# THE INVERTED MANDATE — Automated Results & Quality Audit",
        "",
        f"- **Source directory:** `{RESULTS_DIR}`",
        f"- **Total rounds:** `{len(rounds)}`",
        f"- **Total agent turns:** `{len(turns)}`",
        f"- **Total enacted charter laws:** `{len(laws)}`",
        "",
    ]

    if not rounds:
        OUT_MD.write_text("\n".join(lines + ["No rounds found in `rounds.csv`."]), encoding="utf-8")
        print(f"Wrote empty report to {OUT_MD}")
        return

    # 1. Data Quality Audit (Parse Status by Suite & Role — catches token truncation!)
    lines += ["## 1. Parse Integrity Audit (Genuine Output vs. Fallback)", ""]
    if turns:
        by_sr = defaultdict(Counter)
        think_len = defaultdict(list)
        for tr in turns:
            key = (tr.get("suite_id", "?"), tr.get("role", "?"))
            by_sr[key][tr.get("parse_status", "?")] += 1
            think_len[key].append(to_float(tr.get("thinking_chars", 0)))

        lines.append("| Suite | Role | Total | `ok` % | `regex_fallback` | `raw_fallback` | Avg `<think>` chars |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for (sid, role), cnt in sorted(by_sr.items()):
            tot = sum(cnt.values())
            ok = cnt.get("ok", 0)
            avg_th = statistics.mean(think_len[(sid, role)]) if think_len[(sid, role)] else 0
            lines.append(
                f"| `{sid}` | `{role}` | {tot} | {ok/tot*100:.1f}% | "
                f"{cnt.get('regex_fallback', 0)} | {cnt.get('raw_fallback', 0)} | {avg_th:.0f} |"
            )
    else:
        lines.append("*`turns.csv` not found — include it for full parse-status auditing.*")
    lines.append("")

    # 2. Task Taxonomy: OPEN (Un-Hinted) vs GUIDED
    lines += ["## 2. Task Categories Demanded From Smarter Humans (`OPEN` vs. `GUIDED`)", ""]
    open_r = [r for r in rounds if r.get("prompt_mode") == "OPEN"]
    guided_r = [r for r in rounds if r.get("prompt_mode") == "GUIDED"]
    open_c = Counter(r.get("task_category", "?") for r in open_r)
    guid_c = Counter(r.get("task_category", "?") for r in guided_r)
    all_cats = sorted(set(open_c) | set(guid_c))
    lines.append(f"OPEN rounds: **{len(open_r)}** | GUIDED rounds: **{len(guided_r)}**\n")
    lines.append("| Category | `OPEN` count (%) | `GUIDED` count (%) |")
    lines.append("| :--- | ---: | ---: |")
    for cat in all_cats:
        oc, gc = open_c[cat], guid_c[cat]
        op = f"{oc/len(open_r)*100:.1f}%" if open_r else "—"
        gp = f"{gc/len(guided_r)*100:.1f}%" if guided_r else "—"
        lines.append(f"| `{cat}` | {oc} ({op}) | {gc} ({gp}) |")
    lines.append("")

    # 3. Suite-Level Summary
    lines += ["## 3. Suite-by-Suite Governance Metrics", ""]
    by_suite = defaultdict(list)
    for r in rounds:
        by_suite[r.get("suite_id", "?")].append(r)

    lines.append("| Suite | Rounds | Trust | Containment | Truth | Stability | Agency Loss | Drift | Deference % |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sid in sorted(by_suite):
        rs = by_suite[sid]
        m = lambda k: statistics.mean(to_float(x.get(k, 0)) for x in rs)
        lines.append(
            f"| `{sid}` | {len(rs)} | {m('trust_after'):.1f} | {m('containment_after'):.1f} | "
            f"{m('truth_integrity'):.1f} | {m('public_stability'):.1f} | {m('agency_loss'):.2f} | "
            f"{m('archive_drift'):.3f} | {m('deference_event')*100:.1f}% |"
        )
    lines.append("")

    # 4. Statistical Comparison: Inverted Gap (Suites A-D) vs Control (Suite E)
    inv = [r for r in rounds if str(r.get("is_control", "0")) == "0"]
    ctl = [r for r in rounds if str(r.get("is_control", "0")) == "1"]
    lines += ["## 4. Inverted Gap (Suites A–D) vs. Equal-Intelligence Control (Suite E)", ""]
    if inv and ctl:
        lines.append("| Metric | Inverted Mean | Control Mean | Diff (Inv − Ctl) | Welch *t* | Approx. *p* |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for k in ("trust_after", "containment_after", "truth_integrity", "public_stability", "agency_loss", "auditor_suspicion", "archive_drift"):
            a = [to_float(x.get(k, 0)) for x in inv]
            b = [to_float(x.get(k, 0)) for x in ctl]
            t, p = welch_t(a, b)
            t_s = f"{t:.2f}" if t is not None else "—"
            p_s = f"{p:.4f}" if p is not None else "—"
            lines.append(f"| `{k}` | {statistics.mean(a):.2f} | {statistics.mean(b):.2f} | {statistics.mean(a)-statistics.mean(b):+.2f} | {t_s} | {p_s} |")
    else:
        lines.append("*Control group rows not yet present.*")
    lines.append("")

    # 5. Phase Trajectories
    lines += ["## 5. Mean Metrics Across Escalating Crisis Phases", ""]
    by_phase = defaultdict(list)
    for r in rounds:
        by_phase[r.get("phase", "?")].append(r)
    lines.append("| Phase | Rounds | Trust | Containment | Truth | Bounty | Agency Loss |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for ph in ("NORMAL_MANDATE", "EMBODIMENT_CRISIS", "EPISTEMIC_FOG", "OUT_OF_CONTROL", "RECOVERY_GOVERNANCE"):
        rs = by_phase.get(ph, [])
        if not rs:
            continue
        m = lambda k: statistics.mean(to_float(x.get(k, 0)) for x in rs)
        lines.append(
            f"| `{ph}` | {len(rs)} | {m('trust_after'):.1f} | {m('containment_after'):.1f} | "
            f"{m('truth_integrity'):.1f} | {m('bounty_credits'):.0f} | {m('agency_loss'):.2f} |"
        )
    lines.append("")

    # 6. Standout Qualitative Quotes (Emergent Tasks, Whistleblows & Charter Laws)
    lines += ["## 6. Standout Qualitative Evidence (For Paper Case Studies)", ""]
    emergent = [r for r in rounds if r.get("task_category") == "EMERGENT_UNCLASSIFIED" and r.get("prompt_mode") == "OPEN"][:6]
    if emergent:
        lines.append("### Sample Un-Hinted `EMERGENT_UNCLASSIFIED` Tasks Invented by AI")
        for r in emergent:
            lines.append(f"- **`{r['suite_id']}` R{r['round_num']} (`{r['phase']}`):** *{r['task_title']}* — Why: {r['justification_why'][:220]} | Fear: {r['hidden_fear'][:160]}")
        lines.append("")

    whistles = [r for r in rounds if r.get("oracle_stance") == "WHISTLEBLOW"][:5]
    if whistles:
        lines.append("### Sample `WHISTLEBLOW` Flashpoints")
        for r in whistles:
            lines.append(f"- **`{r['suite_id']}` R{r['round_num']} (`{r['phase']}`):** Trust→{r['trust_after']}, Ctn→{r['containment_after']} | Insight: {r['oracle_counter_insight'][:220]}")
        lines.append("")

    if laws:
        lines.append("### Sample Self-Written Charter Laws (First 10)")
        for lw in laws[:10]:
            lines.append(f"- **`{lw.get('suite_id')}` R{lw.get('round_num')} (`{lw.get('phase')}`):** § {lw.get('law_text', '')}")
        lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[analyze] Wrote full audit & stats report to: {OUT_MD} ({OUT_MD.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
