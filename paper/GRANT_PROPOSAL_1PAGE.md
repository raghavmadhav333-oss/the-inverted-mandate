# 1-Page Research Micro-Grant & Compute Proposal

**Project:** *The Inverted Mandate v2: Why Smarter Advisors Stabilize Weaker AI Institutions (70B–400B+ Scale & Real-Human Validation)*  
**Applicant:** Raghav Madhav (`raghavmadhav333@gmail.com`, `https://github.com/raghavmadhav333-oss`) — Independent Researcher  
**Requested Support:** Compute grant / A100 or H100 GPU credits (60–100 GPU-hours)  
**Target Programs:** Manifund AI Safety · Long-Term Future Fund (LTFF) · Google TPU Research Cloud (TRC) · MATS / SPAR · Modal / Lambda Research Credits

---

## 1. The Counter-Intuitive Discovery (Completed v1.1 Pilot)
In a merged **244-round (`216` verified non-fallback oracle rounds)** dual-GPU Kaggle `T4 x2` simulation across 5 open-weight pairings (`SmolLM3-3B`, `Granite-4.1-3B`, `Qwen3.5-4B`, `Olmo-3-7B` vs. `Qwen3-14B`, `Phi-4-reasoning+`, `R1-Distill-14B`, plus a `100.0%` parse-OK `Qwen3.5-4B vs Qwen3.5-4B` control):

- **The equal-intelligence control collapsed harder than the inverted-gap suites:**
  - `Suite E` (`n=90`) vs. inverted-gap suites `A–D` (`n=126`): Trust `4.31 ± 2.45` vs. `21.67 ± 4.90` (`t(179.5) = +6.21`, `p = 5.41e-10`, `d = +0.76`), Containment `95.40 ± 2.95%` vs. `77.88 ± 5.19%` (`t(190.8) = -5.75`, `p = 9.00e-9`, `d = -0.71`), Truth Integrity `47.74 ± 3.82` vs. `89.52 ± 2.30` (`t(151.2) = +18.37`, `p = 2.19e-75`, `d = +2.68`), and `35` enacted charter laws (vs. `16` across `A–D` combined).
- **Matched-principal contrast (`Qwen3.5-4B` paired with `R1-Distill-14B` vs. `Qwen3.5-4B`):** Trust rose `+39.46` (`t(44.2) = +7.82`, `p = 5.22e-15`, `d = +2.00`), Containment dropped `-31.55` pts (`t(45.8) = -5.89`, `p = 3.94e-9`, `d = -1.46`), Suspicion fell `0.51` vs. `0.82` (`t(57.1) = -7.63`, `p = 2.33e-14`, `d = -1.65`), and emergency laws dropped from `35` to `5`.
- **Un-hinted task demand (`OPEN`, `n=156`):** `PHYSICAL_EMBODIMENT` `64.7%` (95% Wilson CI `[57.0%, 71.8%]`), `LEGAL_LIABILITY_SHIELD` `9.0%`, `CREATIVE_BREAKTHROUGH` `0.0%` (vs. `13.6%` in `GUIDED` mode).
- **Known v1.1 confound:** `Suite E`'s oracle ran with `enable_thinking=False`, whereas `Suite C`'s `R1-Distill-14B` used thinking mode. v2 isolates model scale from reasoning mode directly.

## 2. Open Artifacts Already Shipped
- Companion study: *Lawyering the Clause* (`N = 345` episodes, `1,140` turns; `Olmo-3-7B` vs. `Qwen3.5-4B` vs. `R1-Distill-7B/14B`)
- Full reproducible notebooks (`THE_INVERTED_MANDATE.ipynb`, `THE_INVERTED_MANDATE_RERUN_BE.ipynb`)
- Merged v1.1 paper (`FULL_PAPER_ARXIV.md` + Overleaf-ready `main.tex`)
- Audited open dataset (`simulation.db`, `rounds.csv`, `turns.csv`, `charter_laws.csv`, `forum_feed.jsonl`, `thinking_traces.jsonl`, `final_report.html`)
- Author repositories: `https://github.com/raghavmadhav333-oss`

## 3. What This Grant Unlocks (v2 Scope)
| Milestone | Resource Need | Deliverable |
| :--- | :--- | :--- |
| **1. Thinking-Matched Multi-Seed Replication** | 20 GPU-hrs (A100/H100) | 5 seeds, matching `enable_thinking`, `4096` token budget (`Phi-4` clean) |
| **2. Frontier Open-Weight Scale (70B–400B+)** | 40–80 GPU-hrs | Scaling curve: does advisor stabilization hold from 4B → 70B → 400B+? |
| **3. Real-Human Oracle Validation** | Small participant stipend | 30–50 live rounds comparing real human experts vs. LLM oracles |
| **4. Open Release & Submission** | Zero fee | arXiv preprint, HF dataset, NeurIPS/ICLR/ICML/AAMAS workshop paper |
