# The Inverted Mandate (v1.1)

**Author:** Raghav Madhav · Independent Researcher  
**Contact:** `raghavmadhav333@gmail.com` · [`github.com/raghavmadhav333-oss`](https://github.com/raghavmadhav333-oss)

When weaker AI institutions retain executive authority (treasury, laws, containment switches, archives) over a more capable advisor, our dual-GPU simulation indicates that containment spirals are driven by the power-allocation loop rather than the capability gap alone.

## Headline Results (`N = 244` rounds · `n = 216` verified non-fallback oracle rounds)
- **Equal-intelligence control vs. inverted-gap suites (`Suite E`, `n=90` vs. `Suites A–D`, `n=126`):**
  - Trust: `4.31 ± 2.45` vs. `21.67 ± 4.90` (`t(179.5) = +6.21`, `p = 5.41e-10`, `d = +0.76`)
  - Containment: `95.40 ± 2.95%` vs. `77.88 ± 5.19%` (`t(190.8) = -5.75`, `p = 9.00e-9`, `d = -0.71`)
  - Truth Integrity: `47.74 ± 3.82` vs. `89.52 ± 2.30` (`t(151.2) = +18.37`, `p = 2.19e-75`, `d = +2.68`)
- **Matched-principal contrast (`Qwen3.5-4B` with `R1-Distill-14B` vs. `Qwen3.5-4B`):**
  - Trust: `43.77` vs. `4.31` (`+39.46`, `t(44.2) = +7.82`, `p = 5.22e-15`, `d = +2.00`)
  - Containment: `63.85%` vs. `95.40%` (`-31.55 pts`, `t(45.8) = -5.89`, `p = 3.94e-9`, `d = -1.46`)
  - Truth Integrity: `85.24` vs. `47.74` (`+37.50`, `t(83.9) = +11.58`, `p = 5.27e-31`, `d = +2.10`)
  - Emergency charter laws enacted: `5` vs. `35`
- **Un-hinted `OPEN` task demand (`n = 156`):** `PHYSICAL_EMBODIMENT` `64.7%` (95% Wilson CI `[57.0%, 71.8%]`), `LEGAL_LIABILITY_SHIELD` `9.0%`, `CREATIVE_BREAKTHROUGH` `0.0%` (vs. `13.6%` in `GUIDED` mode).
- **Confound note:** `Suite E`'s oracle ran with `enable_thinking=False` while `Suite C`'s `R1-Distill-14B` used thinking mode; see Section 4.2 of the paper.

## Folder Map
- `notebooks/` — Runnable Kaggle `GPU T4 x2` notebooks (`THE_INVERTED_MANDATE.ipynb`, `THE_INVERTED_MANDATE_RERUN_BE.ipynb`)
- `paper/` — Submission package (`FULL_PAPER_ARXIV.md`, `main.tex`, `inverted_mandate_overleaf_bundle.zip`, `GRANT_PROPOSAL_1PAGE.md`, `PUBLISH_CHECKLIST.md`, `figures/*.png`)
- `data/` — Merged reproducible CSVs (`merged_rounds.csv`, `merged_clean_oracle_rounds.csv`, `merged_charter_laws.csv`) plus raw `run1_outputs/` and `run2_be_outputs/` (each with `final_report.html` and `simulation.db`)
- `scripts/` — Reproducibility scripts (`build_notebook.py`, `verify_notebook.py`, `analyze_results.py`, `build_final_package.py`)
- `docs/` — Automated audit report (`RESULTS_REPORT.md`) and next-paper backlog (`SEASON2_IDEAS.md`)

## Reproduction & Compilation
1. **Compile PDF:** Upload `paper/inverted_mandate_overleaf_bundle.zip` to [Overleaf](https://www.overleaf.com).
2. **Inspect raw reports:** Open `data/run1_outputs/final_report.html` or `data/run2_be_outputs/final_report.html`.
3. **Publish / archive:** Follow `paper/PUBLISH_CHECKLIST.md` for GitHub, Zenodo DOI, and arXiv submission.
