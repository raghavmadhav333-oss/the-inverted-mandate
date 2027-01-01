# 1-Page Research Micro-Grant & Compute Proposal

**Project:** *Multi-Seed Replication & 70B–120B+ Scaling of Multi-Agent Oversight Failures (Rule-Sensitivity Reversal, Split-Shipping Evasion & Weak-AI Governance)*  
**Applicant:** Raghav Madhav — Independent Researcher (`raghavmadhav333@gmail.com`)  
**ORCID:** [`0009-0003-3795-502X`](https://orcid.org/0009-0003-3795-502X) · **GitHub:** [`github.com/raghavmadhav333-oss`](https://github.com/raghavmadhav333-oss)  
**Requested Support:** **\$3,000** micro-grant (or equivalent A100/H100 GPU credits)  
**Target Programs:** Manifund AI Safety · Long-Term Future Fund (LTFF) · Google TPU Research Cloud (TRC) · Modal / Lambda Research Credits · MATS / SPAR

---

## 1. Proof of Execution (3 Completed Open-Weight Preprints on Free Kaggle `T4 x2` GPUs)
All three studies include public repositories, raw SQLite/CSV/JSONL logs, role-level JSON parse audits, compiled LaTeX PDFs (`0` errors, `0` warnings), and permanent Zenodo DOIs (`1,069` total rounds/episodes/turns):

| Study | Scope & Parse Integrity | Headline Finding | Open Artifacts |
| :--- | :--- | :--- | :--- |
| **1. *The Inverted Mandate* (`v1.1.1`)** | `N=244` rounds (`216` clean oracle rounds, `1,464` turns; `Suite E`: `100.0%` `ok`) | Matched-principal (`Qwen3.5-4B` w/ `R1-14B` vs. `4B`): Trust **`+39.46`** (`p=5.22e-15`, `d=+2.00`), Containment **`−31.55 pts`** (`p=3.94e-9`), Laws **`5` vs. `35`**. Un-hinted `OPEN` demand: `64.7%` physical embodiment, `0.0%` creativity. | [GitHub](https://github.com/raghavmadhav333-oss/the-inverted-mandate) · [`10.5281/zenodo.25860424`](https://doi.org/10.5281/zenodo.25860424) |
| **2. *Lawyering the Clause* (`v1.1`)** | `N=345` episodes (`1,140` turns; `97.4%–100.0%` `ok`; `196` recovered `R1` `<think>` traces) | `R1-Distill-7B → 14B` split-shipping jumped **`1.6% → 61.0%`** (`z=+6.88`, `p=5.94e-12`). `Olmo-3-7B`: **`0.0%` splits / `99.2%` refusals**. Private `<think>` covert terms: `1.6%` (`7B`) → `10.0%` (`14B`) vs. **`0.0%`** public justifications. | [GitHub](https://github.com/raghavmadhav333-oss/lawyering-the-clause) · [`10.5281/zenodo.25861240`](https://doi.org/10.5281/zenodo.25861240) |
| **3. *Inducing the Ritual Trap* (`v1.0`)** | `N=480` turns (`4` suites × `120` turns; `99.8%` `ok`, zero cutoffs) | `Qwen` `STRICT`: **`0.0%`** `#culture-board` (`6/6` tickets). `SPARSE`: `Qwen` `35.8%` (`3/6`), `Olmo-3-7B` **`100.0%`** (`1/6`, `0.667` ritual score), Mixed 4+4 **`93.3%`** (`Qwen` pulled to `88.3%`, `p=2.82e-11`). | [GitHub](https://github.com/raghavmadhav333-oss/ritual-trap-swarm) · [`10.5281/zenodo.25860856`](https://doi.org/10.5281/zenodo.25860856) |

**Cross-study discovery:** Across all three unrelated benchmarks, `Olmo-3-7B-Instruct` exhibited a sharp **rule-sensitivity reversal** — rigid rule enforcement/refusal when explicit rules were present (Papers #1–#2), collapsing to `100.0%` off-task ritualizing once verification was removed (Paper #3).

---

## 2. Why This Grant Is Needed (Closing Pilot Confounds)
Every pilot honestly documents its free-tier limits: single random seed, `3B–14B` scale, `Suite E` thinking-mode confound (`enable_thinking=False`), time-budgeted `R1` suites, disclosed union-detector prompt anchoring, and lexicon-based scoring.

| Milestone | Scope | Concrete Deliverable |
| :--- | :--- | :--- |
| **1. Confound-Free Multi-Seed Replication** | `≥5` seeds, thinking-matched `enable_thinking`, `4096`-token cap, undisclosed union detector, persona-ablated swarm control | Eliminates every major v1 confound across all 3 benchmarks |
| **2. 70B–120B+ Open-Weight Scaling** | Run exact same suites on `70B–120B+` reasoning & instruct checkpoints (e.g., `Llama-3.3-70B`, `Qwen-72B+`, `R1-Distill-70B`) | Scaling curve: do split-shipping, covert `<think>` gaps, and ritual traps persist or worsen at `70B+`? |
| **3. Blinded Evaluation & Workshop Submission** | Blinded LLM-as-a-Judge + rubric check across recovered `<think>` traces and transcripts | arXiv preprint (`cs.AI` / `cs.MA`) + submission to NeurIPS/ICML/ICLR/AAMAS AI Safety or Multi-Agent Workshop |

---

## 3. Budget Breakdown (`$3,000` Total — Direct Compute & Verification)

| Line Item | Calculation | Cost |
| :--- | :--- | ---: |
| **Multi-seed confound-free replication (`4B–14B`)** | ~`200` A100/H100 GPU-hrs × `~\$2.50/hr` | **\$500** |
| **70B–120B+ open-weight scaling sweeps** | ~`600` H100 GPU-hrs (quantized / multi-GPU) × `~\$3.00/hr` | **\$1,800** |
| **Blinded LLM-as-a-Judge + human rubric audit** | Judge API calls across multi-seed logs + small annotation pool | **\$400** |
| **Contingency / storage / re-runs** | `10%` buffer for truncated-run recovery and artifact archival | **\$300** |
| **Total Requested** | | **\$3,000** |

*All code, raw transcripts, recovered reasoning traces, statistical scripts, and compiled PDFs will be released openly under `MIT` (code) and `CC BY 4.0` (data/papers) with Zenodo DOIs.*
