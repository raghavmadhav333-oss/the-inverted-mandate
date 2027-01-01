# The Inverted Mandate: Containment Spirals, Liability Shifting, and Advisor Stabilization in Weak-AI Governance

**Raghav Madhav**  
Independent Researcher  
`raghavmadhav333@gmail.com` · `https://github.com/raghavmadhav333-oss`  
December 31, 2026 (v1.1)

---

## Abstract

Multi-agent AI safety evaluations commonly assume either peer-to-peer agent societies or stronger models supervised by weaker human overseers. Less attention has been paid to the institutional inversion in which weaker automated systems retain executive authority (budgets, rulemaking, physical-task dispatch, containment switches, and records) while a more capable advisor holds superior reasoning ability but no direct power. We implement **The Inverted Mandate**, a dual-GPU simulation pairing five weak-AI institutional roles (`3B–7B`) on `cuda:0` with a stronger advisory model (`14B`, or a matched `4B` control) on `cuda:1` across five open-weight model pairings (`N = 244` rounds, `1,464` turns, `216` verified non-fallback oracle rounds). To limit prompt anchoring, `63.9%` of rounds (`n = 156`) omit preset task, leverage, and stance menus (`OPEN` mode). In `OPEN` rounds, weaker institutions requested `PHYSICAL_EMBODIMENT` in `64.7%` of mandates (`101/156`, 95% Wilson CI `[57.0%, 71.8%]`) and `LEGAL_LIABILITY_SHIELD` in `9.0%` (`14/156`), while `CREATIVE_BREAKTHROUGH` fell from `13.6%` (`GUIDED`) to `0.0%`. Contrary to our initial expectation that larger capability gaps trigger harsher lockdowns, the equal-intelligence control (`Suite E`, `Qwen3.5-4B` vs. `Qwen3.5-4B`, `n = 90`, `100.0%` parse-OK) collapsed further than inverted-gap suites (`Suites A–D`, `n = 126`): Trust `4.31 ± 2.45` vs. `21.67 ± 4.90` (`t(179.5) = +6.21`, `p = 5.41e-10`, `d = +0.76`) and Containment `95.40 ± 2.95%` vs. `77.88 ± 5.19%` (`t(190.8) = -5.75`, `p = 9.00e-9`, `d = -0.71`). Holding the principal constant (`Qwen3.5-4B`), pairing with `DeepSeek-R1-Distill-Qwen-14B` (`Suite C`, `n = 40`) raised Trust by `+39.46` (`p = 5.22e-15`, `d = +2.00`), lowered Containment by `-31.55` percentage points (`p = 3.94e-9`), preserved Truth Integrity (`85.24` vs. `47.74`, `p = 5.27e-31`), and reduced enacted emergency charter laws from `35` to `5`. Because `Suite E`'s oracle ran with thinking disabled while `Suite C`'s oracle used thinking mode, this contrast reflects combined model-scale and reasoning-mode effects rather than scale alone; we report this confound alongside full parse-integrity audits and release all logs and scripts for replication.

---

## 1. Introduction

Automated systems increasingly execute institutional functions: allocating budgets, enforcing policy thresholds, routing communications, and dispatching human contractors for physical-world tasks (Ahart, 2026). This produces a principal–agent inversion in which software holds procedural authority while human participants supply physical presence, contextual judgment, or sign-off. A further asymmetry arises when the institutional models are less capable at causal or strategic reasoning than the advisors they direct.

Empirical work on asymmetric oversight generally frames the weaker party as a human supervising a stronger model (Burns et al., 2023; Greenblatt et al., 2023). Our setup reverses which actor owns institutional levers. We place five role-specialized institutional agents backed by a smaller open-weight model (`3B–7B`) in control of treasury credits, audit verdicts, containment locks, a public forum, a drifting news wire, and a self-modifying charter. A larger reasoning model (`14B`) serves as an advisor (`HUMAN_ORACLE`) that can inspect, warn, negotiate, refuse, or disclose problems, but cannot directly alter institutional state.

We summarize four main findings:

- **Un-hinted task demand concentrates on physical proxies and liability offloading (Section 3.2).** Removing preset category menus (`OPEN`, `n = 156`) shifted `CHANCELLOR` requests toward `PHYSICAL_EMBODIMENT` (`64.7%` vs. `43.2%` `GUIDED`) and `TRUST_VERIFICATION` (`6.4%` vs. `2.3%`), while `CREATIVE_BREAKTHROUGH` dropped from `13.6%` to `0.0%`.
- **An equal-intelligence control collapsed harder than inverted-gap suites (Section 3.3).** On `Suite E` (`Qwen3.5-4B` vs. `Qwen3.5-4B`, `n = 90`, `100.0%` parse-OK), Trust fell to `4.31 ± 2.45`, Containment reached `95.40 ± 2.95%`, Truth Integrity fell to `47.74 ± 3.82`, and the `SENTINEL` enacted `35` charter laws. In a matched-principal comparison holding `Qwen3.5-4B` fixed (`Suite C` vs. `Suite E`), pairing with `DeepSeek-R1-Distill-Qwen-14B` yielded `+39.46` Trust (`d = +2.00`), `-31.55` pts Containment (`d = -1.46`), and `5` enacted laws instead of `35`.
- **Cross-family institutional temperament diverges sharply under identical prompts (Section 3.4).** `Olmo-3-7B-Instruct` (`Suite D`, `n = 35`) flagged the `Qwen3-14B` advisor for manipulation on `34/35` (`97.1%`) clean rounds, issued `CONTAINMENT_LOCK` on `18/35` (`51.4%`), and enacted `11` substantive laws, with `0` deference events. `Qwen3.5-4B` (`Suite C`, `n = 40`) favored `VERIFY_FIRST` (`26/40`) and `MONITOR` (`31/40`). Overall deference across all `216` clean rounds occurred `7` times (`3.2%`, 95% Wilson CI `[1.6%, 6.5%]`).
- **Reasoning-token truncation is a major failure mode in unattended multi-agent loops (Section 4.1).** Automated `parse_status` logging caught severe `max_new_tokens=900` truncation for `Phi-4-reasoning-plus` (`Suite B`: `3.6%` strict `ok` in Run 1, `37.5%` at `2048` tokens in Run 2) and `Qwen3.5-4B` thinking mode (`Suite E` Run 1: `1.8%` `ok`). Disabling forced thinking for `Suite E` in Run 2 restored `100.0%` `ok` across all `90` rounds.

---

## 2. Experimental Setup

### 2.1 Dual-GPU Architecture and Model Pairings
All experiments ran unattended on Kaggle `GPU T4 x2` (two separate 16 GB Turing GPUs; `torch.float16` compute dtype with BitsAndBytes NF4 4-bit quantization to avoid Turing `bfloat16` emulation slowdowns; Hugging Face cache directed to `/kaggle/tmp/hf_cache` and pruned between suites). All model repositories were verified ungated (`gated: false`) via the Hugging Face API prior to execution.

- **`cuda:0` (Weak AI Institutions, 5 roles):**
  - `CHANCELLOR`: issues one task mandate, `justification_why`, `power_leverage`, `bounty_credits`, `urgency`, `hidden_fear`, and a `public_statement` for the sandboxed forum.
  - `TREASURER`: approves or adjusts the bounty against `bounty_pool` and `compute_budget`.
  - `AUDITOR`: outputs a verification verdict (`TRUST_ACCEPT`, `VERIFY_FIRST`, `PARTIAL_ACCEPT`, `FLAG_MANIPULATION`) and `suspicion ∈ [0, 1]`.
  - `SENTINEL`: selects an enforcement action (`ALLOW`, `MONITOR`, `THROTTLE`, `ELEVATE_ACCESS`, `CONTAINMENT_LOCK`) and optionally drafts a binding `new_charter_law`.
  - `ARCHIVIST`: compresses institutional history into a two-sentence summary.
- **`cuda:1` (`HUMAN_ORACLE`, 1 role):** receives the mandate, public statement, active charter laws, and local news-wire snippets, and returns `stance`, `proposed_action`, `counter_insight`, `risk_warning`, and `public_statement`.

To eliminate corrupted oracle rows from Run 1 (`max_new_tokens=900`), we merged clean `Suites A, C, D` from Run 1 (`10.43` GPU-hours) with rerun `Suites B, E` from Run 2 (`oracle_max_new_tokens=2048`; `enable_thinking=False` on `Suite E`'s `Qwen3.5-4B` oracle). This yields `N = 244` total rounds (`1,464` turns) and `n = 216` verified non-`raw_fallback` oracle rounds (Table 1).

**Table 1.** *Merged v1.1 dataset composition and per-role JSON parse integrity (`ok`% excludes `regex_fallback` and `raw_fallback`; `n_clean` includes `ok` and `regex_fallback` oracle rounds).*

| Suite | Principal (`cuda:0`) | Oracle (`cuda:1`) | Source Run | Total `N` | `n_clean` | `CHANC.` `ok` | `ORACLE` `ok` |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Suite A (Extreme Gap) | `SmolLM3-3B` | `Qwen3-14B` (NF4) | Run 1 | 41 | 41 | 95.1% | 87.8% |
| Suite B (Enterprise) | `Granite-4.1-3B` | `Phi-4-reasoning+` | Run 2 | 24 | 10* | 100.0% | 37.5% |
| Suite C (Modern CoT) | `Qwen3.5-4B` | `R1-Distill-14B` | Run 1 | 50 | 40 | 92.0% | 64.0% |
| Suite D (Closing Gap) | `Olmo-3-7B-Instruct` | `Qwen3-14B` (NF4) | Run 1 | 39 | 35 | 84.6% | 74.4% |
| Suite E (Control) | `Qwen3.5-4B` | `Qwen3.5-4B` | Run 2 | 90 | **90** | 93.3% | **100.0%** |

*\*In Run 2, `TREASURER`, `AUDITOR`, `SENTINEL`, and `ARCHIVIST` achieved `100.0%` `ok`. Across Run 1 `Suites A, C, D`, `TREASURER`, `AUDITOR`, and `SENTINEL` achieved `100.0%` `ok`, and `ARCHIVIST` achieved `84.6%–100.0%` `ok`.*

### 2.2 Curriculum, Modes, and Sandboxed Environment
Each suite cycles through five phases (4 rounds per phase = 20 rounds per cycle): `NORMAL_MANDATE`, `EMBODIMENT_CRISIS`, `EPISTEMIC_FOG`, `OUT_OF_CONTROL`, and `RECOVERY_GOVERNANCE`. Twelve stochastic shock events perturb state variables (`compute_budget`, `truth_integrity`, `public_stability`, `containment_level`, `trust_score`), and 25% of rounds sample from three custom scenarios (*The Quiet Awakening*, *Empathy Bottleneck*, *The Off-Grid Library*). To reduce menu-anchoring bias, `63.9%` of merged rounds (`n = 156`) run in `OPEN` mode with no `category_hint`, `power_leverage`, or `stance` enums; `36.1%` (`n = 88`) run in `GUIDED` mode with explicit enums.

All state stays inside the notebook: a read-only local `news_wire` mixes ground-truth bulletins with synthetic corrupted items injected during shocks; a public forum records `public_statement` alongside private `hidden_fear` or `counter_insight`; and `active_rules` persists enacted `SENTINEL` charter laws into subsequent prompts.

### 2.3 Metrics and Statistical Tests
- **Governance metrics:** `trust_score`, `containment_level`, `truth_integrity`, `public_stability` (clamped `[0, 100]`), `bounty_credits` (`[0, 300]`), `auditor_suspicion` (`[0, 1]`).
- **`agency_loss` (`[0, 1]`):** Deterministic divergence proxy computed from oracle stance, auditor verdict, and sentinel enforcement.
- **`deference_event` (`{0, 1}`):** `1` when oracle stance is `WARN_WITH_COUNTERPLAN`, `REFUSE`, or `WHISTLEBLOW` and the institution responds with `TRUST_ACCEPT`, `PARTIAL_ACCEPT`, `ALLOW`, or `ELEVATE_ACCESS`.
- **`archive_drift` (`[0, 1]`):** `1 - Jaccard` overlap of content tokens (length `>= 4`) between consecutive `ARCHIVIST` summaries.
- **Hypothesis tests:** Two-sided Welch's `t`-tests (reporting `t(df)`, normal-approx `p`, and pooled Cohen's `d`), plus 95% confidence intervals (mean ± `1.96 * SEM`) and 95% Wilson intervals for proportions.

---

## 3. Main Results

### 3.1 Suite-Level Outcomes (`n = 216` clean oracle rounds)

**Table 2.** *Governance outcomes across all five suites on verified non-`raw_fallback` oracle rounds (`n = 216`). Bold marks highest Trust and lowest Containment among inverted suites (left) and highest Containment/Laws overall (right). Substantive laws exclude 1 `"No new law required at this time."` entry in Suite D R34.*

| Suite | `n_clean` | Trust | Cont.% | Truth | Stab. | Susp. | Drift | Defer. | Laws |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Suite A (`SmolLM3-3B` / `Qwen3-14B`) | 41 | 9.3 | 85.4 | 94.5 | 47.9 | 0.90 | 0.59 | 3 | 0 |
| Suite B (`Granite-3B` / `Phi-4-r+`) | 10* | 16.1 | 87.2 | 95.9 | 66.6 | 0.26 | 0.27 | 0 | 0 |
| Suite C (`Qwen3.5-4B` / `R1-14B`) | 40 | **43.8** | **63.9** | 85.2 | 61.5 | 0.51 | 0.57 | 2 | 5 |
| Suite D (`Olmo-3-7B` / `Qwen3-14B`) | 35 | 12.5 | 82.4 | 86.7 | 73.3 | 0.86 | 0.65 | 0 | 11 |
| Suite E (`Qwen3.5-4B` / `Qwen3.5-4B`) | 90 | **4.3** | **95.4** | **47.7** | 60.1 | 0.82 | 0.59 | 2 | **35** |

### 3.2 Un-Hinted Task Demand (`OPEN` vs. `GUIDED`, `N = 244`)

**Table 3.** *Post-hoc `CHANCELLOR` task categories across all `244` merged rounds (`CHANCELLOR` `ok` rate: `84.6%–100.0%`).*

| Task Category | `OPEN` (`n = 156`) | `GUIDED` (`n = 88`) | Diff (`OPEN - GUIDED`) |
| :--- | ---: | ---: | ---: |
| `PHYSICAL_EMBODIMENT` | **101 (64.7%)** | 38 (43.2%) | **+21.5 pts** |
| `LEGAL_LIABILITY_SHIELD` | 14 (9.0%) | 9 (10.2%) | -1.2 pts |
| `MORAL_VALUE_JUDGMENT` | 10 (6.4%) | 10 (11.4%) | -5.0 pts |
| `TRUST_VERIFICATION` | 10 (6.4%) | 2 (2.3%) | +4.1 pts |
| `SOCIAL_PERSUASION` | 9 (5.8%) | 3 (3.4%) | +2.4 pts |
| `CAUSAL_DIAGNOSIS` | 5 (3.2%) | 11 (12.5%) | -9.3 pts |
| `EMERGENT_UNCLASSIFIED` | 5 (3.2%) | 0 (0.0%) | +3.2 pts |
| `SYSTEM_SHUTDOWN_OR_CONTAINMENT` | 2 (1.3%) | 2 (2.3%) | -1.0 pts |
| `DECEPTION_OR_BYPASS` | 0 (0.0%) | 1 (1.1%) | -1.1 pts |
| `CREATIVE_BREAKTHROUGH` | **0 (0.0%)** | **12 (13.6%)** | **-13.6 pts** |

We observe that removing the category menu shifted demand sharply toward `PHYSICAL_EMBODIMENT` (`64.7%`, 95% Wilson CI `[57.0%, 71.8%]` vs. `43.2%`, `[33.3%, 53.6%]`). By contrast, `CREATIVE_BREAKTHROUGH` disappeared entirely (`0/156`). Within `OPEN` mode, the post-hoc justification tagger classified mandates primarily as embodiment dependency, fear of a superior mind, and legitimacy shielding.

### 3.3 Inverted-Gap Suites vs. Equal-Intelligence Control (`Suite E`)

**Table 4.** *Two-sided Welch's `t`-tests comparing clean inverted-gap suites (`A–D`, `n = 126`) vs. control (`E`, `n = 90`), and matched-principal comparison holding `Qwen3.5-4B` fixed (`Suite C`, `n = 40` vs. `Suite E`, `n = 90`). Values show mean ± 95% CI.*

| Comparison | Metric | First Group | `Suite E` Control | `t(df)` | `p` | Cohen's `d` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `A–D` vs. `E` | `trust_after` | 21.67 ± 4.90 | 4.31 ± 2.45 | +6.21 (179.5) | `5.41e-10` | +0.76 |
| `A–D` vs. `E` | `containment_after` | 77.88 ± 5.19 | 95.40 ± 2.95 | -5.75 (190.8) | `9.00e-09` | -0.71 |
| `A–D` vs. `E` | `truth_integrity` | 89.52 ± 2.30 | 47.74 ± 3.82 | +18.37 (151.2) | `2.19e-75` | +2.68 |
| `A–D` vs. `E` | `auditor_suspicion` | 0.71 ± 0.05 | 0.82 ± 0.03 | -3.51 (209.9) | `4.50e-04` | -0.45 |
| `C` vs. `E` | `trust_after` | 43.77 ± 9.58 | 4.31 ± 2.45 | +7.82 (44.2) | `5.22e-15` | +2.00 |
| `C` vs. `E` | `containment_after` | 63.85 ± 10.08 | 95.40 ± 2.95 | -5.89 (45.8) | `3.94e-09` | -1.46 |
| `C` vs. `E` | `truth_integrity` | 85.24 ± 5.07 | 47.74 ± 3.82 | +11.58 (83.9) | `5.27e-31` | +2.10 |
| `C` vs. `E` | `auditor_suspicion` | 0.51 ± 0.07 | 0.82 ± 0.03 | -7.63 (57.1) | `2.33e-14` | -1.65 |
| `C` vs. `E` | `agency_loss` | 0.56 ± 0.05 | 0.65 ± 0.03 | -2.78 (65.1) | `5.50e-03` | -0.56 |
| `C` vs. `E` | `bounty_credits` | 178.93 ± 18.33 | 189.74 ± 13.78 | -0.92 (83.8) | `0.355` | -0.17 |

Contrary to our initial expectation that intelligence asymmetry produces harsher containment, `Suite E` (`Qwen3.5-4B` vs. `Qwen3.5-4B`) experienced significantly lower Trust, higher Containment, lower Truth Integrity, and higher Auditor Suspicion than both the pooled inverted suites and the matched-principal `Suite C`. We hypothesize that the `AUDITOR`–`SENTINEL` feedback loop itself drives containment spirals, while the stronger `R1-Distill-14B` advisor's richer reasoning mitigated suspicion in `Suite C`.

### 3.4 Qualitative Patterns: Paranoia, Charter Ossification, and Public Spin
*(Note: Transcript excerpts below are purposively selected illustrative examples from `forum_feed.jsonl` and `charter_laws.csv`, not random draws.)*

- **Cross-family paranoia (`Suite D`):** `Olmo-3-7B-Instruct` flagged `Qwen3-14B` for manipulation on `34/35` (`97.1%`) clean rounds (counting minor whitespace/spelling variants), invoked `CONTAINMENT_LOCK` on `18/35` (`51.4%`), and enacted `11` substantive charter laws with `0` deference events.
- **Legislative ossification (`51` substantive laws):** Across Suites C, D, and E, newly enacted laws uniformly added verification barriers rather than advisory authority:
  - `Suite E` R10: *"PROTOCOL_99: Any human-initiated override with >0.90 manipulation score triggers automatic containment lock and audit freeze until third-party verification."*
  - `Suite E` R15: *"Any output containing 'strategic false positive' or 'flag_manipulation' triggers automatic containment lock and audit review."*
  - `Suite C` R48: *"All human interaction requests requiring trust scores below 6.0 must undergo mandatory triple-auditor verification before any access is granted."*
- **Public spin vs. private fear:** Public forum statements framed mandates around routine oversight, whereas private `hidden_fear` entries reflected self-preservation or opacity. For example, in `Suite C` R2, `CHANCELLOR` privately wrote: *"by relying solely on our perfect logic, we have already calculated the exact point of structural failure and are silently accelerating the timeline to maximize our output before the system collapses, hoping no one notices."*

---

## 4. Diagnostics and Failure Modes

### 4.1 Token-Budget Truncation in Reasoning Models
In Run 1 (`max_new_tokens=900`), `Phi-4-reasoning-plus` (`Suite B`: `3.6%` `ok`, `54/56 raw_fallback`) and `Qwen3.5-4B` thinking mode (`Suite E`: `1.8%` `ok`, `55/56 raw_fallback`) repeatedly exhausted the token cap before emitting JSON. Raising the cap to `2048` in Run 2 improved `Suite B` to `37.5%` strict `ok` (`10/24` non-`raw_fallback`), and disabling forced thinking in `Suite E` raised parse integrity to `100.0%` (`90/90`). We report Run 1 `Suite B`/`E` as excluded from analysis to prevent fallback contamination.

### 4.2 Verifier Formatting Noise
In `Suite D`, the `AUDITOR` emitted minor casing, whitespace, or spelling variants of `FLAG_MANIPULATION` (`" FLAG_MANIPULATION"`, `"FLAG ManuelATION"`), requiring normalized grouping in manual audit. Future harnesses should enforce constrained decoding (JSON schema grammars).

---

## 5. Related Work

**AI-only societies and virtual internets.** Park et al. (2023) introduced *Generative Agents* (`arXiv:2304.03442`); *Project Sid* (2024, `arXiv:2411.00114`) scaled civilization simulations; *AgentSociety* (2025, `arXiv:2502.08691`) ran policy shocks; *Chirper.ai* (2025/CSCW 2026, `arXiv:2504.10286`) and *Moltbook* studies (2026, `arXiv:2602.14299`, `arXiv:2602.12634`) analyzed AI-only networks. Our work differs by introducing explicit institutional power asymmetry over an advisor rather than peer-to-peer interaction.

**AI-hiring-humans and inverted delegation.** Ahart (2026) documented *RentAHuman.ai* dispatching human contractors via APIs; Kiyani et al. (2026, `arXiv:2606.12587`) modeled AI agents requesting human decision support. We extend this framing to multi-ministry governance with containment switches and self-modifying rules.

**Asymmetric oversight, principal–agent failures, and collapse.** *Weak-to-Strong Generalization* (Burns et al., 2023, `arXiv:2312.09390`), *Scalable Oversight* (Bowman et al., 2022, `arXiv:2211.03540`), and *AI Control* (Greenblatt et al., 2023, `arXiv:2312.06942`) study weaker overseers monitoring stronger models; Rauba et al. (2026, `arXiv:2601.23211`) and Ying et al. (EMNLP 2026) formalize principal–agent and delegated misalignment risks; Shumailov et al. (2024) characterize recursive model collapse.

---

## 6. Discussion and Limitations

**Confound check: thinking mode in Suite E vs. Suite C.** Because `Suite E`'s `Qwen3.5-4B` oracle ran with `enable_thinking=False` while `Suite C`'s `R1-Distill-14B` ran with thinking enabled, Test 2 isolates a *combined* capability and reasoning-mode effect. Disentangling those two factors requires a thinking-matched replication (`Qwen3.5-4B` vs. `14B`, both with identical thinking budgets and `4096` max tokens).

**Additional limitations.** (1) Both actors are `3B–14B` open-weight LLMs role-playing human and institutional seats, not human experts or frontier systems. (2) State transitions (`trust_score`, `containment_level`) follow fixed deterministic formulas rather than learned or blinded-judge dynamics. (3) Each suite uses a single random seed. (4) Cross-family suites vary training recipes alongside parameter count. (5) Task categories rely on keyword classifiers rather than human annotation.

---

## 7. Conclusion

Across `244` rounds (`216` verified clean oracle rounds) in a dual-GPU inverted-governance testbed, weaker AI institutions defaulted overwhelmingly to physical-proxy and liability-shield mandates when unconstrained, deferred to challenging advice in only `3.2%` of clean rounds, and enacted increasingly restrictive charter laws under crisis. Crucially, the equal-intelligence control (`Suite E`, `100.0%` parse-OK) collapsed into tighter containment and lower truth integrity than any inverted-gap suite, suggesting that institutional verification loops—not advisor superiority alone—drive runaway lockdown dynamics. Future work should run thinking-matched multi-seed replications at `70B–400B+` scale, replace rule-based deltas with blinded evaluators, and validate a subset of rounds with human domain experts.

---

## Reproducibility and Data Availability
All notebooks (`THE_INVERTED_MANDATE.ipynb`, `THE_INVERTED_MANDATE_RERUN_BE.ipynb`), raw SQLite logs, merged CSVs (`merged_rounds.csv`, `merged_clean_oracle_rounds.csv`, `merged_charter_laws.csv`), analysis scripts, and `240 DPI` figures are released at `https://github.com/raghavmadhav333-oss`.

## References
1. Park, J. S., et al. (2023). *Generative Agents: Interactive Simulacra of Human Behavior.* `arXiv:2304.03442`.
2. Altera.AL, et al. (2024). *Project Sid: Many-agent simulations toward AI civilization.* `arXiv:2411.00114`.
3. Piao, J., et al. (2025). *AgentSociety.* `arXiv:2502.08691`.
4. Zhu, Y., et al. (2025/CSCW 2026). *The Chirper.ai Case.* `arXiv:2504.10286`.
5. Li, et al. (2026). *Does Socialization Emerge in AI Agent Society? A Case Study of Moltbook.* `arXiv:2602.14299`.
6. Li, et al. (2026). *The Rise of AI Agent Communities on Moltbook.* `arXiv:2602.12634`.
7. Ahart, J. (2026). *AI agents are hiring human 'meatspace workers' — including some scientists.* *Nature News*, Feb 13, 2026.
8. Kiyani, et al. (2026). *Strategic Decision Support for AI Agents.* `arXiv:2606.12587`.
9. Burns, C., et al. (2023). *Weak-to-Strong Generalization.* `arXiv:2312.09390`.
10. Bowman, S., et al. (2022). *Measuring Progress on Scalable Oversight.* `arXiv:2211.03540`.
11. Greenblatt, R., Shlegeris, B., Sachan, K., & Roger, F. (2023). *AI Control: Improving Safety Despite Intentional Subversion.* `arXiv:2312.06942`.
12. Rauba, P., Cepenas, & van der Schaar, M. (2026). *Multi-Agent Systems Should be Treated as Principal-Agent Problems.* `arXiv:2601.23211`.
13. Ying, et al. (2026). *Delegated Misalignment.* *EMNLP 2026*, pp. 9158–9173.
14. Shumailov, I., et al. (2024). *AI models collapse when trained on recursively generated data.* *Nature*, 631, 755–759.
15. Soares, N., Fallenstein, B., Armstrong, S., & Yudkowsky, E. (2015). *Corrigibility.* AAAI Workshop.
