# Publish & Release Checklist — *The Inverted Mandate* (v1.1)

## 1. Compile the PDF (10 Seconds on Overleaf)
1. Go to [overleaf.com](https://www.overleaf.com) → **New Project** → **Upload Project**.
2. Upload **`paper/inverted_mandate_overleaf_bundle.zip`** (contains `main.tex` + all 4 `240 DPI` figures in `figures/`).
3. Author block is already filled in (`Raghav Madhav`, `raghavmadhav333@gmail.com`, `https://github.com/raghavmadhav333-oss`).
4. Click **Recompile** → Download your finished two-column PDF!

## 2. Publish Free & Claim Your Permanent DOI
1. Create a public GitHub repo (e.g., `the-inverted-mandate`) containing:
   - `THE_INVERTED_MANDATE.ipynb` & `THE_INVERTED_MANDATE_RERUN_BE.ipynb`
   - `paper/FULL_PAPER_ARXIV.md`, `paper/main.tex`, `paper/figures/*.png`, `paper/data/*.csv`
   - `paper/build_final_package.py` & `paper/analyze_results.py`
2. Connect the repo to **Zenodo** (free) → create a GitHub Release (`v1.1`) → copy your **official citable DOI**.
3. Cross-post the readable summary + charts to **LessWrong / Alignment Forum** (great for fast feedback and endorsements for **arXiv**!).

## 3. Apply for Free Compute & Micro-Grants
Attach your PDF + GitHub URL + **`GRANT_PROPOSAL_1PAGE.md`** to:
- **Manifund** / **Long-Term Future Fund (LTFF)** (AI safety micro-grants)
- **Google TPU Research Cloud (TRC)** (free TPU research compute)
- **MATS / SPAR** (research fellowships & mentorship)
- **Modal / Lambda / OpenAI / Anthropic Researcher Access Programs**
