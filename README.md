# Improvement of "AI Skills Improve Job Prospects: Causal Evidence from a Hiring Experiment" (Stephany, Teutloff and Leone)

arXiv 2601.13286, version 2, March 2026.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, from the recruiters' answer file that the paper's codebook describes to the candidate-level logistic regressions and
predicted probabilities of Figures 2, 3 and A5 and Table 1, with tests on made-up files. Everything is in `improved/`. It holds none of the
authors' materials and no data. The code has never been run on the authors' data.

## Where to get the original materials

- **The paper**: https://arxiv.org/abs/2601.13286v2. The authors published no code and no data for it. Section 2 of the report lists the
  places searched.
- **The recruiters' answers** (one row per recruiter, columns as in Annex G of the paper): private to the authors, collected on Prolific in
  2025. The paper gives no address or access route.

## Running

Python 3 with numpy, pandas and statsmodels. From `improved/`:

    python3 test/make_fake.py test/fake          # made-up answer files in the codebook's layout
    python3 code/run_all.py test/fake/inputs     # the chain, on the made-up files
    python3 test/test_all.py                     # checks against the generator's own truth
    python3 test/plant_errors.py                 # planted errors, each must be caught

With the authors' file saved as `responses.csv` in a folder: `python3 code/run_all.py <folder>`.
