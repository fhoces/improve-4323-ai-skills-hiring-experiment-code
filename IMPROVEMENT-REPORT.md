# Improvement report: AI skills and interview invitations, a hiring experiment

| | |
|---|---|
| Study | AI Skills Improve Job Prospects: Causal Evidence from a Hiring Experiment |
| Authors | Fabian Stephany, Ole Teutloff and Angelo Leone, 2026 |
| Version used | arXiv version 2, March 2026, https://arxiv.org/abs/2601.13286v2 |
| Census score before | 3 of 7: method described in detail (the authors' own hiring experiment with 1,725 recruiters, its treatments, codebook and logistic regression stated); no data or code published |
| Census score after | 4 of 7: code written from the paper, from the recruiters' answer file it describes to the logistic regressions and predicted probabilities, tested on made-up files; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Claude Opus 5.5, under the census project's improvement protocol |
| Cost | 5.52 dollars at API list prices: 3.01 for the searches, the code and its checks and 2.51 for the second check and this repository |

## 1. Summary
The authors describe their experiment and its analysis in detail, but published neither the recruiters' answers nor their Python scripts. This improvement adds code, written from the paper alone, that goes from an answer file in the layout of the paper's codebook (Annex G) to the predicted probabilities of Figures 2, 3 and A5 and the coefficients of Table 1, with every choice the paper leaves open as a named switch. It was tested only on made-up files, so it shows what an outside reader could run once the answers are released, not that the paper's numbers hold.

## 2. What the authors published
The paper (57 pages, arXiv version 2 of 4 March 2026) prints the design (38 cases plus one listed in Annex A), the codebook of the answer file (Annex G), the processing steps (Annex E) and the model (section 3.1). Annex E says the processing ran in Python scripts, and Annex G names a design file of CV combinations; neither has an address. Places searched on 29 December 2026: DataCite (title, authors, DOI): no package. GitHub repositories and code: nothing of the authors. arXiv: still version 2, no journal version, no link. Zenodo: one unrelated record. OpenAlex: one record, an SSRN copy (not opened by this project). The Oxford Internet Institute project page "Hire AI": links the arXiv paper only. Not searched, for a reader with a browser: OSF (refuses the census project's network) and Harvard Dataverse (out of service at the time). Earlier searches by the census project (23 to 26 December 2026) found no package either.

## 3. What was improved
`code/` holds the whole chain in Python. It reads the wide answer file (one row per recruiter; per role, contract and case one answer column and eight columns describing the two candidates). It keeps recruiters who gave consent, turns each answered task into two rows, one per candidate, with the chosen candidate marked 1 (Annex E), and derives each candidate's AI skill type, own disadvantage (older, lower education, or female facing a male candidate), the pair's type and the counter-certificate of the advantaged candidate (section 2.2 and Annex A). It then fits the candidate-level logistic regressions of section 3.1 with standard errors clustered by recruiter, and computes predicted probabilities with 95 percent intervals by the delta method. Outputs: Figure 2 (pairs without disadvantage, by AI skill type), Figure 3 (the same by role), Figure A5 (by country, all AI skill types combined; the United States is the census headline) and Table 1 (six models, age and education disadvantages by role). `code/settings.json` holds every open choice with its place in the paper.

`test/` holds a generator of made-up answer files in the codebook's layout, with its own sizes and effects (none taken from the paper), the checks, and a script that plants ten errors in a copy of the code.

## 4. How it was checked
On made-up files (2,000 made-up recruiters, 2 percent without consent, 20 percent with fewer than 15 answers, a few from countries other than the three named): 48 checks, all passed. The generator writes a truth file from its own simulation before it writes the answer file. The checks compare our counts of recruiters, tasks and rows with it, check that each task has exactly one chosen candidate, compare our predicted probabilities with the shares chosen in the truth file, and compare every probability, coefficient and clustered standard error with a separate fit written in the test itself (its own Newton steps and its own clustered sandwich formula). Ten planted errors were each caught: one row per task instead of one per candidate; each row counted twice; Self instead of No AI skill as the reference; probabilities averaged as fitted values over all rows; Figure A5 from all pairs; clustering left out; the age disadvantage read from the wrong candidate; answers without consent kept; the treated candidate always taken as the one shown second; other countries counted as the United States. Every other option of each switch runs. A run from a clean copy gave identical files. A second check by a different agent wrote its own version of Figure A5 from the paper before reading this code; on the same made-up files it gave the same probabilities, intervals and sample sizes for the three countries to six decimals. It planted six more errors (predictions at the means, gender pairs or no case A20 in the Figure A5 sample, other countries in the United States model, the text None read as a blank, one row per pair in Figure A5), and all were caught. On these made-up files the value at the means differs from the average by less than 0.000002, so the second check added a check of the prediction rule on a small typed design where the two differ widely.

## 5. What it does not do
It does not reproduce any number of the paper: the recruiters' answers are not public, and the numbers in our output come from made-up files and mean nothing about recruiters. It does not build Table 2 (pair-level models with recruiters' traits), Figures 4, 5 and A1 to A4 as charts, or the sentiment analysis of open answers (Annex C, which used a language model). Figures 2, 3 and A5 are written as tables, not drawn. No step calls a language model.

## 6. Choices the paper does not state
Each is a switch in `code/settings.json`, with its place in the paper and the default:
- Incomplete answers: every answered task is kept (the paper says each recruiter completed 10 to 15 tasks and that sample sizes vary because of missing values). Option: keep only recruiters with all 15.
- Sample of Figure A5: pairs without a disadvantage, as in Figure 2 (the figure uses the same even-chance line, which the paper gives as the baseline for such pairs). Option: all pairs.
- Country models: one model per country. Option: one pooled model with country interactions.
- Predicted probabilities: the average over the estimation sample with the AI skill set to the level. Options: controls at their reference values, or at their means.
- Controls in pooled models: role, contract and counter-certificate (the formula of section 3.1 names Graphic Designer as the reference role). Option: without role.
- Case A20 (no AI skill, no disadvantage), listed in Annex A but outside the 38 cases counted in section 2.2: kept when present.
- Counter-certificate: on the advantaged candidate in B cases with an AI skill and a disadvantage, as in Annex A. Option: in every B case with an AI skill.
- Cluster: the Prolific id of the codebook, the row when blank.
- Recruiters outside the three countries: kept in the pooled figures. Section 2.1 names only the United Kingdom (921) and the United States (729); Table D.1 adds Germany (58) and 17 recruiters with no answer on country, which make the total of 1,725. The caption of Figure A5 gives 57 for Germany. Option: leave them out.
- The country labels of the answer file are not printed; the defaults are the usual survey list names.

## 7. How to get the data
The recruiters' answers belong to the authors, collected on Prolific in August and September 2025 and processed from a Qualtrics export. They are not public and the paper gives no address or access route; a reader would have to ask the authors. Nothing was obtained in this improvement. The repository holds no data, only the generator of made-up files.

## 8. How to run it
Python 3.11 with numpy 1.26, pandas 2.2 and statsmodels 0.14. From the folder `improved/`: with the authors' answer file saved as `responses.csv` in a folder, `python3 code/run_all.py <folder>`. On made-up files: `python3 test/make_fake.py test/fake`, then `python3 code/run_all.py test/fake/inputs`. Checks: `python3 test/test_all.py`; planted errors: `python3 test/plant_errors.py`.

## 9. Files
`improved/`: `code/` (the chain and its settings), `test/` (generator of made-up files, checks, planted errors), `out/` (`checks.txt`, `planted.txt`, `switches.txt`, `choices.tsv`; the tables made from made-up files are left out, since they mean nothing), `inputs/SOURCES.tsv`, `log/frozen.txt` (the note written before any run). Nothing of the authors: their materials are listed in the top `README.md`.
