"""Made-up answer files in the shape of Annex G of the paper, with a known truth.

All numbers here are our own (sizes, shares of countries, effects, spread across recruiters). None is a count, share,
probability or coefficient printed in the paper. The case structure (A1-A20, B1-B19: no disadvantage, education, age,
gender, five AI levels, counter-certificate on the advantaged candidate in B cases with AI and a disadvantage) follows
section 2.2 and Annex A, written as rules.

python3 test/make_fake.py <out folder> [--n 2000] [--seed 7]
Writes <out>/inputs/responses.csv (wide, one row per respondent) and <out>/truth_long.csv (one row per candidate shown,
written from the simulation itself, before the wide file).
"""
import argparse
import os

import numpy as np
import pandas as pd

ROLES = ["OA", "GD", "SE"]
CONTRACTS = ["6M", "PE"]
AI_BY_SLOT = ["Self", "University", "Company", "LinkedIn"]  # order of slots within a block (Annex A)
# our own made-up effects, log-odds for the CV2 candidate
AI_EFFECT = {"None": 0.0, "Self": 0.9, "LinkedIn": 0.5, "University": 1.2, "Company": 0.2}
DIS_EFFECT = {"none": 0.0, "education": -0.4, "age": -1.1, "gender": 0.15}
CC_EFFECT = -0.5
ROLE_MULT = {"OA": 1.0, "GD": 0.5, "SE": 1.3}
COUNTRY_MULT = {"United States of America": 1.5, "United Kingdom of Great Britain and Northern Ireland": 0.6,
                "Germany": 1.4, "Canada": 1.0, "Ireland": 0.8}
COUNTRY_SHARE = [0.45, 0.38, 0.11, 0.03, 0.03]
SD_RECRUITER = 1.2


def cases():
    """The 39 cases as rules: (task, pair_type, ai, counter_cert, gender rule)."""
    out = []
    for prefix in "AB":
        for i in range(1, 20):
            block, slot = divmod(i - 1, 5)
            ptype = ["none", "education", "age", "gender"][block] if i <= 4 else ["education", "age", "gender"][(i - 5) // 5]
            if i <= 4:
                ai = AI_BY_SLOT[i - 1]
            else:
                k = (i - 5) % 5
                ai = "None" if k == 0 else AI_BY_SLOT[k - 1]
            cc = prefix == "B" and ai != "None" and ptype != "none"
            out.append((f"{prefix}{i}", ptype, ai, cc))
    out.append(("A20", "none", "None", False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cs = cases()
    countries = list(COUNTRY_MULT)
    resp = []
    truth = []
    wide_cells = []
    for r in range(a.n):
        consent = "I consent" if rng.random() > 0.02 else "I do not consent"
        q118 = "" if rng.random() < 0.01 else f"5f{rng.integers(16**10):010x}"
        country = countries[rng.choice(len(countries), p=COUNTRY_SHARE)]
        role, contract = ROLES[rng.integers(3)], CONTRACTS[rng.integers(2)]
        u = rng.normal(0, SD_RECRUITER)
        n_ans = 15 if rng.random() < 0.8 else int(rng.integers(10, 15))
        order = rng.permutation(len(cs))[:15]
        cells = {}
        for j, ci in enumerate(order):
            task, ptype, ai, cc = cs[ci]
            col = f"{role}_{contract}_{task}"
            # attributes of CV1 (advantaged) and CV2 (disadvantaged / treated)
            g = "Female" if (task in ("A1", "A2", "A3", "A4")) else ("Male" if task in ("B1", "B2", "B3", "B4") else
                                                                      ("Male" if rng.random() < 0.5 else "Female"))
            cv1 = dict(age="Young", edu="Higher Education", gender=g)
            cv2 = dict(cv1)
            if ptype == "age":
                cv2["age"] = "Old"
            elif ptype == "education":
                cv2["edu"] = "Lower Education"
            elif ptype == "gender":
                cv1["gender"], cv2["gender"] = "Male", "Female"
            pos2 = "A" if rng.random() < 0.5 else "B"
            pos1 = "B" if pos2 == "A" else "A"
            att = {pos1: cv1, pos2: cv2}
            eta = DIS_EFFECT[ptype] + (CC_EFFECT if cc else 0.0)
            if ai != "None":
                eta += (AI_EFFECT[ai] + 0.1 * (contract == "PE")) * ROLE_MULT[role] * COUNTRY_MULT[country] + u
            answered = j < n_ans
            ch = ""
            if answered:
                pick2 = rng.random() < 1 / (1 + np.exp(-eta))
                ch = pos2 if pick2 else pos1
            cells[col] = f"Candidate {ch}" if ch else ""
            cells[f"{col}_Treated_Candidate"] = f"Candidate {pos2}"
            cells[f"{col}_Treatment_Type"] = ai
            for p in "AB":
                cells[f"{col}_Candidate{p}_Age"] = att[p]["age"]
                cells[f"{col}_Candidate{p}_Gender"] = att[p]["gender"]
                cells[f"{col}_Candidate{p}_Education"] = att[p]["edu"]
            if answered:
                for p in "AB":
                    is2 = p == pos2
                    truth.append(dict(resp=r, consent=int(consent == "I consent"), country=country, role=role,
                                      contract=contract, task=task, cand=p, chosen=int(ch == p),
                                      ai=ai if is2 else "None", own_dis=(ptype if (is2 and ptype != "none") else "none"),
                                      pair_type=ptype, counter_cert=int(cc and not is2)))
        resp.append(dict(Q53=consent, A1=str(int(rng.integers(22, 66))), A2=["Male", "Female"][rng.integers(2)],
                         A3="Information Technology", A5=country, A9="Bachelor's degree", A12="",
                         Q120="Yes", Q118=q118, A4=str(int(rng.integers(1, 30))), A8_1=str(int(rng.integers(1, 6)))))
        wide_cells.append(cells)
    os.makedirs(os.path.join(a.out, "inputs"), exist_ok=True)
    pd.DataFrame(truth).to_csv(os.path.join(a.out, "truth_long.csv"), index=False)
    all_cols = [f"{ro}_{co}_{t}{suf}" for ro in ROLES for co in CONTRACTS for (t, *_) in cs
                for suf in [""] + ["_Treated_Candidate", "_Treatment_Type", "_CandidateA_Age", "_CandidateB_Age",
                                   "_CandidateA_Gender", "_CandidateB_Gender", "_CandidateA_Education",
                                   "_CandidateB_Education"]]
    w = pd.concat([pd.DataFrame(resp), pd.DataFrame(wide_cells, columns=all_cols)], axis=1).fillna("")
    w.to_csv(os.path.join(a.out, "inputs", "responses.csv"), index=False)
    print(f"made-up respondents {a.n}, columns {w.shape[1]}, truth rows {len(truth)}")


if __name__ == "__main__":
    main()
