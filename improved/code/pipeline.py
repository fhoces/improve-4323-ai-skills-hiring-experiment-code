"""Our code for "AI Skills Improve Job Prospects" (Stephany, Teutloff, Leone 2026), written from the paper.

From the wide answer file described in Annex G to the candidate-level logistic regressions of section 3.1 and the
predicted probabilities of Figures 2, 3 and A5 and the coefficients of Table 1. Never run on the authors' data.
Every open choice is read from settings.json (see its "place" fields and log/frozen.txt).
"""
import json
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm

TASK_RE = re.compile(r"^(OA|GD|SE)_(6M|PE)_([AB]\d{1,2})$")
DESCRIPTORS = ["Treated_Candidate", "Treatment_Type", "CandidateA_Age", "CandidateB_Age", "CandidateA_Gender",
               "CandidateB_Gender", "CandidateA_Education", "CandidateB_Education"]


def load_settings(path):
    with open(path) as f:
        raw = json.load(f)
    return {k: v["value"] for k, v in raw.items()}


def country_of(label, s):
    for name, labels in s["country_labels"].items():
        if isinstance(label, str) and label.strip() in labels:
            return name
    return "Other"


def to_long(wide, s):
    """Step 2 and 3 of the frozen note: one row per candidate evaluation (Annex E)."""
    w = wide.copy()
    if s["require_consent"]:
        w = w[w["Q53"].astype(str).str.strip() == "I consent"]
    w = w.reset_index(drop=True)
    if s["cluster_id"] == "Q118":
        rid = w["Q118"].astype("string")
        rid = rid.where(rid.notna() & (rid.str.strip() != ""), "row" + pd.Series(w.index.astype(str), index=w.index))
    else:
        rid = "row" + pd.Series(w.index.astype(str), index=w.index)
    w["_rid"] = rid.astype(str)
    w["_country"] = [country_of(x, s) for x in w["A5"]]

    task_cols = [c for c in w.columns if TASK_RE.match(c)]
    if not task_cols:
        raise SystemExit("No task columns of the form ROLE_CONTRACT_TASKID found in the answer file.")
    rows = []
    for col in task_cols:
        role, contract, task = TASK_RE.match(col).groups()
        if task == "A20" and not s["include_A20"]:
            continue
        missing = [f"{col}_{d}" for d in DESCRIPTORS if f"{col}_{d}" not in w.columns]
        if missing:
            raise SystemExit(f"Missing descriptor columns: {missing[:3]}")
        ans = w[col].astype("string").str.strip()
        shown = ans.isin(["Candidate A", "Candidate B"])
        if not shown.any():
            continue
        sub = w.loc[shown]
        chosen = ans[shown].str[-1]
        treated = sub[f"{col}_Treated_Candidate"].astype(str).str.strip().str[-1]
        ttype = sub[f"{col}_Treatment_Type"].astype(str).str.strip()
        att = {}
        for c in "AB":
            att[c] = dict(age=sub[f"{col}_Candidate{c}_Age"].astype(str).str.strip(),
                          gender=sub[f"{col}_Candidate{c}_Gender"].astype(str).str.strip(),
                          edu=sub[f"{col}_Candidate{c}_Education"].astype(str).str.strip())
        diff_age = att["A"]["age"] != att["B"]["age"]
        diff_edu = att["A"]["edu"] != att["B"]["edu"]
        diff_gen = att["A"]["gender"] != att["B"]["gender"]
        pair_type = np.select([diff_age, diff_edu, diff_gen], ["age", "education", "gender"], "none")
        for c, other in (("A", "B"), ("B", "A")):
            own_dis = np.select(
                [(att[c]["age"] == "Old") & (att[other]["age"] == "Young"),
                 (att[c]["edu"] == "Lower Education") & (att[other]["edu"] == "Higher Education"),
                 (att[c]["gender"] == "Female") & (att[other]["gender"] == "Male")],
                ["age", "education", "gender"], "none")
            is_treated = (treated == c).to_numpy()
            ai = np.where(is_treated, ttype.to_numpy(), "None")
            if s["counter_cert_rule"] == "B_with_disadvantage_and_AI":
                cc = (task.startswith("B")) & (~is_treated) & (ttype.to_numpy() != "None") & (pair_type != "none")
            else:
                cc = (task.startswith("B")) & (~is_treated) & (ttype.to_numpy() != "None")
            rows.append(pd.DataFrame({
                "rid": sub["_rid"].to_numpy(), "country": sub["_country"].to_numpy(),
                "role": role, "contract": contract, "task": task, "cand": c,
                "chosen": (chosen == c).astype(int).to_numpy(), "ai": ai,
                "own_dis": own_dis, "pair_type": pair_type, "counter_cert": cc.astype(int)}))
    long = pd.concat(rows, ignore_index=True)
    if s["incomplete"] == "complete_only":
        n_tasks = long.groupby("rid")["task"].size() / 2
        keep = n_tasks[n_tasks >= s["tasks_full"]].index
        long = long[long["rid"].isin(keep)]
    return long.sort_values(["rid", "role", "contract", "task", "cand"]).reset_index(drop=True)


def design(df, s, ai_mode, controls):
    """Design matrix. ai_mode: 'type' (dummies against the reference) or 'any' (one binary)."""
    X = pd.DataFrame({"const": 1.0}, index=df.index)
    if ai_mode == "type":
        for lv in s["ai_levels"]:
            if lv != s["reference_ai"]:
                X[f"ai_{lv}"] = (df["ai"] == lv).astype(float)
    else:
        X["ai_any"] = (df["ai"] != "None").astype(float)
    if "role" in controls:
        for r in s["roles"]:
            if r != s["reference_role"]:
                X[f"role_{r}"] = (df["role"] == r).astype(float)
    if "contract" in controls:
        X["contract_PE"] = (df["contract"] == "PE").astype(float)
    if "counter_cert" in controls:
        X["counter_cert"] = df["counter_cert"].astype(float)
    if "own_dis" in controls:
        X["own_dis"] = (df["own_dis"] != "none").astype(float)
    # a control that does not vary in this sample is dropped (it would make the model singular)
    keep = [c for c in X.columns if c == "const" or c.startswith("ai_") or X[c].nunique() > 1]
    return X[keep]


def fit(df, X, s):
    model = sm.Logit(df["chosen"].astype(float), X)
    if s["cluster_se"]:
        return model.fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(df["rid"])[0]})
    return model.fit(disp=0)


def predict_level(res, X, set_cols, s):
    """Predicted probability with set_cols fixed (dict column -> value), by settings 'prediction'; delta-method SE."""
    b = res.params.to_numpy()
    V = res.cov_params().to_numpy()
    if s["prediction"] == "average":
        Xk = X.copy()
    elif s["prediction"] == "at_reference":
        Xk = X.iloc[[0]].copy() * 0.0
        Xk["const"] = 1.0
    elif s["prediction"] == "at_means":
        Xk = X.mean().to_frame().T
    else:
        raise SystemExit("unknown prediction setting")
    for c in [c for c in Xk.columns if c.startswith("ai_")]:
        Xk[c] = 0.0
    for c, v in set_cols.items():
        Xk[c] = v
    M = Xk.to_numpy()
    p = 1.0 / (1.0 + np.exp(-M @ b))
    grad = (p * (1 - p))[:, None] * M
    g = grad.mean(axis=0)
    est = float(p.mean())
    se = float(np.sqrt(g @ V @ g))
    return est, se


def pooled_controls(s):
    return ["role", "contract", "counter_cert"] if s["controls_pooled"] == "role_contract_countercert" else ["contract", "counter_cert"]


def figure2(long, s, by_role=False):
    """Figures 2 and 3: pairs without disadvantage, AI type categorical."""
    d = long[long["pair_type"] == "none"]
    if s["other_countries"] == "drop":
        d = d[d["country"] != "Other"]
    out = []
    groups = [(r, d[d["role"] == r]) for r in s["roles"]] if by_role else [("pooled", d)]
    for g, dd in groups:
        ctrl = [c for c in pooled_controls(s) if not (by_role and c == "role")]
        X = design(dd, s, "type", ctrl)
        res = fit(dd, X, s)
        for lv in s["ai_levels"]:
            if lv == s["reference_ai"]:
                continue
            est, se = predict_level(res, X, {f"ai_{lv}": 1.0}, s)
            out.append(dict(figure="3" if by_role else "2", group=g, ai=lv, prob=est, se=se,
                            lo=est - 1.96 * se, hi=est + 1.96 * se, n_rows=len(dd), n_resp=dd["rid"].nunique()))
    return pd.DataFrame(out)


def figureA5(long, s):
    """Figure A5: by country, all AI skill levels combined."""
    d = long if s["figA5_sample"] == "all_pairs" else long[long["pair_type"] == "none"]
    out = []
    countries = list(s["country_labels"])
    if s["country_model"] == "separate":
        for c in countries:
            dd = d[d["country"] == c]
            X = design(dd, s, "any", pooled_controls(s))
            res = fit(dd, X, s)
            est, se = predict_level(res, X, {"ai_any": 1.0}, s)
            out.append(dict(country=c, prob=est, se=se, lo=est - 1.96 * se, hi=est + 1.96 * se,
                            n_rows=len(dd), n_resp=dd["rid"].nunique()))
    else:
        dd = d[d["country"].isin(countries)]
        X = design(dd, s, "any", pooled_controls(s))
        ai = X.pop("ai_any")
        for c in countries[1:]:
            X[f"cty_{c}"] = (dd["country"] == c).astype(float)
        for c in countries:
            X[f"ai_x_{c}"] = ai * (dd["country"] == c).astype(float)
        res = fit(dd, X, s)
        for c in countries:
            m = (dd["country"] == c).to_numpy()
            est, se = predict_level(res, X[m], {f"ai_x_{c}": 1.0}, s)
            out.append(dict(country=c, prob=est, se=se, lo=est - 1.96 * se, hi=est + 1.96 * se,
                            n_rows=int(m.sum()), n_resp=dd.loc[m, "rid"].nunique()))
    return pd.DataFrame(out)


def table1(long, s):
    """Table 1: age pairs (models 1-3) and education pairs (models 4-6), one model per role, SE, GD, OA."""
    out = []
    k = 0
    for ptype in ("age", "education"):
        for r in s["roles"]:
            k += 1
            dd = long[(long["pair_type"] == ptype) & (long["role"] == r)]
            X = design(dd, s, "type", ["own_dis", "contract", "counter_cert"])
            res = fit(dd, X, s)
            for term in res.params.index:
                out.append(dict(model=k, disadvantage=ptype, role=r, term=term, coef=float(res.params[term]),
                                se=float(res.bse[term]), n_rows=len(dd), n_resp=dd["rid"].nunique()))
    return pd.DataFrame(out)
