"""Checks of our code on made-up files. Every expected number is computed here from the generator's own truth file
(written from the simulation, before the wide file), with formulas typed here independently of code/.

python3 test/test_all.py [--code <code folder>] [--fake <fake folder>] [--quiet]
Exit code 0 when every check passes, 1 otherwise. Writes the list of checks to <code folder>/../out/checks.txt unless --no-write.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LABELS = {"United States of America": "United States", "United Kingdom of Great Britain and Northern Ireland":
          "United Kingdom", "Germany": "Germany"}
# printed numbers of the paper that must not appear in code/ or the generator (targets live in test/ only)
PRINTED = ["0.61", "0.62", "0.71", "1,725", "1725", "921", "729", "22195", "22,195", "57 respondents", "0.55", "0.60"]


def logit_cluster(y, X, g):
    """Logit by Newton steps, clustered sandwich with the small-sample factor G/(G-1)*(N-1)/(N-K). Typed here."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    p = 1 / (1 + np.exp(-X @ b))
    Hinv = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    S = pd.DataFrame(X * (y - p)[:, None]).groupby(np.asarray(g)).sum().to_numpy()
    G, N, K = S.shape[0], X.shape[0], X.shape[1]
    V = Hinv @ (S.T @ S) @ Hinv * (G / (G - 1)) * ((N - 1) / (N - K))
    return b, V, Hinv


def avg_pred(b, V, X, col):
    Xk = X.copy()
    Xk[:, col] = 1.0
    p = 1 / (1 + np.exp(-Xk @ b))
    gr = ((p * (1 - p))[:, None] * Xk).mean(axis=0)
    return p.mean(), float(np.sqrt(gr @ V @ gr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=os.path.join(ROOT, "code"))
    ap.add_argument("--fake", default=os.path.join(HERE, "fake"))
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    checks = []

    def check(name, ok, detail):
        checks.append((name, bool(ok), detail))

    def val(df, key, col):
        return df.loc[key, col] if key in df.index else float("nan")

    if not os.path.exists(os.path.join(a.fake, "truth_long.csv")):
        subprocess.run([sys.executable, os.path.join(HERE, "make_fake.py"), a.fake], check=True)
    tmp = tempfile.mkdtemp()
    r = subprocess.run([sys.executable, os.path.join(a.code, "run_all.py"), os.path.join(a.fake, "inputs"), "--out", tmp],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("RUN FAILED", r.stderr[-800:])
        sys.exit(1)
    long = pd.read_csv(os.path.join(tmp, "long.csv"), keep_default_na=False)
    a5 = pd.read_csv(os.path.join(tmp, "figureA5.csv")).set_index("country")
    f2 = pd.read_csv(os.path.join(tmp, "figure2.csv")).set_index("ai")
    t1 = pd.read_csv(os.path.join(tmp, "table1.csv"))

    truth = pd.read_csv(os.path.join(a.fake, "truth_long.csv"), keep_default_na=False)
    tr = truth[truth["consent"] == 1].copy()
    tr["cty"] = tr["country"].map(LABELS).fillna("Other")

    # 1. counts and structure
    n_resp, n_tasks = tr["resp"].nunique(), len(tr) // 2
    check("respondents with consent and an answer", long["rid"].nunique() == n_resp, f"{long['rid'].nunique()} vs {n_resp}")
    check("answered tasks", len(long) // 2 == n_tasks, f"{len(long) // 2} vs {n_tasks}")
    check("two rows per answered task", len(long) == 2 * long.groupby(["rid", "role", "contract", "task"]).ngroups,
          f"{len(long)} rows")
    per = long.groupby(["rid", "role", "contract", "task"])["chosen"].sum()
    check("exactly one chosen per task", (per == 1).all(), f"{(per != 1).sum()} tasks off")
    for col in ["ai", "own_dis", "pair_type"]:
        a_ct = long[col].value_counts().sort_index()
        t_ct = tr[col].value_counts().sort_index()
        check(f"counts by {col}", a_ct.equals(t_ct), f"{a_ct.to_dict()} vs {t_ct.to_dict()}")
    check("counter-certificate rows", long["counter_cert"].sum() == tr["counter_cert"].sum(),
          f"{long['counter_cert'].sum()} vs {tr['counter_cert'].sum()}")

    # 2. Figure A5: raw share among AI candidates in pairs without disadvantage, and an exact refit on the truth file
    nd = tr[tr["pair_type"] == "none"]
    for c in ["United States", "United Kingdom", "Germany"]:
        d = nd[nd["cty"] == c]
        share = d.loc[d["ai"] != "None", "chosen"].mean()
        check(f"A5 {c}: close to the raw share chosen (0.01)", abs(val(a5, c, "prob") - share) < 0.01,
              f"{val(a5, c, 'prob'):.4f} vs {share:.4f}")
        X = np.column_stack([np.ones(len(d)), (d["ai"] != "None"), d["role"] == "OA", d["role"] == "SE",
                             d["contract"] == "PE"]).astype(float)
        b, V, Hinv = logit_cluster(d["chosen"], X, d["resp"])
        p, se = avg_pred(b, V, X, 1)
        check(f"A5 {c}: same as the refit on the truth file", abs(val(a5, c, "prob") - p) < 1e-6,
              f"{val(a5, c, 'prob'):.6f} vs {p:.6f}")
        check(f"A5 {c}: clustered SE as the sandwich typed here", abs(val(a5, c, "se") / se - 1) < 1e-3,
              f"{val(a5, c, 'se'):.6f} vs {se:.6f}")
        if c == "United States":
            _, se_naive = avg_pred(b, Hinv, X, 1)
            check("A5 United States: clustering matters in the made-up data (ratio above 1.1)", se / se_naive > 1.1,
                  f"clustered {se:.5f}, ordinary {se_naive:.5f}")

    # 3. Figure 2: by type, raw shares (0.015) and an exact refit
    X = np.column_stack([np.ones(len(nd))] + [(nd["ai"] == lv) for lv in ["Self", "LinkedIn", "University", "Company"]] +
                        [nd["role"] == "OA", nd["role"] == "SE", nd["contract"] == "PE"]).astype(float)
    b, V, _ = logit_cluster(nd["chosen"], X, nd["resp"])
    for j, lv in enumerate(["Self", "LinkedIn", "University", "Company"], start=1):
        share = nd.loc[nd["ai"] == lv, "chosen"].mean()
        check(f"Fig 2 {lv}: close to the raw share chosen (0.015)", abs(val(f2, lv, "prob") - share) < 0.015,
              f"{val(f2, lv, 'prob'):.4f} vs {share:.4f}")
        Xj = X.copy()
        Xj[:, 1:5] = 0
        p, _ = avg_pred(b, V, Xj, j)
        check(f"Fig 2 {lv}: same as the refit", abs(val(f2, lv, "prob") - p) < 1e-6, f"{val(f2, lv, 'prob'):.6f} vs {p:.6f}")

    # 4. Table 1: six models, AI coefficients against No AI skill, refit here
    k = 0
    for ptype in ["age", "education"]:
        for role in ["SE", "GD", "OA"]:
            k += 1
            d = tr[(tr["pair_type"] == ptype) & (tr["role"] == role)]
            X = np.column_stack([np.ones(len(d))] + [(d["ai"] == lv) for lv in ["Self", "LinkedIn", "University", "Company"]] +
                                [d["own_dis"] != "none", d["contract"] == "PE", d["counter_cert"] == 1]).astype(float)
            b, V, _ = logit_cluster(d["chosen"], X, d["resp"])
            m = t1[t1["model"] == k].set_index("term")
            terms = ["ai_Self", "ai_LinkedIn", "ai_University", "ai_Company"]
            if not all(t in m.index for t in terms):
                check(f"Table 1 model {k}: AI terms against No AI skill", False, f"terms {list(m.index)}")
                continue
            ours = m.loc[terms, "coef"].to_numpy()
            ses = m.loc[terms, "se"].to_numpy()
            check(f"Table 1 model {k} ({ptype}, {role}): coefficients as the refit", np.max(np.abs(ours - b[1:5])) < 1e-6,
                  f"max gap {np.max(np.abs(ours - b[1:5])):.2e}")
            check(f"Table 1 model {k}: clustered SE as the sandwich", np.max(np.abs(ses / np.sqrt(np.diag(V))[1:5] - 1)) < 1e-3,
                  f"max ratio gap {np.max(np.abs(ses / np.sqrt(np.diag(V))[1:5] - 1)):.2e}")
            od = m.loc["own_dis", "coef"] if "own_dis" in m.index else np.nan
            check(f"Table 1 model {k}: own disadvantage as the refit", abs(od - b[5]) < 1e-6, f"{od:.6f} vs {b[5]:.6f}")

    # 5. the switch for incomplete answers
    s = json.load(open(os.path.join(a.code, "settings.json")))
    s["incomplete"]["value"] = "complete_only"
    sf = os.path.join(tmp, "settings_complete.json")
    json.dump(s, open(sf, "w"))
    tmp2 = tempfile.mkdtemp()
    r2 = subprocess.run([sys.executable, os.path.join(a.code, "run_all.py"), os.path.join(a.fake, "inputs"), "--out", tmp2,
                         "--settings", sf], capture_output=True)
    full = (tr.groupby("resp").size() // 2 >= 15).sum()
    if r2.returncode == 0:
        l2 = pd.read_csv(os.path.join(tmp2, "long.csv"), keep_default_na=False)
        check("switch incomplete = complete_only keeps only respondents with 15 answers", l2["rid"].nunique() == full,
              f"{l2['rid'].nunique()} vs {full}")
    else:
        check("switch incomplete = complete_only keeps only respondents with 15 answers", False, "the run stopped with an error")

    # 5b. the prediction rule on a small typed design where the average over rows and the value at the means differ
    # widely (added by the second check: on the made-up files the two differ by less than 0.000002)
    sys.path.insert(0, a.code)
    import pipeline as code_pipeline
    s_code = code_pipeline.load_settings(os.path.join(a.code, "settings.json"))
    Xt = pd.DataFrame({"const": 1.0, "ai_any": [0.0, 1.0] * 4, "ctl": [0.0] * 4 + [1.0] * 4})

    class ToyResult:
        params = pd.Series([-1.0, 0.8, 3.0], index=Xt.columns)

        @staticmethod
        def cov_params():
            return pd.DataFrame(np.eye(3) * 0.01, index=Xt.columns, columns=Xt.columns)

    est_t, _ = code_pipeline.predict_level(ToyResult(), Xt, {"ai_any": 1.0}, s_code)
    want_t = float(np.mean(1 / (1 + np.exp(-(-1.0 + 0.8 + 3.0 * Xt["ctl"].to_numpy())))))
    check("prediction averaged over the rows with AI set to 1 (toy design)", abs(est_t - want_t) < 1e-9,
          f"{est_t:.6f} vs {want_t:.6f}")

    # 6. every switch has a place in the paper; no printed number in code/ or the generator
    raw = json.load(open(os.path.join(a.code, "settings.json")))
    check("every switch names its place in the paper", all(v.get("place") for v in raw.values()), f"{len(raw)} switches")
    found = []
    for f in [os.path.join(a.code, x) for x in os.listdir(a.code) if x.endswith((".py", ".json"))] + \
             [os.path.join(HERE, "make_fake.py")]:
        txt = open(f).read()
        found += [(os.path.basename(f), p) for p in PRINTED if re.search(r"(?<![\d.])" + re.escape(p) + r"(?!\d)", txt)]
    check("no printed number of the paper in code/ or the generator", not found, f"{found}")

    ok = all(c[1] for c in checks)
    lines = [f"{'PASS' if c[1] else 'FAIL'}\t{c[0]}\t{c[2]}" for c in checks]
    if not a.no_write:
        with open(os.path.join(os.path.dirname(a.code), "out", "checks.txt"), "w") as fh:
            fh.write("\n".join(lines) + f"\n{sum(c[1] for c in checks)} of {len(checks)} passed\n")
    if not a.quiet:
        print("\n".join(lines))
    print(f"{sum(c[1] for c in checks)} of {len(checks)} passed")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
