"""Plant each error of log/frozen.txt in a copy of code/ and check that test/test_all.py fails on it.

python3 test/plant_errors.py      (exit 0 when every planted error is caught; writes out/planted.txt)
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

PLANTS = [
    ("P1 one row per task (only the treated candidate kept)",
     'long = pd.concat(rows, ignore_index=True)',
     'long = pd.concat(rows, ignore_index=True); long = long[long["cand"] == "B"]'),
    ("P2 each candidate row counted twice",
     'long = pd.concat(rows, ignore_index=True)', 'long = pd.concat(rows + rows, ignore_index=True)'),
    ("P3 wrong reference category (Self instead of None, in the settings)",
     '"reference_ai": {"value": "None"', '"reference_ai": {"value": "Self"', "settings.json"),
    ("P4 probability averaged over the wrong rows (fitted values, AI as observed)",
     "M = Xk.to_numpy()", 'M = X.to_numpy() if s["prediction"] == "average" else Xk.to_numpy()'),
    ("P5 Figure A5 from all pairs",
     'd = long if s["figA5_sample"] == "all_pairs" else long[long["pair_type"] == "none"]', "d = long"),
    ("P6 clustering missing", 'if s["cluster_se"]:', "if False:"),
    ("P7 own age disadvantage read from the wrong candidate",
     '[(att[c]["age"] == "Old") & (att[other]["age"] == "Young"),',
     '[(att[other]["age"] == "Old") & (att[c]["age"] == "Young"),'),
    ("P8 answers without consent kept", 'if s["require_consent"]:', "if False:"),
    ("P9 treated candidate taken as always Candidate B (wrong merge of the treatment column)",
     'treated = sub[f"{col}_Treated_Candidate"].astype(str).str.strip().str[-1]',
     'treated = pd.Series("B", index=sub.index)'),
    ("P10 respondents of other countries counted as the United States (wrong country mapping)",
     'return "Other"', 'return "United States"'),
]


def main():
    lines = []
    all_caught = True
    for name, old, new, *target in PLANTS:
        tmp = tempfile.mkdtemp()
        code = os.path.join(tmp, "code")
        shutil.copytree(os.path.join(ROOT, "code"), code)
        os.makedirs(os.path.join(tmp, "out"))
        f = os.path.join(code, target[0] if target else "pipeline.py")
        txt = open(f).read()
        if txt.count(old) != 1:
            lines.append(f"NOT PLANTED\t{name}\t(text found {txt.count(old)} times)")
            all_caught = False
            continue
        open(f, "w").write(txt.replace(old, new))
        r = subprocess.run([sys.executable, os.path.join(HERE, "test_all.py"), "--code", code, "--quiet", "--no-write"],
                           capture_output=True, text=True)
        caught = r.returncode != 0
        all_caught &= caught
        tail = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
        if "RUN FAILED" in r.stdout:
            tail = "the run stopped with an error"
        lines.append(f"{'CAUGHT' if caught else 'MISSED'}\t{name}\t{tail}")
        shutil.rmtree(tmp)
    with open(os.path.join(ROOT, "out", "planted.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if all_caught else 1)


if __name__ == "__main__":
    main()
