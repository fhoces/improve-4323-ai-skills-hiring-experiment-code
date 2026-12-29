"""One command: python3 code/run_all.py <inputs folder> [--out <folder>] [--settings <file>]

Reads the wide answer file of the recruiters (Annex G of the paper) from the inputs folder and writes Figures 2, 3, A5
and Table 1 of the paper as tables. The authors' file is private: this code was only ever run on made-up files.
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pipeline as P  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "out"))
    ap.add_argument("--settings", default=os.path.join(HERE, "settings.json"))
    a = ap.parse_args(argv)
    s = P.load_settings(a.settings)
    f = os.path.join(a.inputs, s["responses_file"])
    if not os.path.exists(f):
        raise SystemExit(f"Input missing: {s['responses_file']} in the inputs folder. The authors' answer file is not "
                         "public; see the report, section 7.")
    wide = pd.read_csv(f, dtype=str, keep_default_na=False)
    long = P.to_long(wide, s)
    os.makedirs(a.out, exist_ok=True)
    long.to_csv(os.path.join(a.out, "long.csv"), index=False)
    f2 = P.figure2(long, s)
    f3 = P.figure2(long, s, by_role=True)
    a5 = P.figureA5(long, s)
    t1 = P.table1(long, s)
    for name, df in (("figure2", f2), ("figure3", f3), ("figureA5", a5), ("table1", t1)):
        df.to_csv(os.path.join(a.out, f"{name}.csv"), index=False, float_format="%.6f")
    with open(a.settings) as fh:
        raw = json.load(fh)
    with open(os.path.join(a.out, "choices.tsv"), "w") as fh:
        fh.write("switch\tvalue\toptions\tplace in the paper\n")
        for k, v in raw.items():
            fh.write(f"{k}\t{json.dumps(v['value'])}\t{json.dumps(v['options'])}\t{v['place']}\n")
    n_tasks = len(long) // 2
    print(f"respondents {long['rid'].nunique()}, answered tasks {n_tasks}, candidate rows {len(long)}")
    us = a5[a5["country"] == "United States"].iloc[0]
    print(f"Figure A5, United States, any AI skill: {us['prob']:.4f} [{us['lo']:.4f}, {us['hi']:.4f}]")
    return long, f2, f3, a5, t1


if __name__ == "__main__":
    main()
