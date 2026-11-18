"""Share of degrees of freedom whose error falls in the reference ranges suggested by McGinley et al. (Gait Posture 29:360-369,
2009): <= 2 deg, 2-5 deg and > 5 deg, for the raw pipeline and HiCal with one calibration trial per activity (Discussion).
Input: the per-DOF results of hical.analyses.per_dof_and_learning_curve (perdof mode) under <OUT>/exp_20261107/perdof/<cfg>/.
Counts are given (a) for the participant-mean error of each degree of freedom and (b) for every participant x degree of freedom.
Usage: python -m hical.analyses.reference_ranges"""
import glob
import os

import numpy as np
import pandas as pd

import hical.paths as _hp

R = f"{_hp.OUT}/exp_20261107/perdof/"
META = ["config", "sub", "tag", "scheme", "method", "act"]


def band(v):
    v = np.asarray(v)
    return np.array([(v <= 2).sum(), ((v > 2) & (v <= 5)).sum(), (v > 5).sum()])


def main():
    for cfg in sorted(os.listdir(R)):
        fs = glob.glob(R + cfg + "/*.csv")
        if not fs:
            continue
        df = pd.concat([pd.read_csv(f) for f in fs]); df = df[df.scheme == "one-each"]
        dofs = [c for c in df.columns if c not in META and df[c].dtype != object and not c.startswith("t_")][:18]
        cell = df.groupby(["method", "sub"])[dofs].mean()                  # mean over activities within a participant
        print(f"\n== {cfg}: {df['sub'].nunique()} participants, {len(dofs)} degrees of freedom")
        for m, label in (("raw", "raw pipeline"), ("final", "HiCal")):
            c = cell.loc[m]; pm = c.mean(0)                               # participant mean per degree of freedom
            b1 = band(pm.values); b2 = band(c.values.ravel())
            print(f"  {label:12s} mean of 18 DOF {pm.mean():.2f} deg | DOF means <=2: {b1[0]}, 2-5: {b1[1]}, >5: {b1[2]} | "
                  f"participant x DOF (n = {c.size}): <=2 {100 * b2[0] / c.size:.1f}%, 2-5 {100 * b2[1] / c.size:.1f}%, >5 {100 * b2[2] / c.size:.1f}%")
            print("     DOFs above 5 deg:", [d for d in dofs if pm[d] > 5])


if __name__ == "__main__":
    main()
