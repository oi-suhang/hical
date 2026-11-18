# Part of the HiCal code release. Research-stage name: cx20_ablation_20261020.py (see docs/MODULE_MAP.md).
"""Ablation ladder of the final method (same LOSO, schemes and draws as cx14), both datasets.
  raw -> A (population term) -> +personal constant, unshrunk -> +independent shrinkage (diag REML) -> +cross-activity correlated
  shrinkage (cs; = HiCal) -> +personal pose slope, no gate -> +data gate (= HiCal-final)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.population as C1  # noqa: E402
import hical.core.model as H  # noqa: E402

OUT = Path(f"{_hp.OUT}/cx20")
LADDER = ["raw", "A", "A+unshrunk", "hical-diag", "hical", "slope-nogate", "hical-final"]


def run(name, T, acts):
    subs = sorted({d["s"] for d in T}); rows = []; rng = np.random.default_rng(20261020)
    for s in subs:
        tr = [d for d in T if d["s"] != s]; own = [d for d in T if d["s"] == s]
        M = H.Final(tr, acts); Mng = H.Final(tr, acts, gate=False)
        H.C8.setup(acts); tsubs = sorted({d["s"] for d in tr})
        VCd = [H.C5.reml([(np.array([H.C5.AI[d["a"]] for d in tr if d["s"] == s2]), np.array([M.R[d["t"], s2][:, j].mean() for d in tr if d["s"] == s2])) for s2 in tsubs], "diag") for j in range(H.ND)]
        for sc, Cs in {k: v for k, v in H.schemes(own, acts, rng).items() if k != "none"}.items():
            acc = {}
            for C in Cs:
                tests = [d for d in own if all(d is not c for c in C)]; P = M.predict(C, tests); Png = Mng.predict(C, tests)
                H.C8.setup(acts); AI = H.C5.AI
                ci = np.array([AI[d["a"]] for d in C], int)
                rC = np.stack([np.mean(d[H.BE] - M.g[d["a"]](d[H.BE]) - M.mu[AI[d["a"]]] - d["Y"], 0) for d in C])
                Bd = np.stack([H.C5.blup(VCd[j][0], VCd[j][1], ci, rC[:, j])[0] for j in range(H.ND)], 1)
                out = {k: P[k] for k in ["raw", "A", "A+unshrunk", "hical", "hical-final"]}
                out["hical-diag"] = [a - Bd[AI[d["a"]]] for a, d in zip(P["A"], tests)]
                out["slope-nogate"] = Png["hical-final"]
                for m, xs in out.items():
                    for d, x in zip(tests, xs):
                        acc.setdefault((m, d["a"]), []).append(H.rmse(x, d["Y"]))
            for (m, a), v in acc.items():
                rows.append(dict(dataset=name, sub=s, scheme=sc, method=m, act=a, rmse=float(np.mean(v))))
        print(name, s, "done", flush=True)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.concat([run("OpenCap", H.load_opencap(), H.OC_ACTS), run("SUMediPose", H.load_sumedi(), H.SU_ACTS)]); D.to_csv(OUT / "cx20_cells.csv", index=False)
    S = D.groupby(["dataset", "scheme", "method", "sub"]).rmse.mean().unstack("method")[LADDER]; pd.set_option("display.width", 220)
    print("\n=== ablation ladder (deg)\n", S.groupby(["dataset", "scheme"]).mean().round(3).to_string())
    print("\nstep gains (previous - current; positive = step helps), paired:")
    for (ds, sc), g in S.groupby(["dataset", "scheme"]):
        msg = []
        for a, b in zip(LADDER[:-1], LADDER[1:]):
            d = (g[a] - g[b]).values[:, None]; lo, hi = C1.boot(d); msg.append(f"{b} {d.mean():+.3f} [{lo[0]:+.2f},{hi[0]:+.2f}] {int((d > 0).sum())}/{len(d)}")
        print(f"  {ds:10s} {sc:10s}: " + " | ".join(msg))


if __name__ == "__main__":
    main()
