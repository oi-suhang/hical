# Part of the HiCal code release. Research-stage name: altreg_validate_20261106.py (see docs/MODULE_MAP.md).
"""Validate hical.comparators.altreg (general and balanced paths) against the ORIGINAL MethComp::AltReg run in R
(external_ref/methcomp_pkg/altreg_reference.R -> altreg_ref/*.csv). Writes outputs/altreg_check.csv."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import numpy as np
import pandas as pd

import hical.comparators.altreg as A

REF = f"{_hp.METHCOMP}/altreg_ref"
conv = pd.read_csv(f"{REF}/altreg_conv.csv"); vc = pd.read_csv(f"{REF}/altreg_vc.csv"); rows = []
for (name, linked), cr in conv.groupby(["data", "linked"], sort=False):
    d = pd.read_csv(f"{REF}/{name}_data.csv").dropna()
    for path in ("general", "balanced"):
        if path == "balanced":
            Mn = sorted(d.meth.astype(str).unique()); cnt = d.groupby(["item", "meth"]).size()
            nr = cnt.max()
            if not ((cnt == nr).all() and len(cnt) == d.item.nunique() * len(Mn)):
                continue
            items = sorted(d.item.astype(str).unique()); reps = sorted(d.repl.astype(str).unique())
            Y = np.full((len(items), len(Mn), len(reps)), np.nan)
            for r in d.itertuples():
                Y[items.index(str(r.item)), Mn.index(str(r.meth)), reps.index(str(r.repl))] = r.y
            if np.isnan(Y).any():
                continue
            res = A.altreg_bal(Y, linked=bool(linked)); key = lambda t, f: (Mn.index(t), Mn.index(f)); VC = res["VarComp"]; VC.index = Mn
        else:
            res = A.altreg(d, linked=bool(linked)); key = lambda t, f: (t, f); VC = res["VarComp"]
        for r in cr.itertuples():
            c = res["Conv"][key(str(r.to), str(r.from_))] if hasattr(r, "from_") else res["Conv"][key(str(r.to), str(getattr(r, "_4")))]
            for p, ref in (("alpha", r.alpha), ("beta", r.beta), ("sd_pred", getattr(r, "_7"))):
                rows.append(dict(data=name, linked=linked, path=path, quantity=f"{p} {r.to}<-{getattr(r, '_4')}", python=c[p], R=ref))
        for r in vc[(vc.data == name) & (vc.linked == linked)].itertuples():
            for p in ("IxR", "MxI", "res"):
                rows.append(dict(data=name, linked=linked, path=path, quantity=f"sd {p} {r.meth}", python=float(VC.loc[str(r.meth), p]), R=getattr(r, p)))
        print(name, linked, path, "iterations", res["iterations"], flush=True)
R = pd.DataFrame(rows); R["abs_diff"] = (R.python - R.R).abs(); R["rel_diff"] = R.abs_diff / R.R.abs().clip(lower=1e-9)
R.to_csv(f"{_hp.OUT}/altreg_check.csv", index=False)
print(R.groupby(["data", "linked", "path"]).agg(n=("abs_diff", "size"), max_abs=("abs_diff", "max"), max_rel=("rel_diff", "max")).round(5))
print(R.sort_values("rel_diff", ascending=False).head(8).round(5).to_string())
