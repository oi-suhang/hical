# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Hang Su
# This module follows the methods of the R package MethComp by Bendix Carstensen (MethComp::BA.est and MethComp::DA.reg; MethComp is licensed
# under GPL (>= 2)), and is therefore distributed under the GNU General Public License, version 2 or (at your option)
# any later version, unlike the rest of this repository (MIT). It is distributed WITHOUT ANY WARRANTY; see
# LICENSES/GPL-2.0.txt for the full licence text.
# Part of the HiCal code release. Research-stage name: methcomp_py.py (see docs/MODULE_MAP.md).
"""Python re-implementation of MethComp (Carstensen) BA.est and DA.reg, for a faithful Carstensen-type comparator.
BA.est model (Carstensen, Simpson & Gurrin 2008; MethComp::BA.est):
    y_mir = alpha_m + mu_i + a_ir + c_mi + e_mir
    mu_i fixed item effects, a_ir ~ N(0, omega^2) item x replicate (only if replicates are linked across methods),
    c_mi ~ N(0, tau_m^2) method x item (common tau when only 2 methods), e_mir ~ N(0, sigma_m^2).  Fitted by REML.
    sd.pred(m -> k) = sqrt(tau_m^2 + tau_k^2 + sigma_m^2 + sigma_k^2) (+2 omega^2 between different replicates; MethComp IxR.pr=FALSE default)
DA.reg (MethComp::DA.reg): OLS of D = y1 - y2 on A = (y1 + y2)/2 -> conversion y1 = a/(1-b/2) + (1+b/2)/(1-b/2) y2.
Numerical check against the outputs printed in introMethComp.pdf (sbp, cardiac): see __main__."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def ba_est(df, linked=True):
    df = df.copy(); df["meth"] = df.meth.astype(str); df["item"] = df.item.astype(str); df["repl"] = df.repl.astype(str)
    meths = sorted(df.meth.unique()); M = len(meths); items = sorted(df.item.unique()); mi = {m: k for k, m in enumerate(meths)}
    nt = M if M > 2 else 1                                                       # number of tau parameters
    blocks = []
    for it in items:
        g = df[df.item == it]; y = g.y.values; mm = g.meth.map(mi).values; rr = g.repl.values
        Xm = np.zeros((len(g), M)); Xm[np.arange(len(g)), mm] = 1
        Zr = (rr[:, None] == np.unique(rr)[None, :]).astype(float); Zc = Xm
        blocks.append((y, Xm, Zr, Zc, mm))
    nI = len(items); p = (M - 1) + nI                                          # alpha contrasts (method 1 reference) + item effects

    def unpack(th):
        k = 0; om2 = np.exp(2 * th[k]) if linked else 0.0; k += 1 if linked else 0
        tau2 = np.exp(2 * th[k:k + nt]); k += nt; sig2 = np.exp(2 * th[k:k + M])
        return om2, (np.repeat(tau2, M) if nt == 1 else tau2), sig2

    def nll(th):
        om2, tau2, sig2 = unpack(th); XtVX = np.zeros((p, p)); XtVy = np.zeros(p); ld = 0.0; yVy = 0.0
        for ii, (y, Xm, Zr, Zc, mm) in enumerate(blocks):
            V = om2 * Zr @ Zr.T + (Zc * tau2) @ Zc.T + np.diag(sig2[mm])
            c, l = np.linalg.slogdet(V)
            if c <= 0:
                return 1e12
            Vi = np.linalg.inv(V); ld += l
            X = np.zeros((len(y), p)); X[:, :M - 1] = Xm[:, 1:]; X[:, M - 1 + ii] = 1
            XtVX += X.T @ Vi @ X; XtVy += X.T @ Vi @ y; yVy += y @ Vi @ y
        c, la = np.linalg.slogdet(XtVX); b = np.linalg.solve(XtVX, XtVy)
        return 0.5 * (ld + la + yVy - XtVy @ b)

    sd0 = df.y.std() / 4; best = None
    for f_om, f_tau in [(1, 1), (1, 0.01), (0.3, 0.3), (2, 0.1)]:          # multi-start: tau may sit on the boundary (flat REML surface)
        th0 = np.log(np.r_[[sd0 * f_om] * (1 if linked else 0), [sd0 * f_tau] * nt, [sd0] * M])
        r = minimize(nll, th0, method="L-BFGS-B", options=dict(ftol=1e-12, gtol=1e-8, maxiter=2000))
        r = minimize(nll, r.x, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=20000))
        if best is None or r.fun < best.fun:
            best = r
    om2, tau2, sig2 = unpack(best.x)
    # fixed effects at the optimum
    XtVX = np.zeros((p, p)); XtVy = np.zeros(p)
    for ii, (y, Xm, Zr, Zc, mm) in enumerate(blocks):
        V = om2 * Zr @ Zr.T + (Zc * tau2) @ Zc.T + np.diag(sig2[mm]); Vi = np.linalg.inv(V)
        X = np.zeros((len(y), p)); X[:, :M - 1] = Xm[:, 1:]; X[:, M - 1 + ii] = 1; XtVX += X.T @ Vi @ X; XtVy += X.T @ Vi @ y
    b = np.linalg.solve(XtVX, XtVy); alpha = np.r_[0.0, b[:M - 1]]
    conv = []
    for to in meths:
        for fr in meths:
            i, j = mi[to], mi[fr]
            sdp = np.sqrt(2 * sig2[i]) if i == j else np.sqrt(tau2[i] + tau2[j] + sig2[i] + sig2[j])
            a = alpha[i] - alpha[j]; conv.append(dict(To=to, From=fr, alpha=a, beta=1.0, sd_pred=sdp, LoA_lo=a - 2 * sdp, LoA_up=a + 2 * sdp))
    vc = pd.DataFrame(dict(IxR=np.sqrt(om2) * np.ones(M), MxI=np.sqrt(tau2), res=np.sqrt(sig2)), index=meths)
    return pd.DataFrame(conv), vc


def da_reg(df, m1, m2):
    """MethComp DA.reg on replicate-paired data: D = y_m1 - y_m2 regressed on A; returns conversion y_m1 = alpha + beta y_m2."""
    w = df.pivot_table(index=["item", "repl"], columns="meth", values="y").dropna(); D = w[m1] - w[m2]; A = (w[m1] + w[m2]) / 2
    b, a = np.polyfit(A, D, 1)
    return dict(int_D=a, slope_D=b, alpha=a / (1 - b / 2), beta=(1 + b / 2) / (1 - b / 2))


if __name__ == "__main__":
    P = f"{_hp.METHCOMP}/"
    sbp = pd.read_csv(P + "sbp.csv"); card = pd.read_csv(P + "cardiac.csv")
    chk = []
    def rec(name, got, ref):
        chk.append(dict(check=name, python=round(float(got), 4), methcomp_doc=ref, abs_diff=round(abs(float(got) - ref), 4)))
    c2, v2 = ba_est(sbp[sbp.meth.isin(["J", "R"])], linked=True)
    rec("sbp J,R linked: omega (IxR)", v2.loc["J", "IxR"], 5.933); rec("sbp J,R: tau (MxI)", v2.loc["J", "MxI"], 0.248)
    rec("sbp J,R: sigma_J", v2.loc["J", "res"], 1.486); rec("sbp J,R: sigma_R", v2.loc["R", "res"], 1.667)
    rec("sbp alpha(To J, From R)", c2[(c2.To == "J") & (c2.From == "R")].alpha.iloc[0], 0.086)
    rec("sbp sd.pred(J<-R)", c2[(c2.To == "J") & (c2.From == "R")].sd_pred.iloc[0], 2.261)
    c3, v3 = ba_est(sbp, linked=True)
    for m, (t, s) in {"J": (0.338, 1.630), "R": (0.001, 1.547), "S": (18.077, 9.143)}.items():
        rec(f"sbp 3 meth: tau_{m}", v3.loc[m, "MxI"], t); rec(f"sbp 3 meth: sigma_{m}", v3.loc[m, "res"], s)
    rec("sbp 3 meth: omega", v3.loc["J", "IxR"], 5.887); rec("sbp 3 meth alpha(To J, From S)", c3[(c3.To == "J") & (c3.From == "S")].alpha.iloc[0], -15.620)
    rec("sbp 3 meth sd.pred(S<-S)", c3[(c3.To == "S") & (c3.From == "S")].sd_pred.iloc[0], 12.930)
    cl, vl = ba_est(card, linked=True)
    rec("cardiac linked: omega", vl.loc["IC", "IxR"], 0.193); rec("cardiac linked: tau", vl.loc["IC", "MxI"], 0.661)
    rec("cardiac linked: sigma_IC", vl.loc["IC", "res"], 0.317); rec("cardiac linked: sigma_RV", vl.loc["RV", "res"], 0.265)
    rec("cardiac alpha(To IC, From RV)", cl[(cl.To == "IC") & (cl.From == "RV")].alpha.iloc[0], -0.705)
    ce, ve = ba_est(card, linked=False)
    rec("cardiac exch: tau", ve.loc["IC", "MxI"], 0.654); rec("cardiac exch: sigma_IC", ve.loc["IC", "res"], 0.371); rec("cardiac exch: sigma_RV", ve.loc["RV", "res"], 0.328)
    dr = da_reg(card, "RV", "IC")
    rec("cardiac DA.reg: D intercept", dr["int_D"], 0.422); rec("cardiac DA.reg: D slope", dr["slope_D"], 0.036)
    rec("cardiac DA.reg: RV = a + b IC, a", dr["alpha"], 0.430); rec("cardiac DA.reg: b", dr["beta"], 1.036)
    R = pd.DataFrame(chk); pd.set_option("display.width", 200); print(R.to_string(index=False))
    print("\nmax abs diff:", R.abs_diff.max(), "| all within 0.002 (3-decimal printing):", bool((R.abs_diff <= 0.002).all()))
    R.to_csv(f"{_hp.OUT}/methcomp_check.csv", index=False)
