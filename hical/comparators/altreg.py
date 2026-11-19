# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Hang Su
# This module follows the methods of the R package MethComp by Bendix Carstensen (MethComp::AltReg (R/AltReg.R, R/VC.est.fixed.R); MethComp is licensed
# under GPL (>= 2)), and is therefore distributed under the GNU General Public License, version 2 or (at your option)
# any later version, unlike the rest of this repository (MIT). It is distributed WITHOUT ANY WARRANTY; see
# LICENSES/GPL-2.0.txt for the full licence text.
# Part of the HiCal code release. Research-stage name: altreg_py.py (see docs/MODULE_MAP.md).
"""Python port of MethComp::AltReg (Carstensen 2004, Biostatistics 5:399-413; MethComp 1.30.0 R/AltReg.R + R/VC.est.fixed.R).  Model:  y_mir = alpha_m + beta_m * (mu_i + a_ir + c_mi) + e_mir,
  a_ir ~ N(0, omega^2) item x replicate (only if replicates are linked, IxR), c_mi ~ N(0, tau^2) method x item (MxI),
  e_mir ~ N(0, sigma_m^2).  Fitted by alternating regressions exactly as AltReg:
  0. zeta = fitted values of lm(y ~ meth*item + item*repl)        (MxI & IxR; the other cases analogously)
  repeat until max relative change of the conversion parameters and sds < eps (sds below sd.lim ignored) or maxiter:
  1. per method m: lme(y ~ zeta, random = ~1 | item)  (REML)  -> alpha_m, beta_m, sigma_m
  2. working units w = (y - alpha_m) / beta_m;  VC.est(bias = FALSE): lme(w ~ item - 1, random = list(item = pdIdent(~meth-1),
     repl = ~1), weights = varIdent(~1 | meth))  (REML) -> Mu_i, BLUPs a_ir, c_mi, sds (omega, tau, sigma_m)
  3. zeta = Mu_i + a_ir + c_mi;  reported sds: IxR = omega*beta_m, MxI = tau*beta_m*Ni/(Ni-2), res = sigma_m*beta_m
  Conversion To k From m: alpha = a_k - a_m*b_k/b_m, beta = b_k/b_m;
  sd.pred = sqrt(MxI_k^2 + res_k^2 + beta^2 (MxI_m^2 + res_m^2))  (k != m).
The two lme fits are replaced by exact REML (per-item covariance blocks, profiled fixed effects, L-BFGS-B on log-sds).
Usage: altreg(df[meth, item, repl, y], linked=True) -> dict(Conv, VarComp, cf, iterations, BLUPs)."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _ri_reml(y, X, groups):
    """REML for y = X b + u_g + e, u_g ~ N(0, t2), e ~ N(0, s2) (lme(y ~ x, random = ~1 | g)). Returns b, t2, s2."""
    idx = [np.where(groups == g)[0] for g in np.unique(groups)]
    p = X.shape[1]

    def parts(th):
        t2, s2 = np.exp(2 * th)
        XtVX = np.zeros((p, p)); XtVy = np.zeros(p); ld = 0.0
        for ii in idx:
            n = len(ii); Xi, yi = X[ii], y[ii]
            # V^-1 = (I - t2/(s2 + n t2) J) / s2
            k = t2 / (s2 + n * t2); sx = Xi.sum(0); sy = yi.sum()
            XtVX += (Xi.T @ Xi - k * np.outer(sx, sx)) / s2; XtVy += (Xi.T @ yi - k * sx * sy) / s2
            ld += (n - 1) * np.log(s2) + np.log(s2 + n * t2)
        b = np.linalg.solve(XtVX, XtVy); q = 0.0
        for ii in idx:
            n = len(ii); r = y[ii] - X[ii] @ b; k = t2 / (s2 + n * t2)
            q += (r @ r - k * r.sum() ** 2) / s2
        return b, ld, np.linalg.slogdet(XtVX)[1], q

    def nll(th):
        _, ld, ldx, q = parts(th)
        return 0.5 * (ld + ldx + q)
    r0 = np.log(np.std(y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) + 1e-8)
    best = min((minimize(nll, np.array([r0 + d, r0]), method="L-BFGS-B") for d in (-1.0, 0.0)), key=lambda r: r.fun)
    best = minimize(nll, best.x, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=4000))
    b, *_ = parts(best.x); t2, s2 = np.exp(2 * np.clip(best.x, -12.0, 8.0))
    return b, t2, s2


def _ri_reml_bal(Y, x, th0=None):
    """Balanced fast path of _ri_reml: Y, x (Ni, n) -> REML of y = a + b x + u_i + e. Returns (a, b), t2, s2, theta.
    Uses sufficient statistics, so one likelihood evaluation costs O(1) in the number of items; th0 = warm start."""
    Ni, n = Y.shape
    LO = np.log(1e-3 * np.std(Y) + 1e-12)                  # sds bounded below at 0.1% of the data sd
    Syy, Sxx, Sxy, Sy, Sx = (Y * Y).sum(), (x * x).sum(), (x * Y).sum(), Y.sum(), x.sum()
    gy, gx = Y.sum(1), x.sum(1); Gyy, Gxx, Gxy = (gy * gy).sum(), (gx * gx).sum(), (gx * gy).sum(); N = Ni * n

    def parts(th):
        th = np.clip(th, LO, LO + 12.0)                   # keeps the likelihood finite when a component -> 0
        t2, s2 = np.exp(2 * th); k = t2 / (s2 + n * t2)
        XtVX = np.array([[N - k * Ni * n * n, Sx - k * n * Sx], [Sx - k * n * Sx, Sxx - k * Gxx]]) / s2
        XtVy = np.array([Sy - k * n * Sy, Sxy - k * Gxy]) / s2
        sg, lx = np.linalg.slogdet(XtVX)
        if sg <= 0 or not np.isfinite(lx) or np.linalg.cond(XtVX) > 1e13:   # degenerate corner (e.g. zeta constant within item and
            return np.zeros(2), 1e300, 0.0, 0.0                               # t2 >> s2): reject, the optimiser moves away
        b = np.linalg.solve(XtVX, XtVy); b0, b1 = b
        RR = Syy + b0 * b0 * N + b1 * b1 * Sxx - 2 * b0 * Sy - 2 * b1 * Sxy + 2 * b0 * b1 * Sx
        GG = Gyy + b0 * b0 * n * n * Ni + b1 * b1 * Gxx - 2 * b0 * n * Sy - 2 * b1 * Gxy + 2 * b0 * b1 * n * Sx
        q = (RR - k * GG) / s2
        ld = Ni * ((n - 1) * np.log(s2) + np.log(s2 + n * t2))
        return b, ld, np.linalg.slogdet(XtVX)[1], q
    nll = lambda th: 0.5 * sum(parts(th)[1:])
    if th0 is None:
        r0 = np.log(np.std(Y) / 3 + 1e-8)
        best = min((minimize(nll, np.array([r0 + d, r0]), method="L-BFGS-B") for d in (-1.0, 0.0, 1.0)), key=lambda r: r.fun)
    else:
        best = minimize(nll, th0, method="L-BFGS-B")
    best = minimize(nll, best.x, method="L-BFGS-B", options=dict(ftol=1e-15, gtol=1e-10, maxiter=2000))
    best = minimize(nll, best.x, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=400))   # short polish
    best.x = np.clip(best.x, LO, LO + 12.0); b, *_ = parts(best.x); t2, s2 = np.exp(2 * best.x)
    return b, t2, s2, best.x


def _vc_fixed_bal(W, mcol, rcol, Nm, Nr, IxR=True, MxI=True, th0=None):
    """Balanced fast path of _vc_fixed: W (Ni, n) with the same (method, replicate) layout in every item (columns mcol, rcol).
    The REML likelihood uses the sufficient statistic S = W'W (O(n^3) per evaluation); th0 = warm start."""
    Ni, n = W.shape; S = W.T @ W; LO = np.log(1e-3 * np.std(W) + 1e-12)    # sds bounded below at 0.1% of the data sd
    Zc = (mcol[:, None] == np.arange(Nm)[None, :]).astype(float); Zr = (rcol[:, None] == np.arange(Nr)[None, :]).astype(float)

    def V_of(th):
        th = np.clip(th, LO, LO + 12.0)                   # keeps V invertible when a component -> 0
        s2 = np.exp(2 * th[:Nm]); k = Nm; t2 = np.exp(2 * th[k]) if MxI else 0.0; k += 1 if MxI else 0
        o2 = np.exp(2 * th[k]) if IxR else 0.0
        return t2 * Zc @ Zc.T + o2 * Zr @ Zr.T + np.diag(s2[mcol]), t2, o2

    def nll(th):
        V, _, _ = V_of(th)
        try:
            Vi = np.linalg.inv(V)
        except np.linalg.LinAlgError:
            return 1e300
        one = np.ones(n); a = one @ Vi @ one; v = Vi @ one
        return 0.5 * (Ni * (np.linalg.slogdet(V)[1] + np.log(a)) + np.trace(Vi @ S) - v @ S @ v / a)
    if th0 is None:
        th0 = np.full(Nm + int(MxI) + int(IxR), np.log(np.std(W) / 3 + 1e-8))
    r = minimize(nll, th0, method="L-BFGS-B")
    r = minimize(nll, r.x, method="L-BFGS-B", options=dict(ftol=1e-15, gtol=1e-10, maxiter=2000))
    r = minimize(nll, r.x, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=800))           # short polish
    r.x = np.clip(r.x, LO, LO + 12.0); V, t2, o2 = V_of(r.x); Vi = np.linalg.pinv(V); one = np.ones(n)
    mu = (W @ Vi @ one) / (one @ Vi @ one); RES = (W - mu[:, None]) @ Vi
    C = (RES @ Zc) * t2 @ Zc.T if MxI else np.zeros_like(W)
    A = (RES @ Zr) * o2 @ Zr.T if IxR else np.zeros_like(W)
    k = Nm; tau = np.exp(r.x[k]) if MxI else 0.0; k += 1 if MxI else 0
    return mu, A, C, dict(IxR=np.exp(r.x[k]) if IxR else 0.0, MxI=tau, res=np.exp(r.x[:Nm]), theta=r.x)


def altreg_bal(Y, linked=True, MxI=True, eps=0.001, maxiter=50, sd_lim=0.01, trace=False, init="methcomp"):
    """AltReg for a balanced array Y (Ni items, Nm methods, Nr replicates); same algorithm as altreg(). Returns the same dict
    (Conv keyed by method index pairs (to, from)).
    init = 'methcomp': starting zeta = fitted lm(y ~ meth*item + item*repl), as in MethComp's AltReg.R;
    init = 'paper'   : starting mu_i = item means over all methods and replicates, as in Carstensen (2004), Sec. 3.1 step 1.
    (MethComp's start contains method-specific item means, so each method regresses exactly on its own start (alpha 0,
    beta 1) and a constant between-method offset is put into c_mi; the iteration can stop there at the eps criterion.)"""
    Ni, Nm, Nr = Y.shape; IxR = linked; GM = Y.mean()
    W = Y.reshape(Ni, Nm * Nr); mcol = np.repeat(np.arange(Nm), Nr); rcol = np.tile(np.arange(Nr), Nm)
    # initial zeta = fitted lm(y ~ meth*item + item*repl): within item, additive method + replicate effects
    if init == "paper":
        zeta = np.broadcast_to(Y.mean((1, 2), keepdims=True), Y.shape)
    elif MxI and IxR:
        zeta = Y.mean(2, keepdims=True) + Y.mean(1, keepdims=True) - Y.mean((1, 2), keepdims=True)
    elif MxI:
        zeta = np.broadcast_to(Y.mean(2, keepdims=True), Y.shape)
    elif IxR:
        zeta = np.broadcast_to(Y.mean(1, keepdims=True), Y.shape)
    else:
        zeta = np.broadcast_to(Y.mean((1, 2), keepdims=True), Y.shape)
    zeta = np.array(zeta, float); cf = np.zeros((Nm, 3)); cr_old = None; crit = 2 * eps; it = 0
    th_m = [None] * Nm; th_vc = None                       # warm starts (optimiser speed only; the REML optima are unchanged)
    while crit > eps and it < maxiter:
        it += 1
        for m in range(Nm):
            b, t2, s2, th_m[m] = _ri_reml_bal(Y[:, m, :], zeta[:, m, :], th_m[m]); cf[m] = [b[0], b[1], np.sqrt(s2)]
        Wk = ((Y - cf[:, 0][None, :, None]) / cf[:, 1][None, :, None]).reshape(Ni, Nm * Nr)
        mu, A, C, vc = _vc_fixed_bal(Wk, mcol, rcol, Nm, Nr, IxR=IxR, MxI=MxI, th0=th_vc); th_vc = vc["theta"]
        sd = np.zeros((Nm, 3))
        if IxR:
            sd[:, 0] = vc["IxR"] * cf[:, 1]
        if MxI:
            sd[:, 1] = vc["MxI"] * cf[:, 1] * Ni / (Ni - 2)
        sd[:, 2] = vc["res"] * cf[:, 1]
        zeta = (mu[:, None] + A + C).reshape(Ni, Nm, Nr)
        itc, slp = abconv(cf[:, 0], cf[:, 1], GM); cr = np.c_[itc, slp, sd]
        if cr_old is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                conv = np.abs((cr - cr_old) / cr)
            conv[:, 2 * Nm:] = conv[:, 2 * Nm:] * (cr_old[:, 2 * Nm:] > sd_lim); crit = np.nanmax(conv)
        cr_old = cr.copy()
        if trace:
            print("iteration", it, "criterion", crit, np.round(np.c_[cf, cr], 4))
    itc0, slp0 = abconv(cr[:, 0], cr[:, Nm], 0.0); Conv = {}
    for i in range(Nm):
        for j in range(Nm):
            ti = ([sd[i, 1]] if i != j else []) + [sd[i, 2]]; tj = ([sd[j, 1]] if i != j else []) + [sd[j, 2]]
            Conv[(i, j)] = dict(alpha=itc0[i, j], beta=slp0[i, j], sd_pred=np.sqrt(sum(t ** 2 for t in ti) + sum((slp0[i, j] * t) ** 2 for t in tj)))
    return dict(Conv=Conv, VarComp=pd.DataFrame(sd, columns=["IxR", "MxI", "res"]), cf=pd.DataFrame(cf, columns=["alpha", "beta", "sigma"]),
                iterations=it, crit=crit)


def _vc_fixed(w, meth, item, repl, Mn, IxR=True, MxI=True):
    """VC.est.fixed with bias=FALSE, two methods or varMxI=FALSE: w ~ item - 1, random item: meth (pdIdent, tau^2),
    item:repl (omega^2, if IxR), residual var per method (varIdent). Exact REML. Returns Mu (per item), BLUPs, sds."""
    items = list(pd.unique(item)); Nm = len(Mn)
    blocks = []
    for it in items:
        ii = np.where(item == it)[0]; mm = np.array([Mn.index(m) for m in meth[ii]]); rr = repl[ii]
        Zc = (mm[:, None] == np.arange(Nm)[None, :]).astype(float)
        ur = list(pd.unique(rr)); Zr = (np.array([ur.index(r) for r in rr])[:, None] == np.arange(len(ur))[None, :]).astype(float)
        blocks.append((ii, w[ii], mm, Zc, Zr))

    def V_of(th, b):
        k = 0; s2 = np.exp(2 * th[k:k + Nm]); k += Nm
        t2 = np.exp(2 * th[k]) if MxI else 0.0; k += 1 if MxI else 0
        o2 = np.exp(2 * th[k]) if IxR else 0.0
        _, _, mm, Zc, Zr = b
        return t2 * Zc @ Zc.T + o2 * Zr @ Zr.T + np.diag(s2[mm]), t2, o2

    def nll(th):
        tot = 0.0
        for b in blocks:
            V, _, _ = V_of(th, b); y = b[1]; Vi = np.linalg.inv(V); one = np.ones(len(y))
            a = one @ Vi @ one; mu = (one @ Vi @ y) / a; r = y - mu
            tot += np.linalg.slogdet(V)[1] + np.log(a) + r @ Vi @ r
        return 0.5 * tot
    sd0 = np.log(np.std(w) / 3 + 1e-8)
    th0 = np.full(Nm + int(MxI) + int(IxR), sd0)
    r = minimize(nll, th0, method="L-BFGS-B")
    r = minimize(nll, r.x, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000))
    th = r.x; s2 = np.exp(2 * th[:Nm])
    Mu = {}; a_ir = np.zeros(len(w)); c_mi = np.zeros(len(w))
    for it, b in zip(items, blocks):
        V, t2, o2 = V_of(th, b); ii, y, mm, Zc, Zr = b; Vi = np.linalg.inv(V); one = np.ones(len(y))
        mu = (one @ Vi @ y) / (one @ Vi @ one); res = Vi @ (y - mu); Mu[it] = mu
        if MxI:
            c_mi[ii] = (Zc @ (t2 * Zc.T @ res))
        if IxR:
            a_ir[ii] = (Zr @ (o2 * Zr.T @ res))
    k = Nm; tau = np.sqrt(np.exp(2 * th[k])) if MxI else 0.0; k += 1 if MxI else 0
    omega = np.sqrt(np.exp(2 * th[k])) if IxR else 0.0
    return Mu, a_ir, c_mi, dict(IxR=omega, MxI=tau, res=np.sqrt(s2))


def abconv(a, b, int_loc):
    Nm = len(a); loc = np.broadcast_to(np.asarray(int_loc, float), (Nm,))
    slp = np.array([[b[j] / b[i] for i in range(Nm)] for j in range(Nm)])
    itc = np.array([[a[j] - a[i] * b[j] / b[i] + slp[j, i] * loc[i] for i in range(Nm)] for j in range(Nm)])
    return itc, slp


def altreg(data, linked=True, MxI=True, eps=0.001, maxiter=50, sd_lim=0.01, trace=False):
    d = data[["meth", "item", "repl", "y"]].dropna()
    meth = d.meth.astype(str).values; item = d.item.astype(str).values; repl = d.repl.astype(str).values; y = d.y.values.astype(float)
    Mn = sorted(pd.unique(meth)); Nm = len(Mn); Ni = len(pd.unique(item)); IxR = linked
    GM = y.mean()
    # initial zeta: fitted values of lm(y ~ meth*item + item*repl) = cell structure meth:item + item:repl (additive within item)
    df = pd.DataFrame(dict(m=meth, i=item, r=repl, y=y))
    if MxI and IxR:
        X = pd.get_dummies(df.m + "|" + df.i).join(pd.get_dummies(df.i + "|" + df.r), rsuffix="_r").values.astype(float)
    elif MxI:
        X = pd.get_dummies(df.m + "|" + df.i).values.astype(float)
    elif IxR:
        X = pd.get_dummies(df.i + "|" + df.r).values.astype(float)
    else:
        X = pd.get_dummies(df.i).values.astype(float)
    zeta = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    cf = np.zeros((Nm, 3)); cr_old = None; crit = 2 * eps; it = 0
    while crit > eps and it < maxiter:
        it += 1
        for m in range(Nm):
            sub = meth == Mn[m]
            b, t2, s2 = _ri_reml(y[sub], np.c_[np.ones(sub.sum()), zeta[sub]], item[sub])
            cf[m] = [b[0], b[1], np.sqrt(s2)]
        mi = np.array([Mn.index(m) for m in meth])
        wk = (y - cf[mi, 0]) / cf[mi, 1]
        Mu, a_ir, c_mi, vc = _vc_fixed(wk, meth, item, repl, Mn, IxR=IxR, MxI=MxI)
        sd = np.zeros((Nm, 3))
        if IxR:
            sd[:, 0] = vc["IxR"] * cf[:, 1]
        if MxI:
            sd[:, 1] = vc["MxI"] * cf[:, 1] * Ni / (Ni - 2)
        sd[:, 2] = vc["res"] * cf[:, 1]
        zeta = np.array([Mu[i] for i in item]) + a_ir + c_mi
        itc, slp = abconv(cf[:, 0], cf[:, 1], GM)
        cr = np.c_[itc, slp, sd]
        if cr_old is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                conv = np.abs((cr - cr_old) / cr)
            conv[:, 2 * Nm:] = conv[:, 2 * Nm:] * (cr_old[:, 2 * Nm:] > sd_lim)
            crit = np.nanmax(conv)
        cr_old = cr.copy()
        if trace:
            print("iteration", it, "criterion", crit, np.round(np.c_[cf, cr], 3))
    itc0, slp0 = abconv(cr[:, 0], cr[:, Nm], 0.0)
    Conv = {}
    for i in range(Nm):
        for j in range(Nm):
            terms = ([sd[i, 1]] if i != j else []) + [sd[i, 2]]
            termj = ([sd[j, 1]] if i != j else []) + [sd[j, 2]]
            sdp = np.sqrt(sum(t ** 2 for t in terms) + sum((slp0[i, j] * t) ** 2 for t in termj))
            Conv[(Mn[i], Mn[j])] = dict(alpha=itc0[i, j], beta=slp0[i, j], sd_pred=sdp)
    VarComp = pd.DataFrame(sd, index=Mn, columns=["IxR", "MxI", "res"])
    return dict(Conv=Conv, VarComp=VarComp, cf=pd.DataFrame(cf, index=Mn, columns=["alpha", "beta", "sigma"]), iterations=it,
                crit=crit, Mn=Mn, Mu=Mu, a_ir=a_ir, c_mi=c_mi)
