# Part of the HiCal code release. Research-stage name: hical_q.py (see docs/MODULE_MAP.md).
"""FROZEN v4 (decision B): the main method uses QuadG(mode="ridge") - the quadratic block is a ridge regression on the
residual after the linear slope, alpha chosen by the inner LOSO below from ALPHA (no EB prior, c_q = 1); default no R/L sharing.
mode="eb" (CX20Q v2 design, v3) and sym=True are kept as ablations. The change from EB to ridge was made AFTER seeing outer results
(CX21Q), i.e. a post-hoc development decision.
HiCal-final-Q (design of CX20Q v2): HiCal-final + a sequential quadratic personal pose term.
Linear block = HiCal-final unchanged (population term, correlated BLUP offsets, EB-shrunk gated linear PCA slope).
Nonlinear block: phi = [z1^2, z1 z2, z2^2] orthogonalised per activity against [1, z] on training video frames (label-free), personal
coefficients on the residual AFTER the linear slope, own 3-D EB prior and own gate c_q.
Gate c_q by inner LOSO in which every LABEL-dependent personal component is re-estimated without the held-out subject s2:
linear slope prior, linear gate (R13b.gate on train - s2), linear-slope residuals of the other subjects and the quadratic prior.
The population residuals R are cross-fitted (as in HiCal-final); PCA and the orthogonalisation use video only.
c_q = 0 recovers HiCal-final exactly (same stacking weights)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys

import numpy as np

sys.path.insert(0, f"{_hp.REPO}")
import hical.core.slopes as R13  # noqa: E402
import hical.core.slope_gate as R13b  # noqa: E402
import hical.core.model as H  # noqa: E402

GRID = [0.0, 0.25, 0.5, 0.75, 1.0]; ALPHA = [1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]
PAIRS = [(H.ROT.index(f"{j}_r"), H.ROT.index(f"{j}_l")) for j in ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle", "subtalar_angle"]]


def ridge(rs, Ps, alpha):
    """pooled within-trial-centred ridge of residuals on features; alpha relative to the number of frames (standardised features)."""
    R = np.concatenate([r - r.mean(0) for r in rs]); P = np.concatenate([p - p.mean(0) for p in Ps]); sd = P.std(0) + 1e-9; Z = P / sd
    return np.linalg.solve(Z.T @ Z + alpha * len(Z) * np.eye(Z.shape[1]), Z.T @ R) / sd[:, None]


def symm(b):
    """bilateral constraint: the same nonlinear coefficient for the right and left DOF of each pair."""
    b = b.copy()
    for i, j in PAIRS:
        b[:, i] = b[:, j] = 0.5 * (b[:, i] + b[:, j])
    return b


def _phi(Z):
    return np.c_[Z[:, 0] ** 2, Z[:, 0] * Z[:, 1], Z[:, 1] ** 2]


class QuadG:
    def __init__(self, M, tr, acts, gate=True, mode="ridge", sym=False):
        """mode: 'eb' (frozen design: EB-shrunk + gate), 'ols' (no shrinkage, gate), 'ridge' (ridge, alpha by the same inner LOSO,
        no gate); gate=False -> c_q = 1; sym -> bilateral coefficient sharing (ablation)."""
        self.M, self.acts, self.mode, self.sym = M, acts, mode, sym; self.proj = {}; self.cache = {}
        for a in acts:
            Z = np.concatenate([M.z(d) for d in tr if d["a"] == a]); A = np.c_[np.ones(len(Z)), Z]
            self.proj[a] = np.linalg.lstsq(A, _phi(Z), rcond=None)[0]
        self.pa = self._qprior(tr, M.pa, M.gate)
        self.alpha = {a: 1.0 for a in acts}
        if mode == "ridge":
            self.alpha = self._gate(tr, ALPHA); self.gq = {a: 1.0 for a in acts}
        else:
            self.gq = self._gate(tr) if gate else {a: 1.0 for a in acts}

    def f(self, d):
        k = id(d)
        if k not in self.cache:
            Z = self.M.z(d); self.cache[k] = np.c_[Z, _phi(Z) - np.c_[np.ones(len(Z)), Z] @ self.proj[d["a"]]]
        return self.cache[k]

    def ph(self, d):
        return self.f(d)[:, 2:]

    def _bl(self, r, d, pa, gl):
        return gl[d["a"]] * R13.post_slope(*pa[d["a"]], [R13.slope(r, self.M.z(d))])

    def _qprior(self, rows, pa, gl):
        bs = {}
        for d in rows:
            r = self.M.R[d["t"], d["s"]]; rl = r - self.M.z(d) @ self._bl(r, d, pa, gl)
            bs.setdefault(d["a"], {}).setdefault(d["s"], []).append(R13.slope(rl, self.ph(d)))
        return {a: R13.slope_prior(v, 3) for a, v in bs.items()}

    def _bq(self, a, pa_q, rs, Ps, alpha=None):
        if self.mode == "ridge":
            b = ridge(rs, Ps, self.alpha[a] if alpha is None else alpha)
        elif self.mode == "ols":
            b = np.mean([R13.slope(r, p) for r, p in zip(rs, Ps)], 0)
        else:
            b = R13.post_slope(*pa_q[a], [R13.slope(r, p) for r, p in zip(rs, Ps)])
        return symm(b) if self.sym else b

    def _gate(self, tr, grid=GRID):
        M = self.M; sc = {a: np.zeros(len(grid)) for a in self.acts}; n = {a: 0 for a in self.acts}
        for s2 in sorted({d["s"] for d in tr}):
            rest = [d for d in tr if d["s"] != s2]; bs = {}
            for d in rest:
                bs.setdefault(d["a"], {}).setdefault(d["s"], []).append(R13.slope(M.R[d["t"], d["s"]], M.z(d)))
            pa_l = {a: R13.slope_prior(v, H.K) for a, v in bs.items()}
            g_l = R13b.gate(rest, M.R, M.z, self.acts, False, False); pa_q = self._qprior(rest, pa_l, g_l)
            own = [d for d in tr if d["s"] == s2]
            for a in self.acts:
                t = [d for d in own if d["a"] == a]
                if len(t) < 2 or a not in pa_q:
                    continue
                for c1 in t:
                    for c2 in t:
                        if c1 is c2:
                            continue
                        r1, r2 = M.R[c1["t"], s2], M.R[c2["t"], s2]; z1, z2 = M.z(c1), M.z(c2)
                        bl = self._bl(r1, c1, pa_l, g_l); P1, P2 = self.ph(c1), self.ph(c2)
                        for i, c in enumerate(grid):
                            if grid is GRID:
                                bq = self._bq(a, pa_q, [r1 - z1 @ bl], [P1]) if i == 0 else bq
                            else:
                                bq = self._bq(a, pa_q, [r1 - z1 @ bl], [P1], alpha=c); c = 1.0
                            ic = (r1 - z1 @ bl - P1 @ (c * bq)).mean(0)
                            sc[a][i] += np.sqrt(((r2 - ic - z2 @ bl - P2 @ (c * bq)) ** 2).mean(0)).mean()
                        n[a] += 1
        return {a: grid[int(np.argmin(v))] if n[a] else (0.0 if grid is GRID else grid[-1]) for a, v in sc.items()}

    def predict(self, C, tests):
        M = self.M; H.C8.setup(self.acts); AI = H.C5.AI
        A = {id(d): d[H.BE] - M.g[d["a"]](d[H.BE]) - M.mu[AI[d["a"]]] for d in list(C) + list(tests)}
        res = {id(d): A[id(d)] - d["Y"] for d in C}; bet = {}
        for a in self.acts:
            cal = [d for d in C if d["a"] == a]
            if cal:
                bl = M.gate[a] * R13.post_slope(*M.pa[a], [R13.slope(res[id(d)], M.z(d)) for d in cal])
                bq = self.gq[a] * self._bq(a, self.pa, [res[id(d)] - M.z(d) @ bl for d in cal], [self.ph(d) for d in cal]); bet[a] = np.r_[bl, bq]
        sl = lambda d: self.f(d) @ bet[d["a"]] if d["a"] in bet else 0.0
        ci = np.array([AI[d["a"]] for d in C], int)
        if C:
            rC = np.stack([np.mean(res[id(d)] - sl(d), 0) for d in C])
            Bh = np.stack([H.C5.blup(M.VC[j][0], M.VC[j][1], ci, rC[:, j])[0] for j in range(H.ND)], 1)
        else:
            Bh = np.zeros((len(self.acts), H.ND))
        return [A[id(d)] - Bh[AI[d["a"]]] - sl(d) for d in tests]


class RidgeQuad:
    """Comparator: PLAIN personal quadratic residual ridge (no hierarchy). Population term + per-activity personal intercept + ridge on
    [z, phi_perp] (same features as QuadG), alpha by inner LOSO on the training subjects (pairs of trials of one subject and activity,
    population residuals cross-fitted); no BLUP offsets, no EB slope, no gate; uncalibrated activity -> population term only."""
    def __init__(self, M, Q, tr, acts):
        self.M, self.Q, self.acts = M, Q, acts; sc = {a: np.zeros(len(ALPHA)) for a in acts}
        for s2 in sorted({d["s"] for d in tr}):
            own = [d for d in tr if d["s"] == s2]
            for a in acts:
                t = [d for d in own if d["a"] == a]
                for c1 in t:
                    for c2 in t:
                        if c1 is c2:
                            continue
                        r1, r2 = M.R[c1["t"], s2], M.R[c2["t"], s2]; F1, F2 = Q.f(c1), Q.f(c2)
                        for i, al in enumerate(ALPHA):
                            b = ridge([r1], [F1], al); ic = (r1 - F1 @ b).mean(0)
                            sc[a][i] += np.sqrt(((r2 - ic - F2 @ b) ** 2).mean(0)).mean()
        self.alpha = {a: ALPHA[int(np.argmin(v))] for a, v in sc.items()}

    def predict(self, C, tests):
        out = []
        for d in tests:
            x = d[H.BE] - self.M.g[d["a"]](d[H.BE]); cal = [c for c in C if c["a"] == d["a"]]
            if cal:
                rs = [c[H.BE] - self.M.g[c["a"]](c[H.BE]) - c["Y"] for c in cal]; Fs = [self.Q.f(c) for c in cal]
                b = ridge(rs, Fs, self.alpha[d["a"]]); ic = np.mean([(r - f @ b).mean(0) for r, f in zip(rs, Fs)], 0)
                x = x - ic - self.Q.f(d) @ b
            out.append(x)
        return out
