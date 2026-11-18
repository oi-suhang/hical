# Part of the HiCal code release. Research-stage name: hical_final.py (see docs/MODULE_MAP.md).
"""Final HiCal (HiCal-RS + data gate, K=2) and the comparison methods, as one reusable module.
Model: e = g_a(x) + mu_a + b_{s,a} + z_a(x) beta_{s,a} + noise
  g_a      : population term A (nested per-DOF selection, cx1.Model) per activity
  b        : personal offset, cs REML + BLUP across activities (cx5)
  beta     : personal pose slope on K=2 per-activity PCA features, EB shrink Omega(Omega+W/n)^-1, times a gate c_a chosen by
             inner LOSO on training subjects (cx13b)
Comparators: raw | Carstensen (pooled linear + shared intercept from calibration) | A (population only) | A+unshrunk personal
constant | HiCal (offset only) | static offset (video static - mocap static, needs mocap static) | oracle per-trial alignment
(Schreuder et al. 2026 style; uses the test trial's own truth, reference only).
Data loaders: OpenCap (v0.3 enhancer, 2 cams) and SUMediPose (2cam; walk A1 from video-only 1-s restarted IK, front-facing
frames by the mocap mask for evaluation)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import itertools
import sys
from pathlib import Path

import numpy as np

for p in [f"{_hp.REPO}", f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.core.population as C1  # noqa: E402
import hical.core.offsets as C5  # noqa: E402
import hical.core.design as C8  # noqa: E402
import hical.core.slopes as R13  # noqa: E402
import hical.core.slope_gate as R13b  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402

BE = "v0.3"; K = 2; ROT, ND = C1.ROT, C1.ND
OC_ACTS = ["walk", "squat", "sts", "dj"]; SU_ACTS = ["walk", "squat", "sqj"]
S4 = Path(f"{_hp.OUT}/" + ("s4_synth" if __import__("os").environ.get("HICAL_SRC") == "synth" else "s4"))   # env HICAL_SRC=synth: SynthPose marker source (hical.positions.synthpose)


def load_opencap(be=BE):
    T = C1.load()
    out = [dict(d, a={"walking": "walk", "squat": "squat", "STS": "sts", "DJ": "dj"}[d["a"]]) for d in T]
    if be != BE:
        for d in out:
            d[BE] = d[be]
    return out


def load_sumedi(cs="2cam", walk_ik="restart1"):
    """as cx5.load, but walk (A1) video angles come from the video-only 1-s restarted IK (outputs/s4) when walk_ik='restart1'."""
    T = []
    for s in C5.SUBS:
        for a_ in ("A1", "A3", "A8"):
            for d_ in C5.REPS:
                tr = a_ + d_; fm = C5.IK / f"S{s}/{tr}_mocap.mot"
                if a_ == "A1" and walk_ik == "restart1":
                    pat = f"{tr}_W1_*.mot" if cs == "2cam" else f"{tr}_{cs}_W1_*.mot"
                    ps = sorted(p for p in (S4 / f"S{s}").glob(pat) if "marker" not in p.name)
                    if not (fm.exists() and ps):
                        continue
                    vt = np.concatenate([read_mot(p)["time"] for p in ps]); vx = np.concatenate([np.stack([read_mot(p)[c] for c in ROT], 1) for p in ps])
                    o = np.argsort(vt); v = {"time": vt[o], **{c: vx[o, j] for j, c in enumerate(ROT)}}
                else:
                    fv = C5.IK / f"S{s}/{tr}_video_{cs}.mot"
                    if not (fm.exists() and fv.exists()):
                        continue
                    v = read_mot(fv)
                m = read_mot(fm); t = m["time"]; lo, hi = max(t[0], v["time"][0]), min(t[-1], v["time"][-1])
                k = (t >= lo) & (t <= hi) & (t < C5.mocap_end(s, tr))       # drop frames after a mocap reconstruction fault
                Y = np.stack([m[c][k] for c in ROT], 1); X = np.stack([np.interp(t[k], v["time"], v[c]) for c in ROT], 1)
                X = C5.wrap(X)                                            # video-only principal value (-180,180]; no reference used
                seg = np.zeros(len(Y), int)
                if a_ == "A1":
                    keep = C5.front_mask(m["pelvis_rotation"][k])        # NOTE: mocap-based front-facing selection (documented limitation)
                    if keep.sum() < 60:
                        continue
                    seg = np.cumsum(np.r_[0, np.diff(keep.astype(int)) == 1])[keep]   # contiguous-segment id of retained frames
                    X, Y = X[keep], Y[keep]
                T.append(dict(s=f"S{s}", t=tr, a=C5.ACODE[a_], Y=Y, **{BE: X}, seg=seg, fps=60.0, dur=len(Y) / 60.0))
    return T


def statics(dataset):
    """per-subject (video static, mocap static) 18-angle vectors (mean over the static window)."""
    from hical.preprocessing.opencap_ideal_keypoints import osim
    out = {}
    if dataset == "OpenCap":
        V = Path(f"{_hp.OUT}/v03off")
        for sd in sorted(V.glob("subject*")):
            s = sd.name; vm = read_mot(sd / "static1_v03_ik.mot"); mm = sd / "static1_mocap_ik.mot"
            if not mm.exists():
                trc = DATA / s / "MarkerData/Mocap/static1.trc"; L = trc.read_text().splitlines()
                tt = [float(l.split("\t")[1]) for l in L[6:] if l.strip() and len(l.split("\t")) > 2]
                setup = next((DATA / s / "OpenSimData/Mocap/IK").glob("*_setup_ik.xml"))
                tool = osim.InverseKinematicsTool(str(setup)); m = osim.Model(str(next((DATA / s / "OpenSimData/Mocap/Model").glob("*_scaled.osim")))); tool.setModel(m)
                tool.setMarkerDataFileName(str(trc)); tool.setStartTime(tt[0]); tool.setEndTime(tt[-1]); tool.setOutputMotionFileName(str(mm))
                tool.set_report_errors(False); tool.setResultsDir(str(sd)); tool.run()
            mo = read_mot(mm); out[s] = (np.array([np.mean(vm[c]) for c in ROT]), np.array([np.mean(mo[c]) for c in ROT]))
    else:
        for s in C5.SUBS:
            st = "A3D1" if (C5.IK / f"S{s}/A3D1_video_2cam.mot").exists() else "A8D1"     # S2 has no squat video: static = first 1 s of A8D1
            fv, fm = C5.IK / f"S{s}/{st}_video_2cam.mot", C5.IK / f"S{s}/{st}_mocap.mot"
            if fv.exists() and fm.exists():
                v, m = read_mot(fv), read_mot(fm)
                out[f"S{s}"] = (np.array([np.mean(v[c][:60]) for c in ROT]), np.array([np.mean(m[c][:60]) for c in ROT]))
    return out


class Final:
    def __init__(self, train, acts, gate=True, statics=None, extra=False, pooled=False, xfer=False):
        """statics: {subject: (video static, mocap static)} -> also fits a model with a 'static' calibration activity
        (residual = video static - mocap static); extra=True also fits the activity-similarity ('un') covariance."""
        C8.setup(acts); self.acts = acts; tsubs = sorted({d["s"] for d in train})
        self.g = C5.fit_A(train); R = {}
        for s2 in tsubs:
            gi = C5.fit_A([d for d in train if d["s"] != s2])
            for d in train:
                if d["s"] == s2:
                    R[d["t"], s2] = d[BE] - gi[d["a"]](d[BE]) - d["Y"]
        self.sel = None
        if pooled:
            # per activity x DOF: keep per-activity A or switch to the pooled-across-activities linear term, by inner LOSO
            def lin(rows):
                X = np.concatenate([d[BE][::5] for d in rows]); E = np.concatenate([(d[BE] - d["Y"])[::5] for d in rows])
                Lc = [np.polyfit(X[:, j], E[:, j], 1) for j in range(ND)]
                return lambda x: np.stack([np.polyval(Lc[j], x[:, j]) for j in range(ND)], 1)
            RP = {}
            for s2 in tsubs:
                f = lin([d for d in train if d["s"] != s2])
                for d in train:
                    if d["s"] == s2:
                        RP[d["t"], s2] = d[BE] - f(d[BE]) - d["Y"]
            sc = lambda RR, a: np.mean([np.mean([np.sqrt((RR[d["t"], s2] ** 2).mean(0)) for d in train if d["s"] == s2 and d["a"] == a], 0)
                                        for s2 in tsubs if any(d["s"] == s2 and d["a"] == a for d in train)], 0)
            self.sel = {a: sc(RP, a) < sc(R, a) for a in acts}
            fl = lin(train); gA = self.g
            self.g = {a: (lambda x, a=a: np.where(self.sel[a], fl(x), gA[a](x))) for a in acts}
            for (t, s2), r in list(R.items()):
                a = next(d["a"] for d in train if d["t"] == t and d["s"] == s2)
                R[t, s2] = np.where(self.sel[a], RP[t, s2], r)
        self.R = R
        self.VC = [C5.reml([(np.array([C5.AI[d["a"]] for d in train if d["s"] == s2]), np.array([R[d["t"], s2][:, j].mean() for d in train if d["s"] == s2])) for s2 in tsubs], "cs") for j in range(ND)]
        self.mu = np.stack([self.VC[j][2] for j in range(ND)], 1)
        self.VCu = None; self.VCs = None
        if extra:
            import hical.core.activity_covariance as C8b
            datas = [[(np.array([C5.AI[d["a"]] for d in train if d["s"] == s2]), np.array([R[d["t"], s2][:, j].mean() for d in train if d["s"] == s2])) for s2 in tsubs] for j in range(ND)]
            self.VCu = C8b.reml_un(datas)[0]
        if statics is not None:
            C8.setup(acts + ["static"]); iS = C5.AI["static"]
            self.VCs = [C5.reml([(np.r_[[C5.AI[d["a"]] for d in train if d["s"] == s2], iS].astype(int),
                                  np.r_[[R[d["t"], s2][:, j].mean() for d in train if d["s"] == s2], statics[s2][0][j] - statics[s2][1][j]]) for s2 in tsubs if s2 in statics], "cs") for j in range(ND)]
            C8.setup(acts)
        self.P = {a: R13.pca([d for d in train if d["a"] == a]) for a in acts}
        bs = {}
        for d in train:
            bs.setdefault(d["a"], {}).setdefault(d["s"], []).append(R13.slope(R[d["t"], d["s"]], self.z(d)))
        self.pa = {a: R13.slope_prior(v, K) for a, v in bs.items()}
        self.gate = R13b.gate(train, R, self.z, acts, False, False) if gate else {a: 1.0 for a in acts}
        self.xw = self._xfer_weights(train, R, tsubs) if xfer else None
        X = np.concatenate([d[BE][::5] for d in train]); E = np.concatenate([(d[BE] - d["Y"])[::5] for d in train])
        self.cars = [np.polyfit(X[:, j], E[:, j], 1) for j in range(ND)]
        # mature statistical comparator: pooled linear conversion + SHARED random intercept (one personal offset common to all
        # activities, REML 'shared' covariance, shrunk by BLUP); residuals cross-fitted like R
        RPs = {}
        for s2 in tsubs:
            rows = [d for d in train if d["s"] != s2]
            Xi = np.concatenate([d[BE][::5] for d in rows]); Ei = np.concatenate([(d[BE] - d["Y"])[::5] for d in rows])
            Li = [np.polyfit(Xi[:, j], Ei[:, j], 1) for j in range(ND)]
            for d in train:
                if d["s"] == s2:
                    RPs[d["t"], s2] = d[BE] - np.stack([np.polyval(Li[j], d[BE][:, j]) for j in range(ND)], 1) - d["Y"]
        self.VCsh = [C5.reml([(np.array([C5.AI[d["a"]] for d in train if d["s"] == s2]), np.array([RPs[d["t"], s2][:, j].mean() for d in train if d["s"] == s2])) for s2 in tsubs], "shared") for j in range(ND)]

    def _xfer_weights(self, train, R, tsubs, grid=(0.0, 0.25, 0.5, 0.75, 1.0)):
        """for a target activity WITHOUT calibration: offset = (1-w) BLUP + w * mean calibration residual (full transfer).
        w_a by inner LOSO: each inner subject is calibrated with one trial of each other activity in turn (outer VC; mild leak)."""
        err = {a: np.zeros(len(grid)) for a in self.acts}; n = {a: 0 for a in self.acts}
        for s2 in tsubs:
            own = [d for d in train if d["s"] == s2]
            for a in self.acts:
                tgt = [d for d in own if d["a"] == a]
                if not tgt:
                    continue
                truth = np.mean([R[d["t"], s2].mean(0) for d in tgt], 0) - self.mu[C5.AI[a]]
                for c in [d for d in own if d["a"] != a]:
                    r = R[c["t"], s2].mean(0) - self.mu[C5.AI[c["a"]]]; ci = np.array([C5.AI[c["a"]]])
                    bl = np.array([C5.blup(self.VC[j][0], self.VC[j][1], ci, r[j:j + 1])[0][C5.AI[a]] for j in range(ND)])
                    for i, w in enumerate(grid):
                        err[a][i] += np.mean(((1 - w) * bl + w * r - truth) ** 2)
                    n[a] += 1
        return {a: grid[int(np.argmin(err[a]))] if n[a] else 0.0 for a in self.acts}

    def z(self, d):
        return R13.feats(d[BE], self.P[d["a"]], K)

    def predict(self, C, tests, static=None):
        """C: calibration trials (with Y); tests: trials to correct. Returns {method: [corrected arrays aligned with tests]}."""
        C8.setup(self.acts); AI = C5.AI
        A = {d["t"]: d[BE] - self.g[d["a"]](d[BE]) - self.mu[AI[d["a"]]] for d in list(C) + list(tests)}
        res = {d["t"]: A[d["t"]] - d["Y"] for d in C}
        out = {"raw": [d[BE] for d in tests], "A": [A[d["t"]] for d in tests],
               "oracle-trial-align": [d[BE] - (d[BE] - d["Y"]).mean(0) for d in tests]}
        cl = lambda x: np.stack([np.polyval(self.cars[j], x[:, j]) for j in range(ND)], 1)
        sh = np.mean([np.mean(d[BE] - cl(d[BE]) - d["Y"], 0) for d in C], 0) if C else 0.0
        out["carstensen"] = [d[BE] - cl(d[BE]) - sh for d in tests]          # = pooled linear + UNSHRUNK personal offset
        musd = np.stack([self.VCsh[j][2] for j in range(ND)], 1); cish = np.array([AI[d["a"]] for d in C], int)
        if C:
            rS = np.stack([np.mean(d[BE] - cl(d[BE]) - d["Y"], 0) - musd[AI[d["a"]]] for d in C])
            Bs = np.stack([C5.blup(self.VCsh[j][0], self.VCsh[j][1], cish, rS[:, j])[0] for j in range(ND)], 1)
        else:
            Bs = np.zeros((len(self.acts), ND))
        out["pooled-shared-ri"] = [d[BE] - cl(d[BE]) - musd[AI[d["a"]]] - Bs[AI[d["a"]]] for d in tests]
        out["A+unshrunk"] = [A[d["t"]] - (np.mean([res[c["t"]].mean(0) for c in C if c["a"] == d["a"]], 0) if any(c["a"] == d["a"] for c in C) else 0) for d in tests]
        ci = np.array([AI[d["a"]] for d in C], int)
        for name, use_slope in (("hical", False), ("hical-final", True)):
            bet = {}
            if use_slope:
                for a in self.acts:
                    cal = [d for d in C if d["a"] == a]
                    if cal:
                        bet[a] = self.gate[a] * R13.post_slope(*self.pa[a], [R13.slope(res[d["t"]], self.z(d)) for d in cal])
            sl = lambda d: self.z(d) @ bet[d["a"]] if d["a"] in bet else 0.0
            if C:
                rC = np.stack([np.mean(res[d["t"]] - sl(d), 0) for d in C])
                Bh = np.stack([C5.blup(self.VC[j][0], self.VC[j][1], ci, rC[:, j])[0] for j in range(ND)], 1)
            else:
                Bh = np.zeros((len(self.acts), ND))
            out[name] = [A[d["t"]] - Bh[AI[d["a"]]] - sl(d) for d in tests]
            if self.xw is not None and C and use_slope:
                calacts = {d["a"] for d in C}; full = rC.mean(0)
                Bx = np.stack([Bh[AI[a]] if a in calacts else (1 - self.xw[a]) * Bh[AI[a]] + self.xw[a] * full for a in self.acts])
                out["hical-final-x"] = [A[d["t"]] - Bx[AI[d["a"]]] - sl(d) for d in tests]
        # ablation: personal slope WITHOUT empirical-Bayes shrinkage and without gate
        betn = {a: np.mean([R13.slope(res[d["t"]], self.z(d)) for d in C if d["a"] == a], 0) for a in self.acts if any(d["a"] == a for d in C)}
        sln = lambda d: self.z(d) @ betn[d["a"]] if d["a"] in betn else 0.0
        if C:
            rCn = np.stack([np.mean(res[d["t"]] - sln(d), 0) for d in C])
            Bn = np.stack([C5.blup(self.VC[j][0], self.VC[j][1], ci, rCn[:, j])[0] for j in range(ND)], 1)
        else:
            Bn = np.zeros((len(self.acts), ND))
        out["slope-noshrink"] = [A[d["t"]] - Bn[AI[d["a"]]] - sln(d) for d in tests]
        if static is not None:
            vs, ms = static; out["static-offset"] = [d[BE] - (vs - ms) for d in tests]
        bet = {}
        for a in self.acts:
            cal = [d for d in C if d["a"] == a]
            if cal:
                bet[a] = self.gate[a] * R13.post_slope(*self.pa[a], [R13.slope(res[d["t"]], self.z(d)) for d in cal])
        sl = lambda d: self.z(d) @ bet[d["a"]] if d["a"] in bet else 0.0
        if self.VCu is not None and C:
            rC = np.stack([np.mean(res[d["t"]] - sl(d), 0) for d in C])
            Bh = np.stack([C5.blup(self.VCu[j][0], self.VCu[j][1], ci, rC[:, j])[0] for j in range(ND)], 1)
            muu = np.stack([self.VCu[j][2] for j in range(ND)], 1)
            out["hical-final-un"] = [A[d["t"]] + self.mu[AI[d["a"]]] - muu[AI[d["a"]]] - Bh[AI[d["a"]]] - sl(d) for d in tests]
        if self.VCs is not None and static is not None:
            C8.setup(self.acts + ["static"]); iS = C5.AI["static"]
            mus = np.stack([self.VCs[j][2] for j in range(ND)], 1)
            ci2 = np.r_[ci, iS].astype(int)
            rC = np.stack([np.mean(res[d["t"]] + self.mu[AI[d["a"]]] - mus[AI[d["a"]]] - sl(d), 0) for d in C] + [vs - ms - mus[iS]])
            Bh = np.stack([C5.blup(self.VCs[j][0], self.VCs[j][1], ci2, rC[:, j])[0] for j in range(ND)], 1)
            out["hical-final+static"] = [A[d["t"]] + self.mu[AI[d["a"]]] - mus[AI[d["a"]]] - Bh[AI[d["a"]]] - sl(d) for d in tests]
            C8.setup(self.acts)
        return out


def rmse(x, y):
    return float(np.sqrt(((x - y) ** 2).mean(0)).mean())


def schemes(own, acts, rng, ndraw=10):
    by = {a: [d for d in own if d["a"] == a] for a in acts}
    S = {"none": [[]], "walk x1": [[w] for w in by["walk"]],
         "walk+squat": [[w, q] for w in by["walk"] for q in by["squat"]],
         "one-each": [list(c) for c in itertools.product(*[by[a] for a in acts if by[a]])]}
    for k, v in S.items():
        if len(v) > ndraw:
            S[k] = [v[i] for i in rng.choice(len(v), ndraw, replace=False)]
    return S
