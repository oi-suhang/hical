# Part of the HiCal code release. Research-stage name: fig_scirep_20261025.py (see docs/MODULE_MAP.md).
"""Figures of the manuscript (first drawn for an earlier draft), restyled from the frozen v4 outputs (same data as hical.figures.result_tables).
Journal figure rules: one sans-serif face at one size, lower-case bold panel letters, labels in sentence case with units after a space,
white background, thinnest line 1 pt, vector PDF (plus 300 dpi PNG preview). Widths: 183 mm double column, 89 mm single column.
Output: <OUT>/paper/paper_v2_20261104/figures/*.pdf|png (PAPER_SU=full; 10-participant SUMediPose subset: .../paper_scirep/figures).  The example time series reuse hical.figures.examples.series() (cached to npz)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, f"{_hp.REPO}")
import hical.figures.result_tables as FF  # noqa: E402

OUT = Path(f"{_hp.OUT}/paper/" + ("paper_v2_20261104" if FF.SU25 else "paper_scirep") + "/figures"); OUT.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4; W2, W1 = 183 * MM, 89 * MM
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7,
                     "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                     "ytick.major.width": 1.0, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "axes.titleweight": "normal", "legend.frameon": False})
C = {"raw": "#9A9A9A", "carstensen": "#E08A3C", "final-L": "#6BAED6", "final": "#08519C", "ridge-quad+stack": "#7B4F9E", "mocap": "#111111", "hical": "#41AB5D"}
LAB = {"raw": "Raw", "carstensen": "P branch", "final-L": "HiCal, no quadratic", "final": "HiCal", "ridge-quad+stack": "Plain ridge", "mocap": "Motion capture"}
DS = {"opencap": "OpenCap", "sumedi": "SUMediPose"}; SCH = {"none": "No calibration", "walk x1": "One walking trial", "walk+squat": "Walking + squat", "one-each": "One trial per activity"}


def panel(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=300); plt.close(fig); print("saved", name)


def fig_timeseries():
    cache = OUT / "ts_cache.npz"
    if cache.exists():
        z = np.load(cache); SER = {tr: {m: z[f"{tr}|{m}"] for m in ["mocap", "raw", "carstensen", "final"]} for tr in ["squats1", "DJ1"]}
    else:
        import hical.figures.examples as FE
        SER = FE.series(); np.savez(cache, **{f"{tr}|{m}": v for tr, d in SER.items() for m, v in d.items()})
    import hical.core.model as H
    js = [("pelvis_tilt", "Pelvis tilt"), ("hip_flexion_r", "Hip flexion (right)"), ("knee_angle_r", "Knee flexion (right)"), ("ankle_angle_r", "Ankle dorsiflexion (right)")]
    fig, ax = plt.subplots(2, 4, figsize=(W2, 3.4)); letters = iter("abcdefgh")
    for r, (tr, act) in enumerate([("squats1", "Squat"), ("DJ1", "Drop jump")]):
        S = SER[tr]; t = np.arange(len(S["mocap"])) / 100.0
        for c, (j, nm) in enumerate(js):
            k = H.ROT.index(j); a = ax[r, c]
            for m, ls, lw in [("mocap", "-", 1.6), ("raw", (0, (3, 1.5)), 1.1), ("carstensen", "-", 1.0), ("final", "-", 1.3)]:
                a.plot(t, S[m][:, k], color=C[m], ls=ls, lw=lw, label=LAB[m])
            e = {m: np.sqrt(np.mean((S[m][:, k] - S["mocap"][:, k]) ** 2)) for m in ["raw", "carstensen", "final"]}
            a.set_title(f"{nm}\nRMSE: raw {e['raw']:.1f}°, P {e['carstensen']:.1f}°, HiCal {e['final']:.1f}°", loc="left", pad=3, fontsize=6.5)
            a.set_xlabel("Time (s)"); a.set_ylabel(f"{act}\nangle (°)" if c == 0 else ""); panel(a, next(letters), x=-0.3 if c == 0 else -0.16, y=1.13)
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.2, w_pad=0.6); save(fig, "fig2_timeseries")


def fig_subjects():
    S = FF.subj(FF.load("cells")); ms = ["raw", "carstensen", "final-L", "final"]; sch = ["walk x1", "walk+squat", "one-each"]
    fig, ax = plt.subplots(2, 3, figsize=(W2, 3.9), sharey="row"); letters = iter("abcdef")
    for r, cfg in enumerate(["opencap", "sumedi"]):
        for c, sc in enumerate(sch):
            a = ax[r, c]; g = S.loc[(cfg, sc)][ms]
            for _, row in g.iterrows():
                a.plot(range(len(ms)), row.values, color="#D0D0D0", lw=1.0, zorder=1)
            for i, m in enumerate(ms):
                a.scatter([i] * len(g), g[m], s=9, color=C[m], zorder=2, linewidths=0); a.hlines(g[m].mean(), i - 0.28, i + 0.28, color=C[m], lw=2.2, zorder=3)
            a.set_xticks(range(len(ms))); a.set_xticklabels([LAB[m].replace(", ", ",\n") for m in ms]); a.set_xlim(-0.5, len(ms) - 0.5)
            a.set_title(f"{DS[cfg]}, {SCH[sc].lower()}", loc="left")
            if c == 0:
                a.set_ylabel("RMSE (°)")
            panel(a, next(letters), x=-0.2 if c == 0 else -0.08, y=1.04)
    fig.tight_layout(h_pad=1.0, w_pad=0.8); save(fig, "fig3_subjects")


def fig_ablation():
    S = FF.subj(FF.load("cells")); L = ["raw", "A", "A+unshrunk", "hical-diag", "hical", "slope-nogate", "hical-final", "hical-final-q", "final"]
    names = ["Raw", "+ Population", "+ Offset", "+ Shrinkage", "+ Correlation", "+ Slope", "+ Gate", "+ Quadratic", "+ Stacking"]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.9)); cols = {"walk x1": "#9ECAE1", "walk+squat": "#4292C6", "one-each": "#08306B"}
    for k, (a, cfg) in enumerate(zip(ax, ["opencap", "sumedi"])):
        for sc, mk in [("walk x1", "o"), ("walk+squat", "s"), ("one-each", "^")]:
            g = S.loc[(cfg, sc)][L]
            a.errorbar(range(len(L)), g.mean().values, yerr=(g.std() / np.sqrt(len(g))).values, marker=mk, ms=3.5, lw=1.2, capsize=1.8, elinewidth=1.0, color=cols[sc], label=SCH[sc])
        a.set_xticks(range(len(L))); a.set_xticklabels(names, rotation=40, ha="right", rotation_mode="anchor"); a.set_ylabel("RMSE (°)"); a.set_title(DS[cfg], loc="left")
        panel(a, "ab"[k], x=-0.13, y=1.02)
    ax[1].legend(loc="upper right"); fig.tight_layout(w_pad=1.5); save(fig, "fig4_ablation")


def fig_transfer():
    # values: tables.md Table 6 (frozen v4); paired gain of HiCal over the plain ridge with stacking, non-walking targets
    conds = ["No calibration", "Walking only", "Other activities,\ntarget not calibrated", "Target activity\ncalibrated once"]
    oc = [(-0.022, -0.041, -0.003, "3/10"), (-0.029, -0.123, 0.074, "4/10"), (0.121, 0.046, 0.203, "8/10"), (0.018, -0.019, 0.057, "7/10")]
    su = [(-0.012, -0.027, 0.004, "3/10"), (-0.060, -0.124, -0.004, "1/10"), (0.033, -0.016, 0.103, "5/10"), (-0.094, -0.142, -0.049, "1/10")]
    fig, a = plt.subplots(figsize=(W1, 2.7))
    for vals, col, off, lab in [(oc, C["final"], -0.14, "OpenCap"), (su, C["carstensen"], 0.14, "SUMediPose")]:
        for i, (m, lo, hi, n) in enumerate(vals):
            y = i + off; a.plot([lo, hi], [y, y], color=col, lw=1.4); a.plot(m, y, "o", color=col, ms=4, label=lab if i == 0 else None)
            a.text(max(hi, m) + 0.008, y, n, va="center", fontsize=6.5, color=col)
    a.axvline(0, color="#777777", lw=1.0, ls=(0, (3, 2))); a.set_yticks(range(4)); a.set_yticklabels(conds); a.invert_yaxis()
    a.set_xlabel("RMSE difference, plain ridge − HiCal (°)"); a.legend(loc="upper right", handletextpad=0.2); a.set_xlim(-0.17, 0.25)
    fig.tight_layout(); save(fig, "fig5_transfer")


def fig_coverage():
    D = FF.load("intervals"); D = D[D.config.isin(["opencap", "sumedi"]) & (D.level == 0.9)]
    S = D.groupby(["config", "scheme", "method", "sub"])[["cov", "wid"]].mean().reset_index()
    MS = [("pooled-quantile", -0.24, "#BDBDBD", "Pooled quantile"), ("stratified-quantile", 0.0, "#E08A3C", "Activity × DOF quantile"), ("hical-interval", 0.24, C["final"], "Ours")]   # manuscript label
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True); rng = np.random.default_rng(0)
    for k, (a, cfg) in enumerate(zip(ax, ["opencap", "sumedi"])):
        for i, sc in enumerate(["none", "walk x1", "one-each"]):
            for m, dx, col, lab in MS:
                v = S[(S.config == cfg) & (S.scheme == sc) & (S.method == m)]["cov"]
                a.scatter(i + dx + rng.uniform(-0.05, 0.05, len(v)), v, s=8, color=col, linewidths=0, label=lab if i == 0 else None)
                a.hlines(v.mean(), i + dx - 0.09, i + dx + 0.09, color=col, lw=1.6)
        a.axhline(0.9, color="#555555", lw=1.0, ls=(0, (3, 2))); a.set_xticks(range(3)); a.set_xticklabels(["No calibration", "One walking trial", "One trial per activity"])
        a.set_title(DS[cfg], loc="left"); panel(a, "ab"[k], x=-0.12 if k == 0 else -0.05, y=1.02)
    ax[0].set_ylabel("Coverage of 90% intervals"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.0); save(fig, "fig6_coverage")


if __name__ == "__main__":
    for f in (fig_subjects, fig_ablation, fig_transfer, fig_coverage, fig_timeseries):
        f()


# ---------------- Supplementary figures ----------------
def si_protocol():
    D = FF.load("design"); budgets = {"opencap": [3, 6, 15, 30], "sumedi": [10, 30, 45]}
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
    for k, (a, cfg) in enumerate(zip(ax, ["opencap", "sumedi"])):
        g = D[D.config == cfg]; rows = []
        for B in budgets[cfg]:
            r = []
            for s, gs in g.groupby("sub"):
                gb = gs[gs.cost <= B]
                if len(gb):
                    o = gb.loc[gb.score.idxmin()]; same_k = gb[gb.k == o.k]
                    r.append((o.rmse_final, gb.rmse_final.mean(), same_k.rmse_final.mean(), gb.rmse_final.min()))
            r = np.array(r); rows.append((B, *r.mean(0)))
        R = np.array(rows)
        a.plot(R[:, 0], R[:, 1], "-o", ms=3.5, color=C["final"], label="Criterion-selected protocol")
        a.plot(R[:, 0], R[:, 2], "-s", ms=3.5, color=C["raw"], label="Random protocol within budget")
        a.plot(R[:, 0], R[:, 3], "-^", ms=3.5, color=C["carstensen"], label="Random protocol, same number of trials")
        a.plot(R[:, 0], R[:, 4], ls=(0, (2, 1.5)), color="#555555", label="Best protocol in hindsight")
        a.set_xlabel("Time budget (s of recorded trials)"); a.set_ylabel("RMSE (°)"); a.set_title(DS[cfg], loc="left"); panel(a, "ab"[k], x=-0.13, y=1.02)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.5); save(fig, "si/figS1_protocol")


def si_bland_altman():
    M = FF.load("metrics"); dif, mc = FF._per_trial(M); cs = [c for c in mc if c.startswith("peak_hip")]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
    for k, (a, cfg) in enumerate(zip(ax, ["opencap", "sumedi"])):
        dfin = dif["final"].xs((cfg, "one-each"), level=("config", "scheme"))[cs]
        ref = M[(M.config == cfg) & (M.scheme == "one-each") & (M.method == "mocap")].drop_duplicates(["draw", "sub", "act", "t"]).set_index(["draw", "sub", "act", "t"])[cs]
        d0 = sorted(dfin.index.get_level_values("draw").unique())[0]
        dd = dfin.xs(d0, level="draw").stack().rename("d").reset_index().merge(ref.xs(d0, level="draw").stack().rename("y").reset_index())
        b = dd.d.mean(); gs = dd.groupby("sub").d; ni = gs.size(); N = len(dd); kk = len(ni)
        msw = ((dd.d - gs.transform("mean")) ** 2).sum() / (N - kk); msb = (ni * (gs.mean() - b) ** 2).sum() / (kk - 1); n0 = (N ** 2 - (ni ** 2).sum()) / (N * (kk - 1))
        loa = 1.96 * np.sqrt(max(msb - msw, 0) / n0 + msw)
        a.scatter(dd.y + dd.d / 2, dd.d, s=7, color=C["final"], linewidths=0)
        for v, ls in [(b, "-"), (b + loa, (0, (3, 2))), (b - loa, (0, (3, 2)))]:
            a.axhline(v, color="#333333", lw=1.0, ls=ls)
        a.set_title(f"{DS[cfg]}: bias {b:+.1f}°, limits of agreement ±{loa:.1f}°", loc="left")
        a.set_xlabel("Mean of HiCal and motion capture (°)"); a.set_ylabel("HiCal − motion capture (°)"); panel(a, "ab"[k], x=-0.13, y=1.02)
    fig.tight_layout(w_pad=1.5); save(fig, "si/figS2_bland_altman")


# ---------------- real-image overlay (main Fig. 3) ----------------
def overlay_data():
    """Skeletons of motion capture, raw pipeline and HiCal projected into the synced OpenCap video of the held-out participant
    (subject3, calibration = one other trial per activity). Frame = instant of peak right-knee flexion in the reference (not chosen by
    error). Body geometry, pelvis pose and non-evaluated coordinates from the video IK; the 18 evaluated angles from each method."""
    import cv2
    import hical.figures.examples as FE
    import hical.figures.overlay as FO
    import hical.figures.overlay_calibration as OC
    import hical.core.model as H
    from hical.preprocessing.opencap_io import read_mot, DATA
    z = np.load(OUT / "ts_cache.npz"); S = FE.S
    model = FO.osim.Model(str(FO.V / S / "model_v03.osim")); state = model.initSystem(); cs = model.getCoordinateSet()
    coords = {cs.get(i).getName(): cs.get(i) for i in range(cs.getSize())}; res = []
    for tr in ["squats1", "DJ1"]:
        ser = {m: z[f"{tr}|{m}"] for m in ["mocap", "raw", "final"]}
        ref = read_mot(DATA / S / "OpenSimData/Mocap/IK" / f"{tr}.mot"); vid = read_mot(FO.V / S / tr / "V03OFF.mot")
        lo, hi = max(vid["time"][0], ref["time"][0]), min(vid["time"][-1], ref["time"][-1]); tt = ref["time"][(ref["time"] >= lo) & (ref["time"] <= hi)]
        J = [H.ROT.index(c) for c in ("pelvis_tilt", "hip_flexion_r", "knee_angle_r", "ankle_angle_r")]
        er = np.abs(ser["raw"][:, J] - ser["mocap"][:, J]).sum(1); i = int(np.argsort(er)[len(er) // 2]); ti = tt[i]   # typical frame: median RAW error
        ef = np.abs(ser["final"][:, J] - ser["mocap"][:, J]).sum(1); print(tr, "share of frames improved", round(float((ef < er).mean()), 3))
        vrow = {c: float(np.interp(ti, vid["time"], vid[c])) for c in vid if c != "time" and c in coords}; sk = {}
        for m in ser:
            vals = dict(vrow); vals.update({c: ser[m][i, j] for j, c in enumerate(H.ROT)}); sk[m] = FO.fk(model, state, coords, vals)
            sk[m]["pel_ant"] = np.array(model.getBodySet().get("pelvis").findStationLocationInGround(state, FO.osim.Vec3(0.18, 0, 0)).to_numpy())
        cam = "Cam1"; p = OC.cam(S, FO.SESS, cam)
        cap = cv2.VideoCapture(str(OC.D / S / f"VideoData/{FO.SESS}/{cam}/{tr}/{tr}_syncdWithMocap.avi")); fr = int(round(ti * 60)) + FO.OFFS[tr]
        for _ in range(fr + 1):
            ok, img = cap.read()
        pr = lambda v: OC.proj(p, (v * 1000.0)[None] @ FO.RR.T + FO.TT)[0]
        uv = {m: {b: pr(v) for b, v in sk[m].items()} for m in sk}
        ang = {m: {j: ser[m][i, H.ROT.index(j)] for j in ("hip_flexion_r", "knee_angle_r", "ankle_angle_r", "pelvis_tilt")} for m in ser}
        res.append(dict(tr=tr, t=ti, img=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), uv=uv, ang=ang))
    return res


def fig_overlay():
    import matplotlib.patheffects as pe
    from matplotlib.patches import Rectangle
    R = overlay_data()
    BONES = [("pelvis", "femur_r"), ("femur_r", "tibia_r"), ("tibia_r", "talus_r"), ("talus_r", "toes_r"), ("pelvis", "femur_l"), ("femur_l", "tibia_l"),
             ("tibia_l", "talus_l"), ("talus_l", "toes_l")]
    STY = {"mocap": dict(color="white", lw=2.2, path_effects=[pe.Stroke(linewidth=3.6, foreground="black"), pe.Normal()], zorder=4),
           "raw": dict(color="#E8423B", lw=1.6, ls=(0, (3, 1.5)), zorder=5), "final": dict(color="#2D8CFF", lw=1.6, zorder=6)}
    BONES = BONES + [("pelvis", "pel_ant")]
    fig = plt.figure(figsize=(W2, 4.9)); gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.05, 0.95], hspace=0.16, wspace=0.06); letters = iter("abcdef")
    for r, d in enumerate(R):
        img = d["img"]; U = d["uv"]; pts = np.array([v for m in U.values() for k, v in m.items() if k != "neck"])
        pel_y = min(U[m]["pelvis"][1] for m in U); foot_y = max(U[m][b][1] for m in U for b in ("toes_r", "toes_l", "talus_r", "talus_l")); h = foot_y - pel_y
        x0, x1 = pts[:, 0].min(), pts[:, 0].max()
        bx0, bx1 = int(max(x0 - 0.25 * h, 0)), int(min(x1 + 0.25 * h, img.shape[1])); by0, by1 = int(max(pel_y - 0.22 * h, 0)), int(min(foot_y + 0.12 * h, img.shape[0]))
        kn = np.mean([U[m]["tibia_r"] for m in U], 0); hz = 0.3 * h
        zx0, zx1, zy0, zy1 = max(kn[0] - hz, bx0), min(kn[0] + hz, bx1), max(kn[1] - hz, by0), min(kn[1] + hz, by1)
        for c, (lim, zoom) in enumerate([((bx0, bx1, by1, by0), False), ((zx0, zx1, zy1, zy0), True)]):
            a = fig.add_subplot(gs[r, c]); a.imshow(img); a.set_xlim(lim[0], lim[1]); a.set_ylim(lim[2], lim[3]); a.set_xticks([]); a.set_yticks([])
            for m in ["mocap", "raw", "final"]:
                for b0, b1 in BONES:
                    P = np.array([U[m][b0], U[m][b1]]); a.plot(P[:, 0], P[:, 1], solid_capstyle="round", **STY[m])
                Jp = np.array([U[m][b] for b in ["pelvis", "femur_r", "tibia_r", "talus_r", "femur_l", "tibia_l", "talus_l"]])
                a.scatter(Jp[:, 0], Jp[:, 1], s=9 if m != "mocap" else 12, color=STY[m]["color"], edgecolors="black" if m == "mocap" else "none", linewidths=0.6, zorder=STY[m]["zorder"] + 1)
            for s in a.spines.values():
                s.set_visible(True); s.set_linewidth(1.0)
            if not zoom:
                a.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="#FFD400", lw=1.2, zorder=7))
                a.set_title(f"{'Squat' if d['tr'] == 'squats1' else 'Drop jump'}, t = {d['t']:.2f} s", loc="left")
            else:
                a.set_title("Magnified right knee", loc="left")
            panel(a, next(letters), x=-0.06, y=1.02)
        a = fig.add_subplot(gs[r, 2]); a.axis("off"); g = d["ang"]
        rows = [("Pelvis tilt", "pelvis_tilt"), ("Hip flexion", "hip_flexion_r"), ("Knee flexion", "knee_angle_r"), ("Ankle dorsiflexion", "ankle_angle_r")]
        cell = [[nm, f"{g['mocap'][j]:.1f}", f"{g['raw'][j]:.1f}", f"{g['final'][j]:.1f}"] for nm, j in rows]
        tb = a.table(cellText=cell, colLabels=["Angle (°)", "Mocap", "Raw", "HiCal"], loc="center", cellLoc="center", colLoc="center", edges="horizontal")
        tb.auto_set_font_size(False); tb.set_fontsize(7); tb.scale(1.0, 1.6)
        for (ri, ci), cl in tb.get_celld().items():
            cl.set_linewidth(0.8)
            if ci == 0:
                cl.set_text_props(ha="left"); cl._loc = "left"
            if ri > 0 and ci > 0:
                e = abs(float(cell[ri - 1][ci]) - float(cell[ri - 1][1]))
                if ci > 1 and e == min(abs(float(cell[ri - 1][k]) - float(cell[ri - 1][1])) for k in (2, 3)):
                    cl.set_text_props(fontweight="bold")
        tb.auto_set_column_width([0, 1, 2, 3])
        panel(a, next(letters), x=0.0, y=0.83)
    from matplotlib.lines import Line2D
    hs = [Line2D([0], [0], **{k: v for k, v in STY[m].items() if k != "zorder"}) for m in ["mocap", "raw", "final"]]
    fig.legend(hs, ["Motion capture (reference)", "Raw pipeline output", "HiCal"], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.95, bottom=0.08); save(fig, "fig3_overlay")
    for d in R:
        print(d["tr"], round(float(d["t"]), 3), {m: {k: round(float(v), 1) for k, v in g.items()} for m, g in d["ang"].items()})


def fig_hierarchy():
    """HiCal versus the same method without the hierarchical structure (redrawn as one forest plot): rows = calibration set,
    grouped by whether the target activity was calibrated; both datasets per row; estimates with 95% CI and n listed on the right
    (outputs/final/by_target.csv from hical.analyses.by_target; SUMediPose from the 25-participant run with PAPER_SU=full)."""
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory as blend
    T = pd.read_csv(Path(f"{_hp.OUT}/final/by_target.csv"))
    if FF.SU25:   # SUMediPose rows from the 25-participant run
        T = pd.concat([T[T.cfg != "sumedi"], pd.read_csv(Path(f"{_hp.OUT}/final_sumedi_full_20261104/by_target.csv"))])
    T = T[T.method == "ridge-quad+stack"]
    groups = [("not", "Target activity not calibrated", [("walk x1", "Walking"), ("walk+squat", "Walking + squat"), ("others", "All other activities")]),
              ("cal", "Target activity calibrated", [("walk x1", "Walking"), ("walk+squat", "Walking + squat"), ("one-each", "One trial per activity")])]
    sty = {"opencap": dict(color=C["final"], marker="o", off=-0.16, x=0.0), "sumedi": dict(color="#D9822B", marker="s", off=0.16, x=0.49)}
    rows, y = [], 0.0
    for kind, title, conds in groups:
        rows.append(("head", title, None, y)); y += 1.0
        for cnd, lab in conds:
            rows.append(("row", lab, (kind, cnd), y)); y += 1.0
        y += 0.4
    ymax = y - 0.4
    fig = plt.figure(figsize=(W2, 3.2))
    a = fig.add_axes([0.2, 0.2, 0.4, 0.72]); b = fig.add_axes([0.62, 0.2, 0.37, 0.72], sharey=a)
    xl = (-0.15, 0.32); a.set_xlim(*xl); a.set_ylim(ymax - 0.4, -1.0); b.set_xlim(0, 1); b.axis("off")
    ty = blend(a.transAxes, a.transData)
    for typ, lab, key, yy in rows:
        if typ == "head":
            a.text(-0.03, yy, lab, transform=ty, ha="right", va="center", fontsize=7, fontweight="bold")
            continue
        a.text(-0.03, yy, lab, transform=ty, ha="right", va="center", fontsize=7)
        for cfg, s in sty.items():
            r = T[(T.cfg == cfg) & (T.kind == key[0]) & (T.cond == key[1])].iloc[0]; yo = yy + s["off"]
            a.plot([r.lo, r.hi], [yo, yo], color=s["color"], lw=1.5, solid_capstyle="butt")
            a.plot(r["diff"], yo, s["marker"], color=s["color"], ms=4.3, mec="white", mew=0.6, zorder=3)
            txt = f"{r['diff']:+.3f} ({r.lo:+.3f}, {r.hi:+.3f})".replace("-", "\u2212") + f"   {int(r.nbetter)}/{int(r.n)}"
            b.text(s["x"], yo, txt, ha="left", va="center", fontsize=6.5, color=s["color"])
    first = [r[3] for r in rows if r[0] == "head"]
    a.axhspan(first[0] - 0.5, first[1] - 0.7, color="#F3F3F3", zorder=0, lw=0)
    b.axhspan(first[0] - 0.5, first[1] - 0.7, color="#F3F3F3", zorder=0, lw=0)
    a.axvline(0, color="#777777", lw=1.0, ls=(0, (3, 2)), zorder=1)
    a.set_yticks([]); a.spines["left"].set_visible(False)
    a.set_xlabel("RMSE difference, no hierarchy \u2212 HiCal (\u00b0)")
    a.text(1.0, -0.2, "favours HiCal \u2192", transform=a.transAxes, ha="right", va="top", fontsize=6.5, color="#555555")
    a.text(0.0, -0.2, "\u2190 favours no hierarchy", transform=a.transAxes, ha="left", va="top", fontsize=6.5, color="#555555")
    for cfg, s in sty.items():
        b.text(s["x"], -0.75, f"{DS[cfg]}", ha="left", va="center", fontsize=7, fontweight="bold", color=s["color"])
        b.text(s["x"], -0.25, "difference (95% CI)   n", ha="left", va="center", fontsize=6.5, color="#555555")
    hs = [Line2D([0], [0], color=s["color"], marker=s["marker"], lw=1.5, ms=4.3, mec="white", mew=0.6) for s in sty.values()]
    a.legend(hs, [DS[c] for c in sty], loc="lower right", handletextpad=0.4, fontsize=6.5, frameon=False)
    save(fig, "fig5_hierarchy")


def fig_positions():
    """Corrected angles inside inverse kinematics: per participant, raw -> reference-scaled model -> + marker calibration ->
    + HiCal coordinate tasks (W 0.03); angle RMSE and joint-centre error. Sources as hical.analyses.positions_table."""
    R = Path(f"{_hp.OUT}")
    src = {"opencap": R / "full10_20261102/eval.csv", "sumedi": R / ("sumedi_ms_full_20261104/eval.csv" if FF.SU25 else "sumedi_ms_20261103/eval.csv")}
    steps = ["raw", "MS-raw", "MS-pers", "MS-pers+HC W0.03"]; labs = ["Raw", "Reference-\nscaled model", "+ Marker\ncalibration", "+ HiCal in\nIK"]
    cols = ["#9A9A9A", "#BDBDBD", "#E08A3C", C["final"]]
    fig, ax = plt.subplots(2, 2, figsize=(W2, 4.2)); letters = iter("abcd")
    for c, cfg in enumerate(["opencap", "sumedi"]):
        d = pd.read_csv(src[cfg]); d = d[d.variant.isin(steps)]
        for r, (col, ylab) in enumerate([("angle_rmse", "RMSE (°)"), ("joint_mm", "Joint-centre error (mm)")]):
            a = ax[r, c]; g = d.groupby(["variant", "s", "act"])[col].mean().groupby(["variant", "s"]).mean().unstack(0)[steps]
            for _, row in g.iterrows():
                a.plot(range(4), row.values, color="#D0D0D0", lw=1.0, zorder=1)
            for i, m in enumerate(steps):
                a.scatter([i] * len(g), g[m], s=9, color=cols[i], zorder=2, linewidths=0); a.hlines(g[m].mean(), i - 0.28, i + 0.28, color=cols[i], lw=2.2, zorder=3)
            a.set_xticks(range(4)); a.set_xticklabels(labs if r == 1 else [""] * 4); a.set_xlim(-0.5, 3.5); a.set_ylabel(ylab)
            if r == 0:
                a.set_title(f"{DS[cfg]} (n = {len(g)})", loc="left")
            panel(a, next(letters), x=-0.14, y=1.04)
    fig.tight_layout(h_pad=0.8, w_pad=1.5); save(fig, "fig7_positions")


def fig_subjects3(comp):
    """Fig. 2 variant: raw -> one existing comparator -> HiCal per participant, three calibration schemes, both datasets.
    comp: 'carst-BA' (faithful Carstensen constant-bias model) or 'const-act' (constant offset, one per calibrated activity).
    Same participant aggregation as fig_subjects (mean over activities of the cells)."""
    lab = {"carst-BA": "Carstensen,\nconstant bias", "const-act": "Constant offset,\nper activity"}[comp]
    fn = {"carst-BA": "carstensen_faithful.csv", "const-act": "const_baseline.csv"}[comp]
    D = []
    for cfg in ("opencap", "sumedi"):
        c = pd.read_csv(FF.src(cfg) / "cells.csv"); c = c[c.method.isin(["raw", "final"])]
        x = pd.read_csv(FF.src(cfg) / fn); x = x[x.method == comp]
        D.append(pd.concat([c, x]))
    S = FF.subj(pd.concat(D, ignore_index=True)); ms = ["raw", comp, "final"]; sch = ["walk x1", "walk+squat", "one-each"]
    cols = {"raw": C["raw"], comp: C["carstensen"], "final": C["final"]}; labs = {"raw": "Raw", comp: lab, "final": "HiCal"}
    fig, ax = plt.subplots(2, 3, figsize=(W2, 3.9), sharey="row"); letters = iter("abcdef")
    for r, cfg in enumerate(["opencap", "sumedi"]):
        for k, sc in enumerate(sch):
            a = ax[r, k]; g = S.loc[(cfg, sc)][ms].dropna()
            for _, row in g.iterrows():
                a.plot(range(len(ms)), row.values, color="#D0D0D0", lw=1.0, zorder=1)
            for i, m in enumerate(ms):
                a.scatter([i] * len(g), g[m], s=9, color=cols[m], zorder=2, linewidths=0); a.hlines(g[m].mean(), i - 0.28, i + 0.28, color=cols[m], lw=2.2, zorder=3)
            a.set_xticks(range(len(ms))); a.set_xticklabels([labs[m] for m in ms]); a.set_xlim(-0.5, len(ms) - 0.5)
            a.set_title(f"{DS[cfg]}, {SCH[sc].lower()} (n = {len(g)})", loc="left")
            if k == 0:
                a.set_ylabel("RMSE (°)")
            panel(a, next(letters), x=-0.2 if k == 0 else -0.08, y=1.04)
    fig.tight_layout(h_pad=1.0, w_pad=0.8); save(fig, f"fig2_subjects_{comp.replace('-', '')}")


def fig_subjects_raw_hical():
    """Fig. 2: raw pipeline -> HiCal for every participant under four calibration schemes (none, one walking trial,
    walking + squat, one trial per activity), both datasets; comparators are in Table 1. Same participant aggregation as fig_subjects."""
    D = []
    for cfg in ("opencap", "sumedi"):
        c = pd.read_csv(FF.src(cfg) / "cells.csv"); D.append(c[c.method.isin(["raw", "final"])])
    S = FF.subj(pd.concat(D, ignore_index=True)); ms = ["raw", "final"]; sch = ["none", "walk x1", "walk+squat", "one-each"]
    cols = {"raw": C["raw"], "final": C["final"]}; labs = {"raw": "Raw", "final": "Ours"}   # manuscript label of the method
    fig, ax = plt.subplots(2, 4, figsize=(W2, 3.9), sharey="row"); letters = iter("abcdefgh")
    for r, cfg in enumerate(["opencap", "sumedi"]):
        for k, sc in enumerate(sch):
            a = ax[r, k]; g = S.loc[(cfg, sc)][ms].dropna()
            for _, row in g.iterrows():
                a.plot(range(2), row.values, color="#D0D0D0", lw=1.0, zorder=1)
            for i, m in enumerate(ms):
                a.scatter([i] * len(g), g[m], s=9, color=cols[m], zorder=2, linewidths=0); a.hlines(g[m].mean(), i - 0.25, i + 0.25, color=cols[m], lw=2.2, zorder=3)
            a.set_xticks(range(2)); a.set_xticklabels([labs[m] for m in ms]); a.set_xlim(-0.5, 1.5)
            a.set_title(f"{DS[cfg]}, {SCH[sc].lower()}\n(n = {len(g)}; mean {g['raw'].mean():.2f}° → {g['final'].mean():.2f}°)", loc="left", fontsize=6.5)
            if k == 0:
                a.set_ylabel("RMSE (°)")
            panel(a, next(letters), x=-0.28 if k == 0 else -0.1, y=1.06)
    fig.tight_layout(h_pad=1.0, w_pad=0.6); save(fig, "fig2_subjects_rawhical")
