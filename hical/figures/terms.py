# Part of the HiCal code release. Research-stage name: fig_terms_20261023.py (see docs/MODULE_MAP.md).
"""Per-term explanatory figures for the group-meeting slides, Chinese labels.
Effect panels use the frozen v4 outputs (outputs/final/<cfg>/cells.csv, weights.csv, intervals.csv; 'mean of subject means' as in
tables.md, subject bootstrap 95% CI). Mechanism panels use outputs/final/fig_terms/<cfg>.pkl (hical.figures.terms_extract, one outer
fold of the frozen model for one illustrative subject). Output: docs/paper_figs/terms/*.png"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(f"{_hp.OUT}/final"); O = Path(f"{_hp.OUT}/paper/paper_figs/terms"); O.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial"], "axes.unicode_minus": False, "font.size": 11,
                     "savefig.dpi": 220, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "dejavusans"})
NAVY, BLUE, LIGHT, GREY, ORANGE, TEAL = "#0B3C7D", "#1E73BE", "#9CC3EC", "#9AA3AE", "#E07B39", "#3E8E86"
DS = {"opencap": "OpenCap", "sumedi": "SUMediPose"}
ACTN = {"walk": "步行", "squat": "深蹲", "sts": "坐站", "dj": "跳落", "sqj": "深蹲跳"}
DOFN = {"pelvis_tilt": "骨盆前倾", "pelvis_list": "骨盆侧倾", "pelvis_rotation": "骨盆旋转", "lumbar_extension": "腰椎伸展",
        "lumbar_bending": "腰椎侧屈", "lumbar_rotation": "腰椎旋转"}
for side, sn in (("r", "右"), ("l", "左")):
    DOFN.update({f"hip_flexion_{side}": f"{sn}髋屈曲", f"hip_adduction_{side}": f"{sn}髋内收", f"hip_rotation_{side}": f"{sn}髋旋转",
                 f"knee_angle_{side}": f"{sn}膝屈曲", f"ankle_angle_{side}": f"{sn}踝背屈", f"subtalar_angle_{side}": f"{sn}距下关节"})
SCH = {"walk x1": "只走 1 次", "walk+squat": "步行+深蹲", "one-each": "每类各 1 次"}


def cells(cfg):
    return pd.read_csv(R / cfg / "cells.csv")


def subj(d, scheme, method):
    x = d[(d.scheme == scheme) & (d.method == method)]
    return x.groupby("sub").rmse.mean()


def boot(v, n=5000):
    rng = np.random.default_rng(0); v = np.asarray(v); b = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def save(fig, name):
    fig.tight_layout(); fig.savefig(O / name, bbox_inches="tight"); plt.close(fig); print("saved", name)


def paired(ax, a, b, la, lb, title, col=BLUE):
    for s in a.index:
        ax.plot([0, 1], [a[s], b[s]], color=GREY, lw=0.8, alpha=0.7)
    ax.scatter(np.zeros(len(a)), a, color=GREY, s=22, zorder=3); ax.scatter(np.ones(len(b)), b, color=col, s=22, zorder=3)
    ax.plot([0, 1], [a.mean(), b.mean()], color=NAVY, lw=2.5, marker="D", ms=7, zorder=4)
    m, lo, hi = boot(a - b); nb = int(((a - b) > 0).sum())
    ax.set_xticks([0, 1]); ax.set_xticklabels([la, lb]); ax.set_xlim(-0.35, 1.35); ax.set_ylabel("RMSE (°)")
    ax.set_title(f"{title}\n平均 {a.mean():.2f} → {b.mean():.2f}°，降 {m:.2f}° [{lo:.2f}, {hi:.2f}]，{nb}/{len(a)} 人改善", fontsize=10.5)


def per_act_gain(ax, cfg, scheme, m0, m1, title, col):
    d = cells(cfg); d = d[d.scheme == scheme]; p = d.pivot_table(index=["sub", "act"], columns="method", values="rmse")
    g = (p[m0] - p[m1]).unstack(); acts = [a for a in ["walk", "squat", "sts", "dj", "sqj"] if a in g.columns]
    top = 0.0
    for i, a in enumerate(acts):
        v = g[a].dropna(); m, lo, hi = boot(v); top = max(top, hi, v.max())
        ax.bar(i, m, color=col, width=0.6, alpha=0.9); ax.errorbar(i, m, [[m - lo], [hi - m]], color=NAVY, capsize=4, lw=1.2)
        ax.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, color=NAVY, s=10, alpha=0.6, zorder=3)
        ax.text(i, max(hi, v.max()) + 0.03, f"{m:.2f}\n{int((v > 0).sum())}/{len(v)}", ha="center", va="bottom", fontsize=9)
    ax.axhline(0, color=GREY, lw=0.8); ax.set_xticks(range(len(acts))); ax.set_xticklabels([ACTN[a] for a in acts]); ax.set_ylim(top=top * 1.5)
    ax.set_ylabel("RMSE 降低量 (°)"); ax.set_title(title, fontsize=10.5, pad=10)


# ---------------- effect figures (frozen outputs) ----------------
def overview_chain():
    steps = [("raw", "原始"), ("A", "+群体项"), ("hical", "+个人偏移"), ("hical-final", "+线性姿态"), ("hical-final-q", "+二次姿态"), ("final", "+融合")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, cfg in zip(axs, DS):
        d = cells(cfg); v = [subj(d, "one-each", m).mean() for m, _ in steps]
        cols = [GREY, NAVY, BLUE, TEAL, TEAL, ORANGE]
        for i in range(len(v)):
            if i == 0 or i == len(v) - 1:
                ax.bar(i, v[i], color=GREY if i == 0 else NAVY, width=0.62)
            else:
                ax.bar(i, v[i - 1] - v[i], bottom=v[i], color=cols[i], width=0.62)
                ax.text(i, v[i - 1] + 0.05, f"−{v[i - 1] - v[i]:.2f}", ha="center", fontsize=9.5, color=cols[i])
            if i < len(v) - 1:
                ax.plot([i + 0.31, i + 0.69], [v[i], v[i]], color=GREY, lw=0.8, ls=":")
        ax.text(0, v[0] + 0.05, f"{v[0]:.2f}", ha="center", fontsize=10); ax.text(len(v) - 1, v[-1] + 0.05, f"{v[-1]:.2f}", ha="center", fontsize=10, color=NAVY, weight="bold")
        ax.set_xticks(range(len(v))); ax.set_xticklabels([s for _, s in steps], fontsize=9.5); ax.set_ylim(0, v[0] * 1.12)
        ax.set_ylabel("18 自由度 RMSE (°)"); ax.set_title(f"{DS[cfg]}：每类动作各标定 1 次（降 {100 * (1 - v[-1] / v[0]):.0f}%）", fontsize=11)
    fig.text(0.5, -0.02, "按这一添加顺序逐项加入；换顺序时各步数值会变，各步不代表物理误差来源的大小", ha="center", fontsize=9, color="#555")
    save(fig, "t0_overview_waterfall.png")


def t1_effect():
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, cfg in zip(axs, DS):
        d = cells(cfg); paired(ax, subj(d, "one-each", "raw"), subj(d, "one-each", "A"), "原始输出", "+群体项", f"{DS[cfg]}（群体项不需要本人的标定数据）", NAVY)
    save(fig, "t1_effect_population.png")


def t2_effect():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    meth = [("A", "只有群体项"), ("A+unshrunk", "+个人偏移\n（直接求平均）"), ("hical-diag", "+收缩\n（动作间独立）"), ("hical", "+动作间相关\n（HiCal）")]
    for ax, cfg in zip(axs, DS):
        d = cells(cfg); xs = np.arange(len(meth))
        for k, (sc, col, mk) in enumerate([("walk x1", LIGHT, "o"), ("walk+squat", BLUE, "s"), ("one-each", NAVY, "^")]):
            v = [subj(d, sc, m).mean() for m, _ in meth]
            ax.plot(xs, v, color=col, marker=mk, lw=2, label=SCH[sc])
            g = boot(subj(d, sc, "hical-diag") - subj(d, sc, "hical"))
            ax.annotate(f"−{g[0]:.3f}" if g[0] >= 0 else f"+{-g[0]:.3f}", (3, v[3]), (3.08, v[3]), fontsize=8.5, color=col, va="center")
        ax.set_xticks(xs); ax.set_xticklabels([m for _, m in meth], fontsize=9); ax.set_ylabel("RMSE (°)"); ax.set_xlim(-0.2, 3.75)
        ax.set_title(DS[cfg], fontsize=11); ax.legend(frameon=False, fontsize=9)
    fig.text(0.5, -0.03, "末端数字 = 加入动作间相关后 RMSE 的变化。个人偏移本身降得最多；动作间相关只在部分动作未标定时（只走 1 次、步行+深蹲）有明显作用", ha="center", fontsize=9.5, color="#333")
    save(fig, "t2_effect_offset.png")


def t2_transfer():
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for cfg, col, off in (("opencap", NAVY, -0.15), ("sumedi", TEAL, 0.15)):
        u = pd.read_csv(R / cfg / "unseen.csv"); u = u[u.target != "walk"] if cfg == "opencap" else u[u.target != "walk"]
        conds = [c for c in ["none", "walk", "others", "same"] if c in set(u.scheme)]
        for i, c in enumerate(conds):
            x = u[u.scheme == c].pivot_table(index=["sub", "target"], columns="method", values="rmse")
            if "ridge-quad+stack" not in x or "final" not in x:
                continue
            v = (x["ridge-quad+stack"] - x["final"]).groupby(level=0).mean(); m, lo, hi = boot(v)
            ax.errorbar(m, i + off, xerr=[[m - lo], [hi - m]], fmt="o", color=col, capsize=3, label=DS[cfg] if i == 0 else None)
            ax.text(hi + 0.01, i + off, f"{int((v > 0).sum())}/{len(v)}", va="center", fontsize=8.5, color=col)
    ax.axvline(0, color=GREY, ls="--", lw=0.8); ax.set_yticks(range(4)); ax.set_yticklabels(["不标定", "只标步行", "其他动作已标\n目标动作未标", "目标动作\n已标定 1 次"])
    ax.invert_yaxis(); ax.set_xlabel("HiCal 比普通个人回归好多少 (°)，正值 = HiCal 更好"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("动作间相关的价值：只有\"目标动作没标定\"时才明显", fontsize=11)
    save(fig, "t2_effect_transfer.png")


def t3_effect():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [4, 3]})
    for ax, cfg in zip(axs, DS):
        per_act_gain(ax, cfg, "one-each", "hical", "hical-final", f"{DS[cfg]}：加入个人线性姿态项后各动作的改善", TEAL)
    save(fig, "t3_effect_slope.png")


def t4_effect():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [4, 3]})
    for ax, cfg in zip(axs, DS):
        per_act_gain(ax, cfg, "one-each", "final-L", "final", f"{DS[cfg]}：线性版 → 加入二次项（各自融合）", ORANGE)
    save(fig, "t4_effect_quadratic.png")


def t5_effect():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, cfg in zip(axs, DS):
        iv = pd.read_csv(R / cfg / "intervals.csv"); iv = iv[(iv.level == 0.9)]
        car = pd.read_csv(R / cfg / "carstensen_faithful_intervals.csv") if (R / cfg / "carstensen_faithful_intervals.csv").exists() else None
        rows = []
        for sc in ["none", "walk x1", "one-each"]:
            x = iv[(iv.scheme == sc) & (iv.method == "hical-interval")].groupby("sub")[["cov", "wid"]].mean()
            rows.append((sc, x["cov"].mean(), x["wid"].mean(), x["cov"].min()))
        xs = np.arange(len(rows))
        ax.bar(xs, [r[2] for r in rows], color=LIGHT, width=0.55, label="区间宽度 (°)")
        for i, r in enumerate(rows):
            ax.text(i, r[2] + 0.2, f"覆盖率 {r[1]:.3f}\n最差的人 {r[3]:.2f}", ha="center", fontsize=8.5)
        ax.set_xticks(xs); ax.set_xticklabels(["不标定", "只走 1 次", "每类各 1 次"]); ax.set_ylabel("90% 区间平均宽度 (°)")
        ax.set_ylim(0, max(r[2] for r in rows) * 1.3); ax.set_title(f"{DS[cfg]}：目标覆盖率 0.90", fontsize=11)
    save(fig, "t5_effect_interval.png")


def t6_weights():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"wspace": 0.08})
    for ax, cfg in zip(axs, DS):
        W = pd.read_csv(R / cfg / "weights.csv"); acts = [c[2:] for c in W.columns if c.startswith("w_")]
        M = np.array([[W[W.scheme == sc][f"w_{a}"].mean() for a in acts] for sc in ["none", "walk x1", "walk+squat", "one-each"]])
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="white" if M[i, j] > 0.6 else NAVY, fontsize=9.5)
        ax.set_xticks(range(len(acts))); ax.set_xticklabels([f"目标:{ACTN[a]}" for a in acts], fontsize=9)
        ax.set_yticks(range(4)); ax.set_yticklabels(["不标定", "只走 1 次", "步行+深蹲", "每类各 1 次"] if cfg == "opencap" else []); ax.set_title(f"{DS[cfg]}：HiCal 支路权重 w", fontsize=11)
    fig.colorbar(im, ax=axs, shrink=0.8, label="w（1 = 全用 HiCal，0 = 全用 P 支路）")
    fig.savefig(O / "t6_stacking_weights.png", bbox_inches="tight"); plt.close(fig); print("saved t6_stacking_weights.png")


# ---------------- mechanism figures (one illustrative fold) ----------------
def load(cfg):
    p = R / "fig_terms" / f"{cfg}.pkl"
    return pickle.load(open(p, "rb")) if p.exists() else None


def t1_mech(D, act="squat"):
    P = D["pop"][act]; rot = D["rot"]
    red = [np.var(P["E"][:, j]) - np.var(P["E"][:, j] - P["G"][:, j]) for j in range(len(rot))]; j = int(np.argmax(red))
    x, e, g = P["X"][:, j], P["E"][:, j], P["G"][:, j]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    subs = sorted(set(P["S"])); cm = plt.get_cmap("tab10")
    for i, s in enumerate(subs):
        m = P["S"] == s; ax.scatter(x[m], e[m], s=3, alpha=0.25, color=cm(i % 10))
    bins = np.quantile(x, np.linspace(0, 1, 16)); c = 0.5 * (bins[1:] + bins[:-1]); idx = np.clip(np.digitize(x, bins) - 1, 0, 14)
    ax.plot(c, [e[idx == k].mean() for k in range(15)], color=NAVY, lw=2.5, label="误差的平均趋势")
    ax.plot(c, [g[idx == k].mean() for k in range(15)], color=ORANGE, lw=2.5, ls="--", label="群体项 $g_a(x)$ 的预测")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlabel(f"视频输出的{DOFN[rot[j]]} (°)"); ax.set_ylabel("视频 − 动捕 (°)")
    ax.set_title(f"{DS[D['cfg']]} {ACTN[act]}：9 名训练者（每色一人）的误差\n随角度有共同规律，群体项学的就是这条线", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9); save(fig, f"t1_mech_population_{D['cfg']}.png")


def t2_mech(D):
    rot, acts = D["rot"], D["acts"]; VC = D["VC"]
    tau = np.array([np.sqrt(np.diag(S)) for S, _, _ in VC]); rho = np.array([S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]) for S, _, _ in VC])
    j = int(np.argmax(tau.mean(1) * np.where(rho < 0.95, np.clip(rho, 0, None), 0)))   # avoid boundary REML estimates
    tm = pd.DataFrame([dict(s=r["s"], a=r["a"], m=r["m"][j]) for r in D["train_means"]])
    order = tm.groupby("s").m.mean().sort_values().index.tolist()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]; cols = {a: c for a, c in zip(acts, [NAVY, ORANGE, TEAL, "#8E5EA2"])}
    for k, a in enumerate(acts):
        x = tm[tm.a == a]; xi = [order.index(s) + (k - (len(acts) - 1) / 2) * 0.12 for s in x.s]
        ax.scatter(xi, x.m, color=cols[a], s=22, label=ACTN[a], alpha=0.85)
    ax.axhline(0, color=GREY, lw=0.8); ax.set_xticks(range(len(order))); ax.set_xticklabels([f"人{i + 1}" for i in range(len(order))], fontsize=9)
    ax.set_ylabel("群体校正后，每个试次的平均误差 (°)")
    ax.set_title(f"{DOFN[rot[j]]}：同一个人在各动作上偏向同一方向\n（τ ≈ {tau[j].mean():.1f}°，ρ = {rho[j]:.2f}；18 个自由度 ρ 中位数 {np.median(rho):.2f}）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, ncol=len(acts), loc="upper left")
    ax = axs[1]; n = np.arange(1, 6)
    for k, a in enumerate(acts):
        t2 = np.median(tau[:, k] ** 2); s2 = np.median([VC[jj][1][k] for jj in range(len(rot))])
        ax.plot(n, t2 / (t2 + s2 / n), marker="o", color=cols[a], lw=2, label=ACTN[a])
    ax.set_ylim(0, 1.05); ax.set_xticks(n); ax.set_xlabel("该动作的标定试次数 n"); ax.set_ylabel("相信本人数据的比例  τ²/(τ²+σ²/n)")
    ax.set_title("收缩：标定越少、试次噪声越大，越靠群体值\n（18 个自由度的中位数）", fontsize=10.5); ax.legend(frameon=False, fontsize=9)
    save(fig, f"t2_mech_offset_{D['cfg']}.png")
    # transfer for the test subject
    B1, Bw = D["B"]["one-each"][0], D["B"]["walk x1"][0]; own = D["own_means"]
    jj = int(np.argmax(np.abs([np.mean([own[a][q] for a in acts]) for q in range(len(rot))])))
    fig, ax = plt.subplots(figsize=(7, 4)); xs = np.arange(len(acts)); wd = 0.26
    ax.bar(xs - wd, [own[a][jj] for a in acts], wd, color=GREY, label="此人真实个人偏移（全部试次平均，参考）")
    ax.bar(xs, [Bw[k, jj] for k in range(len(acts))], wd, color=LIGHT, label="只标定步行时的 BLUP 估计")
    ax.bar(xs + wd, [B1[k, jj] for k in range(len(acts))], wd, color=NAVY, label="每类各标定 1 次的 BLUP 估计")
    ax.axhline(0, color=GREY, lw=0.8); ax.set_xticks(xs); ax.set_xticklabels([ACTN[a] + ("（已标定）" if a == "walk" else "") for a in acts])
    ax.set_ylabel(f"{DOFN[rot[jj]]} 个人偏移 (°)"); ax.legend(frameon=False, fontsize=8.5, loc="best")
    ax.set_title(f"{DS[D['cfg']]} 留出受试者：只标步行时，其他动作的偏移也朝同一方向更新\n（经收缩，幅度小于真实值；每类各标 1 次后接近真实值）", fontsize=10.5)
    save(fig, f"t2_mech_transfer_{D['cfg']}.png")


def _pick_dof(D, act, comp):
    """DOF where the given personal pose term most reduces the test-trial residual (illustration only)."""
    te = [t for t in D["tests"] if t["a"] == act][0]; r = te["A"] - te["Y"] - te["b"]; r = r - r.mean(0)
    lin = te["lin"] - te["lin"].mean(0); quad = te["quad"] - te["quad"].mean(0)
    base, p = (r, lin) if comp == "lin" else (r - lin, quad)
    return int(np.argmax(np.sqrt((base ** 2).mean(0)) - np.sqrt(((base - p) ** 2).mean(0))))


def t3_mech(D, act="squat"):
    rot = D["rot"]; j = _pick_dof(D, act, "lin")
    cf = [c for c in D["calib_frames"] if c["a"] == act][0]; te = [t for t in D["tests"] if t["a"] == act][0]
    bl = D["bl"][act][:, j]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axs[0]; r = cf["r"][:, j] - cf["r"][:, j].mean(); z1 = cf["z"][:, 0]; pl = cf["z"] @ bl; pl = pl - pl.mean()
    ax.scatter(z1, r, s=6, color=BLUE, alpha=0.45, label="标定试次的误差（去掉均值）")
    ax.scatter(z1, pl, s=6, color=NAVY, alpha=0.9, label="个人线性姿态项的拟合")
    ax.axhline(0, color=GREY, lw=0.8); ax.set_xlabel("姿态主成分 $z_1$（≈ 下蹲深度）"); ax.set_ylabel("误差 (°)")
    ax.set_title(f"{DOFN[rot[j]]}：这个人的误差随姿态系统变化\n（2 个姿态主成分各 1 个斜率，经验贝叶斯收缩，门控 {D['gate'][act]:.2f}）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5)
    ax = axs[1]; rt = (te["A"] - te["Y"])[:, j] - te["b"][j]; rt = rt - rt.mean(); tt = np.arange(len(rt)) / te["fps"]
    l = te["lin"][:, j] - te["lin"][:, j].mean()
    ax.plot(tt, rt, color=GREY, lw=1.5, label="实际误差（去掉均值）"); ax.plot(tt, l, color=NAVY, lw=2, label="线性姿态项的预测")
    e0, e1 = np.sqrt(np.mean(rt ** 2)), np.sqrt(np.mean((rt - l) ** 2))
    ax.axhline(0, color=GREY, lw=0.8); ax.set_xlabel("时间 (s)"); ax.set_ylabel("误差 (°)"); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title(f"另一条测试试次：用标定试次学到的斜率预测\n随姿态变化的误差 RMS {e0:.2f}° → {e1:.2f}°（该自由度）", fontsize=10.5)
    save(fig, f"t3_mech_slope_{D['cfg']}.png")


def t4_mech(D, act="squat"):
    rot = D["rot"]; j = _pick_dof(D, act, "quad")
    cf = [c for c in D["calib_frames"] if c["a"] == act][0]; te = [t for t in D["tests"] if t["a"] == act][0]
    bl, bq = D["bl"][act][:, j], D["bq"][act][:, j]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axs[0]; r = cf["r"][:, j] - cf["z"] @ bl; r = r - r.mean(); z1 = cf["z"][:, 0]; qp = cf["phi"] @ bq; qp = qp - qp.mean()
    ax.scatter(z1, r, s=6, color=BLUE, alpha=0.45, label="扣除线性项后的残差（标定试次）")
    ax.scatter(z1, qp, s=6, color=ORANGE, alpha=0.9, label="二次项拟合（岭回归）")
    ax.axhline(0, color=GREY, lw=0.8); ax.set_xlabel("姿态主成分 $z_1$（≈ 下蹲深度）"); ax.set_ylabel("残差 (°)")
    ax.set_title(f"{DOFN[rot[j]]}：直线之外还剩一段弯曲", fontsize=10.5); ax.legend(frameon=False, fontsize=8.5)
    ax = axs[1]; rt = (te["A"] - te["Y"])[:, j] - te["b"][j]; tt = np.arange(len(rt)) / te["fps"]
    l = te["lin"][:, j]; q = te["quad"][:, j]
    ax.plot(tt, rt - rt.mean(), color=GREY, lw=1.5, label="实际误差（去掉均值）")
    ax.plot(tt, l - l.mean(), color=NAVY, lw=1.6, ls="--", label="只用线性项")
    ax.plot(tt, (l + q) - (l + q).mean(), color=ORANGE, lw=2, label="线性 + 二次")
    e1 = np.sqrt(np.mean(((rt - rt.mean()) - (l - l.mean())) ** 2)); e2 = np.sqrt(np.mean(((rt - rt.mean()) - (l + q - (l + q).mean())) ** 2))
    ax.axhline(0, color=GREY, lw=0.8); ax.set_xlabel("时间 (s)"); ax.set_ylabel("误差 (°)"); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title(f"测试试次：剩余误差 RMS {e1:.2f}° → {e2:.2f}°（该自由度）", fontsize=10.5)
    save(fig, f"t4_mech_quadratic_{D['cfg']}.png")


def t5_mech(D):
    acts, rot = D["acts"], D["rot"]; VC = D["VC"]
    tau2 = np.array([[VC[j][0][k, k] for j in range(len(rot))] for k in range(len(acts))]); sig2 = np.array([[VC[j][1][k] for j in range(len(rot))] for k in range(len(acts))])
    S2 = D["S2"]
    fig, ax = plt.subplots(figsize=(7, 4)); xs = np.arange(len(acts))
    a1, a2, a3 = np.median(tau2, 1), np.median(sig2, 1), np.median(S2, 1)
    ax.bar(xs, a1, color=NAVY, width=0.55, label="个人偏移方差 τ²（可用标定估计）")
    ax.bar(xs, a2, bottom=a1, color=LIGHT, width=0.55, label="试次间波动 σ²（ε，不可预测）")
    ax.bar(xs, a3, bottom=a1 + a2, color=GREY, width=0.55, label="试次内剩余 S²（η，含部分姿态项）")
    ax.set_xticks(xs); ax.set_xticklabels([ACTN[a] for a in acts]); ax.set_ylabel("方差 (°²)，18 个自由度中位数")
    ax.set_title(f"{DS[D['cfg']]}：群体校正后剩余误差的方差构成\n（ε、η 不被预测，只决定收缩强度和区间宽度）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5); save(fig, f"t5_mech_variance_{D['cfg']}.png")
    # interval example
    te = [t for t in D["tests"] if t["a"] == "squat"][0]; j = D["rot"].index("hip_flexion_r")
    tt = np.arange(len(te["Y"])) / te["fps"]; c = te["final"][:, j]; h = D["k90"] * np.sqrt(te["V"][j]) if np.ndim(te["V"]) == 1 else D["k90"] * np.sqrt(te["V"][:, j])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.fill_between(tt, c - h, c + h, color=LIGHT, alpha=0.6, label="HiCal 90% 预测区间")
    ax.plot(tt, te["Y"][:, j], color="black", lw=2, label="动捕（参考）"); ax.plot(tt, te["raw"][:, j], color=GREY, lw=1.6, ls="--", label="原始视频输出")
    ax.plot(tt, c, color=NAVY, lw=2, label="HiCal 校正后")
    cov = np.mean(np.abs(te["Y"][:, j] - c) <= h)
    ax.set_xlabel("时间 (s)"); ax.set_ylabel(f"{DOFN[rot[j]]} (°)"); ax.legend(frameon=False, fontsize=8.5, ncol=2)
    ax.set_title(f"{DS[D['cfg']]} 留出受试者深蹲：原始 RMSE {np.sqrt(np.mean((te['raw'][:, j] - te['Y'][:, j]) ** 2)):.1f}° → "
                 f"{np.sqrt(np.mean((c - te['Y'][:, j]) ** 2)):.1f}°，区间覆盖 {cov:.0%}", fontsize=10.5)
    save(fig, f"t5_mech_interval_{D['cfg']}.png")


if __name__ == "__main__":
    overview_chain(); t1_effect(); t2_effect(); t2_transfer(); t3_effect(); t4_effect(); t5_effect(); t6_weights()
    for cfg in DS:
        D = load(cfg)
        if D is None:
            print("no pkl", cfg); continue
        t1_mech(D); t2_mech(D); t3_mech(D); t4_mech(D); t5_mech(D)
