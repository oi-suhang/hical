# Part of the HiCal code release. Research-stage name: cx30c_mesh_err_render_20261109.py (see docs/MODULE_MAP.md).
"""Error-coloured version of the cx30b bone-mesh renders.
At the example frames the joint-angle errors are only 1-8 deg, so the geometric differences between raw pipeline and HiCal are a
few pixels at print size.  Here every bone of the raw / HiCal model is coloured by the absolute error (video - mocap, this frame)
of the joint that drives it, on one sequential scale shared by all panels; bones not driven by an evaluated DOF (arms) are grey.
The mocap model stays ivory, and the translucent mocap ghost is kept behind the raw / HiCal models.  Same cameras as cx30b.
  pelvis            RMS of pelvis tilt, list, rotation          femur_*   RMS of hip flexion, adduction, rotation
  tibia_*, patella_* |knee angle|                               talus_*   |ankle angle|
  calcn_*, toes_*   |subtalar angle|                            torso     RMS of lumbar extension, bending, rotation
Output: outputs/exp_20261107/visual/mesh_<act>_<view>_<method>_err.png, err_cmap.json (scale), mesh_cam.json unchanged.
Run in the pptmaster env (pyvista).  Usage: python -m hical.figures.mesh_error_render"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import sys

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap, to_hex

sys.path.insert(0, f"{_hp.REPO}")
from hical.figures.mesh_render import OUT, COLOR, GHOST, W, HGT, VIEWS, GEO  # noqa: E402

VMAX = 8.0                                                 # deg, top of the colour scale (largest error at these frames ~8 deg)
CMAP = LinearSegmentedColormap.from_list("err", ["#EFEAE2", "#EBC3A8", "#D9785A", "#B23A2E", "#6E1414"])
NEUTRAL = "#BDBDBD"
DOFS = {"pelvis": ["pelvis_tilt", "pelvis_list", "pelvis_rotation"], "torso": ["lumbar_extension", "lumbar_bending", "lumbar_rotation"]}
for s in "rl":
    DOFS[f"femur_{s}"] = [f"hip_flexion_{s}", f"hip_adduction_{s}", f"hip_rotation_{s}"]
    DOFS[f"tibia_{s}"] = DOFS[f"patella_{s}"] = [f"knee_angle_{s}"]
    DOFS[f"talus_{s}"] = [f"ankle_angle_{s}"]
    DOFS[f"calcn_{s}"] = DOFS[f"toes_{s}"] = [f"subtalar_angle_{s}"]


def body_mesh(d, cache):
    if d["file"] not in cache:
        cache[d["file"]] = pv.read(str(GEO / d["file"])).triangulate().extract_surface()
    mm = cache[d["file"]].copy(); P = mm.points * np.array(d["scale"]); mm.points = P @ np.array(d["R"]).T + np.array(d["p"]); return mm


def main(mode="err"):
    """mode "err": bones coloured by error, ghost behind; mode "solo": flat method colours, no ghost (for outline overlays)."""
    cache = {}; cam = json.loads((OUT / "mesh_cam.json").read_text(encoding="utf-8")); used = {}
    for act, views in (("squat", ("sag", "front")), ("sts", ("sag",)), ("dj", ("sag",))):
        J = json.loads((OUT / f"mesh_fk_{act}.json").read_text(encoding="utf-8"))
        parts = {m: [(d["body"], body_mesh(d, cache)) for d in J["poses"][m]] for m in ("ref", "raw", "final")}
        ref_all = pv.merge([mm for _, mm in parts["ref"]])
        for v in views:
            d, _ = VIEWS[v]; c = cam[f"{act}_{v}"]; focal = np.array(ref_all.center, float)
            if v == "sag":
                focal[0], focal[1] = c["c"][0], c["c"][1]
            else:
                focal[2], focal[1] = -c["c"][0], c["c"][1]
            for meth in ("ref", "raw", "final"):
                pl = pv.Plotter(off_screen=True, window_size=(W, HGT)); pl.set_background("white"); pl.enable_depth_peeling(10)
                if meth != "ref" and mode == "err":
                    pl.add_mesh(ref_all, color=GHOST, opacity=0.28, smooth_shading=True)
                for body, mm in parts[meth]:
                    if meth == "ref" or mode == "solo":
                        col = COLOR[meth]
                    elif body in DOFS:
                        e = float(np.sqrt(np.mean([J["err"][meth][k] ** 2 for k in DOFS[body]])))
                        col = to_hex(CMAP(min(e, VMAX) / VMAX)); used[f"{act}|{meth}|{body}"] = round(e, 2)
                    else:
                        col = NEUTRAL
                    pl.add_mesh(mm, color=col, smooth_shading=True, specular=0.2, specular_power=12, ambient=0.2, diffuse=0.85)
                pl.camera.position = tuple(focal + d * 5.0); pl.camera.focal_point = tuple(focal); pl.camera.up = (0, 1, 0)
                pl.enable_parallel_projection(); pl.camera.parallel_scale = c["half"]
                pl.screenshot(str(OUT / f"mesh_{act}_{v}_{meth}_{mode}.png"), transparent_background=True); pl.close()
    if mode != "err":
        print("rendered", mode); return
    (OUT / "err_cmap.json").write_text(json.dumps(dict(vmax=VMAX, colors=["#EFEAE2", "#EBC3A8", "#D9785A", "#B23A2E", "#6E1414"],
                                                       neutral=NEUTRAL, body_error=used), indent=1), encoding="utf-8")
    print("rendered error-coloured meshes;", len(used), "coloured bodies")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "err")
