# Part of the HiCal code release. Research-stage name: cx30b_mesh_render_20261108.py (see docs/MODULE_MAP.md).
"""Render the OpenSim bone meshes posed by cx30a (deepest frame of the example squat), sagittal and frontal
orthographic views, one image per method: mocap alone; raw pipeline and HiCal each over a translucent grey mocap ghost.
Same camera for all three images of a view, so they can be compared directly.  Run in an env with pyvista (pptmaster).
Output: outputs/exp_20261107/visual/mesh_<view>_<method>.png and mesh_cam.json (camera, for projecting anchors in cx29).
Usage: python -m hical.figures.mesh_render"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
from pathlib import Path

import numpy as np
import pyvista as pv

OUT = Path(f"{_hp.OUT}/exp_20261107/visual"); GEO = Path(f"{_hp.OPENSIM}/Geometry")
COLOR = {"ref": "#DCD6C8", "raw": "#E09A6E", "final": "#78A9D9"}; GHOST = "#8c8c8c"; W, HGT = 640, 760
VIEWS = {"sag": (np.array([0, 0, 1.0]), lambda q: (q[0], q[1])), "front": (np.array([1.0, 0, 0]), lambda q: (-q[2], q[1]))}


def posed(items, cache):
    out = []
    for d in items:
        if d["file"] not in cache:
            cache[d["file"]] = pv.read(str(GEO / d["file"])).triangulate().extract_surface()
        mm = cache[d["file"]].copy(); P = mm.points * np.array(d["scale"]); mm.points = P @ np.array(d["R"]).T + np.array(d["p"]); out.append(mm)
    return pv.merge(out)


def main():
    cache = {}; cam = {}
    for act, views in (("squat", ("sag", "front")), ("sts", ("sag",)), ("dj", ("sag",))):
      J = json.loads((OUT / f"mesh_fk_{act}.json").read_text(encoding="utf-8")); M = {m: posed(J["poses"][m], cache) for m in ("ref", "raw", "final")}
      for v in views:
        d, proj = VIEWS[v]
        uv = np.array([proj(q) for m in M for q in M[m].points]); lo, hi = uv.min(0), uv.max(0); c2 = (lo + hi) / 2
        half = max((hi[1] - lo[1]) / 2, (hi[0] - lo[0]) / 2 * HGT / W) * 1.04
        cen = M["ref"].center; focal = np.array(cen, float)
        if v == "sag":
            focal[0], focal[1] = c2[0], c2[1]
        else:
            focal[2], focal[1] = -c2[0], c2[1]
        cam[f"{act}_{v}"] = dict(c=c2.tolist(), half=float(half), W=W, H=HGT)
        for meth in ("ref", "raw", "final"):
            pl = pv.Plotter(off_screen=True, window_size=(W, HGT)); pl.set_background("white"); pl.enable_depth_peeling(10)
            if meth != "ref":
                pl.add_mesh(M["ref"], color=GHOST, opacity=0.28, smooth_shading=True)
            pl.add_mesh(M[meth], color=COLOR[meth], smooth_shading=True, specular=0.25, specular_power=12, ambient=0.18, diffuse=0.85)
            pl.camera.position = tuple(focal + d * 5.0); pl.camera.focal_point = tuple(focal); pl.camera.up = (0, 1, 0)
            pl.enable_parallel_projection(); pl.camera.parallel_scale = half
            pl.screenshot(str(OUT / f"mesh_{act}_{v}_{meth}.png"), transparent_background=True); pl.close()
    (OUT / "mesh_cam.json").write_text(json.dumps(cam), encoding="utf-8"); print("rendered", list(cam))


if __name__ == "__main__":
    main()
