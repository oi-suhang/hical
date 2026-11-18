# Part of the HiCal code release. Research-stage name: cx30a_mesh_fk_20261108.py (see docs/MODULE_MAP.md).
"""Pose of every bone mesh of the mocap-scaled OpenSim model at the deepest frame of the example squat
trial (participant and trial from cx29: visual/selection.json), for mocap, raw pipeline and HiCal.  As in cx29, the 18 evaluated
rotational DOFs come from each method and all other coordinates from mocap IK.  Also stores joint-centre positions (for the
circle anchors) and the per-DOF errors at that frame.  Run in the pytorch env (OpenSim); cx30b renders in an env with pyvista.
Output: outputs/exp_20261107/visual/mesh_fk_<act>.json for every activity in selection["mesh_frames"].  Usage: python -m hical.figures.mesh_pose"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import sys
from pathlib import Path

import numpy as np

for p in [f"{_hp.REPO}", f"{_hp.REPO}"]:
    sys.path.insert(0, p)
import hical.positions.opencap_positions as F10  # noqa: E402
import hical.core.model as H  # noqa: E402
from hical.preprocessing.opencap_io import read_mot, DATA  # noqa: E402

ROOT = Path(f"{_hp.OUT}/exp_20261107"); OUT = ROOT / "visual"; GEO = Path(f"{_hp.OPENSIM}/Geometry")


def main():
    from hical.preprocessing.opencap_ideal_keypoints import osim
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8")); s = sel["participant"]
    z = np.load(ROOT / "frames/opencap" / f"{s}.npz", allow_pickle=True)
    for act, pk in sel["mesh_frames"].items():
        one(osim, s, act, sel["trials"][act], pk, z)


def one(osim, s, act, t, pk, z):
    mdl = next((DATA / s / "OpenSimData/Mocap/Model").glob("*_scaled.osim")); m = osim.Model(str(mdl)); st = m.initSystem()
    ik = read_mot(DATA / s / "OpenSimData/Mocap/IK" / f"{t}.mot"); tg = F10.time_grid(s, t); r = int(np.argmin(np.abs(ik["time"] - tg[pk])))
    cs = m.getCoordinateSet(); bs = m.getBodySet()
    meshes = [c for c in m.getComponentsList() if c.getConcreteClassName() == "Mesh"]
    out = dict(participant=s, trial=t, frame=pk, time=float(tg[pk]), err={}, poses={}, joints={})
    for meth in ("ref", "raw", "final"):
        X = z[f"{t}|{meth}"][pk]
        for j in range(cs.getSize()):
            c = cs.get(j); nm = c.getName()
            if nm in ik:
                v = X[H.ROT.index(nm)] if nm in H.ROT else ik[nm][r]
                c.setValue(st, v if c.getMotionType() == 2 else np.deg2rad(v), False)
        m.realizePosition(st); L = []
        for g in meshes:
            g = osim.Mesh.safeDownCast(g); f = g.getFrame(); fn = g.get_mesh_file()
            if not (GEO / fn).exists():
                continue
            R = np.array([[f.expressVectorInGround(st, osim.Vec3(*e)).get(i) for e in np.eye(3)] for i in range(3)])
            p = f.getPositionInGround(st); sc = g.get_scale_factors()
            L.append(dict(file=fn, body=f.findBaseFrame().getName(), R=R.round(6).tolist(), p=[p.get(0), p.get(1), p.get(2)], scale=[sc.get(0), sc.get(1), sc.get(2)]))
        out["poses"][meth] = L
        out["joints"][meth] = {b: [bs.get(b).getPositionInGround(st).get(i) for i in range(3)] for b in
                               ["pelvis", "femur_r", "femur_l", "tibia_r", "tibia_l", "talus_r", "talus_l", "calcn_r", "calcn_l", "torso", "humerus_r", "humerus_l"]}
        if meth != "ref":
            out["err"][meth] = {c: float(X[i] - z[f"{t}|ref"][pk][i]) for i, c in enumerate(H.ROT)}
    out["act"] = act; (OUT / f"mesh_fk_{act}.json").write_text(json.dumps(out), encoding="utf-8")
    print(s, act, t, pk, len(out["poses"]["ref"]), "meshes")


if __name__ == "__main__":
    main()
