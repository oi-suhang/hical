# Part of the HiCal code release. Research-stage name: f2_run_20261017.py (see docs/MODULE_MAP.md).
"""Fixed REAL.trc (main) and IDEAL.trc (secondary) -> IK on VS_GA, MS_VA, MS_GA (VS_VA = cached REAL/IDEAL.mot)."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, f"{_hp.REPO}")
sys.path.insert(0, f"{_hp.REPO}")
SRC = Path(f"{_hp.OUT}/pose2sim/opencap_ik_bias_correction_20261010")
OUT = Path(f"{_hp.OUT}/f2")


def process(subject):
    from hical.preprocessing.opencap_ideal_keypoints import DATA, osim
    from hical.preprocessing.opencap_scaled_models import build
    r = build(subject)
    print(subject, "roundtrip mm", r["rt_mm"], "identity mm", r["id_mm"], flush=True)
    for tdir in sorted((SRC / subject).iterdir()):
        t = tdir.name; od = OUT / subject / t; od.mkdir(parents=True, exist_ok=True)
        for inp in ("REAL", "IDEAL"):
            for cell in ("VS_GA", "MS_VA", "MS_GA"):
                mot = od / f"{inp}_{cell}.mot"
                if mot.exists() or not (tdir / f"{inp}.trc").exists():
                    continue
                tool = osim.InverseKinematicsTool(str(DATA / subject / "OpenSimData/Video/HRNet/2-cameras/IK" / f"{t}_setup_ik.xml"))
                model = osim.Model(str(r[cell])); tool.setModel(model)
                tool.setMarkerDataFileName(str(tdir / f"{inp}.trc")); tool.setOutputMotionFileName(str(mot))
                tool.set_report_errors(False); tool.setResultsDir(str(od)); tool.run()
        print(subject, t, flush=True)


if __name__ == "__main__":
    subs = sorted(p.name for p in SRC.iterdir() if p.is_dir())
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(process, subs))
    print("ALL DONE")
