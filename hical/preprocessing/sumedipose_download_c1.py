# Part of the HiCal code release. Research-stage name: sumedi_download_c1_20261104.py (see docs/MODULE_MAP.md).
"""SUMediPose download of the front camera C1 for the 3-camera (C1 + C2 + C3) configuration on the full set.
Selection: C1 zip of every trial whose C2 and C3 zips are published (walk A1, squat A3, squat jump A8, all repetitions; the 25 subjects
of the full 2-camera set), i.e. 125 files, about 31 GB.  Files already complete on disk are skipped; all files go to the
layout read by the detection:
    <SUMEDI>/frames/C1/S<s>/C1S<s>A<a>D<r>.zip
Same downloader as hical.preprocessing.sumedipose_download (byte ranges with curl, same moderate defaults, resumable, progress line with GB, speed and
time left).  Usage:  python -m hical.preprocessing.sumedipose_download_c1 [--dry | --verify] [--files=2] [--seg=2] [--every=10]"""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hical.preprocessing.sumedipose_download as D  # noqa: E402

OLD = Path(f"{_hp.SUMEDI}/frames/C1"); ACTS = (1, 3, 8)


def selection():
    files = {f["dataFile"]["filename"]: f["dataFile"] for f in D.file_list()}; todo = []
    for n, d in files.items():
        m = re.match(r"C1S(\d+)A(\d)D(\d)\.zip$", n)
        if not m or int(m.group(2)) not in ACTS:
            continue
        rest = n[2:]
        if f"C2{rest}" not in files or f"C3{rest}" not in files:           # 3 cameras needed
            continue
        s = m.group(1); old = OLD / f"S{s}" / n
        path = old if old.exists() and old.stat().st_size == d["filesize"] else D.OUT / "frames" / "C1" / f"S{s}" / n
        todo.append(dict(path=path, id=d["id"], size=d["filesize"]))
    return sorted(todo, key=lambda x: str(x["path"]))


D.selection = selection

if __name__ == "__main__":
    D.main()
