# Part of the HiCal code release. Research-stage name: sumedi_download_full_c23_20261103.py (see docs/MODULE_MAP.md).
"""SUMediPose download for the complete evaluation: ALL subjects with video x cameras C2 + C3 (front +-43 deg, the
configuration of all our results) x walk A1, squat A3, squat jump A8 x ALL repetitions, plus the WCS mocap files of all subjects.
Files already on disk with the right size are skipped (the 10 subjects downloaded earlier stay as they are), so this fetches
about 54 GB.  Layout (same as the existing download, read directly by the pipeline):
    <SUMEDI>/frames/C<c>/S<s>/C<c>S<s>A<a>D<r>.zip      <SUMEDI>/WCS/S<s>.zip
Each file is fetched with curl in byte ranges (two connections per file and two files at a time by default), joined and
size-checked. Please keep the load on the public repository moderate and follow the Harvard Dataverse terms of use.
Resumable: stop at any time (Ctrl+C) and run again; finished parts are kept in <file>.parts/ until the file is complete.
Usage:  python -m hical.preprocessing.sumedipose_download            download
        python -m hical.preprocessing.sumedipose_download --dry      only list what would be downloaded
        python -m hical.preprocessing.sumedipose_download --verify   check every selected file on disk
Options: --files=2 (files in parallel), --seg=2 (connections per file), --every=10 (seconds between progress lines: GB done, speed, time left).  Needs only the Python standard library and curl."""
import hical.paths as _hp  # dataset, tool and output locations (configs/paths.json)
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(f"{_hp.SUMEDI}"); CAMS = (2, 3); ACTS = (1, 3, 8)
DOI = "doi:10.7910/DVN/GRRROM"; API = "https://dataverse.harvard.edu/api"
META = OUT / "dataverse_files_20261103.json"
arg = lambda k, d: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
SEG, PAR, PROG = int(arg("seg", 2)), int(arg("files", 2)), int(arg("every", 10))   # the research run used --seg=12 --files=3
lock = threading.Lock(); state = {"done": 0, "ok": 0, "fail": []}


def file_list():
    """Dataverse file metadata (cached next to the data)."""
    if not META.exists():
        print("fetching the file list from Dataverse ...", flush=True)
        META.parent.mkdir(parents=True, exist_ok=True)      # curl, not urllib: Dataverse answers 403 to the Python user agent
        for _ in range(6):                                  # transient TLS errors (curl exit 35) happen; retry
            if subprocess.run(["curl", "-s", "-L", "--max-time", "300", "-o", str(META), f"{API}/datasets/:persistentId/?persistentId={DOI}"]).returncode == 0:
                break
            time.sleep(10)
        else:
            sys.exit("could not fetch the Dataverse file list; check the network and run again")
    return json.loads(META.read_text(encoding="utf-8"))["data"]["latestVersion"]["files"]


def selection():
    todo = []
    for f in file_list():
        d = f["dataFile"]; n = d["filename"]; m = re.match(r"C(\d)S(\d+)A(\d)D(\d)\.zip$", n)
        if m:
            c, s, a, r = map(int, m.groups())
            if c in CAMS and a in ACTS:
                todo.append(dict(path=OUT / "frames" / f"C{c}" / f"S{s}" / n, id=d["id"], size=d["filesize"]))
        elif f.get("directoryLabel") == "WCS" and re.match(r"S\d+\.zip$", n):
            todo.append(dict(path=OUT / "WCS" / n, id=d["id"], size=d["filesize"]))
    return sorted(todo, key=lambda x: str(x["path"]))


def complete(x):
    return x["path"].exists() and x["path"].stat().st_size == x["size"]


def part(url, p, a, b):
    want = b - a + 1
    for _ in range(30):
        have = p.stat().st_size if p.exists() else 0
        if have == want:
            return True
        if have > want:
            p.unlink(); have = 0
        t = Path(str(p) + ".tmp")
        subprocess.run(["curl", "-s", "-L", "--max-time", "1800", "-r", f"{a + have}-{b}", "-o", str(t), url])
        if t.exists():
            with open(p, "ab") as f, open(t, "rb") as g:
                shutil.copyfileobj(g, f)
            t.unlink()
        time.sleep(2)
    return p.exists() and p.stat().st_size == want


def get(x, total):
    p, size = x["path"], x["size"]; url = f"{API}/access/datafile/{x['id']}"
    if not complete(x):
        p.parent.mkdir(parents=True, exist_ok=True); pd = Path(str(p) + ".parts"); pd.mkdir(exist_ok=True)
        n = max(1, min(SEG, size // (2 * 1024 * 1024) + 1)); edges = [size * i // n for i in range(n + 1)]
        with ThreadPoolExecutor(n) as ex:
            ok = list(ex.map(lambda i: part(url, pd / f"{i:03d}", edges[i], edges[i + 1] - 1), range(n)))
        if all(ok):
            tmp = Path(str(p) + ".joining")
            with open(tmp, "wb") as f:
                for i in range(n):
                    with open(pd / f"{i:03d}", "rb") as g:
                        shutil.copyfileobj(g, f)
            if tmp.stat().st_size == size:
                tmp.replace(p); shutil.rmtree(pd)
            else:
                tmp.unlink()
    with lock:
        state["done"] += size; good = complete(x); state["ok"] += good
        if not good:
            state["fail"].append(str(p))
        print(f"{time.strftime('%H:%M')} {p.name:22s} {'OK' if good else 'FAILED'}   {state['done'] / 1e9:6.2f} / {total / 1e9:.2f} GB", flush=True)


def on_disk(x):
    """bytes of x already on disk: the whole file if complete, else its finished and in-flight parts (capped at the file size)."""
    if complete(x):
        return x["size"]
    pd = Path(str(x["path"]) + ".parts")
    return min(x["size"], sum(f.stat().st_size for f in pd.iterdir() if f.is_file())) if pd.exists() else 0


def monitor(todo, total, stop):
    """progress line every PROG seconds: downloaded / total, current and average speed, time left."""
    t0 = time.time(); b0 = sum(on_disk(x) for x in todo); last_t, last_b = t0, b0
    while not stop.wait(PROG):
        try:
            b = sum(on_disk(x) for x in todo)
        except OSError:                                     # a part file renamed/removed while scanning
            continue
        now = time.time(); cur = (b - last_b) / (now - last_t); avg = (b - b0) / (now - t0); last_t, last_b = now, b
        left = (total - b) / avg if avg > 0 else float("inf"); eta = f"{left / 3600:.1f} h" if left < 1e7 else "?"
        print(f"{time.strftime('%H:%M:%S')} [progress] {b / 1e9:6.2f} / {total / 1e9:.2f} GB ({100 * b / total:5.1f}%)   "
              f"now {cur / 1e6:5.2f} MB/s   avg {avg / 1e6:5.2f} MB/s   left ~{eta}   files done {state['ok']}/{len(todo)}", flush=True)


def main():
    sel = selection(); todo = [x for x in sel if not complete(x)]; total = sum(x["size"] for x in todo)
    subs = sorted({int(re.search(r"S(\d+)", x["path"].name).group(1)) for x in sel if x["path"].parent.parent.name.startswith("C")})
    print(f"selection: {len(sel)} files ({sum(x['size'] for x in sel) / 1e9:.1f} GB), {len(subs)} subjects with video: {subs}")
    print(f"already complete: {len(sel) - len(todo)} files; to download: {len(todo)} files, {total / 1e9:.2f} GB", flush=True)
    if "--verify" in sys.argv:
        for x in todo:
            print("MISSING/INCOMPLETE", x["path"], x["path"].stat().st_size if x["path"].exists() else 0, "of", x["size"])
        return
    if "--dry" in sys.argv:
        for x in todo:
            print(f"  {x['path']}  {x['size'] / 1e6:.1f} MB")
        return
    free = shutil.disk_usage(OUT.anchor).free
    if free < total * 1.1:
        sys.exit(f"not enough space on {OUT.anchor}: {free / 1e9:.1f} GB free, need about {total * 1.1 / 1e9:.1f} GB")
    if shutil.which("curl") is None:
        sys.exit("curl not found on PATH")
    print(f"downloading with {PAR} files x {SEG} connections; Ctrl+C to stop, run again to resume", flush=True)
    stop = threading.Event(); mon = threading.Thread(target=monitor, args=(todo, total, stop), daemon=True); mon.start()
    with ThreadPoolExecutor(PAR) as ex:
        list(ex.map(lambda x: get(x, total), todo))
    stop.set(); mon.join()
    print(f"\nDONE: {state['ok']} / {len(todo)} files complete")
    if state["fail"]:
        print("failed (run the script again to retry):\n  " + "\n  ".join(state["fail"]))


if __name__ == "__main__":
    main()
