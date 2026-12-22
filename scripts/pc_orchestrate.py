"""PC side of the final run: every 2 min push compile status and new HEFs to
the Pi's status screen, and when the Pi queue is done pull the results back.

Run from the project root with the Windows venv:  python scripts/pc_orchestrate.py
"""
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
PI = "pi5@192.168.1.115"
SSH = r"C:\Windows\System32\OpenSSH\ssh.exe"
SCP = r"C:\Windows\System32\OpenSSH\scp.exe"
OPT = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
JOB_MIN = 52            # measured: s1_clean 21:47 -> 22:39 on this PC
LOG = ROOT / "hef" / "compile_log.txt"
FIRST_SEEN = {}         # job -> time first seen in the log (the "=== start" echo lines may be missing)


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600)


def ssh(c):
    return run([SSH, *OPT, PI, c])


def scp(src, dst):
    return run([SCP, "-q", *OPT, *src, dst])


def compile_status():
    txt = LOG.read_text(errors="replace") if LOG.exists() else ""
    hefs = sorted(p.stem for p in (ROOT / "hef").glob("yolo11n_s*_*.hef"))
    starts = re.findall(r"=== (s\d_\w+) start (\d\d:\d\d:\d\d)", txt)
    dones = set(re.findall(r"=== (s\d_\w+) done", txt))
    cur, step, eta = None, "", time.time()
    today = datetime.now().date()
    remaining = [j for j in ("s2_clean", "s2_mixed") if f"yolo11n_{j}" not in hefs]
    seen = re.findall(r"Translation started on ONNX model yolo11n_(s\d_\w+)", txt)
    for j in seen:
        FIRST_SEEN.setdefault(j, time.time())
    for j, t in starts:
        t0 = datetime.combine(today, datetime.strptime(t, "%H:%M:%S").time()).timestamp()
        FIRST_SEEN[j] = t0 - 86400 if t0 > time.time() + 60 else t0
    cand = [j for j in seen if f"yolo11n_{j}" not in hefs]
    if cand:
        cur = cand[-1]
        t0 = FIRST_SEEN[cur]
        part = txt[max(0, txt.rfind(f"Translation started on ONNX model yolo11n_{cur}")):]
        bc = re.findall(r"Bias Correction:\s+(\d+)%", part[-4000:])
        if "Starting Hailo allocation" in part:
            step = "HEF derleme: bölümleme ve yerleşim (son adım)"
        elif bc:
            step = f"optimizasyon: Bias Correction %{bc[-1]}"
        else:
            step = "optimizasyon: kalibrasyon"
        eta = t0 + JOB_MIN * 60 + 60 * JOB_MIN * max(0, len(remaining) - 1)
    elif remaining:
        eta = time.time() + JOB_MIN * 60 * len(remaining)
    eta = max(eta, time.time() + 300) if remaining else time.time()
    return {"hefs": hefs, "current": f"yolo11n_{cur}" if cur else None, "step": step,
            "hef_eta_s2": eta, "time": datetime.now().strftime("%H:%M")}


def main():
    import os
    if os.environ.get("JOB_START"):          # e.g. s2_clean=1797975660
        j, t = os.environ["JOB_START"].split("=")
        FIRST_SEEN[j] = float(t)
    sent = set(ssh("ls ~/ugb/hef").stdout.split())
    while True:
        st = compile_status()
        for h in st["hefs"]:
            if f"{h}.hef" not in sent:
                src = ROOT / "hef" / f"{h}.hef"
                if scp([str(src)], f"{PI}:ugb/hef/{h}.hef.part").returncode == 0 and \
                        ssh(f"mv ~/ugb/hef/{h}.hef.part ~/ugb/hef/{h}.hef").returncode == 0:
                    sent.add(f"{h}.hef")
                    print(datetime.now().strftime("%T"), "sent", h, flush=True)
        tmp = ROOT / "results" / "_pc_status.json"
        tmp.write_text(json.dumps(st))
        scp([str(tmp)], f"{PI}:ugb/dashboard/pc_status.json")
        if ssh("test -f ~/ugb/results/PI_DONE").returncode == 0:
            out = ROOT / "results"
            r = scp([f"{PI}:ugb/results/hailo_test_s*.csv", f"{PI}:ugb/results/hailo_test_s*.dets.pkl",
                     f"{PI}:ugb/results/hailo_s*.log", f"{PI}:ugb/results/queue.log"], str(out))
            print(datetime.now().strftime("%T"), "PI_DONE, pulled results rc", r.returncode, r.stderr[-300:], flush=True)
            tmp.unlink(missing_ok=True)
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
