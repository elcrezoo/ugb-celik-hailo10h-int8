#!/usr/bin/env python3
"""Status screen for the Pi 5 display (runs in a full-screen terminal).

Full redraw every 120 s; the countdown line ticks every second.
Sources: ~/ugb/results/hailo_s{0,1,2}.log (Pi runs), ~/ugb/dashboard/pc_status.json
(pushed by the PC every 2 min), ~/ugb/dashboard/final.txt (written when all is done).
"""
import json
import os
import re
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

U = Path.home() / "ugb"
D = U / "dashboard"
RUNS_PER_SEED = 42                       # 2 calibrations x 3 preprocessing x 7 sets
DEFAULT_RUN_S = 21.0                     # seconds per run, until measured
REPORT_MIN = 40                          # final analysis + report on the PC
LINE = re.compile(r"^(\d) (clean|mixed) (none|fixed|gated) (\w+) mAP50-95=([\d.]+) ms=([\d.]+)")
PRE_TR = {"none": "ön işleme yok", "fixed": "medyan+CLAHE", "gated": "kapılı medyan"}
SET_TR = {"clean": "temiz", "noise_l": "gürültü σ.08", "noise_h": "gürültü σ.18", "blur_l": "bulanık σ1",
          "blur_h": "bulanık σ3", "dark_l": "karanlık γ1.8", "dark_h": "karanlık γ2.5"}

B, DIM, R0 = "\033[1m", "\033[2m", "\033[0m"
G, Y, C, RED = "\033[32m", "\033[33m", "\033[36m", "\033[31m"


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "?"


def seed_state(s):
    log = U / "results" / f"hailo_s{s}.log"
    if not log.exists():
        return {"done": 0, "lines": [], "start": None, "finished": False, "error": False}
    txt = log.read_text(errors="replace").splitlines()
    rows = [m.groups() for l in txt if (m := LINE.match(l))]
    return {"done": len(rows), "lines": rows, "start": log.stat().st_mtime if not rows else None,
            "ctime": os.stat(log).st_ctime, "finished": any(l.endswith(f"hailo_test_s{s}.csv") for l in txt),
            "error": any("Traceback" in l for l in txt), "mtime": log.stat().st_mtime}


def compute():
    now = time.time()
    seeds = {s: seed_state(s) for s in (0, 1, 2)}
    pc = {}
    try:
        pc = json.loads((D / "pc_status.json").read_text())
    except Exception:
        pass
    # measured seconds per run from finished or running logs
    rates = []
    for st in seeds.values():
        if st["done"] >= 3:
            born = float(sh(f"stat -c %W {U}/results/hailo_s{[k for k, v in seeds.items() if v is st][0]}.log") or 0)
            if born > 0:
                rates.append((st["mtime"] - born) / st["done"])
    run_s = sum(rates) / len(rates) if rates else DEFAULT_RUN_S
    final = (D / "final.txt").exists()
    # Pi chain: seeds 0, 1 now; seed 2 after its HEFs
    t = now
    for s in (0, 1):
        t += (RUNS_PER_SEED - seeds[s]["done"]) * run_s
    hef2_ready = pc.get("hef_eta_s2", now)
    t = max(t, hef2_ready) + (RUNS_PER_SEED - seeds[2]["done"]) * run_s
    eta = now if final else t + REPORT_MIN * 60
    return seeds, pc, run_s, eta, final


def bar(done, total, w=30):
    f = int(w * done / total) if total else 0
    return "█" * f + "░" * (w - f)


def fmt_left(sec):
    sec = max(0, int(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def draw(seeds, pc, run_s, eta, final):
    out = []
    p = out.append
    now = datetime.now()
    p(f"{B}{C}  UGB · Çelik yüzey hata tespiti (NEU-DET) · YOLO11n INT8 · Raspberry Pi 5 + Hailo-10H{R0}")
    p(f"{DIM}  Karabük Üniversitesi · Uygulamalı Bilgisayarlı Görme · ekran 2 dakikada bir yenilenir · son yenileme {now:%H:%M:%S}{R0}")
    p("")
    if final:
        p(f"  {B}{G}██  TÜM İŞLER TAMAMLANDI  ██{R0}")
    else:
        p(f"  {B}Tahmini bitiş: {Y}{datetime.fromtimestamp(eta):%H:%M}{R0}   {B}Kalan:{R0} ")   # countdown goes here
    p("")
    # ---- stages
    p(f"{B}  AŞAMALAR{R0}")
    hefs = pc.get("hefs", [])
    nh = len(hefs)
    mark = lambda ok, act: f"{G}✓{R0}" if ok else (f"{Y}▶{R0}" if act else f"{DIM}○{R0}")
    p(f"  {mark(True, 0)} Veri: NEU-DET 1800 görüntü → eğitim 1260 / doğrulama 270 / test 270 (tohum 42), 7 test kümesi")
    p(f"  {mark(True, 0)} Eğitim: 3 tohum × 150 epoch (PC, RTX 4050) · FP32 ve ONNX Runtime INT8 sonuçları hazır")
    p(f"  {mark(nh >= 6, nh < 6)} Hailo derlemesi (PC, DFC 5.1.0, WSL): {nh}/6 HEF  {bar(nh, 6, 12)}")
    cur = pc.get("current")
    if cur and nh < 6:
        p(f"      şu an: {cur}  {pc.get('step', '')}")
        if pc.get("hef_eta_s2"):
            p(f"      son HEF tahmini: {datetime.fromtimestamp(pc['hef_eta_s2']):%H:%M}")
    for s in (0, 1, 2):
        st = seeds[s]
        act = 0 < st["done"] < RUNS_PER_SEED and not st["finished"]
        note = f"{RED} HATA{R0}" if st["error"] else ""
        p(f"  {mark(st['finished'], act)} Pi ölçümü tohum {s}: {st['done']:2d}/{RUNS_PER_SEED}  {bar(st['done'], RUNS_PER_SEED)}{note}")
    p(f"  {mark(final, False)} Analiz, tablolar, grafikler ve rapor (PC)")
    p("")
    # ---- latest runs
    p(f"{B}  SON ÖLÇÜMLER (Hailo-10H, 270 test görüntüsü, mAP@50-95, ms = görüntü başına toplam){R0}")
    last = []
    for s in (0, 1, 2):
        last += [(s, r) for r in seeds[s]["lines"]]
    for s, (sd, cal, pre, cor, mp, ms) in last[-8:]:
        p(f"   tohum {sd} · kalibrasyon {cal:5s} · {PRE_TR[pre]:14s} · {SET_TR.get(cor, cor):14s}  mAP {B}{float(mp):.3f}{R0}  {float(ms):5.1f} ms")
    if not last:
        p(f"   {DIM}henüz yok{R0}")
    p("")
    # ---- summary per finished seed: clean and mean over corrupted
    p(f"{B}  ÖZET (şimdiye kadarki ölçümler; temiz / bozulmuş 6 kümenin ortalaması){R0}")
    agg = {}
    for s in (0, 1, 2):
        for (sd, cal, pre, cor, mp, ms) in seeds[s]["lines"]:
            agg.setdefault((cal, pre), {"clean": [], "cor": []})["clean" if cor == "clean" else "cor"].append(float(mp))
    names = {("clean", "none"): "1 INT8 temel", ("clean", "fixed"): "2 +medyan/CLAHE", ("mixed", "none"): "3 bozuk kalibrasyon",
             ("mixed", "fixed"): "4 ikisi birlikte", ("clean", "gated"): "5 +kapılı medyan", ("mixed", "gated"): "6 kalib.+kapılı"}
    for k, n in names.items():
        a = agg.get(k)
        if a:
            cl = sum(a["clean"]) / len(a["clean"]) if a["clean"] else float("nan")
            co = sum(a["cor"]) / len(a["cor"]) if a["cor"] else float("nan")
            p(f"   {n:20s} temiz {cl:.3f}   bozulmuş ort. {co:.3f}   ({len(a['clean']) + len(a['cor'])} ölçüm)")
    p("")
    # ---- system
    temp = sh("vcgencmd measure_temp").replace("temp=", "")
    thr = sh("vcgencmd get_throttled").replace("throttled=", "")
    load = os.getloadavg()[0]
    mem = sh("free -m | awk '/Mem:/{print $3\"/\"$2\" MB\"}'")
    if seeds_running(seeds):
        hailo = "Hailo-10H ölçümde"
    else:
        hailo = "Hailo-10H bağlı" if "HAILO10H" in sh("hailortcli fw-control identify 2>/dev/null") else "Hailo-10H yanıt vermedi"
    p(f"{B}  SİSTEM{R0}  Pi sıcaklık {temp} · kısma {thr} · yük {load:.2f} · bellek {mem} · {hailo}")
    p(f"          ölçüm başına ort. {run_s:.0f} s · PC durumu: {pc.get('time', 'henüz gelmedi')}")
    if final:
        p("")
        for l in (D / "final.txt").read_text().splitlines():
            p("  " + l)
    return out


def seeds_running(seeds):
    return any(0 < st["done"] < RUNS_PER_SEED and not st["finished"] for st in seeds.values())


def main():
    D.mkdir(parents=True, exist_ok=True)
    while True:
        seeds, pc, run_s, eta, final = compute()
        lines = draw(seeds, pc, run_s, eta, final)
        print("\033[2J\033[H" + "\n".join(lines), flush=True)
        t_end = time.time() + 120
        while time.time() < t_end:
            if not final:
                # countdown is on screen row 4, after "Kalan: "
                left = fmt_left(eta - time.time())
                print(f"\0337\033[4;1H  {B}Tahmini bitiş: {Y}{datetime.fromtimestamp(eta):%H:%M}{R0}   {B}Kalan: {Y}{left}{R0}   \0338", end="", flush=True)
            time.sleep(1)


if __name__ == "__main__":
    main()
