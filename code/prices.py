#!/usr/bin/env python3
"""prices.py — close harian dari API Nasdaq (Yahoo memblokir IP VPS).

Resume-able: out/prices.jsonl; jalankan ulang = lanjut.
Session + 8 thread (TLS handshake per request = lambat kalau tanpa session).
"""
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pandas as pd

F4 = os.path.expanduser("~/trading/form4")
OUT = os.path.join(F4, "out/prices.jsonl")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
START, END = "2021-06-01", "2026-11-28"
_local = threading.local()
lock = threading.Lock()


def sess():
    if not hasattr(_local, "s"):
        s = requests.Session()
        s.headers.update({"User-Agent": UA, "Accept": "application/json"})
        _local.s = s
    return _local.s


def get(t):
    for cls in (("stocks",) if t != "SPY" else ("stocks", "etf")):
        u = (f"https://api.nasdaq.com/api/quote/{t}/historical?assetclass={cls}"
             f"&fromdate={START}&todate={END}&limit=9999")
        try:
            d = sess().get(u, timeout=12).json()
        except Exception:
            continue
        rows = ((d.get("data") or {}).get("tradesTable") or {}).get("rows") or []
        out = []
        for x in rows:
            try:
                out.append([time.strftime("%Y-%m-%d", time.strptime(x["date"], "%m/%d/%Y")),
                            float(x["close"].replace("$", "").replace(",", ""))])
            except Exception:
                continue
        if out:
            return out
    return []


def main():
    c = pd.read_parquet(os.path.join(F4, "out/clusters.parquet"))
    s = pd.read_parquet(os.path.join(F4, "out/singles.parquet"))
    tick = {t for t in set(c.ticker) | set(s.ticker) if t and t != "NONE"}
    todo = sorted(tick | {"SPY"} | {x for x in sys.argv[1:] if not x.startswith("-")})
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                done.add(json.loads(line)["ticker"])
            except Exception:
                pass
    todo = [t for t in todo if t not in done]
todo.sort(key=lambda t: (t != "SPY", t))
    print(f"{len(done)} sudah ada, {len(todo)} tersisa", flush=True)
    ok = fail = 0
    with open(OUT, "a") as f, ThreadPoolExecutor(16) as ex:
        futs = {ex.submit(get, t): t for t in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            t = futs[fu]
            try:
                px = fu.result()
            except Exception:
                px = []
            if px:
                with lock:
                    f.write(json.dumps({"ticker": t, "px": px}) + "\n")
                ok += 1
            else:
                fail += 1
            if i % 200 == 0:
                with lock:
                    f.flush()
                print(f"{i}/{len(todo)} ok={ok} gagal={fail}", flush=True)
    print(f"selesai ok={ok} gagal={fail}")


if __name__ == "__main__":
    main()
