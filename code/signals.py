#!/usr/bin/env python3
"""signals.py — cluster buy point-in-time dari purchases.parquet.

Aturan (sama dengan form4_scan.py clusters, tapi tanpa lookahead):
  * transaksi kode P, harga wajar, filing <= 30 hari setelah trade
  * cluster = >=2 insider BERBEDA di emiten sama, trade_date dalam 10 hari
  * sinyal baru "diketahui" pada tanggal filing yang MELENGKAPI cluster
    (filing kedua dst), entry = hari bursa berikutnya.

Output: out/clusters.parquet + out/singles.parquet
"""
import os
import numpy as np
import pandas as pd

F4 = os.path.expanduser("~/trading/form4")
WINDOW = 10          # hari kalender, sama dengan default scanner
DEDUPE = 30          # satu sinyal per emiten per 30 hari


def load():
    df = pd.read_parquet(os.path.join(F4, "out/purchases.parquet"))
    df = df[(df.price > 0) & (df.price < 100000) & (df.shares > 0)]
    df = df[(df.value <= 1e9) & df.ticker.notna() & (df.ticker != "")]
    df["owner"] = df.owner.fillna("(tanpa nama)")
    df["title"] = df.title.fillna("")
    df["filed_d"] = pd.to_datetime(df.filed, format="%Y%m%d", errors="coerce")
    df["trade_d"] = pd.to_datetime(df.trade_date, errors="coerce")
    df = df.dropna(subset=["filed_d", "trade_d"])
    gap = (df.filed_d - df.trade_d).dt.days
    df = df[(gap >= 0) & (gap <= 30)]
    # satu baris per (filing, insider) — beberapa transaksi P dalam satu form digabung
    g = (df.groupby(["acc", "issuer_cik", "owner_cik"], as_index=False)
           .agg(filed_d=("filed_d", "max"), trade_d=("trade_d", "min"),
                ticker=("ticker", "first"), issuer=("issuer", "first"),
                owner=("owner", "first"), title=("title", "first"),
                value=("value", "sum"), shares=("shares", "sum")))
    return g.sort_values("filed_d").reset_index(drop=True)


def build(g):
    """Iterasi menurut tanggal filing -> tandai cluster saat insider ke-2 muncul."""
    last_fire = {}
    clusters, used_keys = [], set()
    g = g.assign(key=g.acc + "|" + g.owner_cik)
    for iss, grp in g.groupby("issuer_cik", sort=False):
        rows = grp.sort_values("filed_d").to_dict("records")
        used = set()                      # indeks lokal per emiten (bukan global)
        for i, r in enumerate(rows):
            if i in used:
                continue
            # cari filing lain (sudah publik, filed <= r) oleh insider berbeda,
            # trade_date dalam +/- WINDOW hari
            peers = [j for j in range(i)
                     if rows[j]["owner"] != r["owner"]
                     and abs((rows[j]["trade_d"] - r["trade_d"]).days) <= WINDOW
                     and rows[j]["filed_d"] <= r["filed_d"]]
            if not peers:
                continue
            prev = last_fire.get(iss)
            if prev is not None and (r["filed_d"] - prev).days < DEDUPE:
                continue
            group = [j for j in range(len(rows))
                     if abs((rows[j]["trade_d"] - r["trade_d"]).days) <= WINDOW
                     and rows[j]["filed_d"] <= r["filed_d"]]
            ins = {rows[j]["owner"] for j in group}
            forms = {rows[j]["acc"] for j in group}
            # >=2 insider DAN >=2 filing terpisah: joint filer (Berkshire+Buffett,
            # PIF+Ayar) bukan cluster, mereka satu keputusan ekonomi.
            if len(ins) < 2 or len(forms) < 2:
                continue
            used.update(group)
            used_keys.update(rows[j]["key"] for j in group)
            last_fire[iss] = r["filed_d"]
            clusters.append({
                "issuer_cik": iss, "ticker": r["ticker"], "issuer": r["issuer"],
                "signal_date": r["filed_d"], "n_insiders": len(ins),
                "total_value": sum(rows[j]["value"] for j in group),
                "insiders": "; ".join(sorted(ins)),
                "titles": "; ".join(sorted({rows[j]["title"] or "" for j in group})),
            })
    c = pd.DataFrame(clusters)
    singles = g[~g.key.isin(used_keys)].drop(columns="key").copy()  # baseline: bukan cluster
    return c, singles


if __name__ == "__main__":
    g = load()
    print("purchase-filings (per filing x insider):", len(g), "| emiten:", g.issuer_cik.nunique())
    c, singles = build(g)
    c.to_parquet(os.path.join(F4, "out/clusters.parquet"), index=False)
    singles.to_parquet(os.path.join(F4, "out/singles.parquet"), index=False)
    print("cluster signals:", len(c), "| singles:", len(singles))
    print(c.signal_date.dt.year.value_counts().sort_index().to_string())
    print("\nnilai cluster (juta USD):")
    print((c.total_value / 1e6).describe().round(2).to_string())
    print("\ntop 10:")
    print(c.sort_values("total_value", ascending=False)
           .head(10)[["signal_date", "ticker", "issuer", "n_insiders", "total_value"]]
           .assign(total_value=lambda x: (x.total_value / 1e6).round(1)).to_string(index=False))
