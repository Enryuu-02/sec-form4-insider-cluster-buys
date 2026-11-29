#!/usr/bin/env python3
"""bt5.py — pertanyaan INVESTASI, bukan trading: kalau sinyal cluster dibeli
lalu DIPEGANG bertahun-tahun, hasilnya bagaimana?

Horizon: 1 tahun (252 hari bursa), 3 tahun (756), dan "pegang sampai akhir data".
Dibandingkan dengan SPY (beli-index pasif) DAN median saham universe (beli saham biasa).
Yang penting bukan return absolut (pasar AS naik → hampir semua naik) tapi
selisihnya vs beli-index, dan berapa yang kalah.
"""
import numpy as np
import pandas as pd
import bt
from bt3 import typical_return

F4 = bt.F4
H = {"1y": 252, "3y": 756, "akhir": None}


def run(df, px, label):
    C = px.div(px.iloc[0])
    cal = px.index
    spy = px["SPY"]
    cache, rows = {}, []
    for r in df.itertuples():
        t = r.ticker
        if t not in px.columns:
            continue
        i = cal.searchsorted(r.signal_date)
        if i >= len(cal) - 1:
            continue
        i0 = i + 1                      # entry = close hari bursa setelah filing
        p0, b0 = px[t].get(cal[i0]), spy.get(cal[i0])
        if not (p0 and p0 > 0 and b0):
            continue
        for lab, h in H.items():
            j = len(cal) - 1 if h is None else i0 + h
            if j >= len(cal):
                continue
            p1, b1 = px[t].get(cal[j]), spy.get(cal[j])
            if not (p1 and p1 > 0 and b1):
                continue
            key = (i0, j)
            if key not in cache:
                cache[key] = typical_return(C, i0, j)
            years = max((j - i0) / 252, 0.05)
            rows.append({"entry_date": cal[i0], "hor": lab, "years": years,
                         "r": p1 / p0 - 1, "spy": b1 / b0 - 1, "med": cache[key]})
    d = pd.DataFrame(rows)
    d["x_spy"] = d.r - d.spy
    d["x_med"] = d.r - d.med
    d["cagr"] = (1 + d.r).clip(lower=1e-9).pow(1 / d.years) - 1
    d["spy_cagr"] = (1 + d.spy).clip(lower=1e-9).pow(1 / d.years) - 1

    print(f"\n== {label} — BELI & PEGANG")
    for lab in H:
        x = d[d.hor == lab].dropna(subset=["x_spy"])
        if len(x) < 5:
            continue
        m = x.groupby(x.entry_date.str[:7])["x_spy"].mean()
        t = m.mean() / (m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 2 else 0
        print(f"  {lab:6} n={len(x):5d} thn={x.years.mean():.1f}  "
              f"return saham mean={x.r.mean()*100:+6.1f}% median={x.r.median()*100:+6.1f}% | "
              f"SPY {x.spy.mean()*100:+6.1f}%")
        print(f"         CAGR saham {x.cagr.median()*100:+5.1f}% vs SPY {x.spy_cagr.median()*100:+5.1f}% "
              f"| absolut positif {(x.r>0).mean()*100:.0f}% | kalah dari SPY {(x.x_spy<0).mean()*100:.0f}%")
        print(f"         excess vs SPY: mean={x.x_spy.mean()*100:+5.2f}% t_bulanan={t:+5.2f} "
              f"| vs median saham mean={x.x_med.mean()*100:+5.2f}% "
              f"median={x.x_med.median()*100:+5.2f}%")
    return d


if __name__ == "__main__":
    px = bt.load_prices()
    c = pd.read_parquet(f"{F4}/out/clusters.parquet")
    s = pd.read_parquet(f"{F4}/out/singles.parquet")
    c = c[c.ticker.ne("NONE")].copy()
    s = s[s.ticker.ne("NONE")].copy()
    c["signal_date"] = c.signal_date.dt.strftime("%Y-%m-%d")
    s = s.rename(columns={"filed_d": "signal_date"})
    s["signal_date"] = s.signal_date.dt.strftime("%Y-%m-%d")

    dc = run(c, px, "CLUSTER")
    ds = run(s, px, "SINGLE")
    dc.to_parquet(f"{F4}/out/hold_clusters.parquet", index=False)
    ds.to_parquet(f"{F4}/out/hold_singles.parquet", index=False)

    print("\n== kalah dari SPY per tahun entry (hold sampai akhir, %)")
    x = dc[dc.hor == "akhir"].copy()
    x["year"] = x.entry_date.str[:4]
    print(x.groupby("year").apply(
        lambda g: pd.Series({"n": len(g), "mean_r": g.r.mean() * 100,
                             "mean_x_spy": g.x_spy.mean() * 100,
                             "kalah_%": (g.x_spy < 0).mean() * 100}), include_groups=False
    ).round(1).to_string())
