#!/usr/bin/env python3
"""bt.py — backtest cluster buy Form 4.

Aturan entry: sinyal = tanggal FILING yang melengkapi cluster (bukan tanggal
trade). Entry = close hari bursa pertama SETELAH tanggal filing (T+1).
Return = close entry -> close entry+H hari bursa. Excess = return - SPY.

Output: tabel n/mean/median/t-stat per horizon, per tahun, per bucket.
"""
import json, os
import numpy as np
import pandas as pd

F4 = os.path.expanduser("~/trading/form4")
HOR = (21, 63)
COST = 0.002          # 20 bps round-trip (spread + komisi), asumsi konservatif


def load_prices():
    rows = []
    for line in open(os.path.join(F4, "out/prices.jsonl")):
        d = json.loads(line)
        for dt, px in d["px"]:
            rows.append((dt, d["ticker"], px))
    df = pd.DataFrame(rows, columns=["date", "ticker", "close"])
    df = df.drop_duplicates(["date", "ticker"])
    return df.pivot(index="date", columns="ticker", values="close").sort_index()


def tstat(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 3 or x.std(ddof=1) == 0:
        return 0.0
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def events(px, sig, bench="SPY", hor=HOR):
    cal = px.index
    pos = {d: i for i, d in enumerate(cal)}
    out = []
    for r in sig.itertuples():
        t = r.ticker
        if t not in px.columns or bench not in px.columns:
            continue
        i = cal.searchsorted(r.signal_date)
        if i >= len(cal) - 1 or i < 0:
            continue
        entry_d = cal[i + 1]                       # T+1 setelah filing
        p0 = px[t].get(entry_d)
        b0 = px[bench].get(entry_d)
        if not (p0 and b0 and p0 > 0):
            continue
        rec = {"ticker": t, "signal_date": r.signal_date, "entry_date": entry_d,
               "total_value": getattr(r, "total_value", np.nan),
               "n_insiders": getattr(r, "n_insiders", np.nan)}
        for h in hor:
            j = i + 1 + h
            if j >= len(cal):
                rec[f"r{h}"] = np.nan
                continue
            p1, b1 = px[t].get(cal[j]), px[bench].get(cal[j])
            rec[f"r{h}"] = (p1 / p0 - 1) if p1 and p1 > 0 else np.nan
            rec[f"x{h}"] = (p1 / p0 - b1 / b0) if p1 and p1 > 0 and b1 else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def summarize(res, label):
    print(f"\n== {label} | n={len(res)}")
    for h in HOR:
        for col, name in ((f"r{h}", f"{h}d"), (f"x{h}", f"{h}d excess")):
            x = res[col].dropna()
            if len(x) < 5:
                continue
            print(f"  {name:10} n={len(x):5} mean={x.mean()*100:+6.2f}% "
                  f"median={x.median()*100:+6.2f}%  t={tstat(x):+5.2f}  "
                  f"positif={(x>0).mean()*100:4.1f}%  net(cost)={(x.mean()-COST)*100:+6.2f}%")


if __name__ == "__main__":
    px = load_prices()
    assert "SPY" in px.columns, "SPY belum terunduh — benchmark wajib ada"
    print("harga:", px.shape, px.index[0], "->", px.index[-1])
    c = pd.read_parquet(os.path.join(F4, "out/clusters.parquet"))
    s = pd.read_parquet(os.path.join(F4, "out/singles.parquet"))
    c = c[c.ticker.ne("NONE")].copy()
    s = s[s.ticker.ne("NONE")].copy()
    c["signal_date"] = c.signal_date.dt.strftime("%Y-%m-%d")
    s = s.rename(columns={"filed_d": "signal_date"})
    s["signal_date"] = s.signal_date.dt.strftime("%Y-%m-%d")

    ec = events(px, c)
    es = events(px, s)
    ec.to_parquet(os.path.join(F4, "out/events_clusters.parquet"), index=False)
    es.to_parquet(os.path.join(F4, "out/events_singles.parquet"), index=False)

    print(f"cluster: {len(c)} -> {len(ec)} punya harga "
          f"({len(ec)/max(len(c),1)*100:.0f}%) | singles: {len(s)} -> {len(es)}")
    summarize(ec, "CLUSTER (>=2 insider, 10 hari)")
    summarize(es, "BASELINE: single purchase")

    m = {h: (ec[f"x{h}"].mean(), es[f"x{h}"].mean()) for h in HOR}
    print("\nselisih cluster - single (excess):",
          {f"{h}d": round((a - b) * 100, 2) for h, (a, b) in m.items()}, "poin persen")

    ec["year"] = ec.entry_date.str[:4]
    print("\nper tahun (excess 63d):")
    print(ec.groupby("year")["x63"].agg(["count", "mean", "median"])
            .assign(mean=lambda d: (d["mean"] * 100).round(2),
                    median=lambda d: (d["median"] * 100).round(2)).to_string())

    ec["bucket"] = pd.cut(ec.total_value, [0, 1e5, 1e6, 1e12],
                          labels=["<$100k", "$100k-1M", ">$1M"])
    print("\nper ukuran cluster (excess 63d, %):")
    print(ec.groupby("bucket", observed=True)["x63"]
            .agg(["count", "mean", "median"]).mul([1, 100, 100]).round(2).to_string())
    print("\nper jumlah insider (excess 63d, %):")
    ec["grp"] = np.where(ec.n_insiders >= 4, "4+", ec.n_insiders.astype(str))
    print(ec.groupby("grp")["x63"].agg(["count", "mean", "median"])
            .mul([1, 100, 100]).round(2).to_string())
