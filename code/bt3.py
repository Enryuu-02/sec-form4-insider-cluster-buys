#!/usr/bin/env python3
"""bt3.py — benchmark "saham biasa" yang benar: median total return universe
pada JENDELA IDENTIK dengan event (entry → exit), bukan indeks yang di-compound
dari return harian (median harian → drag turun; mean harian → artefak split).

Juga: t bulanan (tahan overlap) untuk excess ini.
"""
import numpy as np
import pandas as pd
import bt

F4 = bt.F4


def typical_return(C, i, j):
    """median total return seluruh universe dari baris i ke j."""
    a, b = C.iloc[i], C.iloc[j]
    r = (b / a - 1).replace([np.inf, -np.inf], np.nan).dropna()
    return r.median() if len(r) > 100 else np.nan


def run(df, px, label):
    C = px.div(px.iloc[0])
    cal = px.index
    pos = {d: k for k, d in enumerate(cal)}
    cache = {}
    recs = []
    for r in df.itertuples():
        if r.ticker not in px.columns:
            continue
        i = cal.searchsorted(r.signal_date)
        if i >= len(cal) - 1:
            continue
        rec = {"ticker": r.ticker, "entry_date": cal[i + 1]}
        p0 = px[r.ticker].iloc[i + 1] if False else px[r.ticker].get(cal[i + 1])
        for h in bt.HOR:
            j = i + 1 + h
            if j >= len(cal) or not (p0 and p0 > 0):
                rec[f"y{h}"] = np.nan
                continue
            p1 = px[r.ticker].get(cal[j])
            if not (p1 and p1 > 0):
                rec[f"y{h}"] = np.nan
                continue
            key = (i + 1, j)
            if key not in cache:
                cache[key] = typical_return(C, i + 1, j)
            rec[f"y{h}"] = p1 / p0 - 1 - cache[key]
        recs.append(rec)
    out = pd.DataFrame(recs)
    print(f"\n== {label} — excess vs MEDIAN saham universe (jendela identik)")
    for h in bt.HOR:
        x = out[f"y{h}"].dropna()
        m = x.groupby(out.entry_date.str[:7]).mean()
        t = m.mean() / (m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 2 else 0
        print(f"  {h}d n={len(x):5d} mean={x.mean()*100:+6.2f}% median={x.median()*100:+6.2f}% "
              f"t_naif={bt.tstat(x):+5.2f} t_bulanan={t:+5.2f} (n_bulan={len(m)}) "
              f"positif={(x>0).mean()*100:4.1f}% net={(x.mean()-bt.COST)*100:+6.2f}%")
    return out


if __name__ == "__main__":
    px = bt.load_prices()
    C = px.div(px.iloc[0])
    tot = (C.iloc[-1] - 1).dropna()
    print(f"jendela: {px.index[0]} -> {px.index[-1]}")
    print(f"total return: SPY {tot.get('SPY', np.nan)*100:+.0f}% | "
          f"median saham {tot.median()*100:+.0f}% | mean (clip) "
          f"{tot.clip(-0.99, 20).mean()*100:+.0f}% | n_ticker={len(tot)}")

    c = pd.read_parquet(f"{F4}/out/clusters.parquet")
    s = pd.read_parquet(f"{F4}/out/singles.parquet")
    c = c[c.ticker.ne("NONE")].copy()
    s = s[s.ticker.ne("NONE")].copy()
    c["signal_date"] = c.signal_date.dt.strftime("%Y-%m-%d")
    s = s.rename(columns={"filed_d": "signal_date"})
    s["signal_date"] = s.signal_date.dt.strftime("%Y-%m-%d")

    oc = run(c, px, "CLUSTER")
    os_ = run(s, px, "SINGLE")
    oc.to_parquet(f"{F4}/out/events_clusters_med.parquet", index=False)
    os_.to_parquet(f"{F4}/out/events_singles_med.parquet", index=False)

    oc["year"] = oc.entry_date.str[:4]
    print("\nper tahun (excess 63d vs median saham, %):")
    print(oc.groupby("year")["y63"].agg(["count", "mean", "median"])
          .assign(mean=lambda d: (d["mean"] * 100).round(2),
                  median=lambda d: (d["median"] * 100).round(2)).to_string())
