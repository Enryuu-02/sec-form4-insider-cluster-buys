#!/usr/bin/env python3
"""bt2.py — dua koreksi metodologis atas bt.py (jalan setelah bt.py).

1) Benchmark equal-weight universe (semua 1.380 ticker yang kita punya harga)
   selain SPY. Alasan: 73% cluster punya harga → yang hilang = emiten non-Nasdaq/
   kecil; membandingkan small-cap ke SPY mencampur sinyal insider dengan faktor
   ukuran (SPY 2022-26 sangat kuat vs small cap).
2) t-stat terklaster per bulan entry (Fama-MacBeth). Event tumpang tindih
   (banyak entry di tanggal sama, horizon 63 hari) → t naif di bt.py terlalu besar.
3) Bias koverase: distribusi nilai cluster yang punya vs tidak punya harga.
"""
import numpy as np
import pandas as pd
import bt

F4 = bt.F4
HOR = bt.HOR


def mb_t(df, col):
    """mean + t dari rata-rata bulanan (entry month) — tahan terhadap overlap."""
    x = df.dropna(subset=[col])
    m = x.groupby(x.entry_date.str[:7])[col].mean()
    if len(m) < 3 or m.std(ddof=1) == 0:
        return 0.0, 0.0, len(m)
    return m.mean() * 100, m.mean() / (m.std(ddof=1) / np.sqrt(len(m))), len(m)


if __name__ == "__main__":
    c = pd.read_parquet(f"{F4}/out/clusters.parquet")
    s = pd.read_parquet(f"{F4}/out/singles.parquet")
    c = c[c.ticker.ne("NONE")].copy()
    s = s[s.ticker.ne("NONE")].copy()
    c["signal_date"] = c.signal_date.dt.strftime("%Y-%m-%d")
    s = s.rename(columns={"filed_d": "signal_date"})
    s["signal_date"] = s.signal_date.dt.strftime("%Y-%m-%d")

    px = bt.load_prices()
    # benchmark "saham biasa": median return harian universe (tahan outlier split
    # yang belum disesuaikan; mean meledak +285.877% karena artefak harga)
    rets = px.pct_change(fill_method=None)
    px["EW"] = (1 + rets.median(axis=1).fillna(0)).cumprod()
    print(f"kualitas harga: median |ret| harian = {rets.abs().median().median()*100:.2f}%; "
          f"hari dengan median ret > 5% = {(rets.median(axis=1) > .05).sum()}")

    ec = pd.read_parquet(f"{F4}/out/events_clusters.parquet")
    es = pd.read_parquet(f"{F4}/out/events_singles.parquet")
    ece = bt.events(px, c, bench="EW")
    ese = bt.events(px, s, bench="EW")

    print(f"universe EW: {px['EW'].iloc[0]:.1f} -> {px['EW'].iloc[-1]:.1f} "
          f"({(px['EW'].iloc[-1]/px['EW'].iloc[0]-1)*100:+.0f}%) "
          f"| SPY {px['SPY'].iloc[0]:.1f} -> {px['SPY'].iloc[-1]:.1f} "
          f"({(px['SPY'].iloc[-1]/px['SPY'].iloc[0]-1)*100:+.0f}%)")

    print("\n== EXCESS vs EW universe (t naif | t bulanan)")
    for lab, df, col in [("cluster 21d", ece, "x21"), ("cluster 63d", ece, "x63"),
                         ("single  21d", ese, "x21"), ("single  63d", ese, "x63")]:
        x = df[col].dropna()
        mm, tt, nm = mb_t(df, col)
        print(f"  {lab}: n={len(x):5d} mean={x.mean()*100:+6.2f}% "
              f"median={x.median()*100:+6.2f}% t_naif={bt.tstat(x):+5.2f} | "
              f"bulanan mean={mm:+6.2f}% t={tt:+5.2f} (n_bulan={nm}) "
              f"net(cost)={(x.mean()-bt.COST)*100:+6.2f}%")

    print("\n== CLUSTER vs SPY — t bulanan (pembanding bt_report)")
    for col in ("x21", "x63"):
        mm, tt, nm = mb_t(ec, col)
        print(f"  {col}: bulanan mean={mm:+6.2f}% t={tt:+5.2f} (n_bulan={nm})")

    # bias koverase: siapa yang hilang
    have = set(ec.ticker)
    c["punya_harga"] = c.ticker.isin(have)
    print(f"\n== BIAS KOVERASE: {c.punya_harga.mean()*100:.0f}% cluster punya harga")
    c["bucket"] = pd.cut(c.total_value, [0, 1e5, 1e6, 1e12],
                         labels=["<$100k", "$100k-1M", ">$1M"])
    print(pd.crosstab(c.bucket, c.punya_harga, normalize="index").round(3).to_string())
    print("porsi cluster per bucket (yang punya harga):",
          c[c.punya_harga].bucket.value_counts(normalize=True).round(3).to_dict())
