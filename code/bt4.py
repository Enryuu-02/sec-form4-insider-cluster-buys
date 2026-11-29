#!/usr/bin/env python3
"""bt4.py — uji hipotesis inti (cluster LEBIH BAIK dari single) tanpa bergantung
pilihan benchmark: selisih bulanan cluster-vs-single + sebaran ekor."""
import numpy as np
import pandas as pd
import bt

F4 = bt.F4


def monthly(df, col):
    x = df.dropna(subset=[col])
    return x.groupby(x.entry_date.str[:7])[col].mean()


if __name__ == "__main__":
    for tag, f in [("vs SPY", ("events_clusters.parquet", "events_singles.parquet", "x")),
                   ("vs median saham", ("events_clusters_med.parquet",
                                        "events_singles_med.parquet", "y"))]:
        fc, fs, p = f
        ec = pd.read_parquet(f"{F4}/out/{fc}")
        es = pd.read_parquet(f"{F4}/out/{fs}")
        print(f"\n== cluster - single, {tag} (bulanan, uji DiD)")
        for h in bt.HOR:
            diff = monthly(ec, f"{p}{h}") - monthly(es, f"{p}{h}")
            diff = diff.dropna()
            t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
            print(f"  {h}d selisih={diff.mean()*100:+5.2f}pp t={t:+5.2f} "
                  f"(n_bulan={len(diff)}, menang di {(diff>0).mean()*100:.0f}% bulan)")

    ec = pd.read_parquet(f"{F4}/out/events_clusters_med.parquet")
    es = pd.read_parquet(f"{F4}/out/events_singles_med.parquet")
    print("\n== sebaran excess (63d, vs median saham) — apakah edge = ekor?")
    for lab, df in (("cluster", ec), ("single", es)):
        x = df["y63"].dropna()
        q = x.quantile([.05, .25, .5, .75, .95]) * 100
        w = x.clip(x.quantile(.01), x.quantile(.99))
        print(f"  {lab}: mean={x.mean()*100:+.2f}% mean_winsor1%={w.mean()*100:+.2f}% "
              f"q05={q[.05]:+.1f} q25={q[.25]:+.1f} q50={q[.5]:+.1f} "
              f"q75={q[.75]:+.1f} q95={q[.95]:+.1f}")
