#!/usr/bin/env python3
"""extract.py — ZIP Form 3/4/5 -> satu parquet pembelian open-market (kode P).

Kolom hasil: acc, filed, trade_date, ticker, issuer_cik, issuer, owner_cik,
owner, title, shares, price, value.
"""
import glob, os, zipfile
import pandas as pd

RAW = os.path.expanduser("~/trading/form4/raw")
OUT = os.path.expanduser("~/trading/form4/out/purchases.parquet")
COLS = {"SUBMISSION": ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK",
                      "ISSUERNAME", "ISSUERTRADINGSYMBOL"],
        "REPORTINGOWNER": ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME",
                           "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"],
        "NONDERIV_TRANS": ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
                           "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"]}


def read(zf, name):
    with zf.open(name + ".tsv") as f:
        return pd.read_csv(f, sep="\t", usecols=COLS[name], dtype=str, quoting=3,
                           on_bad_lines="skip", low_memory=False)


def main():
    frames = []
    for zp in sorted(glob.glob(os.path.join(RAW, "*_form345.zip"))):
        try:
            zf = zipfile.ZipFile(zp)
        except zipfile.BadZipFile:
            print("skip rusak:", zp)
            continue
        sub, own, tr = read(zf, "SUBMISSION"), read(zf, "REPORTINGOWNER"), read(zf, "NONDERIV_TRANS")
        sub = sub[sub.DOCUMENT_TYPE.fillna("").str.startswith("4")]
        tr = tr[(tr.TRANS_CODE == "P") & (tr.TRANS_ACQUIRED_DISP_CD == "A")]
        m = (tr.merge(sub, on="ACCESSION_NUMBER", how="inner")
               .merge(own, on="ACCESSION_NUMBER", how="inner"))
        for c in ("TRANS_SHARES", "TRANS_PRICEPERSHARE"):
            m[c] = pd.to_numeric(m[c], errors="coerce")
        m = m[m.TRANS_SHARES > 0].drop(columns=["TRANS_CODE", "TRANS_ACQUIRED_DISP_CD"])
        frames.append(m)
        print(os.path.basename(zp), len(m), flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.columns = ["acc", "trade_date", "shares", "price", "filed", "doc", "issuer_cik",
                  "issuer", "ticker", "owner_cik", "owner", "rel", "title"]
    df["filed"] = pd.to_datetime(df.filed, errors="coerce").dt.strftime("%Y%m%d")
    df["trade_date"] = pd.to_datetime(df.trade_date, format="mixed", errors="coerce").dt.strftime("%Y-%m-%d")
    df["value"] = (df.shares * df.price).round()
    df = df.drop_duplicates(["acc", "owner_cik", "trade_date", "shares", "price"])
    df.to_parquet(OUT, index=False)
    print("TOTAL", len(df), "->", OUT)
    print(df.filed.str[:4].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
