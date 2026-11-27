"""Pass 1: reduce a raw review file to per-(item, month) sufficient statistics.

Everything downstream (ICC, N*, window means/variances, cluster bootstrap,
drift calibration) is a function of (count, sum, sumsq) per item-month, so this
single pass replaces repeated scans of multi-GB files.
Output columns: item, month (year*12+month), cnt, s1 (sum), s2 (sum of squares).
"""
import json, sys, time, os
import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
kind = sys.argv[3] if len(sys.argv) > 3 else "amazon"
t0 = time.time()
items, months, ratings = [], [], []
with open(src, "rt", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if kind == "yelp":
            items.append(d["business_id"]); ratings.append(d["stars"])
            ds = d["date"]; months.append(int(ds[:4]) * 12 + int(ds[5:7]))
        else:
            items.append(d.get("parent_asin") or d.get("asin")); ratings.append(d["rating"])
            ts = d["timestamp"]
            months.append(ts)
df = pd.DataFrame({"item": items, "month": months, "r": np.asarray(ratings, dtype=np.float64)})
del items, months, ratings
if kind != "yelp":
    unit = "ms" if df["month"].max() > 1e11 else "s"
    dt = pd.to_datetime(df["month"], unit=unit)
    df["month"] = (dt.dt.year * 12 + dt.dt.month).astype(np.int32)
df["month"] = df["month"].astype(np.int32)
df["r2"] = df["r"] ** 2
g = df.groupby(["item", "month"], sort=False).agg(cnt=("r", "size"), s1=("r", "sum"), s2=("r2", "sum")).reset_index()
g["cnt"] = g["cnt"].astype(np.int32)
g.to_parquet(out, index=False)
print(f"{os.path.basename(src)}: {len(df):,} reviews -> {len(g):,} item-months, "
      f"{df['item'].nunique():,} items, months {df['month'].min()}..{df['month'].max()} ({time.time()-t0:.0f}s)")
