"""Etiketlenmiş snapshot'lar için özellik tablosu üret.

    python build_features.py           # önce build_labels.py çalışmış olmalı

Çıktı: data/features.parquet  (özellikler + churn etiketi, snapshot × müşteri–marka)
"""
import time

import pandas as pd

from churnmodel.features import build_features, prepare

t0 = time.time()
tx = pd.read_parquet("data/transactions.parquet")
customers = pd.read_parquet("data/customers.parquet")
segments = pd.read_parquet("data/segment_history.parquet")
stores = pd.read_parquet("data/stores.parquet")
labels = pd.read_parquet("data/labels.parquet")

t = prepare(tx, customers)
parts = []
for s in sorted(labels.snapshot.unique()):
    f = build_features(t, customers, segments, stores, s)
    lab = labels[labels.snapshot == s][["customer_id", "brand", "group", "churn"]]
    m = f.merge(lab, on=["customer_id", "brand"], how="inner", validate="1:1")
    assert len(m) == len(lab) == len(f), (s, len(f), len(lab), len(m))
    parts.append(m)
    print(f"{pd.Timestamp(s).date()}: {len(m):,} satır, churn %{m.churn.mean()*100:.1f}  ({time.time()-t0:.0f} sn)")

out = pd.concat(parts, ignore_index=True)
out.to_parquet("data/features.parquet", index=False)
print(f"data/features.parquet: {out.shape[0]:,} satır × {out.shape[1]} sütun")
