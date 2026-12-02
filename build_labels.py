"""Churn eşiklerini öğren ve snapshot'lara etiket üret.

    python build_labels.py

Çıktılar:
    outputs/churn_thresholds.csv   marka × sipariş grubu eşikleri
    data/labels.parquet            snapshot × müşteri–marka etiketleri
    outputs/label_report.txt       churn oranları (yeni tanım vs sabit 24 ay)
"""
from pathlib import Path

import pandas as pd

from churnmodel.labels import fit_thresholds, last_labelable_snapshot, make_labels

tx = pd.read_parquet("data/transactions.parquet", columns=["customer_id", "brand", "order_date"])
customers = pd.read_parquet("data/customers.parquet", columns=["customer_id", "customer_type"])

thr = fit_thresholds(tx, customers)
Path("outputs").mkdir(exist_ok=True)
thr.to_csv("outputs/churn_thresholds.csv", index=False)

last = last_labelable_snapshot(tx, thr)
snapshots = pd.date_range("2021-04-30", last, freq="6ME")
labels = pd.concat([make_labels(tx, customers, s, thr) for s in snapshots], ignore_index=True)
labels.to_parquet("data/labels.parquet", index=False)

# karşılaştırma: sabit 24 ay
fixed = thr.assign(threshold_days=730)
fixed_rates = pd.concat(
    [make_labels(tx, customers, s, fixed) for s in snapshots if s <= tx.order_date.max() - pd.DateOffset(months=24)]
).groupby(["snapshot", "brand"]).churn.mean().unstack()

lines = [
    f"== Eşikler (q={thr.attrs['q']}, takip {thr.attrs['follow_months']} ay, üst sınır {thr.attrs['cap_months']} ay, "
    f"veri sonu {thr.attrs['end']}) ==",
    thr.to_string(index=False),
    "",
    f"Etiketlenebilen son snapshot: {last.date()}",
    "",
    "== Churn oranı — grup bazlı eşik ==",
    labels.groupby(["snapshot", "brand"]).churn.mean().unstack().round(3).to_string(),
    "",
    "== Churn oranı — sabit 24 ay (karşılaştırma) ==",
    fixed_rates.round(3).to_string(),
    "",
    "== Grup bazında churn oranı ve popülasyon (tüm snapshot'lar) ==",
    labels.groupby(["brand", "group"]).agg(churn=("churn", "mean"), n=("churn", "size")).round(3).to_string(),
]
report = "\n".join(lines)
Path("outputs/label_report.txt").write_text(report)
print(report)
