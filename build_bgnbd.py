"""Her snapshot ve marka için BG/NBD'yi yalnızca T'ye kadarki veriyle öğren; skorları kaydet.

    python build_bgnbd.py

Çıktılar:
    data/bgnbd_scores.parquet     snapshot × müşteri–marka: bg_p_alive, bg_p_churn, bg_exp_12m
    outputs/bgnbd_params.csv      öğrenilen parametreler (snapshot × marka)
"""
import time

import numpy as np
import pandas as pd

from churnmodel import bgnbd

t0 = time.time()
tx = pd.read_parquet("data/transactions.parquet", columns=["customer_id", "brand", "order_date"])
cust = pd.read_parquet("data/customers.parquet", columns=["customer_id", "customer_type"])
tx = tx[tx.customer_id.isin(cust.loc[cust.customer_type == "individual", "customer_id"])]
labels = pd.read_parquet("data/labels.parquet", columns=["customer_id", "brand", "snapshot", "threshold_days"])

scores, params = [], []
for T, lab in labels.groupby("snapshot"):
    s_all = bgnbd.summarize(tx, T)
    for brand, s in s_all.groupby("brand"):
        p = bgnbd.fit(s)                                   # tüm kohort (aktif olmayanlar dahil) → seçilim yanlılığı yok
        params.append(dict(snapshot=T.date(), brand=brand, **p))
        q = lab[lab.brand == brand].merge(s, on=["customer_id", "brand"], how="left")
        h = q.threshold_days.to_numpy() / bgnbd.MONTH_DAYS
        q["bg_p_alive"] = bgnbd.p_alive(q, p)
        q["bg_p_churn"] = bgnbd.p_no_purchase(q, p, h)     # etiketle aynı ufuk
        q["bg_exp_12m"] = bgnbd.expected_purchases(q, p, 12.0)
        scores.append(q[["customer_id", "brand", "snapshot", "bg_p_alive", "bg_p_churn", "bg_exp_12m"]])
        print(f"{T.date()} {brand}: r={p['r']:.2f} α={p['alpha']:.2f} a={p['a']:.2f} b={p['b']:.2f} "
              f"conv={p['converged']}  ({time.time()-t0:.0f} sn)")

pd.concat(scores, ignore_index=True).to_parquet("data/bgnbd_scores.parquet", index=False)
pd.DataFrame(params).round(4).to_csv("outputs/bgnbd_params.csv", index=False)
