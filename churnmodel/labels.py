"""Grup bazlı churn etiketi.

Sabit "24 ay alım yok" kuralı yerine, müşterinin sipariş sayısı grubuna göre eşik:

    eşik(marka, grup) = geri dönen müşterilerin %95'inin döndüğü süre (en fazla 24 ay)

- Grup, gözlem anında (snapshot T) o markadaki toplam sipariş sayısıdır: 1 / 2-3 / 4-9 / 10+.
  (2019 öncesi geçmiş görünmez; eski müşterilerin sayısı eksik sayılır — left-censoring.)
- Eşik, siparişten sonraki bir sonraki siparişe kadar geçen sürelerden öğrenilir. Yalnızca
  `follow_months` (36 ay) boyunca takip edilebilen siparişler kullanılır; bu süre içinde geri
  gelmeyenler "dönmedi" sayılır ve yüzdeliğe girmez.
- Etiket: T itibarıyla aktif (son 24 ayda ≥1 sipariş) müşteri–marka ilişkisi için
  y = 1  ⇔  (T, T + eşik] aralığında o markadan hiç sipariş yok.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MONTH_DAYS = 30.44
GROUP_BINS = [0, 1, 3, 9, np.inf]
GROUP_LABELS = ["1", "2-3", "4-9", "10+"]


def _order_group(n: pd.Series) -> pd.Series:
    return pd.cut(n, GROUP_BINS, labels=GROUP_LABELS).astype(str)


def _individual_orders(tx: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    ind = customers.loc[customers.customer_type == "individual", "customer_id"]
    o = tx.loc[tx.customer_id.isin(ind), ["customer_id", "brand", "order_date"]]
    return o.sort_values(["brand", "customer_id", "order_date"], kind="stable")


def fit_thresholds(
    tx: pd.DataFrame,
    customers: pd.DataFrame,
    end: str | pd.Timestamp | None = None,
    q: float = 0.95,
    follow_months: int = 36,
    cap_months: float = 24.0,
) -> pd.DataFrame:
    """Marka × sipariş grubu eşiklerini öğren.

    `end`: kullanılacak son tarih (dahil). Eğitim snapshot'ına sızıntı olmasın istenirse
    eğitim kesim tarihi verilir; boşsa verinin sonu.
    """
    o = _individual_orders(tx, customers)
    end = pd.Timestamp(end) if end is not None else o.order_date.max()
    o = o[o.order_date <= end].copy()
    g = o.groupby(["brand", "customer_id"], sort=False)
    o["n"] = g.cumcount() + 1
    o["gap_m"] = (g.order_date.shift(-1) - o.order_date).dt.days / MONTH_DAYS

    last_start = end - pd.DateOffset(months=follow_months)
    o = o[o.order_date <= last_start]
    o["group"] = _order_group(o.n)
    returned = o[o.gap_m <= follow_months]

    thr = (
        returned.groupby(["brand", "group"]).gap_m.quantile(q).clip(upper=cap_months)
        .rename("threshold_months").reset_index()
    )
    stats = o.groupby(["brand", "group"]).agg(
        n_orders=("gap_m", "size"),
        return_rate=("gap_m", lambda s: (s <= follow_months).mean()),
    ).reset_index()
    thr = thr.merge(stats, on=["brand", "group"])
    thr["threshold_months"] = thr.threshold_months.round(1)
    # aşağı yuvarla: 24 ay = 730 gün, böylece veri sonundan tam 24 ay önceki snapshot etiketlenebilir
    thr["threshold_days"] = np.floor(thr.threshold_months * MONTH_DAYS).astype(int)
    thr.attrs.update(q=q, end=str(end.date()), follow_months=follow_months, cap_months=cap_months)
    return thr


def make_labels(
    tx: pd.DataFrame,
    customers: pd.DataFrame,
    snapshot: str | pd.Timestamp,
    thresholds: pd.DataFrame,
    active_months: int = 24,
) -> pd.DataFrame:
    """Bir snapshot için popülasyon ve 1/0 etiketi.

    Dönen sütunlar: customer_id, brand, snapshot, n_orders, group, last_order,
    threshold_days, label_end, churn (1/0).
    """
    T = pd.Timestamp(snapshot)
    o = _individual_orders(tx, customers)
    data_end = o.order_date.max()

    past = o[o.order_date <= T]
    pop = past.groupby(["customer_id", "brand"]).agg(
        n_orders=("order_date", "size"), last_order=("order_date", "max")
    ).reset_index()
    pop = pop[pop.last_order > T - pd.DateOffset(months=active_months)]
    pop["group"] = _order_group(pop.n_orders)
    pop = pop.merge(thresholds[["brand", "group", "threshold_days"]], on=["brand", "group"], how="left")
    pop["label_end"] = T + pd.to_timedelta(pop.threshold_days, unit="D")
    if (pop.label_end > data_end).any():
        raise ValueError(
            f"{T.date()} snapshot'ı etiketlenemez: en uzun eşik {pop.label_end.max().date()} "
            f"tarihine kadar veri istiyor, veri {data_end.date()}'de bitiyor."
        )

    fut = o[(o.order_date > T)].merge(pop[["customer_id", "brand", "label_end"]], on=["customer_id", "brand"])
    came_back = fut[fut.order_date <= fut.label_end][["customer_id", "brand"]].drop_duplicates()
    came_back["came_back"] = 1
    pop = pop.merge(came_back, on=["customer_id", "brand"], how="left")
    pop["churn"] = 1 - pop.pop("came_back").fillna(0).astype(int)
    pop.insert(2, "snapshot", T)
    return pop


def last_labelable_snapshot(tx: pd.DataFrame, thresholds: pd.DataFrame) -> pd.Timestamp:
    """En uzun eşiğe göre etiketlenebilen son snapshot (ay sonu)."""
    end = tx.order_date.max() - pd.Timedelta(days=int(thresholds.threshold_days.max()))
    return (end + pd.offsets.MonthEnd(0)) if end.is_month_end else (end - pd.offsets.MonthEnd(1))
