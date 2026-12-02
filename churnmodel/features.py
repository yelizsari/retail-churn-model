"""Snapshot tabanlı özellikler (leakage'sız).

Her (müşteri, marka, snapshot T) satırı için yalnızca T ve öncesindeki veriden özellik üretir.
Etiket tablosuyla (`labels.make_labels`) aynı popülasyonu kullanır: T'de aktif bireysel ilişkiler.

Tutarlar **reel TL (2025 fiyatlarıyla)**: nominal tutar / o ayın fiyat endeksi × 2025 ort. endeksi.
Endeks dış bir enflasyon serisi gibi config'deki yıllık fiyat artışı varsayımından gelir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from churnsim import Config
from churnsim.calendar import build_calendar

DAY = pd.Timedelta(days=1)
SALE_MONTHS = (1, 7)


# --------------------------------------------------------------------------- hazırlık
def prepare(tx: pd.DataFrame, customers: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """İşlemlere reel tutar ve yardımcı sütunlar ekle (bir kez çalışır)."""
    cal = build_calendar(cfg or Config())
    idx = pd.Series(cal.price_index, index=cal.months)
    base = idx[idx.index.year == 2025].mean()
    ind = customers.loc[customers.customer_type == "individual", "customer_id"]
    t = tx[tx.customer_id.isin(ind)].copy()
    defl = base / idx.reindex(t.order_date.dt.to_period("M")).to_numpy()
    t["net_real"] = t.net_amount * defl
    t["ret_real"] = t.returned_amount * defl
    t["is_online"] = t.channel.eq("online")
    t["is_disc"] = t.campaign_discount_rate.gt(0)
    t["is_sale_month"] = t.order_date.dt.month.isin(SALE_MONTHS)
    return t.sort_values(["customer_id", "brand", "order_date"], kind="stable")


def _segment_at(seg: pd.DataFrame, T: pd.Timestamp) -> pd.DataFrame:
    s = seg[(seg.valid_from <= T) & (seg.valid_to >= T)]
    return s[["customer_id", "brand", "segment"]].drop_duplicates(["customer_id", "brand"], keep="last")


# --------------------------------------------------------------------------- ana fonksiyon
def build_features(
    t: pd.DataFrame,
    customers: pd.DataFrame,
    segments: pd.DataFrame,
    stores: pd.DataFrame,
    snapshot: str | pd.Timestamp,
    active_months: int = 24,
) -> pd.DataFrame:
    T = pd.Timestamp(snapshot)
    p = t[t.order_date <= T]
    key = ["customer_id", "brand"]

    # popülasyon: son 24 ayda alımı olanlar
    last = p.groupby(key).order_date.max()
    active = last[last > T - pd.DateOffset(months=active_months)].index
    p = p.set_index(key).loc[active].reset_index()
    g = p.groupby(key, sort=False)

    days_ago = (T - p.order_date) / DAY
    w = {m: days_ago <= m * 30.44 for m in (3, 6, 12, 24)}
    prev12 = (days_ago > 365.25) & (days_ago <= 730.5)

    f = g.agg(
        first_order=("order_date", "min"),
        last_order=("order_date", "max"),
        n_orders=("order_id", "size"),
        n_active_months=("order_date", lambda s: s.dt.to_period("M").nunique()),
        net_real_total=("net_real", "sum"),
        avg_items=("n_items", "mean"),
        disc_share=("is_disc", "mean"),
        avg_campaign_disc=("campaign_discount_rate", "mean"),
        sale_month_share=("is_sale_month", "mean"),
        online_share=("is_online", "mean"),
        n_stores=("store_id", "nunique"),
        n_categories=("category", "nunique"),
        return_order_share=("is_returned", "mean"),
        ret_real_total=("ret_real", "sum"),
        card_disc_last=("card_discount_rate", "last"),
    )

    # pencere bazlı sayımlar ve tutarlar
    for m, mask in w.items():
        f[f"orders_{m}m"] = mask.groupby([p.customer_id, p.brand]).sum()
        f[f"net_real_{m}m"] = p.net_real.where(mask, 0).groupby([p.customer_id, p.brand]).sum()
    f["orders_prev12m"] = prev12.groupby([p.customer_id, p.brand]).sum()
    f["net_real_prev12m"] = p.net_real.where(prev12, 0).groupby([p.customer_id, p.brand]).sum()

    # alımlar arası süreler
    gap = g.order_date.diff() / DAY
    gs = gap.groupby([p.customer_id, p.brand])
    f["gap_mean_days"] = gs.mean()
    f["gap_std_days"] = gs.std()
    f["gap_last_days"] = gs.last()
    f = f.reset_index()

    # türetilmiş
    f["recency_days"] = (T - f.last_order) / DAY
    f["tenure_days"] = (T - f.first_order) / DAY
    f["recency_over_gap"] = f.recency_days / f.gap_mean_days.clip(lower=1)         # kendi ritmine göre gecikme
    f["orders_per_year"] = f.n_orders / np.maximum(f.tenure_days, 30) * 365.25
    f["avg_order_real"] = f.net_real_total / f.n_orders
    f["return_amount_share"] = (f.ret_real_total / f.net_real_total.where(f.net_real_total > 0)).fillna(0)
    f["trend_orders_12m"] = f.orders_12m - f.orders_prev12m
    f["trend_spend_12m"] = np.log1p(f.net_real_12m.clip(lower=0)) - np.log1p(f.net_real_prev12m.clip(lower=0))
    f["first_order_left_censored"] = f.first_order < pd.Timestamp("2019-04-01")   # 2019 öncesi geçmiş görünmez
    f["is_single_order"] = f.n_orders.eq(1)

    # Rive tek sneaker: ilk/tek siparişin kategorisi
    first_cat = g.category.first().rename("first_category").reset_index()
    f = f.merge(first_cat, on=key, how="left")

    # segment (T anında geçerli kart)
    f = f.merge(_segment_at(segments, T), on=key, how="left")

    # çok markalılık: son 24 ayda alım yapılan diğer marka sayısı
    nb = f.groupby("customer_id").brand.transform("size") - 1
    f["n_other_brands_active"] = nb

    # müşteri özellikleri
    c = customers[["customer_id", "gender", "birth_date", "city", "registration_date",
                   "registration_channel", "sms_optin", "email_optin"]].copy()
    bd = c.birth_date.where(c.birth_date > pd.Timestamp("1901-01-01"))       # 1900-01-01 varsayılan = bilinmiyor
    c["age"] = ((T - bd) / DAY / 365.25).round(1)
    c["registration_days"] = (T - c.registration_date) / DAY
    c["birth_month"] = bd.dt.month
    c = c.drop(columns=["birth_date", "registration_date"])
    f = f.merge(c, on="customer_id", how="left")
    f["any_optin"] = f.sms_optin | f.email_optin

    # yaşadığı şehirde o markanın mağazası var mı
    sc = stores[["brand", "city"]].drop_duplicates().assign(city_has_store=True)
    f = f.merge(sc, on=["brand", "city"], how="left")
    f["city_has_store"] = f.city_has_store.fillna(False).astype(bool)

    # doğum günü ayındaki sipariş payı (yalnızca doğum tarihi bilinenler)
    bm = p.merge(c[["customer_id", "birth_month"]], on="customer_id", how="left")
    bm["in_bday"] = bm.order_date.dt.month.eq(bm.birth_month)
    f = f.merge(bm.groupby(key).in_bday.mean().rename("bday_month_share").reset_index(), on=key, how="left")
    f.loc[f.birth_month.isna(), "bday_month_share"] = np.nan

    f.insert(2, "snapshot", T)
    return f.drop(columns=["first_order", "last_order", "ret_real_total"])


CATEGORICAL = ["brand", "segment", "gender", "city", "registration_channel", "first_category"]
NON_FEATURES = ["customer_id", "snapshot", "churn", "group", "label_end", "threshold_days"]
