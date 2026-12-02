"""Kalibrasyon raporu: üretilen veri hedeflere (docs/assumptions.md) uyuyor mu?"""
import numpy as np
import pandas as pd


def calibration_report(tx: pd.DataFrame, customers: pd.DataFrame, segments: pd.DataFrame) -> str:
    out = []
    p = lambda *a: out.append(" ".join(str(x) for x in a))
    tx = tx.merge(customers[["customer_id", "customer_type"]], on="customer_id")
    tx["year"] = tx.order_date.dt.year
    tx["rev"] = tx.net_amount - tx.returned_amount

    p("== Yıllık sipariş sayısı (hedef: grup ~1M) ==")
    p(tx.pivot_table(index="year", columns="brand", values="order_id", aggfunc="count", margins=True).to_string())

    p("\n== Yıllık aktif müşteri (marka bazında) ==")
    p(tx.groupby(["year", "brand"]).customer_id.nunique().unstack().to_string())

    p("\n== Exclusive sayısı (hedef: AUR ~2.000) — 1 Ocak'ta ve yıl içi yükseltmelerle yıl sonunda ==")
    ex = segments[segments.segment == "exclusive"]
    jan = ex[ex.reason == "annual_reset"].groupby([ex.valid_from.dt.year, "brand"]).size().unstack()
    rows = {}
    for y in sorted(segments.valid_from.dt.year.unique()):
        d = pd.Timestamp(f"{y}-12-31")
        on = ex[(ex.valid_from <= d) & (ex.valid_to >= d)]
        rows[y] = on.groupby("brand").size()
    p("1 Ocak:\n" + jan.to_string())
    p("31 Aralık:\n" + pd.DataFrame(rows).T.to_string())
    up = segments[segments.reason == "upgrade"]
    p("yıl içi yükseltme sayısı:\n" + up.groupby([up.valid_from.dt.year, "segment"]).size().unstack().to_string())

    p("\n== Kurumsal ciro payı (hedef ~%8-12) ==")
    share = tx.groupby(["brand", "customer_type"]).rev.sum().unstack()
    p((share["corporate"] / share.sum(axis=1)).round(3).to_string())

    ind = tx[tx.customer_type == "individual"]
    on25 = ind[(ind.year == 2025) & (ind.channel == "online")].groupby("customer_id").rev.sum()
    p(f"\n== 2025 online en yüksek bireysel ciro (hedef ~38M TL): {on25.max():,.0f} TL")
    p("   top-5:", ", ".join(f"{v/1e6:.1f}M" for v in on25.nlargest(5)))

    p("\n== Kanal tipi (müşteri-marka) ==")
    ind = ind.assign(is_online=ind.channel == "online")
    cb = ind.groupby(["brand", "customer_id"]).agg(n=("order_id", "count"), on=("is_online", "mean"),
                                                   rev=("rev", "sum"))
    cb["type"] = np.select([cb.on == 1, cb.on == 0], ["online_only", "store_only"], "hybrid")
    p("tüm:\n" + cb.groupby("brand").type.value_counts(normalize=True).unstack().round(3).to_string())
    p("2+ sipariş:\n" + cb[cb.n >= 2].groupby("brand").type.value_counts(normalize=True).unstack().round(3).to_string())
    rv = cb.groupby(["brand", "type"]).rev.sum().unstack()
    p("ciro payı:\n" + rv.div(rv.sum(axis=1), axis=0).round(3).to_string())

    p("\n== Tek siparişli müşteri oranı (RIV en yüksek olmalı) ==")
    p((cb.n == 1).groupby("brand").mean().round(3).to_string())

    p("\n== Churn oranı: 2022-10-31'de aktif (son 24 ay alımlı), sonraki 24 ayda alım yok ==")
    T = pd.Timestamp("2022-10-31")
    last_before = ind[ind.order_date <= T].groupby(["brand", "customer_id"]).order_date.max()
    active = last_before[last_before > T - pd.DateOffset(months=24)]
    after = ind[(ind.order_date > T) & (ind.order_date <= T + pd.DateOffset(months=24))]
    bought = set(zip(after.brand, after.customer_id))
    churn = pd.Series(~active.index.isin(list(bought)), index=active.index)
    p(churn.groupby("brand").agg(["mean", "size"]).round(3).to_string())

    p("\n== Yaş (bireysel, marka bazında medyan) ==")
    c = customers.copy()
    c["age"] = 2024 - c.birth_date.dt.year
    c.loc[c.birth_date.dt.year < 1910, "age"] = np.nan
    cnt = ind.groupby(["customer_id", "brand"]).size().reset_index(name="n")
    main_brand = cnt.sort_values("n").drop_duplicates("customer_id", keep="last").set_index("customer_id").brand
    c = c.merge(main_brand.rename("brand"), left_on="customer_id", right_index=True)
    p(c.groupby("brand").age.describe()[["25%", "50%", "75%"]].to_string())
    p(c.groupby("brand").gender.value_counts(normalize=True).unstack().round(2).to_string())

    p("\n== Çarpıklık (2025, müşteri başı yıllık ciro) ==")
    y = ind[ind.year == 2025].groupby(["brand", "customer_id"]).rev.sum()
    p(y.groupby("brand").agg(["mean", "median", "skew", lambda s: s.quantile(.99)]).round(0).to_string())
    top = y.groupby("brand").apply(lambda s: s.nlargest(int(len(s) * .15)).sum() / s.sum())
    p("en iyi %15'in ciro payı:\n" + top.round(3).to_string())

    p("\n== 2025 ürün fiyatları (TL, brüt / adet, bireysel) ==")
    u = ind[ind.year == 2025].assign(unit=lambda x: x.gross_amount / x.n_items)
    q = u.groupby(["brand", "category"]).unit.quantile([.05, .5, .95]).unstack().round(-1)
    q.columns = ["%5", "medyan", "%95"]
    p(q.to_string())

    p("\n== Hibrit tanımı ne kadar fark eder? (son 24 ay, 2+ siparişli müşteri-marka) ==")
    rows = {}
    for y in [2019, 2021, 2023, 2025]:
        T = pd.Timestamp(f"{y}-12-31") if y < 2026 else pd.Timestamp("2026-10-31")
        w = ind[(ind.order_date > T - pd.DateOffset(months=24)) & (ind.order_date <= T)]
        g = w.groupby(["brand", "customer_id"]).agg(n=("order_id", "count"), on=("is_online", "mean"))
        g = g[g.n >= 2]
        loose = (g.on > 0) & (g.on < 1)                       # her iki kanaldan en az 1 sipariş
        strict = g.on.between(0.2, 0.8)                       # her kanal siparişlerin en az %20'si
        rows[y] = {"gevşek hibrit": loose.mean(), "katı hibrit (%20-%80)": strict.mean(),
                   "online ağırlıklı (>%80)": (g.on > 0.8).mean(), "mağaza ağırlıklı (<%20)": (g.on < 0.2).mean(),
                   "online sipariş payı": w.is_online.mean()}
    p(pd.DataFrame(rows).round(3).to_string())

    p("\n== Segment dağılımı (31.12.2025, bireysel kayıtlar) ==")
    d = pd.Timestamp("2025-12-31")
    on = segments[(segments.valid_from <= d) & (segments.valid_to >= d)]
    p(on.groupby("brand").segment.value_counts().unstack().to_string())
    return "\n".join(out)
