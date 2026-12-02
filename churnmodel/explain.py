"""Kalibrasyon ve SHAP açıklamaları için yardımcılar."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

EPS = 1e-6


# --------------------------------------------------------------------------- kalibrasyon
def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """Tahminin logit'ine tek değişkenli lojistik regresyon (eğim + sabit)."""

    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6).fit(_logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p):
        return self.m.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


class IsotonicCalibrator:
    """Monoton, parça parça sabit eşleme (sıralamayı bozmaz)."""

    def fit(self, p, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(p, y)
        return self

    def predict(self, p):
        return self.m.predict(p)


def calibration_metrics(y, p, bins: int = 10) -> dict:
    p = np.clip(p, EPS, 1 - EPS)
    d = pd.DataFrame(dict(y=y, p=p))
    d["bin"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    g = d.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    ece = (g.n * (g.p - g.y).abs()).sum() / g.n.sum()
    return dict(logloss=log_loss(y, p), brier=brier_score_loss(y, p),
                ECE=ece, max_sapma=(g.p - g.y).abs().max(), ort_tahmin=p.mean(), gercek=np.mean(y))


def decile_table(y, p, bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame(dict(y=y, p=p))
    d["dilim"] = pd.qcut(d.p.rank(method="first"), bins, labels=False) + 1
    return d.groupby("dilim").agg(tahmin=("p", "mean"), gercek=("y", "mean"), n=("y", "size"))


# --------------------------------------------------------------------------- SHAP açıklamaları
LABELS = {
    "bg_p_churn": "BG/NBD churn olasılığı",
    "bg_p_alive": "BG/NBD aktif olma olasılığı",
    "bg_exp_12m": "BG/NBD 12 ayda beklenen alım",
    "recency_days": "son alımdan beri geçen gün",
    "recency_over_gap": "kendi ritmine göre gecikme (kat)",
    "gap_mean_days": "alımlar arası ortalama gün",
    "gap_last_days": "son iki alım arası gün",
    "gap_std_days": "alım aralığı düzensizliği (gün)",
    "n_orders": "toplam sipariş",
    "orders_3m": "son 3 ay sipariş", "orders_6m": "son 6 ay sipariş",
    "orders_12m": "son 12 ay sipariş", "orders_24m": "son 24 ay sipariş",
    "orders_prev12m": "önceki 12 ay sipariş",
    "n_active_months": "alışveriş yapılan ay sayısı",
    "orders_per_year": "yıllık sipariş hızı",
    "net_real_total": "toplam harcama (reel TL)",
    "net_real_12m": "son 12 ay harcama (reel TL)",
    "avg_order_real": "ortalama sepet (reel TL)",
    "trend_orders_12m": "sipariş trendi (son 12 − önceki 12)",
    "trend_spend_12m": "harcama trendi (log fark)",
    "disc_share": "indirimli sipariş payı",
    "avg_campaign_disc": "ortalama kampanya indirimi",
    "sale_month_share": "indirim aylarında alım payı",
    "online_share": "online sipariş payı",
    "n_stores": "gidilen mağaza sayısı",
    "city_has_store": "şehrinde mağaza var",
    "n_categories": "kategori çeşitliliği",
    "first_category": "ilk alınan kategori",
    "return_order_share": "iade edilen sipariş payı",
    "return_amount_share": "iade edilen tutar payı",
    "avg_items": "sipariş başına ortalama adet",
    "net_real_3m": "son 3 ay harcama (reel TL)", "net_real_6m": "son 6 ay harcama (reel TL)",
    "net_real_24m": "son 24 ay harcama (reel TL)", "net_real_prev12m": "önceki 12 ay harcama (reel TL)",
    "is_single_order": "tek siparişli", "first_order_left_censored": "2019 başından beri müşteri",
    "birth_month": "doğum ayı", "registration_channel": "kayıt kanalı",
    "segment": "kart segmenti",
    "card_disc_last": "kart indirimi",
    "tenure_days": "ilk alımdan beri gün",
    "registration_days": "üyelikten beri gün",
    "age": "yaş", "gender": "cinsiyet", "city": "şehir",
    "sms_optin": "SMS izni", "email_optin": "e-posta izni", "any_optin": "iletişim izni",
    "bday_month_share": "doğum günü ayında alım payı",
    "n_other_brands_active": "aktif olduğu diğer marka sayısı",
    "brand": "marka",
}


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "evet" if v else "hayır"
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "bilinmiyor"
        return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}"
    return str(v)


def top_reasons(X: pd.DataFrame, contrib: np.ndarray, k: int = 3) -> pd.DataFrame:
    """Her satır için riski en çok artıran ve azaltan k özellik (log-odds katkısı)."""
    cols = np.array(X.columns)
    c = contrib[:, :-1]                      # son sütun = taban değer
    up = np.argsort(-c, axis=1)[:, :k]
    down = np.argsort(c, axis=1)[:, :k]
    rows = []
    for i in range(len(X)):
        def txt(j):
            f = cols[j]
            return f"{LABELS.get(f, f)} = {_fmt(X.iat[i, j])} ({c[i, j]:+.2f})"
        rows.append(dict(
            riski_artiranlar="; ".join(txt(j) for j in up[i] if c[i, j] > 0),
            riski_azaltanlar="; ".join(txt(j) for j in down[i] if c[i, j] < 0),
        ))
    return pd.DataFrame(rows, index=X.index)
