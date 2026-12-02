"""BG/NBD (Fader, Hardie & Lee 2005) — sıfırdan, scipy ile.

Her müşteri–marka ilişkisi için T anındaki özet:
    x    : tekrar alım sayısı (ilk alım günü hariç, farklı alım günleri)
    t_x  : ilk alımdan son alıma geçen süre (ay)
    age  : ilk alımdan T'ye geçen süre (ay)

Model: aktifken alım hızı λ ~ Gamma(r, α); her alımdan sonra p olasılıkla kopma, p ~ Beta(a, b).
Bu, simülatörün çekirdeğiyle aynı aile — ama simülatörde ek mekanizmalar var (yavaş uzaklaşma,
win-back, mevsimsellik, sıklık kayması, aylık hazard). BG/NBD bunları bilmez; taban model olarak kullanılır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

MONTH_DAYS = 30.44


def summarize(tx: pd.DataFrame, T: pd.Timestamp) -> pd.DataFrame:
    """T'ye kadar alımı olan tüm ilişkiler için (x, t_x, age). tx: customer_id, brand, order_date."""
    d = tx.loc[tx.order_date <= T, ["customer_id", "brand", "order_date"]].drop_duplicates()
    g = d.groupby(["customer_id", "brand"]).order_date
    s = g.agg(first="min", last="max", n_days="size").reset_index()
    s["x"] = s.n_days - 1
    s["t_x"] = (s["last"] - s["first"]).dt.days / MONTH_DAYS
    s["age"] = (T - s["first"]).dt.days / MONTH_DAYS
    return s[["customer_id", "brand", "x", "t_x", "age"]]


def _neg_ll(logp, x, t_x, age):
    r, alpha, a, b = np.exp(logp)
    A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    A3 = -(r + x) * np.log(alpha + age)
    with np.errstate(divide="ignore", invalid="ignore"):
        A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + t_x), -np.inf)
    return -(A1 + A2 + np.logaddexp(A3, A4)).sum()


def fit(s: pd.DataFrame, max_n: int = 200_000, seed: int = 0) -> dict:
    """Parametreleri maksimum olabilirlikle öğren (büyük gruplarda örneklem)."""
    if len(s) > max_n:
        s = s.sample(max_n, random_state=seed)
    x, t_x, age = (s[c].to_numpy(float) for c in ("x", "t_x", "age"))
    res = minimize(_neg_ll, np.log([0.5, 5.0, 0.5, 2.0]), args=(x, t_x, age), method="L-BFGS-B",
                   bounds=[(-8, 6)] * 4)
    r, alpha, a, b = np.exp(res.x)
    return dict(r=r, alpha=alpha, a=a, b=b, converged=bool(res.success), n=len(s))


def p_alive(s: pd.DataFrame, p: dict) -> np.ndarray:
    r, alpha, a, b = p["r"], p["alpha"], p["a"], p["b"]
    x, t_x, age = (s[c].to_numpy(float) for c in ("x", "t_x", "age"))
    ratio = np.where(x > 0, (a / np.maximum(b + x - 1, 1e-12)) * ((alpha + age) / (alpha + t_x)) ** (r + x), 0.0)
    return 1.0 / (1.0 + ratio)


def p_no_purchase(s: pd.DataFrame, p: dict, horizon_months) -> np.ndarray:
    """P(sonraki `horizon` ayda hiç alım yok | geçmiş).

    Ölü ise 1; canlı ise λ'nın sonsal dağılımı Gamma(r+x, α+age) → P(0 alım) = ((α+age)/(α+age+h))^(r+x).
    (Alım olmadan kopma olmadığı için canlılık bu süre boyunca değişmez.)
    """
    pa = p_alive(s, p)
    x, age = s.x.to_numpy(float), s.age.to_numpy(float)
    h = np.asarray(horizon_months, float)
    stay_quiet = ((p["alpha"] + age) / (p["alpha"] + age + h)) ** (p["r"] + x)
    return (1 - pa) + pa * stay_quiet


def expected_purchases(s: pd.DataFrame, p: dict, horizon_months) -> np.ndarray:
    """Koşullu beklenen alım sayısı E[X(h) | x, t_x, age] (Fader vd. 2005, denklem 10)."""
    from scipy.special import hyp2f1
    r, alpha, a, b = p["r"], p["alpha"], p["a"], p["b"]
    x, t_x, age = (s[c].to_numpy(float) for c in ("x", "t_x", "age"))
    h = np.asarray(horizon_months, float)
    z = h / (alpha + age + h)
    term = (a + b + x - 1) / (a - 1) * (1 - ((alpha + age) / (alpha + age + h)) ** (r + x) * hyp2f1(r + x, b + x, a + b + x - 1, z))
    denom = 1 + np.where(x > 0, a / np.maximum(b + x - 1, 1e-12) * ((alpha + age) / (alpha + t_x)) ** (r + x), 0.0)
    return term / denom
