"""Kampanya deneyi (yarı sentetik) ve uplift modeli.

Simülasyon kampanya görmedi; bu yüzden deney, mevcut verinin üstüne **potansiyel sonuçlar** eklenerek kurulur:

    Y0 = gerçekleşen churn etiketi (kampanya yokken ne oldu)
    Y1 = kampanya gelseydi ne olurdu: churn olacak biri s_i olasılıkla kurtarılır (Y1 = 0), diğerleri Y0'la aynı

Kişiye özel ikna edilebilirlik s_i gizli simülasyon değişkenlerinden türetilir (modele verilmez):
    - iletişim izni yoksa mesaj ulaşmaz: s = 0
    - indirim eğilimi yüksek olan teklife daha çok tepki verir
    - çoktan kopmuş ("kayıp dava") müşteri zor döner: kopuşu snapshot'tan ≥ 9 ay önceyse s × 0,25
Zaten gelecek müşterinin indirimi kullanma olasılığı r_i de indirim eğilimine bağlıdır.

Böylece her müşterinin gerçek uplift'i bilinir ve hedefleme stratejileri "gerçekte" kaç kişiyi kurtardığıyla ölçülebilir —
gerçek hayatta bu yalnızca A/B testiyle, ortalamada ölçülebilir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def persuadability(truth: pd.DataFrame, customers: pd.DataFrame, snapshot) -> pd.DataFrame:
    """customer_id, brand → s (kurtarılma olasılığı), r (zaten gelecekse indirimi kullanma olasılığı)."""
    T = pd.Period(pd.Timestamp(snapshot), "M")
    t = truth[["customer_id", "brand", "discount_affinity", "death_month"]].merge(
        customers[["customer_id", "sms_optin", "email_optin"]], on="customer_id", how="left")
    d = t.discount_affinity.to_numpy()
    s = 1 / (1 + np.exp(-(-3.0 + 3.0 * d)))
    dm = pd.PeriodIndex(t.death_month.where(t.death_month.notna(), None), freq="M")
    months_gone = np.where(dm.isna(), -1, (T.ordinal - dm.asi8))
    lost_cause = months_gone >= 9
    s = s * np.where(lost_cause, 0.25, 1.0)
    reach = (t.sms_optin | t.email_optin).to_numpy()
    s = s * reach
    r = (0.15 + 0.7 * d) * reach
    out = pd.DataFrame(dict(customer_id=t.customer_id, brand=t.brand, s=s, r=r, reachable=reach, lost_cause=lost_cause))
    # Bilinen simülatör kusuru: 96 kişi aynı markada iki ilişkiyle üretilmiş (işlemleri tek müşteri–marka altında).
    # Bu kişiler için iki ilişkinin ortalaması alınır.
    return out.groupby(["customer_id", "brand"], as_index=False).agg(
        s=("s", "mean"), r=("r", "mean"), reachable=("reachable", "max"), lost_cause=("lost_cause", "min"))


def run_experiment(pop: pd.DataFrame, treat_share: float = 0.5, seed: int = 0) -> pd.DataFrame:
    """pop: churn (Y0), s. Rastgele atama ve gözlenen sonuç."""
    rng = np.random.default_rng(seed)
    out = pop.copy()
    out["treated"] = rng.random(len(out)) < treat_share
    saved = (out.churn == 1) & (rng.random(len(out)) < out.s)
    out["y_obs"] = np.where(out.treated & saved, 0, out.churn)
    return out


def ab_sample_size(p_control: float, effect: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """İki oran karşılaştırması için kol başına gereken kişi sayısı (churn oranında `effect` puanlık düşüş)."""
    p1, p2 = p_control, p_control - effect
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil(z ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / effect ** 2))


def diff_ci(y_t, y_c, alpha: float = 0.05):
    """Churn oranı farkı (kontrol − tedavi) ve güven aralığı."""
    pt, pc = np.mean(y_t), np.mean(y_c)
    se = np.sqrt(pt * (1 - pt) / len(y_t) + pc * (1 - pc) / len(y_c))
    z = norm.ppf(1 - alpha / 2)
    diff = pc - pt
    return diff, diff - z * se, diff + z * se
