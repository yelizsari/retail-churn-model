"""Kampanya hedefleme ekonomisi: kime "geri kazanma" teklifi gönderelim?

Teklif: bir sonraki alışverişte `discount` oranında indirim. Her müşteri için beklenen kazanç:

    EV = p · s · (m · V − d · A)  −  (1 − p) · r · d · A  −  c
         └── kurtarılan churn'ler ──┘   └─ zaten gelecek olanlara verilen indirim ─┘   └ iletişim

    p  churn olasılığı (kalibre edilmiş model skoru)
    s  kurtarma oranı: churn olacak birinin teklif sayesinde kalma olasılığı
    m  brüt kâr marjı
    V  müşteri kalırsa önümüzdeki 12 ayda beklenen net harcama (reel TL)
    A  ortalama sepet (indirimin uygulanacağı sipariş)
    r  zaten gelecek müşterinin teklifi kullanma oranı (yamyamlaşma)
    c  müşteri başı iletişim maliyeti

Varsayımlar bir A/B testiyle ölçülmeden bilinmez; bu yüzden duyarlılık analizi yapılır.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Economics:
    save_rate: float = 0.10
    margin: float = 0.55
    discount: float = 0.15
    redeem_if_stay: float = 0.50
    contact_cost: float = 10.0


def customer_value(f: pd.DataFrame) -> pd.Series:
    """Kalırsa beklenen 12 aylık harcama: son 24 ayın yıllık ortalaması, en az bir sepet."""
    return np.maximum(f.net_real_24m.clip(lower=0) / 2, f.avg_order_real.clip(lower=0))


def expected_value(p, V, A, e: Economics):
    p, V, A = (np.asarray(x, float) for x in (p, V, A))
    gain = p * e.save_rate * (e.margin * V - e.discount * A)
    cannibal = (1 - p) * e.redeem_if_stay * e.discount * A
    return gain - cannibal - e.contact_cost


def realized_value(y, V, A, e: Economics):
    """Gerçek sonuç (y) bilindiğinde aynı hesabın beklenen değeri: hedeflemenin isabetini ölçer."""
    return expected_value(np.asarray(y, float), V, A, e)
