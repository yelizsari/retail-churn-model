"""Aylık takvim: fiyat endeksi, COVID, indirim/sezon dönemleri, bayramlar."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config

# Ramazan ve Kurban Bayramı ilk günleri
BAYRAMS = [
    "2019-06-04", "2019-08-11", "2020-05-24", "2020-07-31", "2021-05-13", "2021-07-20",
    "2022-05-02", "2022-07-09", "2023-04-21", "2023-06-28", "2024-04-10", "2024-06-16",
    "2025-03-30", "2025-06-06", "2026-03-20", "2026-05-27",
]

# (toplam talep çarpanı, mağaza açıklık oranı)
COVID = {
    "2020-03": (0.75, 0.55), "2020-04": (0.45, 0.0), "2020-05": (0.60, 0.10),
    "2020-06": (0.85, 0.70), "2020-07": (0.90, 0.85), "2020-11": (0.90, 0.80),
    "2020-12": (0.88, 0.75), "2021-01": (0.90, 0.80), "2021-02": (0.92, 0.85),
    "2021-04": (0.85, 0.65), "2021-05": (0.75, 0.30),
}


@dataclass
class Calendar:
    months: pd.PeriodIndex
    moy: np.ndarray            # ay (1-12)
    year: np.ndarray
    days: np.ndarray           # ayın gün sayısı
    price_index: np.ndarray    # 2019-01 = 1.0
    demand: np.ndarray         # COVID toplam talep çarpanı
    store_open: np.ndarray     # mağaza açıklık oranı
    covid_ramp: np.ndarray     # 0 (COVID öncesi) -> 1 (2023 ve sonrası): kalıcı online kaymanın ne kadarının gerçekleştiği
    online_trend: np.ndarray   # COVID'den bağımsız yavaş online artışı (0 -> 0.03)
    is_sale: np.ndarray        # Ocak / Temmuz indirim dönemi
    is_bf: np.ndarray          # Kasım (Black Friday)
    is_launch: np.ndarray      # sezon açılışı
    is_gift: np.ndarray        # hediye dönemi (Aralık + bayram öncesi)
    is_new_year: np.ndarray    # Aralık: yılbaşı (kurumsal hediye zirvesi)
    is_bayram: np.ndarray      # bayram öncesi ay
    bts_weight: np.ndarray     # okula dönüş: Eylül 1.0, Ağustos 0.5, diğer 0
    birthday_on: np.ndarray    # doğum günü programı aktif mi

    @property
    def n(self):
        return len(self.months)


def build_calendar(cfg: Config) -> Calendar:
    months = pd.period_range(cfg.start, cfg.end, freq="M")
    moy = months.month.to_numpy()
    year = months.year.to_numpy()

    # Fiyat endeksi: yıllık oranı aylığa bölerek bileşik büyüt
    monthly = np.array([(1 + cfg.price_growth[y]) ** (1 / 12) for y in year])
    price_index = np.concatenate([[1.0], np.cumprod(monthly[:-1])])

    demand = np.ones(len(months))
    store_open = np.ones(len(months))
    for i, p in enumerate(months.strftime("%Y-%m")):
        if p in COVID:
            demand[i], store_open[i] = COVID[p]

    # COVID sonrası kalıcı online kayma 2020-03'ten itibaren 3 yılda tamamlanır
    t = np.arange(len(months))
    covid_start = months.get_loc(pd.Period("2020-03", "M"))
    covid_ramp = np.clip((t - covid_start) / 36, 0, 1)
    online_trend = t / len(months) * 0.03

    bayram_months = set()
    for d in pd.to_datetime(BAYRAMS):
        p = d.to_period("M")
        bayram_months.add(p)
        if d.day <= 10:                      # bayram ayın başındaysa alışveriş önceki ayda
            bayram_months.add(p - 1)
    is_bayram = np.array([m in bayram_months for m in months])
    is_gift = (moy == 12) | is_bayram

    return Calendar(
        months=months, moy=moy, year=year, days=months.days_in_month.to_numpy(),
        price_index=price_index, demand=demand, store_open=store_open,
        covid_ramp=covid_ramp, online_trend=online_trend,
        is_sale=np.isin(moy, [1, 7]), is_bf=moy == 11, is_launch=np.isin(moy, [3, 4, 9, 10]),
        is_gift=is_gift, is_new_year=moy == 12, is_bayram=is_bayram,
        bts_weight=np.select([moy == 9, moy == 8], [1.0, 0.5], 0.0),
        birthday_on=months >= pd.Period(cfg.birthday_program_start, "M"),
    )
