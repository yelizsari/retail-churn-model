"""Kime kampanya? Hedefleme stratejilerini 2024-10 snapshot'ında gerçek sonuçlarla karşılaştır.

    python campaign_analysis.py      # önce train_models.py

Stratejiler (aynı kişi sayısıyla):
    rastgele        kontrol
    risk            en yüksek churn olasılığı
    deger           en yüksek harcama (yalnızca değer)
    risk_x_deger    p × V
    beklenen_kazanc EV formülü (churnmodel/campaign.py)

"Gerçekleşen" kazanç, model tahmini yerine gerçek churn etiketi (y) konarak hesaplanır; yani hedef listenin
içinde kaç gerçek churn'ün ve kaç "zaten gelecek" müşterinin olduğunu ölçer. Kurtarma oranı ve diğerleri varsayımdır.

Çıktı: outputs/campaign_report.txt
"""
import numpy as np
import pandas as pd

from churnmodel.campaign import Economics, customer_value, expected_value, realized_value
from churnmodel.explain import PlattCalibrator

T = "2024-10-31"
BUDGETS = [10_000, 25_000, 50_000, 100_000]

va = pd.read_parquet("data/valid_predictions.parquet")
te = pd.read_parquet("data/test_predictions.parquet")
te = te[te.snapshot.astype(str) == T]
cal = PlattCalibrator().fit(va.lgbm_bg.to_numpy(), va.churn.to_numpy())

F = pd.read_parquet("data/features.parquet",
                    columns=["customer_id", "brand", "snapshot", "net_real_24m", "avg_order_real", "segment", "n_orders"])
F = F[F.snapshot == T].drop(columns="snapshot")
d = te.merge(F, on=["customer_id", "brand"], how="inner", validate="1:1")
d["p"] = cal.predict(d.lgbm_bg.to_numpy())
d["V"] = customer_value(d)
d["A"] = d.avg_order_real.clip(lower=0)

E = Economics()
rng = np.random.default_rng(0)
scores = {
    "rastgele": rng.random(len(d)),
    "risk": d.p.to_numpy(),
    "deger": d.V.to_numpy(),
    "risk_x_deger": (d.p * d.V).to_numpy(),
    "beklenen_kazanc": expected_value(d.p, d.V, d.A, E),
}
d["ev"] = scores["beklenen_kazanc"]
real = realized_value(d.churn, d.V, d.A, E)

lines = [f"== Ekonomi varsayımları: {E} ==",
         f"Popülasyon {T}: {len(d):,} aktif müşteri–marka, gerçek churn %{d.churn.mean()*100:.1f}", ""]

# ------------------------------------------------------------------ bütçe bazında karşılaştırma
rows = []
for B in BUDGETS:
    for name, s in scores.items():
        top = np.argsort(-s)[:B]
        rows.append(dict(butce=B, strateji=name,
                         churn_orani=d.churn.to_numpy()[top].mean(),
                         ort_deger_TL=d.V.to_numpy()[top].mean(),
                         gerceklesen_kazanc_mTL=real[top].sum() / 1e6,
                         kurtarilan_kisi=(d.churn.to_numpy()[top] * E.save_rate).sum()))
r = pd.DataFrame(rows)
lines += ["== Aynı bütçeyle stratejiler (gerçekleşen kazanç, milyon reel TL) ==",
          r.pivot(index="strateji", columns="butce", values="gerceklesen_kazanc_mTL").round(2).to_string(), "",
          "-- hedef listedeki gerçek churn oranı --",
          r.pivot(index="strateji", columns="butce", values="churn_orani").round(3).to_string(), "",
          "-- hedef listedeki ortalama müşteri değeri (12 ay, reel TL) --",
          r.pivot(index="strateji", columns="butce", values="ort_deger_TL").round(0).to_string(), ""]

# ------------------------------------------------------------------ bütçe sınırı yok: EV > 0 olan herkes
pos = d.ev > 0
lines += ["== Bütçe sınırı yoksa: beklenen kazancı pozitif olan herkes ==",
          f"hedeflenen {pos.sum():,} kişi (%{pos.mean()*100:.1f}), gerçekleşen kazanç {real[pos].sum()/1e6:.1f} milyon TL; "
          f"herkese gönderilseydi {real.sum()/1e6:.1f} milyon TL", ""]

# en iyi liste boyu: sıralı kümülatif gerçekleşen kazanç
order = np.argsort(-d.ev.to_numpy())
cum = np.cumsum(real[order])
k = int(np.argmax(cum)) + 1
lines += [f"EV sıralamasıyla en kârlı liste boyu: {k:,} kişi → {cum[k-1]/1e6:.1f} milyon TL", ""]

# ------------------------------------------------------------------ hedef listenin profili
tgt = d.iloc[order[:50_000]]
lines += ["== EV ile seçilen ilk 50.000 kişinin profili ==",
          "-- marka --", tgt.brand.value_counts(normalize=True).round(3).to_string(),
          "-- segment (liste içi pay / popülasyon payı) --",
          pd.concat([tgt.segment.value_counts(normalize=True), d.segment.value_counts(normalize=True)], axis=1,
                    keys=["liste", "populasyon"]).round(3).to_string(),
          "-- sipariş grubu --",
          pd.concat([tgt.group.value_counts(normalize=True), d.group.value_counts(normalize=True)], axis=1,
                    keys=["liste", "populasyon"]).round(3).to_string(),
          f"-- ortalama risk {tgt.p.mean():.2f} (popülasyon {d.p.mean():.2f}), ortalama değer {tgt.V.mean():,.0f} TL "
          f"(popülasyon {d.V.mean():,.0f} TL)", ""]

# risk dilimi × değer dilimi: EV pozitif payı
d["risk_dilim"] = pd.cut(d.p, [0, .2, .4, .6, .8, 1], labels=["0-20", "20-40", "40-60", "60-80", "80-100"])
d["deger_dilim"] = pd.qcut(d.V, 5, labels=["en düşük", "düşük", "orta", "yüksek", "en yüksek"])
lines += ["== Risk × değer: ortalama beklenen kazanç (TL / kişi) ==",
          d.pivot_table(index="risk_dilim", columns="deger_dilim", values="ev", aggfunc="mean", observed=True).round(0).to_string(), "",
          "-- kişi sayısı --",
          d.pivot_table(index="risk_dilim", columns="deger_dilim", values="ev", aggfunc="size", observed=True).to_string(), ""]

# ------------------------------------------------------------------ duyarlılık
rows = []
for s_rate in [0.05, 0.10, 0.20]:
    for disc in [0.10, 0.20]:
        e = Economics(save_rate=s_rate, discount=disc)
        ev = expected_value(d.p, d.V, d.A, e)
        rv = realized_value(d.churn, d.V, d.A, e)
        o = np.argsort(-ev)
        c = np.cumsum(rv[o])
        kk = int(np.argmax(c)) + 1
        top_risk = np.argsort(-d.p.to_numpy())[:kk]
        rows.append(dict(kurtarma=s_rate, indirim=disc, liste_boyu=kk, ev_kazanc_mTL=c[kk-1] / 1e6,
                         risk_siralamasi_ayni_boy_mTL=rv[top_risk].sum() / 1e6))
lines += ["== Duyarlılık: varsayımlar değişirse en kârlı liste (EV sıralaması vs aynı boyda risk sıralaması) ==",
          pd.DataFrame(rows).round(2).to_string(index=False), ""]

report = "\n".join(lines)
open("outputs/campaign_report.txt", "w").write(report)
print(report)
