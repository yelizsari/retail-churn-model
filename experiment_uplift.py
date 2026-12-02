"""A/B testi ve uplift modeli.

    python experiment_uplift.py      # önce train_models.py

1. Deney (2022-10 snapshot'ı): aktif müşterilerin yarısına teklif, yarısı kontrol. Sonuç 2024-10'da bilinir.
2. Deneyden ortalama etki (ATE) ve alt gruplarda etki.
3. Uplift modeli (T-learner, iki LightGBM): kontrol ve tedavi kolunda ayrı churn modeli; uplift = p_kontrol − p_tedavi.
4. 2024-10'da hedefleme: risk / beklenen kazanç / uplift / uplift ile kazanç — gerçek uplift'e göre karşılaştırma.

Çıktı: outputs/uplift_report.txt
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from churnmodel.campaign import Economics, customer_value, expected_value
from churnmodel.explain import PlattCalibrator
from churnmodel.features import CATEGORICAL, NON_FEATURES
from churnmodel.uplift import ab_sample_size, diff_ci, persuadability, run_experiment

t0 = time.time()
EXP, APPLY = pd.Timestamp("2022-10-31"), pd.Timestamp("2024-10-31")
BUDGETS = [25_000, 50_000, 100_000]
E = Economics()

truth = pd.read_parquet("data/_truth.parquet")
customers = pd.read_parquet("data/customers.parquet")
F = pd.read_parquet("data/features.parquet")
F = F[F.snapshot.isin([EXP, APPLY])]
bg = pd.read_parquet("data/bgnbd_scores.parquet")
F = F.merge(bg, on=["customer_id", "brand", "snapshot"], how="left")
CATS = {c: F[c].astype("category").cat.categories for c in CATEGORICAL}


def with_cats(df):
    """Birleştirmeler kategorileri str'ye çevirir; LightGBM için aynı kategori listesiyle geri kur."""
    for c in CATEGORICAL:
        df[c] = pd.Categorical(df[c].astype(object), categories=CATS[c])
    return df

BG = ["bg_p_alive", "bg_p_churn", "bg_exp_12m"]
FEATS = [c for c in F.columns if c not in NON_FEATURES + BG] + BG

lines = []

# ------------------------------------------------------------------ 1. deney tasarımı: örneklem büyüklüğü
pc = F[F.snapshot == EXP].churn.mean()
lines += [f"== A/B test tasarımı: kontrol churn oranı %{pc*100:.1f}, α=0,05, güç=%80 ==",
          pd.DataFrame([dict(tespit_edilecek_dusus=f"{e*100:.1f} puan", kol_basina_kisi=ab_sample_size(pc, e))
                        for e in [0.005, 0.01, 0.02, 0.05]]).to_string(index=False), ""]

# ------------------------------------------------------------------ 2. deney
ex = F[F.snapshot == EXP].merge(persuadability(truth, customers, EXP), on=["customer_id", "brand"], how="left")
ex = with_cats(run_experiment(ex, treat_share=0.5, seed=1))
d, lo, hi = diff_ci(ex.y_obs[ex.treated], ex.y_obs[~ex.treated])
true_ate = (ex.churn * ex.s).mean()
lines += [f"== Deney {EXP.date()}: {len(ex):,} kişi, %50 teklif ==",
          f"kontrol churn %{ex.y_obs[~ex.treated].mean()*100:.2f} · teklif churn %{ex.y_obs[ex.treated].mean()*100:.2f}",
          f"ölçülen etki: {d*100:.2f} puan düşüş (%95 GA {lo*100:.2f} – {hi*100:.2f}); gerçek ortalama etki {true_ate*100:.2f} puan", ""]

def sub(name, key):
    rows = []
    for k, g in ex.groupby(key, observed=True):
        dd, l, h = diff_ci(g.y_obs[g.treated], g.y_obs[~g.treated])
        rows.append(dict(grup=k, n=len(g), olculen_etki=dd*100, ga_alt=l*100, ga_ust=h*100, gercek_etki=(g.churn*g.s).mean()*100))
    return [f"-- {name} --", pd.DataFrame(rows).round(2).to_string(index=False), ""]

ex["indirim_payi"] = pd.cut(ex.disc_share, [-.01, .1, .4, 1.01], labels=["<%10", "%10-40", ">%40"])
ex["risk"] = pd.cut(ex.bg_p_churn, [0, .4, .7, 1], labels=["düşük", "orta", "yüksek"])
lines += ["== Alt gruplarda etki (puan; gözlenebilir değişkenlerle) =="]
lines += sub("iletişim izni", "any_optin") + sub("indirimli alım payı", "indirim_payi") + sub("segment", "segment") + sub("BG/NBD riski", "risk")
print(f"deney bitti ({time.time()-t0:.0f} sn)")

# ------------------------------------------------------------------ 3. uplift modeli (T-learner)
P = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=500,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=3)
models = {}
for arm, mask in [("kontrol", ~ex.treated), ("teklif", ex.treated)]:
    models[arm] = lgb.train(P, lgb.Dataset(ex.loc[mask, FEATS], ex.loc[mask, "y_obs"]), 400)
print(f"uplift modelleri bitti ({time.time()-t0:.0f} sn)")

# ------------------------------------------------------------------ 4. 2024-10'da hedefleme
ap = F[F.snapshot == APPLY].merge(persuadability(truth, customers, APPLY), on=["customer_id", "brand"], how="left")
va = pd.read_parquet("data/valid_predictions.parquet")
te = pd.read_parquet("data/test_predictions.parquet")
te = te[pd.to_datetime(te.snapshot) == APPLY][["customer_id", "brand", "lgbm_bg"]]
ap = with_cats(ap.merge(te, on=["customer_id", "brand"], how="left", validate="1:1"))
ap["p"] = PlattCalibrator().fit(va.lgbm_bg.to_numpy(), va.churn.to_numpy()).predict(ap.lgbm_bg.to_numpy())
ap["V"] = customer_value(ap)
ap["A"] = ap.avg_order_real.clip(lower=0)
p0, p1 = models["kontrol"].predict(ap[FEATS]), models["teklif"].predict(ap[FEATS])
ap["uplift_hat"] = p0 - p1
# göreli etki: churn olacak biri kurtarılırsa olasılığı (ŝ); kalibre risk p ile çarpılarak kişi başı kurtarma tahmini
ap["s_hat"] = np.clip((p0 - p1) / np.maximum(p0, 0.05), 0, 1)

# gerçek (simülasyonda bilinen) sonuçlar
ap["tau"] = ap.churn * ap.s                                                 # beklenen kurtarılan kişi
ap["true_profit"] = (ap.tau * (E.margin * ap.V - E.discount * ap.A)
                     - (1 - ap.churn) * ap.r * E.discount * ap.A - E.contact_cost)

ev = expected_value(ap.p, ap.V, ap.A, E)
ev_uplift = (ap.p * ap.s_hat * (E.margin * ap.V - E.discount * ap.A)
             - (1 - ap.p) * E.redeem_if_stay * E.discount * ap.A - E.contact_cost).to_numpy()
optin = ap.any_optin.to_numpy().astype(bool)
scores = {
    "rastgele": np.random.default_rng(0).random(len(ap)),
    "risk": ap.p.to_numpy(),
    "beklenen_kazanc (sabit %10 kurtarma)": ev,
    "beklenen_kazanc, yalnızca izinli": np.where(optin, ev, -np.inf),
    "uplift": ap.uplift_hat.to_numpy(),
    "uplift ile kazanç (p × ŝ × değer)": ev_uplift,
    "kahin (gerçek kazanç)": ap.true_profit.to_numpy(),
}
rows = []
for B in BUDGETS:
    for name, s in scores.items():
        top = np.argsort(-s)[:B]
        g = ap.iloc[top]
        rows.append(dict(butce=B, strateji=name, kurtarilan=g.tau.sum(), gercek_churn=g.churn.mean(),
                         ulasilabilir=g.reachable.mean(), kazanc_mTL=g.true_profit.sum() / 1e6))
r = pd.DataFrame(rows)
order = list(scores)
piv = lambda v: r.pivot(index="strateji", columns="butce", values=v).loc[order]
lines += [f"== {APPLY.date()}: hedefleme stratejileri, gerçek uplift'e göre ==",
          "-- beklenen kurtarılan müşteri sayısı --", piv("kurtarilan").round(0).to_string(), "",
          "-- gerçekleşen kazanç (milyon reel TL) --", piv("kazanc_mTL").round(2).to_string(), "",
          "-- listedeki gerçek churn oranı --", piv("gercek_churn").round(3).to_string(), "",
          "-- listede iletişim izni olan payı (izin yoksa mesaj ulaşmaz) --", piv("ulasilabilir").round(3).to_string(), ""]

# uplift modelinin isabeti: tahmin dilimlerine göre gerçek uplift
ap["dilim"] = pd.qcut(ap.uplift_hat.rank(method="first"), 10, labels=False) + 1
lines += ["== Uplift tahmini dilimleri (10 = en yüksek tahmin): gerçek ortalama uplift ==",
          ap.groupby("dilim").agg(tahmin=("uplift_hat", "mean"), gercek=("tau", "mean"), risk=("p", "mean"),
                                  izin=("reachable", "mean"), indirim_payi=("disc_share", "mean")).round(3).to_string(), "",
          f"sıra korelasyonu (tahmin vs gerçek uplift): {ap.uplift_hat.corr(ap.tau, method='spearman'):.3f}; "
          f"risk vs gerçek uplift: {ap.p.corr(ap.tau, method='spearman'):.3f}", ""]

# dört müşteri tipi (klasik uplift tablosu)
ap["tip"] = np.select(
    [(ap.churn == 1) & (ap.s >= 0.15), (ap.churn == 1) & (ap.s < 0.15), (ap.churn == 0)],
    ["ikna edilebilir (churn, s≥%15)", "kayıp dava (churn, s<%15)", "zaten gelecek (churn yok)"], default="?")
top_r = ap.iloc[np.argsort(-scores["risk"])[:50_000]].tip.value_counts(normalize=True)
top_u = ap.iloc[np.argsort(-scores["uplift"])[:50_000]].tip.value_counts(normalize=True)
lines += ["== İlk 50.000 kişinin bileşimi ==",
          pd.concat([ap.tip.value_counts(normalize=True), top_r, top_u], axis=1,
                    keys=["populasyon", "risk_listesi", "uplift_listesi"]).round(3).to_string(), ""]

report = "\n".join(lines)
open("outputs/uplift_report.txt", "w").write(report)
print(report)
print(f"toplam {time.time()-t0:.0f} sn")
