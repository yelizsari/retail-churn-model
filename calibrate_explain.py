"""Olasılıkları yeniden kalibre et ve model kararlarını SHAP ile açıkla.

    python calibrate_explain.py     # önce train_models.py

Kalibrasyon: 2022-10 doğrulama tahminleriyle öğrenilir (2024-10 karar anında etiketi bilinen en güncel snapshot),
             test snapshot'larında değerlendirilir.
SHAP:        LightGBM'in kendi TreeSHAP'i (pred_contrib) — her özelliğin log-odds katkısı.

Çıktılar:
    outputs/calibration_explain_report.txt
    outputs/customer_reasons_sample.csv     20 örnek müşteri: risk + ilk 3 neden
    data/customer_reasons.parquet            2024-10 örneklemi (100 bin) için nedenler
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from churnmodel.explain import (LABELS, IsotonicCalibrator, PlattCalibrator, calibration_metrics,
                                decile_table, top_reasons)
from churnmodel.features import CATEGORICAL

t0 = time.time()
MAIN_TEST = "2024-10-31"
va = pd.read_parquet("data/valid_predictions.parquet")
te = pd.read_parquet("data/test_predictions.parquet")
te["snapshot"] = te.snapshot.astype(str)

# ------------------------------------------------------------------ kalibrasyon
cals = {"ham": None,
        "platt": PlattCalibrator().fit(va.lgbm_bg.to_numpy(), va.churn.to_numpy()),
        "izotonik": IsotonicCalibrator().fit(va.lgbm_bg.to_numpy(), va.churn.to_numpy())}
for name, c in cals.items():
    te[f"p_{name}"] = te.lgbm_bg if c is None else c.predict(te.lgbm_bg.to_numpy())

lines = ["== Kalibrasyon (lgbm_bg; kalibratör 2022-10 doğrulama setiyle öğrenildi) ==",
         "ECE = dilimlerde |tahmin − gerçek| ortalaması (n ağırlıklı); max_sapma = en kötü dilim", ""]
for T, d in te.groupby("snapshot"):
    rows = {k: calibration_metrics(d.churn.to_numpy(), d[f"p_{k}"].to_numpy()) for k in cals}
    lines += [f"-- test {T} --", pd.DataFrame(rows).T.round(4).to_string(), ""]

d = te[te.snapshot == MAIN_TEST]
lines.append(f"== {MAIN_TEST}: dilim tablosu (ham vs Platt) ==")
t = decile_table(d.churn.to_numpy(), d.p_ham.to_numpy()).rename(columns={"tahmin": "ham"})
t["platt"] = decile_table(d.churn.to_numpy(), d.p_platt.to_numpy()).tahmin
lines += [t[["ham", "platt", "gercek", "n"]].round(3).to_string(), ""]
lines.append(f"== {MAIN_TEST}: marka bazında ortalama ==")
lines += [d.groupby("brand")[["churn", "p_ham", "p_platt", "p_izotonik"]].mean().round(3).to_string(), ""]
print(f"kalibrasyon bitti ({time.time()-t0:.0f} sn)")

# ------------------------------------------------------------------ SHAP
model = lgb.Booster(model_file="data/models/lgbm_bg.txt")
feats = pd.read_csv("data/models/lgbm_bg_features.csv", header=None)[0].tolist()
F = pd.read_parquet("data/features.parquet")
F = F[F.snapshot == MAIN_TEST]
bg = pd.read_parquet("data/bgnbd_scores.parquet")
F = F.merge(bg[bg.snapshot == MAIN_TEST].drop(columns="snapshot"), on=["customer_id", "brand"], how="left")
full = pd.read_parquet("data/features.parquet", columns=CATEGORICAL)   # kategorileri eğitimdekiyle aynı kur
for c in CATEGORICAL:
    F[c] = pd.Categorical(F[c], categories=full[c].astype("category").cat.categories)
del full

S = F.sample(100_000, random_state=11).reset_index(drop=True)
X = S[feats]
contrib = model.predict(X, pred_contrib=True)
print(f"SHAP bitti ({time.time()-t0:.0f} sn)")

imp = pd.Series(np.abs(contrib[:, :-1]).mean(0), index=feats).sort_values(ascending=False)
lines += ["== Genel önem: ortalama |SHAP| (log-odds), ilk 20 ==",
          pd.DataFrame(dict(aciklama=[LABELS.get(f, f) for f in imp.index[:20]], ort_abs_shap=imp.values[:20].round(3)),
                       index=imp.index[:20]).to_string(), ""]

# BG/NBD hariç en etkili özelliklerin yönü: değer yükseldikçe risk artıyor mu?
lines.append("== Yön: özellik değeri ile SHAP katkısının sıra korelasyonu (+ = arttıkça risk artar) ==")
num = [f for f in imp.index if f not in CATEGORICAL][:20]
corr = {f: pd.Series(X[f].astype(float)).corr(pd.Series(contrib[:, feats.index(f)]), method="spearman") for f in num}
lines += [pd.Series(corr).round(2).rename("spearman").to_frame()
          .assign(aciklama=[LABELS.get(f, f) for f in num]).to_string(), ""]

# kategorik: ilk kategori ve segment ortalama katkısı
for cat in ["first_category", "segment"]:
    j = feats.index(cat)
    tab = pd.DataFrame(dict(deger=X[cat].astype(str), shap=contrib[:, j])).groupby("deger").shap.agg(["mean", "size"])
    lines += [f"== {LABELS[cat]}: ortalama SHAP katkısı ==", tab.sort_values("mean").round(3).to_string(), ""]

# müşteri bazında nedenler
p_raw = model.predict(X)
S["risk"] = cals["platt"].predict(p_raw)
R = pd.concat([S[["customer_id", "brand", "snapshot", "risk"]], top_reasons(X, contrib)], axis=1)
R.to_parquet("data/customer_reasons.parquet", index=False)

ex = pd.concat([
    R.nlargest(200, "risk").sample(7, random_state=1),
    R[(R.risk > 0.45) & (R.risk < 0.6)].sample(6, random_state=1),
    R.nsmallest(200, "risk").sample(7, random_state=1),
]).round({"risk": 3})
ex.to_csv("outputs/customer_reasons_sample.csv", index=False)
lines += ["== Örnek müşteri açıklamaları (Platt sonrası risk; parantez = log-odds katkısı) ==", ""]
for _, r in ex.iterrows():
    lines += [f"{r.customer_id} {r.brand}  risk %{r.risk*100:.0f}",
              f"   ↑ {r.riski_artiranlar}", f"   ↓ {r.riski_azaltanlar}", ""]

report = "\n".join(lines)
open("outputs/calibration_explain_report.txt", "w").write(report)
print(report)
print(f"toplam {time.time()-t0:.0f} sn")
