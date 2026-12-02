"""Modelleri eğit ve zamana göre (out-of-time) karşılaştır.

    python train_models.py      # önce build_labels, build_features, build_bgnbd

Bölme (karar anı 2024-10-31'de gerçekten elde olacak etiketlerle):
    eğitim     : 2021-04, 2021-10, 2022-04 snapshot'ları
    doğrulama  : 2022-10 (erken durdurma; etiketi 2024-10'da kesinleşir)
    test       : 2024-10 (asıl), ayrıca 2023-10 ve 2024-04

Modeller:
    kural_recency     son alımdan beri geçen gün
    kural_esik_orani  recency / o grubun churn eşiği (yaşam döngüsü kuralına en yakın)
    bgnbd             BG/NBD P(etiket ufkunda alım yok)
    lojistik          seçili özellikler, log dönüşümü + standartlaştırma
    lgbm              tüm özellikler
    lgbm_bg           tüm özellikler + BG/NBD skorları

Çıktılar: outputs/model_report.txt, data/test_predictions.parquet, data/valid_predictions.parquet,
          data/models/lgbm_bg.txt
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from churnmodel.features import CATEGORICAL, NON_FEATURES

t0 = time.time()
TRAIN = ["2021-04-30", "2021-10-31", "2022-04-30"]
VALID = ["2022-10-31"]
TESTS = ["2023-10-31", "2024-04-30", "2024-10-31"]
MAIN_TEST = "2024-10-31"

F = pd.read_parquet("data/features.parquet")
bg = pd.read_parquet("data/bgnbd_scores.parquet")
lab = pd.read_parquet("data/labels.parquet", columns=["customer_id", "brand", "snapshot", "threshold_days"])
F = F.merge(bg, on=["customer_id", "brand", "snapshot"], how="left").merge(
    lab, on=["customer_id", "brand", "snapshot"], how="left")
F["snapshot"] = F.snapshot.dt.strftime("%Y-%m-%d")
for c in CATEGORICAL:
    F[c] = F[c].astype("category")
F["group"] = F.group.astype(str)

BG = ["bg_p_alive", "bg_p_churn", "bg_exp_12m"]
FEATS = [c for c in F.columns if c not in NON_FEATURES + BG]
tr, va = F[F.snapshot.isin(TRAIN)], F[F.snapshot.isin(VALID)]
te = F[F.snapshot.isin(TESTS)].copy()
print(f"eğitim {len(tr):,} · doğrulama {len(va):,} · test {len(te):,}  ({time.time()-t0:.0f} sn)")

scores: dict[str, np.ndarray] = {}

# ------------------------------------------------------------------ kurallar ve BG/NBD
scores["kural_recency"] = te.recency_days.to_numpy()
scores["kural_esik_orani"] = (te.recency_days / te.threshold_days).to_numpy()
scores["bgnbd"] = te.bg_p_churn.to_numpy()

# ------------------------------------------------------------------ lojistik regresyon
LOG_NUM = ["recency_days", "n_orders", "orders_12m", "net_real_12m", "avg_order_real", "tenure_days",
           "n_categories", "trend_orders_12m", "online_share", "disc_share", "return_order_share", "n_stores"]
PLAIN = ["recency_over_gap", "any_optin", "city_has_store", "is_single_order"]
CAT_LR = ["brand", "segment", "first_category"]


def lr_frame(d):
    x = d[LOG_NUM + PLAIN + CAT_LR].copy()
    x["recency_over_gap"] = np.log1p(x.recency_over_gap.fillna(x.recency_days / 30).clip(0, 100))
    x["trend_orders_12m"] = np.sign(x.trend_orders_12m) * np.log1p(x.trend_orders_12m.abs())
    for c in ["any_optin", "city_has_store", "is_single_order"]:
        x[c] = x[c].astype(float)
    for c in CAT_LR:
        x[c] = x[c].astype(str)
    return x


SIGNED = ["trend_orders_12m"]
lr = make_pipeline(
    ColumnTransformer([
        ("log", make_pipeline(FunctionTransformer(lambda a: np.log1p(np.clip(a, 0, None))), StandardScaler()),
         [c for c in LOG_NUM if c not in SIGNED]),
        ("num", StandardScaler(), SIGNED + PLAIN),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=100), CAT_LR),
    ]),
    LogisticRegression(max_iter=500, C=1.0),
)
lr.fit(lr_frame(tr), tr.churn)
scores["lojistik"] = lr.predict_proba(lr_frame(te))[:, 1]
print(f"lojistik bitti ({time.time()-t0:.0f} sn)")

# ------------------------------------------------------------------ LightGBM
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)


def train_lgb(cols, trd=tr, vad=va):
    dtr = lgb.Dataset(trd[cols], trd.churn)
    dva = lgb.Dataset(vad[cols], vad.churn, reference=dtr)
    return lgb.train(PARAMS, dtr, 3000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


m_lgb = train_lgb(FEATS)
scores["lgbm"] = m_lgb.predict(te[FEATS], num_iteration=m_lgb.best_iteration)
print(f"lgbm bitti: {m_lgb.best_iteration} ağaç ({time.time()-t0:.0f} sn)")
m_bg = train_lgb(FEATS + BG)
scores["lgbm_bg"] = m_bg.predict(te[FEATS + BG], num_iteration=m_bg.best_iteration)
print(f"lgbm_bg bitti: {m_bg.best_iteration} ağaç ({time.time()-t0:.0f} sn)")

# marka başına ayrı model (deney)
per_brand = np.zeros(len(te))
for b in te.brand.cat.categories:
    m = train_lgb(FEATS + BG, tr[tr.brand == b], va[va.brand == b])
    idx = (te.brand == b).to_numpy()
    per_brand[idx] = m.predict(te.loc[idx, FEATS + BG], num_iteration=m.best_iteration)
scores["lgbm_bg_marka_basina"] = per_brand
print(f"marka başına modeller bitti ({time.time()-t0:.0f} sn)")


# ------------------------------------------------------------------ değerlendirme
def lift_at(y, s, frac=0.10):
    k = max(int(len(y) * frac), 1)
    top = np.argsort(-s)[:k]
    return y[top].mean() / y.mean()


PROB_MODELS = ["bgnbd", "lojistik", "lgbm", "lgbm_bg", "lgbm_bg_marka_basina"]
lines = []
for T in TESTS:
    m = (te.snapshot == T).to_numpy()
    y = te.churn.to_numpy()[m]
    rows = []
    for name, s in scores.items():
        r = dict(model=name, AUC=roc_auc_score(y, s[m]), PR_AUC=average_precision_score(y, s[m]),
                 lift_ilk10=lift_at(y, s[m]))
        if name in PROB_MODELS:
            p = np.clip(s[m], 1e-6, 1 - 1e-6)
            r.update(logloss=log_loss(y, p), brier=brier_score_loss(y, p), ort_tahmin=p.mean())
        rows.append(r)
    t = pd.DataFrame(rows).set_index("model").round(4)
    lines += [f"== Test {T}  (n={m.sum():,}, gerçek churn %{y.mean()*100:.1f}) ==", t.to_string(), ""]

m = (te.snapshot == MAIN_TEST).to_numpy()
tm = te[m]
y = tm.churn.to_numpy()

lines.append(f"== {MAIN_TEST}: marka × sipariş grubu AUC ==")
rows = []
for (b, g), idx in tm.groupby(["brand", "group"], observed=True).groups.items():
    pos = tm.index.get_indexer(idx)
    yy = y[pos]
    if yy.min() == yy.max():
        continue
    rows.append(dict(brand=b, group=g, n=len(pos), churn=yy.mean(),
                     **{k: roc_auc_score(yy, scores[k][m][pos]) for k in ["kural_esik_orani", "bgnbd", "lgbm_bg"]}))
lines += [pd.DataFrame(rows).round(3).to_string(index=False), ""]

lines.append(f"== {MAIN_TEST}: kalibrasyon (lgbm_bg, tahmin ondalıkları) ==")
cal = pd.DataFrame(dict(p=scores["lgbm_bg"][m], y=y))
cal["ondalik"] = pd.qcut(cal.p, 10, labels=False) + 1
lines += [cal.groupby("ondalik").agg(ort_tahmin=("p", "mean"), gercek=("y", "mean"), n=("y", "size")).round(3).to_string(), ""]

lines.append(f"== {MAIN_TEST}: marka bazında kalibrasyon ==")
cal["brand"] = tm.brand.to_numpy()
cal["bg"] = scores["bgnbd"][m]
lines += [cal.groupby("brand", observed=True).agg(gercek=("y", "mean"), lgbm_bg=("p", "mean"), bgnbd=("bg", "mean")).round(3).to_string(), ""]

imp = pd.Series(m_bg.feature_importance("gain"), index=FEATS + BG)
lines += ["== Özellik önemi (lgbm_bg, gain payı, ilk 20) ==", (imp / imp.sum()).sort_values(ascending=False).head(20).round(3).to_string(), ""]

report = "\n".join(lines)
open("outputs/model_report.txt", "w").write(report)
print(report)

out = te[["customer_id", "brand", "snapshot", "group", "churn"]].copy()
for k in ["kural_esik_orani", "bgnbd", "lojistik", "lgbm_bg"]:
    out[k] = scores[k]
out.to_parquet("data/test_predictions.parquet", index=False)

# kalibrasyon ve açıklama adımları için: model + doğrulama tahminleri
from pathlib import Path
Path("data/models").mkdir(parents=True, exist_ok=True)
m_bg.save_model("data/models/lgbm_bg.txt", num_iteration=m_bg.best_iteration)
pd.Series(FEATS + BG).to_csv("data/models/lgbm_bg_features.csv", index=False, header=False)
va[["customer_id", "brand", "snapshot", "group", "churn"]].assign(
    lgbm_bg=m_bg.predict(va[FEATS + BG], num_iteration=m_bg.best_iteration)
).to_parquet("data/valid_predictions.parquet", index=False)
print(f"toplam {time.time()-t0:.0f} sn")
