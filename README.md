# Çok Markalı Lüks Moda Perakendesinde Churn Tahmini

Türkiye'de faaliyet gösteren, üç markalı kurgusal bir moda grubu (**Aurelle**, **Rive**, **Atlas Men**)
için uçtan uca churn projesi. Veri **tamamen sentetiktir**; işlem seviyesinde simüle edilir,
RFM/segment/churn etiketleri bu işlemlerden türetilir.

## Yapı
```
churnsim/          simülatör paketi
  config.py        tüm parametreler (marka profilleri, etkiler, kalibrasyon)
  calendar.py      fiyat endeksi (enflasyon), COVID, indirim/sezon/bayram takvimi
  simulate.py      kişi -> müşteri-marka ilişkisi -> aylık alım/kopma simülasyonu
  validate.py      kalibrasyon raporu
churnmodel/        modelleme paketi
  labels.py        grup bazlı %95 churn eşiği ve snapshot etiketleri
  features.py      snapshot tabanlı özellikler (RFM, ritim, trend, indirim, kanal, segment, demografi)
  bgnbd.py         BG/NBD (scipy ile): öğrenme, P(alive), P(ufukta alım yok)
  explain.py       kalibrasyon (Platt / izotonik) ve SHAP neden metinleri
  campaign.py      kampanya ekonomisi: beklenen kazanç (risk × değer − yamyamlaşma − maliyet)
  uplift.py        yarı sentetik A/B deneyi, örneklem büyüklüğü, güven aralığı
docs/assumptions.md  varsayımlar, hedefler, churn tanımı
generate_data.py   veriyi üretir -> data/*.parquet, outputs/calibration_report.txt
export_samples.py  500 müşterilik örnek -> samples/*.csv ve samples/ornek_veri.xlsx
build_labels.py    eşikleri öğrenir -> outputs/churn_thresholds.csv, data/labels.parquet, outputs/label_report.txt
build_features.py  özellik tablosu -> data/features.parquet (~5M satır, ~3,5 dk)
build_bgnbd.py     snapshot × marka BG/NBD -> data/bgnbd_scores.parquet, outputs/bgnbd_params.csv
train_models.py    kural / BG/NBD / lojistik / LightGBM, out-of-time -> outputs/model_report.txt
calibrate_explain.py  kalibrasyon + SHAP -> outputs/calibration_explain_report.txt, customer_reasons_sample.csv
campaign_analysis.py  hedefleme stratejileri ve duyarlılık -> outputs/campaign_report.txt
experiment_uplift.py  A/B testi + uplift modeli (T-learner) -> outputs/uplift_report.txt
notebooks/01_eda.ipynb  keşifsel analiz (8 grafik); notebooks/build_eda.py ile yeniden üretilir
```

## Kurulum
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python generate_data.py            # tam ölçek, ~20 sn, ~8M işlem
.venv/bin/python generate_data.py --scale 0.1
.venv/bin/python build_labels.py             # churn etiketleri, ~20 sn
.venv/bin/python build_features.py           # özellikler, ~3,5 dk
.venv/bin/python build_bgnbd.py              # BG/NBD, ~30 sn
.venv/bin/python train_models.py             # modeller, ~7 dk
.venv/bin/python calibrate_explain.py        # kalibrasyon + SHAP, ~4,5 dk
.venv/bin/python campaign_analysis.py        # kime kampanya, ~5 sn
.venv/bin/python experiment_uplift.py        # A/B + uplift, ~25 sn
.venv/bin/python notebooks/build_eda.py      # EDA defterini çalıştırıp kaydeder, ~40 sn
```

## Tablolar
| Tablo | İçerik |
|---|---|
| `transactions` | sipariş: müşteri, marka, tarih, kanal, mağaza, kategori, adet, brüt/net tutar, kampanya ve kart indirimi, iade |
| `customers` | tip (bireysel/kurumsal), cinsiyet, doğum tarihi, şehir, kayıt tarihi/kanalı, SMS/e-posta izni |
| `segment_history` | marka bazlı segment geçmişi (no_tx / mass / massclusive / exclusive): yıllık yenileme, yılın ilk alışverişi ve anlık barem yükseltmeleri (`valid_from`–`valid_to`) |
| `segment_thresholds` | her yılın TL barem eşikleri (massclusive / exclusive) |
| `stores` | mağaza, marka, şehir, tip |
| `_truth` | gizli simülasyon parametreleri — **sadece doğrulama için, modelde kullanılmaz** |

## Kalibrasyon (tam ölçek, seed=42)
- Yıllık ~1,0–1,1M sipariş; 2020'de COVID düşüşü
- Aurelle'de 1 Ocak itibarıyla ~1.800–2.200 exclusive (yıl içi yükseltmelerle yıl sonu ~3.000–3.700)
- 2025'te online en yüksek bireysel ciro ≈ 39M TL
- Kurumsal ciro payı: Aurelle %10, Atlas %5
- Tek siparişli müşteri: Rive %60, Atlas %39, Aurelle %33
- 24 aylık churn oranı (2022-10 snapshot): Aurelle %42, Atlas %47, Rive %68

Ayrıntılar: `outputs/calibration_report.txt`.

## Churn tanımı
Sabit 24 ay yerine sipariş sayısı grubuna göre eşik: geri dönenlerin %95'inin döndüğü süre, en fazla 24 ay
(Aurelle: 1 sipariş 24 ay, 2–3 sipariş 20 ay, 4–9 sipariş 14,4 ay, 10+ sipariş 7,4 ay). Ayrıntı: `docs/assumptions.md` §9.

## Sonuçlar (test: 2024-10 snapshot'ı)
| Model | AUC | İlk %10 lift |
|---|---|---|
| Kural (recency) | 0,730 | 1,50 |
| BG/NBD | 0,793 | 1,65 |
| Lojistik regresyon | 0,784 | 1,65 |
| LightGBM + BG/NBD | **0,799** | 1,66 |

Platt kalibrasyonu sonrası dilimlerde ortalama sapma 2,2 → 1,4 puan. SHAP, simülatöre gömülü etkileri
(indirim, online, iade ↑ risk; izin, mağaza, yaş, üst segment ↓ risk; ilk alımı sneaker olanlar ↑) doğru yönde buldu.

**Kime kampanya?** Aynı 50.000 kişilik bütçeyle beklenen kazanç sıralaması, yalnızca riske göre seçmenin
~2,2 katı kazanç getiriyor (varsayımlar: %10 kurtarma, %15 indirim, %55 marj).

**A/B ve uplift:** En riskli müşterileri hedeflemek rastgeleden bile az kişi kurtarıyor (çoğu kayıp dava ya da
izinsiz). Uplift modeli aynı bütçeyle ~4 kat fazla müşteri kurtarıyor; kâr hedefinde ise değer baskın.

Ayrıntı ve yorum: `docs/assumptions.md` §11–14, `outputs/model_report.txt`, `outputs/calibration_explain_report.txt`, `outputs/campaign_report.txt`, `outputs/uplift_report.txt`.

## Yol haritası
1. ✅ Sentetik veri üretimi
2. ✅ Churn etiketi (grup bazlı %95)
3. ✅ Snapshot tabanlı özellikler
4. ✅ Keşifsel analiz (`notebooks/01_eda.ipynb`)
5. ✅ Modeller: kural → BG/NBD → lojistik → LightGBM; tek model vs marka başına
6. ✅ Out-of-time değerlendirme (AUC, PR-AUC, lift, kalibrasyon)
7. ✅ Kalibrasyon ve açıklanabilirlik (SHAP)
8. ✅ İş aksiyonu: beklenen kazanç ile hedefleme, duyarlılık analizi
9. ✅ A/B testi ve uplift modeli
