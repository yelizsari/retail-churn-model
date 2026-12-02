# Varsayımlar ve Kalibrasyon Hedefleri

Bu projedeki veri **tamamen sentetiktir**; marka adları, rakamlar ve müşteriler kurgusaldır.
Aşağıdaki her madde simülatörde bir parametreye karşılık gelir
(`churnsim/config.py`).

## 1. Grup ve markalar (kurgusal)

| Kod | Marka | Konum | Çekirdek kitle | Davranış |
|---|---|---|---|---|
| `AUR` | **Aurelle** | Köklü lüks moda evi (hazır giyim, eşarp, aksesuar, ev, gurme, gelinlik) | Kadın ağırlıklı (~%72), 40+ yaş, büyük şehir | Yüksek sepet, orta frekans, sadık çekirdek; kurumsal hediye alımları burada |
| `RIV` | **Rive** | Genç, erişilebilir, trend odaklı | 18–35 yaş, karma cinsiyet | Düşük sepet, indirim duyarlı, **tek ürün alıp kaybolma** (sneaker) çok yüksek |
| `ATL` | **Atlas Men** | Erkek giyim (takım, gömlek, ayakkabı) | Erkek (~%88), 30–55 yaş | Seyrek ama yüksek sepet; uzun alımlar arası süre |

- Müşteri ID'si **markalar arasında ortaktır** (aynı kişi birden fazla markadan alabilir).
- Sadakat programı **yoktur**; yalnızca bir önceki yılın harcama baremine göre kart indirimi verilir.

## 2. Müşteri tipleri
- `individual` (bireysel) ve `corporate` (kurumsal). Personel veri setine **alınmaz**.
- Kurumsal: müşterilerin ~%0.3'ü, Aurelle cirosunun ~%10'u; siparişlerin ~yarısı yılbaşında, kalanı
  bayram öncesi toplu hediye alımı (gurme, eşarp, aksesuar). Çoğunluğu Aurelle'de.

## 3. Segmentler (marka bazında, kart baremi)
- **1 Ocak — yıllık yenileme:** her marka için **bir önceki yılın net cirosuna** göre sıralama:
  ilk %1 → `exclusive`, %1–%15 → `massclusive`, kalan → `mass`. Geçen yıl alışveriş yapmamış ama daha önce
  yapmış müşteri de `mass`. `no_tx` = kayıtlı ama o markadan **hiç (tüm zamanlar)** alışveriş yapmamış.
  Segment **düşebilir** yalnızca burada.
- **Barem (TL eşik):** aynı anda yeni yılın eşikleri belirlenir = geçen yılın %99 / %85 dilim sınırı ×
  bu yılın beklenen fiyat artışı (`segment_thresholds` tablosu).
- **Yıl içi yükseltme:** müşterinin o yılki kümülatif (YTD) net cirosu eşiği geçtiği **işlem gününde**
  segmenti hemen yükselir (ör. geçen yıl 1.000 TL, bugün 300 bin TL harcadı → bugünden itibaren exclusive).
  Yeni kart indirimi bir sonraki alışverişten itibaren uygulanır.
- `no_tx` / yeni müşteri ilk alışverişinde `mass` olur (`reason = first_purchase`).
- Kayıtlı ama hiç alışveriş yapmamış kişiler (online üyelik, bülten, kart açtırıp almayan): her ay yeni müşteri
  sayısının %15'i kadar; `customers` tablosunda bulunur, `segment_history`'de `no_tx` (`reason = registration`).
  Siparişi olmadığı için churn modeline girmez.
- Sonuç `segment_history` tablosunda geçerlilik aralıkları olarak tutulur (`valid_from`, `valid_to`, `reason`:
  `annual_reset` / `first_purchase` / `upgrade`). Hiç kaydı olmayan = henüz hiç alışveriş yapmamış.
- Kart indirimi: exclusive %15, massclusive %10, mass %0. Segment elde tutmayı da iyileştirir (**nedensel** etki).
- Kalibrasyon hedefi: Aurelle'de 1 Ocak itibarıyla ~2.000 exclusive. Yıl içi yükseltmelerle yıl sonunda ~3.500'e
  çıkar (geçen yılın exclusive'leri + bu yıl eşiği geçenler).

## 4. Kanal
- Her işlem `online` veya `store`. Müşteri kanal tipi geçmişten türetilir:
  `online_only`, `store_only`, `hybrid`.
- Hibrit, **2+ siparişli müşteriler** arasında ve **ciro** bazında en büyük grup olmalı
  (tek siparişli müşteri tanım gereği tek kanallıdır).
- COVID: 2020 Mart ortası–Mayıs sonu mağazalar kapalı, 2021 Nisan sonu–Mayıs ortası tam kapanma.
- Sonrasında online eğiliminde **ılımlı** kalıcı artış (+6 puan, 3 yılda). Mağaza terk edilmedi:
  massclusive/exclusive müşteriler online'ı da denedi ama online olasılıkları %55 ile sınırlı → hibrit oldular.
- Kanal tercihi kutupludur: çoğu müşteri ya ağırlıkla online ya ağırlıkla mağaza alır. "Hibrit" tanımı bu yüzden
  belirleyicidir: gevşek tanım (her kanaldan ≥1 sipariş) 100 online + 1 mağaza siparişini de hibrit sayar.
  Kalibrasyon raporu gevşek ve katı (%20–%80) tanımı yan yana gösterir; analizde kanal **oranı** kullanılacak.

## 5. Zaman, takvim, fiyat
- Veri aralığı: **2019-01-01 → 2026-10-31** (günlük işlem). 2019 öncesi müşteriler vardır ama
  geçmişleri görünmez (**left-censoring**): 2019'daki "yeni müşteri" bilgisi güvenilmez.
- Ürün fiyatları config'de **2025 TL** olarak kategori bazında verilir (ör. Aurelle kadın giyim medyan 22.000 TL,
  Atlas takım 38.000 TL, Rive sneaker 5.500 TL). Fiyat = kategori medyanı × kategori içi fark (lognormal; aynı
  kategoride ucuz ve pahalı ürün) × müşterinin fiyat seviyesi × o ayın fiyat endeksi / 2025 endeksi.
- Tutarlar **nominal TL**. Yıllık fiyat artışı varsayımı (lüks segment kur etkisiyle TÜFE'nin üstünde):
  2019 %15, 2020 %20, 2021 %40, 2022 %80, 2023 %60, 2024 %45, 2025 %35, 2026 %28.
  → 2025 fiyat seviyesi 2019'un ~11 katı. Modelde nominal tutarları ham kullanmak hatadır.
- Mevsimsellik: Ocak ve Temmuz indirim dönemleri, Kasım sonu Black Friday, Aralık yılbaşı,
  Mart–Nisan / Eylül–Ekim sezon açılışları, bayram öncesi haftalar (tarihler yıla göre değişir), düğün sezonu,
  **okula dönüş** (Eylül; Ağustos sonunda yarısı kadar): Rive ×1.30, Atlas ×1.08, Aurelle etkisiz.
- Kurumsal siparişlerin ~yarısı **yılbaşında** (Aralık), kalanı ağırlıkla bayram öncesi.
- Hacim hedefi: grup genelinde yılda **~1 milyon sipariş** (makul: ~480 bin aktif müşteri × ~2 sipariş).

## 6. Davranış mekanizmaları (gizli değişkenler)
Simülatör "Buy-'Til-You-Die" (BG/NBD) mantığını genişletir. Her müşteri–marka ilişkisinin:
- `λ` alım hızı (Gamma heterojenlik), `p` her alım sonrası kopma olasılığı (Beta heterojenlik),
  aylık taban kopma hazardı,
- ilk alım sonrası "tek seferlik" kopma olasılığı (Rive'de sneaker ilk alımında en yüksek),
- indirim eğilimi `d` (indirim dönemlerinde alır, sezonda almaz) — **indirimli alanlar / sezon alanlar** segmentleri buradan doğar,
- iade eğilimi, online eğilimi, temel sepet büyüklüğü,
- çok küçük bir "balina" kitlesi (ağır kuyruk; online'da tek bireysel müşterinin 2025 cirosu ~38 milyon TL).

Saf BG/NBD varsayımlarını gevşeten, gerçek veriye özgü üç mekanizma:
- **Yavaş uzaklaşma:** kopma kararı verenlerin %60'ı aniden kaybolmaz; ortalama 6 ay boyunca alışveriş sıklığı
  her ay %15 azalır, sonra kopar (gerçek hayattaki "giderek seyrekleşme").
- **Geri kazanım (win-back):** kopmuş müşteri geri dönebilir (aylık %0,15; 24 ayda yarıya iner; izinli ×2,
  indirim ayında ×2). İlişkilerin ~%5'i en az bir kez geri kazanılır. 24 ay sonra dönen = "kayıp sonrası geri kazanım".
- **Hayat değişir:** her Ocak müşterinin alışveriş sıklığı rastgele biraz artar/azalır (sabit müşteri varsayımı yok).

Kopmayı etkileyen gözlenebilir sinyaller (modelin bulması gerekenler):
iletişim izni (SMS/e-posta), mağazası olan şehirde yaşamak, yaş, segment/kart indirimi,
indirim bağımlılığı, iade oranı, kanal tipi, kategori çeşitliliği, doğum günü hediyesi.

- **Doğum günü hediyesi**: 2021'den itibaren, izni olan ve doğum tarihi bilinen müşteriye gönderilir.
  Etki **kişiye göre değişir**: müşterilerin ~%35'i hiç tepki vermez; tepki verenlerde ek alım çarpanı
  Gamma dağılımından gelir, mağaza müşterisinde ve üst segmentte (daha büyük hediye) daha güçlüdür.
  Ek alımlar doğum gününden sonraki ~1 haftaya düşer; hediyeyle gelinen ayda kopma olasılığı yarıya iner.
  Doğrulama: doğum günü ayındaki sipariş payı tepkisizlerde %8,3 (=1/12), yüksek tepkililerde %21.

## 7. Veri kalitesi (bilinçli kirlilik)
- Doğum tarihinin ~%15'i boş, ~%3'ü varsayılan `1900-01-01`; cinsiyetin ~%5'i boş.
- Kurumsal müşterilerde yaş/cinsiyet yok.
- İadeler işlem satırında bayrak + iade tutarı olarak bulunur.

## 8. Yaşam döngüsü durumları (kural tabanlı, raporlama için)
`T` tarihinde son alımdan geçen süreye (recency) göre:

| Durum | Kural |
|---|---|
| `new_customer` | İlk alım son 6 ay içinde |
| `active` | Son alım ≤ 6 ay |
| `potential_churn` | 6–12 ay |
| `alert` | 12–24 ay |
| `churn` | 24–36 ay alım yok |
| `lost` | 36+ ay alım yok |

> Bu eşikler hatırlanan kırılımlara (active, new customer, potential churn, alert, churn, lost)
> göre varsayılmıştır.

## 9. Model hedefi (1/0) — grup bazlı %95 eşiği
Sabit "24 ay alım yok" kuralı herkese aynı süreyi tanır; sık alan sadık müşteri için 24 ay çok geç kalır.
Bunun yerine eşik müşterinin **sipariş sayısı grubuna** göre belirlenir (`churnmodel/labels.py`):

- **Grup** (snapshot `T` anında o markadaki toplam sipariş): `1`, `2-3`, `4-9`, `10+`.
  (İlk sürümde `4+` tek gruptu; 4 siparişli ile 50 siparişli aynı gruptaydı ve eşik çok sık gelenlere kayıyordu.)
- **Eşik** = o marka × gruptaki **geri dönen** müşterilerin %95'inin döndüğü süre, en fazla 24 ay.
  "%95 emin olarak churn" demek değildir; geri dönenlerin %95'i bu süre içinde döner demektir.
  Öğrenme: 36 ay takip edilebilen her siparişten sonraki siparişe kadar geçen süre; 36 ayda dönmeyen hesaba girmez.
- **Popülasyon:** `T` itibarıyla aktif (son 24 ayda ≥1 sipariş) bireysel müşteri–marka ilişkileri.
- `y = 1` ⇔ `(T, T + eşik]` aralığında o markadan **hiç alım yok**.
- Özellikler yalnızca `T` ve öncesinden üretilir (leakage yok). Değerlendirme zamana göre (out-of-time).

Öğrenilen eşikler (`outputs/churn_thresholds.csv`, ay):

| Marka | 1 sipariş | 2–3 | 4–9 | 10+ |
|---|---|---|---|---|
| Aurelle | 24,0 | 20,3 | 14,4 | 7,4 |
| Atlas Men | 24,0 | 21,9 | 16,1 | 8,6 |
| Rive | 24,0 | 20,6 | 14,3 | 7,3 |

- **Neden 36 ay takip?** Churn penceresi en fazla 24 ay olsa da dönüş sürelerini ölçmek için 36 ay izlenir.
  24 ay izlense 25. ayda dönen "hiç dönmedi" sayılır, eşik yapay kısalır (Aurelle 1 sipariş: 24 → 18,1 ay).
  Bedeli: eşik 2023-10'a kadarki siparişlerden öğrenilir.
- **Neden sipariş bazlı?** Her sipariş bir gözlem; sık gelen müşteri daha çok katkı verir. "Her müşteri bir oy"
  alternatifi eski 4+ grubunda eşiği 11,5 → 19,5 aya çıkarıyordu (sabit 24 aya yakın). Sorunu ağırlık değil
  grubun karışıklığıydı; 4–9 / 10+ ayrımıyla çözüldü.
- Churn oranı sabit 24 aya göre ~2–5 puan yüksek (2022-10: Aurelle %45,8, Atlas %49,0, Rive %69,5).
- Yanlış alarm (churn=1 etiketlenip 36 ay içinde geri dönen, 2022-10 snapshot):

| Marka | 1 sipariş | 2–3 | 4–9 | 10+ |
|---|---|---|---|---|
| Aurelle | %6,3 | %18,6 | %20,8 | %20,0 |
| Atlas Men | %5,7 | %15,6 | %17,8 | %18,8 |
| Rive | %2,9 | %10,3 | %12,0 | %13,0 |

- En uzun eşik 24 ay olduğundan etiketlenebilen son snapshot **2024-10-31**.
- Not: eşikler verinin tamamından (2026-10'a kadar) öğrenildi; bu bir **tanım** seçimidir (şirketin bir kez
  belirleyip sabitlediği kural gibi), özellik sızıntısı değildir. Daha katı bir deney için
  `fit_thresholds(..., end=<eğitim kesimi>)` ile yalnızca geçmiş veriden öğrenilebilir.
- **Erken uyarı etiketten gelmez:** model `T` anında bir olasılık skoru üretir; aksiyon (kampanya vb.)
  bu skorun eşiğiyle verilir. §8'deki yaşam döngüsü durumları raporlama içindir.

## 10. Özellikler (snapshot tabanlı, `churnmodel/features.py`)
Her (müşteri, marka, `T`) satırı yalnızca `T` ve öncesindeki veriyle hesaplanır. Etiketle aynı popülasyon.

| Grup | Özellikler |
|---|---|
| Recency / ritim | `recency_days`, `gap_mean_days`, `gap_std_days`, `gap_last_days`, `recency_over_gap` (son alımdan beri geçen süre ÷ kendi ortalama aralığı) |
| Frekans | `n_orders`, `orders_3m/6m/12m/24m`, `orders_prev12m`, `n_active_months`, `orders_per_year`, `is_single_order` |
| Tutar (reel 2025 TL) | `net_real_total`, `net_real_3m…24m`, `net_real_prev12m`, `avg_order_real`, `avg_items` |
| Trend | `trend_orders_12m` (son 12 ay − önceki 12 ay), `trend_spend_12m` (log fark) |
| İndirim / sezon | `disc_share`, `avg_campaign_disc`, `sale_month_share`, `card_disc_last` |
| Kanal | `online_share` (hibrit tanımı yerine oran), `n_stores`, `city_has_store` |
| Ürün | `n_categories`, `first_category` (Rive'de ilk sneaker), `return_order_share`, `return_amount_share` |
| Segment / ilişki | `segment` (T anındaki kart), `tenure_days`, `registration_days`, `first_order_left_censored`, `n_other_brands_active` |
| Demografi / izin | `age` (1900-01-01 = bilinmiyor), `gender`, `city`, `registration_channel`, `sms_optin`, `email_optin`, `any_optin`, `birth_month`, `bday_month_share` |

- Reel tutar: nominal / ayın fiyat endeksi × 2025 ortalama endeksi. Endeks config'deki fiyat artışı varsayımı
  (gerçek hayatta TÜFE ya da şirketin fiyat endeksi gibi dış bir seri).
- Bilinen kısıt: SMS/e-posta izni ve şehir **bugünkü** değerdir (geçmişe ait sürüm tutulmadı); gerçek veride
  izin geçmişi snapshot tarihine göre alınmalı.
- Tek değişkenli AUC (2022-10): en güçlüler `recency_days` 0,74, `orders_12m` 0,73, `net_real_12m` 0,72,
  `recency_over_gap` 0,71. 0,9 üstü bir özellik yok → sızıntı işareti yok.

## 11. Modeller ve ilk sonuçlar (`train_models.py`, `outputs/model_report.txt`)
**Bölme (out-of-time):** eğitim 2021-04 / 2021-10 / 2022-04, doğrulama 2022-10, test 2023-10 / 2024-04 / **2024-10**.
Eğitimde yalnızca 2024-10 karar anında etiketi kesinleşmiş snapshot'lar kullanılır (gerçekçi kurulum).

**BG/NBD** (`churnmodel/bgnbd.py`): her snapshot × marka için yalnızca T'ye kadarki veriyle, aktif olmayanlar dahil
tüm kohortla öğrenilir. Skor = P(etiket ufkunda hiç alım yok) = (1 − P(alive)) + P(alive) × P(sessiz kalır).
Gerçek parametrelerle karşılaştırma (2022-10, balina/kurumsal hariç):

| Marka | Gerçek yıllık alım | BG/NBD | Gerçek kopma p | BG/NBD |
|---|---|---|---|---|
| Aurelle | 2,34 | 2,36 | 0,086 | 0,070 |
| Atlas Men | 1,82 | 1,71 | 0,104 | 0,082 |
| Rive | 2,04 | 1,54 | 0,183 | 0,142 |

(Gerçek p tek seferlik kopmayı ve aylık hazard'ı içermez; BG/NBD bunları da p'ye yedirir.)

**Test 2024-10 (n=667.858, gerçek churn %56,2):**

| Model | AUC | PR-AUC | İlk %10 lift | Log loss |
|---|---|---|---|---|
| Kural: recency | 0,730 | 0,756 | 1,50 | – |
| Kural: recency / grup eşiği | 0,680 | 0,715 | 1,36 | – |
| BG/NBD | 0,793 | 0,823 | 1,65 | 0,549 |
| Lojistik regresyon | 0,784 | 0,821 | 1,65 | 0,557 |
| LightGBM | 0,796 | 0,829 | 1,66 | 0,542 |
| **LightGBM + BG/NBD skorları** | **0,799** | **0,831** | 1,66 | **0,540** |
| Aynısı, marka başına ayrı model | 0,793 | 0,826 | 1,65 | 0,548 |

Gözlemler:
- **BG/NBD çok güçlü bir taban**; ML'in kazancı küçük (+0,006 AUC). Beklenen bir durum: verinin çekirdeği BG/NBD ailesinden
  üretildi, gözlenebilir etkiler (izin, indirim, kanal…) orta büyüklükte. Gerçek veride ML kazancı genelde daha büyüktür.
- LightGBM'in en önemli girdisi BG/NBD skoru (gain'in %64'ü) → ikisi rakip değil, tamamlayıcı.
- **Tek model + marka özelliği**, marka başına ayrı modelden iyi (daha çok veri, ortak örüntüler).
- En zor grup **tek siparişliler** (AUC ~0,67): geçmiş ritim yok, yalnızca ilk alışveriş ve profil bilgisi var.
- Kalibrasyon: orta-üst dilimlerde 3–5 puan fazla tahmin (zaman kayması); kampanya bütçesi için olasılık
  kullanılacaksa son snapshot'la yeniden kalibrasyon gerekir.
- `registration_days` önemli: 2019 öncesi geçmişi görünmeyen müşterilerin gerçek kıdemini taşıyor (left-censoring'i telafi ediyor).

## 12. Kalibrasyon ve açıklanabilirlik (`calibrate_explain.py`, `outputs/calibration_explain_report.txt`)
**Kalibrasyon.** LightGBM orta-üst risk dilimlerinde fazla tahmin ediyordu (zaman kayması). 2022-10 doğrulama
tahminleriyle (karar anında etiketi bilinen en güncel snapshot) iki yöntem öğrenildi, testlerde değerlendirildi:

| Test 2024-10 | Ham | Platt | İzotonik |
|---|---|---|---|
| ECE (dilimlerde ort. sapma) | 2,2 puan | **1,4 puan** | 1,5 puan |
| En kötü dilim sapması | 5,2 puan | **3,4 puan** | 3,5 puan |
| Ortalama tahmin (gerçek %56,2) | %58,3 | %57,0 | %57,0 |

- Platt seçildi (2 parametre, sıralamayı/AUC'yi değiştirmez). Kazanç orta düzeyde; 6.–7. dilimlerde hâlâ
  ~3 puan fazla tahmin var. Kalan sapma zaman kaymasından; canlıda her yeni snapshot'la yeniden kalibre edilmeli.
- 2024-04 testinde Platt belirgin iyileştirme getirmedi (ECE 1,8 → 1,6) — etki snapshot'a göre değişiyor.

**SHAP (LightGBM'in TreeSHAP'i).** Her özelliğin her müşteri için riske log-odds katkısı. 2024-10'dan 100 bin
müşteri örneklemi. En etkili: BG/NBD churn olasılığı (açık ara), alışveriş yapılan ay sayısı, üyelik süresi,
kişisel ritme göre gecikme, iletişim izni.

Model, simülatöre gömülü (ama ona söylenmeyen) etkileri **doğru yönde** buldu:

| Simülatördeki etki | SHAP yönü |
|---|---|
| İndirimli alım payı ↑ → kopma ↑ | ✓ (+) |
| Online payı ↑ → kopma ↑ | ✓ (+) |
| İade payı ↑ → kopma ↑ | ✓ (+) |
| İletişim izni → kopma ↓ | ✓ (−) |
| Şehirde mağaza → kopma ↓ | ✓ (−) |
| Yaş ↑ → kopma ↓ | ✓ (−) |
| İlk alım sneaker → tek seferlik kopma ↑ | ✓ (en yüksek kategori katkısı) |
| Exclusive / massclusive → kopma ↓ | ✓ (−) |

- Müşteri bazında "riski artıran / azaltan ilk 3 neden": `data/customer_reasons.parquet`, örnekler
  `outputs/customer_reasons_sample.csv`.
- Not: çok riskli ve çok güvenli müşterilerde açıklamaya BG/NBD skoru hâkim (ritim bilgisi). Pazarlama mesajı
  seçmek için ritim dışındaki nedenler (indirim, kanal, izin, kategori) ayrıca filtrelenebilir.

## 13. Kime kampanya? (`campaign_analysis.py`, `outputs/campaign_report.txt`)
Teklif: bir sonraki alışverişte %15 indirim. Müşteri başına beklenen kazanç (`churnmodel/campaign.py`):

    EV = p · s · (m · V − d · A)  −  (1 − p) · r · d · A  −  c

| Sembol | Anlam | Varsayım |
|---|---|---|
| p | kalibre edilmiş churn olasılığı | model |
| s | kurtarma oranı (churn olacak birinin teklif sayesinde kalması) | %10 |
| m | brüt marj | %55 |
| V | kalırsa 12 aylık harcama (son 24 ayın yıllık ortalaması, reel TL) | veri |
| d, A | indirim oranı, ortalama sepet | %15, veri |
| r | zaten gelecek müşterinin indirimi kullanması (yamyamlaşma) | %50 |
| c | iletişim maliyeti | 10 TL |

Değerlendirme 2024-10 snapshot'ında, model tahmini yerine **gerçek** churn sonucu konarak yapıldı
(listedeki gerçek churn'ler kurtarılabilir, gerçekten gelenler indirimi boşa kullanır).

| Aynı 50.000 kişi, strateji | Listede gerçek churn | Ort. değer (TL) | Gerçekleşen kazanç |
|---|---|---|---|
| Rastgele | %56 | 42 bin | −2,2 M TL |
| Yalnızca değer (en çok harcayan) | %31 | 256 bin | 18,1 M TL |
| Yalnızca risk (en yüksek p) | %94 | 29 bin | 62,1 M TL |
| Risk × değer | %60 | 188 bin | 95,1 M TL |
| **Beklenen kazanç (EV)** | %72 | 131 bin | **134,9 M TL** |

Gözlemler:
- **Yalnızca riske göre** seçmek, kaybedilecek ama değeri düşük müşterileri (çoğu tek siparişli) hedefler.
  **Yalnızca değere göre** seçmek, zaten gelecek sadık müşterilere boşuna indirim verir. EV ikisini dengeler:
  aynı bütçeyle risk sıralamasının ~2,2 katı kazanç.
- Risk × değer tablosu: risk %40'ın altındayken her değer diliminde zarar (yamyamlaşma); %60 üstünde
  her dilimde kâr; en yüksek kazanç **yüksek risk + yüksek değer** hücresinde (kişi başı ~5.300 TL).
- EV listesi popülasyona göre massclusive/exclusive ve 10+ siparişli müşterilere ağırlık veriyor; %73'ü Aurelle.
- Bütçe sınırı yoksa en kârlı liste ~307 bin kişi (181 M TL). Herkese göndermek −32 M TL.
- **Duyarlılık:** kurtarma oranı %5–20, indirim %10–20 arasında değiştiğinde en kârlı liste boyu 107 bin – 598 bin
  arasında oynuyor; ama EV sıralaması her senaryoda aynı boydaki risk sıralamasını geçiyor.

Kısıt: kurtarma oranı herkes için sabit varsayıldı. Gerçekte teklife yalnızca bir kısım müşteri tepki verir
("ikna edilebilirler"); bunu ölçmek için **A/B testi** ve ardından **uplift modeli** gerekir.

## 14. A/B testi ve uplift (`experiment_uplift.py`, `outputs/uplift_report.txt`)
Simülasyon hiç kampanya görmedi; deney mevcut verinin üstüne **yarı sentetik** kurulur (`churnmodel/uplift.py`):
- `Y0` = gerçekleşen churn (teklif yokken). Teklif gelseydi churn olacak biri **kişiye özel** `s` olasılıkla kurtarılır.
- `s` gizli değişkenlerden: iletişim izni yoksa 0 (mesaj ulaşmaz); indirim eğilimi yükseldikçe artar (%5 → %35);
  snapshot'tan ≥ 9 ay önce kopmuş "kayıp dava" müşteride × 0,25. Zaten gelecek müşterinin indirimi kullanması da indirim eğilimine bağlı.
- Bu sayede her müşterinin **gerçek uplift'i** bilinir; gerçek hayatta yalnızca A/B ile ortalaması ölçülebilir.

**Örneklem büyüklüğü** (kontrol churn %54,8, α = 0,05, güç %80): 1 puanlık düşüşü görmek için kol başına ~39 bin,
2 puan için ~9,8 bin, 5 puan için ~1,6 bin kişi.

**Deney (2022-10, 607 bin kişi, yarısına teklif):** churn %54,8 → %49,4; ölçülen etki **5,4 puan** (%95 GA 5,2–5,7),
gerçek etki 5,5 puan. İzinsiz müşteride etki 0; indirim payı yüksek olanlarda ve orta/yüksek riskte daha büyük.

**Uplift modeli:** T-learner — kontrol ve teklif kollarında ayrı LightGBM churn modeli; uplift = p_kontrol − p_teklif.
Tahmin dilimleri gerçek uplift'i doğru sıralıyor (en alt dilim %1,8, en üst %13,5); sıra korelasyonu 0,39
(risk skorunun gerçek uplift'le korelasyonu 0,27).

**2024-10'da 50.000 kişilik kampanya, gerçek sonuçlara göre:**

| Strateji | Kurtarılan kişi | Kazanç |
|---|---|---|
| Rastgele | 2.824 | 7 M TL |
| En yüksek risk | 1.857 | 27 M TL |
| Beklenen kazanç (sabit %10 kurtarma) | 2.249 | 101 M TL |
| **Beklenen kazanç, yalnızca izinli** | 2.858 | **108 M TL** |
| **Uplift** | **7.227** | 32 M TL |
| Uplift ile kazanç (p × ŝ × değer) | 3.117 | 97 M TL |
| Kâhin (gerçek sonuçları bilen) | 9.116 | 334 M TL |

Gözlemler:
- **En riskli müşteriyi hedeflemek, rastgeleden bile az kişi kurtarıyor.** Risk listesinin %91'i "kayıp dava":
  çoktan kopmuş, teklife tepki vermeyen ya da izni olmadığı için mesajı hiç almayan müşteriler.
- **Uplift, kurtarılan kişi sayısını risk sıralamasının ~4 katına çıkarıyor**: listenin %45'i ikna edilebilir (popülasyonda %14).
- **Kâr hedefinde değer baskın.** Müşteri değerleri arasındaki fark yüzlerce kat, kurtarılma olasılıkları arasındaki fark
  birkaç kat; bu yüzden kazanç sıralamasında değer ve risk belirleyici, uplift tahmini küçük katkı yapıyor.
  En kârlı basit kural: **beklenen kazanç + yalnızca iletişim izni olanlar**.
- Karar hedefe bağlı: **müşteri sayısı** (ör. aktif müşteri tabanını korumak) → uplift; **ciro/kâr** → beklenen kazanç.
- Kâhin farkı büyük ama çoğu "kimin churn olacağını kesin bilmekten" geliyor; uplift tahminindeki gürültü küçük pay.

**Bilinen simülatör kusuru:** 96 kişi aynı markada iki ayrı ilişki olarak üretilmiş (1,6 milyon ilişkinin %0,006'sı);
işlemleri tek müşteri–marka altında birleşiyor. Etkisi ihmal edilebilir; uplift adımında iki ilişkinin ortalaması alınır.
