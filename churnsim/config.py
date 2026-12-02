"""Sentetik veri setinin TÜM ayarları. Gerekçeler: docs/assumptions.md

Kullanım: bir değeri değiştir -> kaydet -> `python generate_data.py` -> outputs/calibration_report.txt'e bak.

Okuma rehberi
-------------
* "..._mean" ile biten değerler: müşterilerin ORTALAMASI. Her müşteri bu ortalamanın etrafında
  kendine özgü bir değer alır (kimi daha sık alır, kimi daha az...).
* "..._mult" ile biten değerler: çarpan. 1.0 = etkisiz, 0.5 = yarıya indirir, 2.0 = iki katına çıkarır.
* Tutarlar 2019 TL'sidir; sonraki yıllar fiyat artışıyla (price_growth) büyür.
"""
from dataclasses import dataclass, field


@dataclass
class BrandParams:
    code: str
    name: str

    # --- Demografi ---
    female_share: float
    age_mean: float
    age_sd: float
    age_min: int
    age_max: int

    # --- Müşteri hacmi (scale=1 için) ---
    customers_at_start: int        # 2019-01-01'de zaten müşterimiz olan kişi sayısı (geçmişleri veride yok)
    new_customers_per_month: int   # 2019'da her ay gelen yeni müşteri
    new_customer_growth: float     # yeni müşteri sayısının yıllık büyümesi (0.04 = %4)

    # --- Alışveriş sıklığı ---
    purchases_per_year_mean: float  # aktif bir müşteri yılda ortalama kaç kez alışveriş yapar
    purchase_rate_shape: float      # müşteriler arası fark: KÜÇÜK = çok farklı (az sayıda çok sık gelen), BÜYÜK = herkes benzer

    # --- Kopma (müşteriyi kaybetme) ---
    dropout_per_purchase_mean: float  # her alışverişten sonra "bir daha gelmeme" olasılığı, müşteriler ortalaması
    dropout_variety: float            # müşteriler arası fark: KÜÇÜK = sadık ve kaçak müşteriler çok ayrışır
    one_and_done: float               # ilk alışverişten sonra ek "tek seferlik müşteri" olasılığı (taban)
    monthly_dropout: float            # alışveriş yapmasa da her ay kopma olasılığı (taşınma, rakibe geçiş...)
    age_dropout_mult: float           # yaş 1 standart sapma arttıkça kopma çarpanı (<1 = yaşlılar daha sadık)

    # --- Fiyat ---
    # Ürün fiyatı = kategorinin 2025 medyan fiyatı × ürün farkı (kategori içi) × müşterinin fiyat seviyesi
    #               × o ayın fiyat endeksi / 2025 endeksi
    price_level_spread: float    # müşteriler arası fark: kimi hep pahalı ürünü seçer, kimi ucuzu (0 = herkes aynı)

    # --- Davranış eğilimleri (0-1 arası, müşteri başına) ---
    discount_affinity_mean: float  # indirim eğilimi: 1'e yakın = sadece indirimde alır, 0'a yakın = sezonda tam fiyat alır
    online_affinity_mean: float    # online eğilimi: bir siparişin online olma olasılığı

    # --- Ürün ve takvim ---
    categories: dict          # kategori -> (sipariş payı, 2025 medyan ürün fiyatı TL, kategori içi fiyat yayılımı)
    seasonality: tuple        # Ocak..Aralık talep çarpanı
    back_to_school_mult: float  # Eylül talep çarpanı (Ağustos sonunda yarısı kadar)

    # --- Kurumsal ---
    corporate_at_start: int
    new_corporate_per_month: float
    corporate_categories: dict

    # --- Çok yüksek harcayanlar ("balina") ---
    whale_share: float

    # --- Mağazalar: şehir -> mağaza sayısı ---
    stores: dict


AURELLE = BrandParams(
    code="AUR", name="Aurelle",
    female_share=0.72, age_mean=49, age_sd=12, age_min=20, age_max=88,
    customers_at_start=210_000, new_customers_per_month=4_000, new_customer_growth=0.04,
    purchases_per_year_mean=2.3, purchase_rate_shape=1.1,
    dropout_per_purchase_mean=0.15, dropout_variety=10.6, one_and_done=0.30,
    monthly_dropout=0.006, age_dropout_mult=0.82,
    price_level_spread=0.45,
    discount_affinity_mean=0.36, online_affinity_mean=0.33,
    categories={
        "womenswear": (0.30, 22_000, 0.55), "menswear": (0.10, 20_000, 0.55),
        "scarves_accessories": (0.22, 6_500, 0.70), "bags_shoes": (0.14, 28_000, 0.50),
        "home": (0.07, 9_000, 0.70), "gourmet": (0.15, 1_800, 0.60), "wedding": (0.02, 120_000, 0.45),
    },
    seasonality=(1.0, 0.8, 0.95, 1.0, 1.05, 0.9, 0.9, 0.75, 0.95, 1.05, 1.15, 1.5),
    back_to_school_mult=1.0,
    corporate_at_start=1_600, new_corporate_per_month=22,
    corporate_categories={"gourmet": (0.6, 2_500, 0.4), "scarves_accessories": (0.35, 6_500, 0.4),
                          "home": (0.05, 9_000, 0.4)},
    whale_share=0.00012,
    stores={"İstanbul": 10, "Ankara": 3, "İzmir": 2, "Bursa": 1, "Antalya": 1, "Muğla": 1, "Adana": 1},
)

RIVE = BrandParams(
    code="RIV", name="Rive",
    female_share=0.58, age_mean=27, age_sd=6.5, age_min=16, age_max=60,
    customers_at_start=110_000, new_customers_per_month=5_200, new_customer_growth=0.06,
    purchases_per_year_mean=2.0, purchase_rate_shape=0.9,
    dropout_per_purchase_mean=0.25, dropout_variety=8.7, one_and_done=0.52,
    monthly_dropout=0.010, age_dropout_mult=1.0,
    price_level_spread=0.35,
    discount_affinity_mean=0.58, online_affinity_mean=0.58,
    categories={
        "sneakers": (0.32, 5_500, 0.40), "denim": (0.20, 3_200, 0.40), "tops": (0.25, 1_600, 0.50),
        "outerwear": (0.10, 7_500, 0.45), "accessories": (0.13, 1_000, 0.70),
    },
    seasonality=(1.0, 0.75, 0.9, 1.0, 1.0, 0.95, 1.0, 0.85, 1.0, 1.0, 1.3, 1.2),
    back_to_school_mult=1.30,
    corporate_at_start=60, new_corporate_per_month=1,
    corporate_categories={"accessories": (0.7, 1_000, 0.4), "tops": (0.3, 1_600, 0.4)},
    whale_share=0.00003,
    stores={"İstanbul": 9, "Ankara": 3, "İzmir": 2, "Bursa": 1, "Antalya": 1, "Kocaeli": 1,
            "Eskişehir": 1, "Konya": 1, "Gaziantep": 1, "Kayseri": 1, "Adana": 1},
)

ATLAS = BrandParams(
    code="ATL", name="Atlas Men",
    female_share=0.12, age_mean=41, age_sd=10, age_min=20, age_max=80,
    customers_at_start=80_000, new_customers_per_month=2_300, new_customer_growth=0.03,
    purchases_per_year_mean=1.8, purchase_rate_shape=1.3,
    dropout_per_purchase_mean=0.17, dropout_variety=9.6, one_and_done=0.33,
    monthly_dropout=0.007, age_dropout_mult=0.90,
    price_level_spread=0.40,
    discount_affinity_mean=0.42, online_affinity_mean=0.38,
    categories={
        "suits": (0.18, 38_000, 0.40), "shirts": (0.30, 4_500, 0.40), "knitwear": (0.15, 7_000, 0.45),
        "shoes": (0.12, 11_000, 0.40), "accessories": (0.13, 2_500, 0.80), "casual": (0.12, 5_000, 0.50),
    },
    seasonality=(0.9, 0.8, 0.95, 1.0, 1.1, 1.1, 0.95, 0.8, 1.0, 1.0, 1.15, 1.3),
    back_to_school_mult=1.08,
    corporate_at_start=300, new_corporate_per_month=4,
    corporate_categories={"accessories": (0.6, 2_500, 0.4), "shirts": (0.4, 4_500, 0.4)},
    whale_share=0.00006,
    stores={"İstanbul": 7, "Ankara": 2, "İzmir": 2, "Bursa": 1, "Antalya": 1, "Adana": 1, "Kocaeli": 1},
)


@dataclass
class Config:
    seed: int = 42                 # aynı seed = birebir aynı veri
    scale: float = 1.0             # 0.1 -> müşterilerin %10'u (hızlı deneme)
    start: str = "2019-01-01"
    end: str = "2026-10-31"
    brands: list = field(default_factory=lambda: [AURELLE, RIVE, ATLAS])

    # Şehir dağılımı (müşteri ikameti)
    cities: dict = field(default_factory=lambda: {
        "İstanbul": .46, "Ankara": .13, "İzmir": .10, "Bursa": .04, "Antalya": .04,
        "Kocaeli": .025, "Muğla": .02, "Adana": .02, "Eskişehir": .015, "Konya": .015,
        "Gaziantep": .015, "Kayseri": .01, "Trabzon": .01, "Diğer": .10,
    })

    # Yıllık fiyat artışı (nominal TL)
    price_growth: dict = field(default_factory=lambda: {
        2019: .15, 2020: .20, 2021: .40, 2022: .80, 2023: .60, 2024: .45, 2025: .35, 2026: .28,
    })

    # Çapraz marka: (hedef, kaynak) -> hedef markanın müşterilerinin ne kadarı kaynak markanın da müşterisi
    cross_brand: dict = field(default_factory=lambda: {("RIV", "AUR"): 0.07, ("ATL", "AUR"): 0.12,
                                                       ("ATL", "RIV"): 0.05})

    # Eğilimlerin müşteriler arası yayılımı (Beta dağılımı). KÜÇÜK = müşteriler uç noktalara dağılır
    discount_affinity_variety: float = 5.0
    online_affinity_variety: float = 2.0   # kanal tercihi kutuplu: çoğu müşteri ya ağırlıkla online ya ağırlıkla mağaza

    # --- Segmentler ---
    # no_tx = kayıtlı ama o markadan HİÇ (tüm zamanlar) alışverişi olmayan. İlk alışverişte mass'a geçer.
    # Geçen yıl alışveriş yapmamış ama daha önce yapmış müşteri = mass.
    exclusive_q: float = 0.01      # geçen yıl cirosuna göre ilk %1
    massclusive_q: float = 0.15    # %1 - %15
    card_discount: dict = field(default_factory=lambda: {
        "no_tx": 0.0, "mass": 0.0, "massclusive": .10, "exclusive": .15})
    tier_dropout_mult: dict = field(default_factory=lambda: {   # segment kopmayı ne kadar azaltır
        "no_tx": 1.0, "mass": 1.0, "massclusive": 0.70, "exclusive": 0.50})
    tier_purchase_mult: dict = field(default_factory=lambda: {  # kart indirimi alışveriş sıklığını artırır
        "no_tx": 1.0, "mass": 1.0, "massclusive": 1.07, "exclusive": 1.15})

    # --- Kopmayı etkileyen gözlenebilir özellikler (modelin bulması gereken sinyaller) ---
    # Çarpan: kopma olasılığını yaklaşık kaç katına çıkarır/indirir. 1.0 = etkisiz.
    dropout_mult: dict = field(default_factory=lambda: {
        "optin": 0.67,        # SMS/e-posta izni olan müşteri
        "store_city": 0.74,   # yaşadığı şehirde markanın mağazası var
        "discount": 2.7,      # tamamen indirimci (eğilim=1) vs hiç indirimci olmayan (eğilim=0)
        "return_x2": 1.27,    # iade eğilimi 2 katına çıkınca
        "online": 1.42,       # tamamen online (eğilim=1) vs tamamen mağaza (eğilim=0)
    })
    # Aylık kopma (monthly_dropout) bu etkilerin ~%60'ını hisseder
    monthly_dropout_sensitivity: float = 0.6

    # Tek seferlik müşteri: ilk alışverişin özelliğine göre one_and_done'a eklenen olasılık
    one_and_done_effects: dict = field(default_factory=lambda: {
        "sneakers": 0.15,     # ilk ürün sneaker (Rive)
        "discounted": 0.12,   # ilk alışveriş indirimli
        "single_item": 0.04,  # tek ürün aldı
        "returned": 0.15,     # ilk alışverişi iade etti
        "optin": -0.08,       # iletişim izni verdi
    })

    # --- Gerçekçilik: saf "Buy-'Til-You-Die" modelinin ötesi ---
    # 1) Yavaş uzaklaşma: kopma kararı verenlerin bir kısmı aniden kaybolmaz; aylarca giderek seyrekleşir
    fade_share: float = 0.6            # kopanların ne kadarı yavaş uzaklaşır (kalanı aniden)
    fade_months_mean: float = 6        # uzaklaşma ortalama kaç ay sürer
    fade_decay: float = 0.85           # uzaklaşırken her ay alışveriş sıklığı bu çarpanla azalır
    # 2) Geri kazanım (win-back): kopmuş müşteri geri dönebilir; zaman geçtikçe olasılık azalır
    winback_monthly: float = 0.0015     # kopmanın hemen ardından bir ayda geri dönme olasılığı
    winback_halflife_months: float = 24  # bu süre geçince olasılık yarıya iner
    winback_optin_mult: float = 2.0    # iletişim izni varsa (kampanyaları görür)
    winback_sale_mult: float = 2.0     # indirim aylarında
    # 3) Hayat değişir: her Ocak müşterinin alışveriş sıklığı rastgele biraz artar/azalır
    rate_drift_sigma: float = 0.15

    # --- Kanal ---
    online_shift_after_covid: float = 0.06   # COVID sonrası kalıcı online artış (mass / no_tx)
    online_shift_top_tiers: float = 0.10     # massclusive/exclusive: daha çok online denediler...
    top_tier_online_cap: float = 0.55        # ...ama mağazayı bırakmadılar -> hibrit (online olasılığı en fazla bu)

    # Kayıtlı ama hiç alışveriş yapmamış kişiler (online üyelik, bülten, mağazada kart açtırıp almayan):
    # her ay yeni müşteri sayısının bu oranı kadar
    registered_no_purchase_ratio: float = 0.15

    # --- Alışveriş zamanlaması ve indirim davranışı (d = müşterinin indirim eğilimi, 0-1) ---
    # İndirim müşteriyi DAHA SIK getirmez; indirimci müşteri alışverişini indirim aylarına KAYDIRIR
    # ve indirimde DAHA ÇOK ürün alır. Aşağıdaki etkiler yıllık toplam alışveriş sayısını değiştirmez:
    # 2 indirim ayı × 1.2 + Black Friday 0.8 = 3.2  ≈  9 normal ay × 0.35
    # Aylık sıklık çarpanı = 1 + etki × d   (d=1 tam indirimci, d=0 hiç indirimci değil)
    purchase_rate_effects: dict = field(default_factory=lambda: {
        "sale_month": 1.2,          # Ocak/Temmuz: tam indirimci 2.2 kat (alışverişini buraya kaydırır)
        "black_friday": 0.8,        # Kasım: tam indirimci 1.8 kat
        "full_price_month": -0.35,  # diğer aylar: tam indirimci %35 daha az
        "season_launch": 0.5,       # sezon açılışı: indirimsiz (d=0) müşteri 1.5 kat — "sezon alanlar"
        "gift_month": 0.12,         # Aralık + bayram öncesi: herkes %12 fazla
    })
    # İndirimli siparişte ek ürün: ortalama ürün sayısı 1.55 + bu × d (tam indirimci indirimde ~2.55 ürün alır)
    discount_extra_items: float = 1.0
    # Bir siparişin indirimli olma olasılığı = taban + eğim × d ; indirim oranı aralığı
    discount_probability: dict = field(default_factory=lambda: {
        "sale_month": (0.25, 0.65, (0.30, 0.50)),
        "black_friday": (0.20, 0.60, (0.20, 0.40)),
        "other": (0.03, 0.12, (0.10, 0.20)),
    })

    # --- İzin ve veri kalitesi ---
    sms_optin: float = 0.52
    email_optin: float = 0.60
    birth_missing: float = 0.15    # doğum tarihi boş
    birth_default: float = 0.03    # doğum tarihi 1900-01-01
    gender_missing: float = 0.05

    # --- Doğum günü hediyesi ---
    birthday_program_start: str = "2021-01-01"
    birthday_nonresponder: float = 0.35     # hediyeye hiç tepki vermeyenlerin oranı
    birthday_response_mean: float = 1.0     # tepki verenlerde ortalama EK alışveriş (1.0 = o ay ~2 kat)
    birthday_tier_mult: dict = field(default_factory=lambda: {  # üst segmente daha büyük hediye
        "no_tx": 1.0, "mass": 1.0, "massclusive": 1.3, "exclusive": 1.6})
    birthday_dropout_mult: float = 0.5      # hediyeyle gelinen ayda kopma olasılığı yarıya iner

    # --- İade ---
    return_base: dict = field(default_factory=lambda: {"online": 0.13, "store": 0.04})

    # --- Kurumsal ---
    corporate_items_median: float = 110     # sipariş başına adet
    corporate_purchases_per_year: float = 1.6
    corporate_month_weights: dict = field(default_factory=lambda: {   # siparişlerin aylara dağılımı
        "new_year": 0.40, "bayram": 0.12, "other": 0.02})
