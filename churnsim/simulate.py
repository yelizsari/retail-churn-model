"""İşlem seviyesinde sentetik veri simülatörü.

Mantık (docs/assumptions.md):
  1. Kişiler (customers) ve müşteri-marka ilişkileri (relationships) üretilir.
  2. Her ilişkiye gizli parametreler atanır: alım hızı, kopma olasılığı, indirim/online/iade eğilimi...
  3. 2019-01'den 2026-10'a ay ay ilerlenir: Poisson alım sayısı -> işlem detayları -> kopma.
  4. Her Ocak'ta önceki yılın net cirosuna göre segment (kart baremi) yeniden hesaplanır.
"""
import numpy as np
import pandas as pd

from .calendar import build_calendar
from .config import Config

TIERS = np.array(["no_tx", "mass", "massclusive", "exclusive", "corporate"])   # kod: 0..4
IND_TIERS = TIERS[:4]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class _Pool:
    """Kişi havuzu: sütun bazında numpy dizileri biriktirir."""

    def __init__(self):
        self.cols = {}
        self.n = 0

    def add(self, **arrays):
        n = len(next(iter(arrays.values())))
        for k, v in arrays.items():
            self.cols.setdefault(k, []).append(np.asarray(v))
        start, self.n = self.n, self.n + n
        return np.arange(start, self.n)

    def get(self, k):
        return np.concatenate(self.cols[k])


def _new_persons(rng, n, bp, cfg, city_p, corporate=False):
    if corporate:
        city = rng.choice(len(city_p), n, p=np.r_[0.6, np.full(len(city_p) - 1, 0.4 / (len(city_p) - 1))])
        return dict(
            is_corp=np.ones(n, bool), gender=np.full(n, "", dtype="<U1"), age=np.full(n, np.nan),
            city=city, sms=np.ones(n, bool), email=np.ones(n, bool),
            bmonth=np.zeros(n, int), bday=np.zeros(n, int), bstate=np.full(n, 1),  # 1 = bilinmiyor
            gmissing=np.zeros(n, bool),
        )
    age = np.clip(rng.normal(bp.age_mean, bp.age_sd, n), bp.age_min, bp.age_max).round()
    u = rng.random(n)
    bstate = np.where(u < cfg.birth_missing, 1, np.where(u < cfg.birth_missing + cfg.birth_default, 2, 0))
    return dict(
        is_corp=np.zeros(n, bool),
        gender=np.where(rng.random(n) < bp.female_share, "F", "M"),
        age=age, city=rng.choice(len(city_p), n, p=city_p),
        sms=rng.random(n) < cfg.sms_optin, email=rng.random(n) < cfg.email_optin,
        bmonth=rng.integers(1, 13, n), bday=rng.integers(1, 29, n),
        bstate=bstate,                                   # 0 = doğru, 1 = boş, 2 = 1900-01-01
        gmissing=rng.random(n) < cfg.gender_missing,
    )


def simulate(cfg: Config | None = None, verbose: bool = True) -> dict:
    cfg = cfg or Config()
    rng = np.random.default_rng(cfg.seed)
    cal = build_calendar(cfg)
    M = cal.n
    city_names = list(cfg.cities)
    city_p = np.array(list(cfg.cities.values()))
    city_p = city_p / city_p.sum()
    brand_codes = [b.code for b in cfg.brands]

    # ---------------- Mağazalar ----------------
    stores = []
    for bi, bp in enumerate(cfg.brands):
        for city, cnt in bp.stores.items():
            for j in range(cnt):
                stype = "flagship" if (city == "İstanbul" and j == 0) else ("outlet" if (city == "İstanbul" and j == cnt - 1) else "mall")
                stores.append((len(stores) + 1, bp.code, city, stype))
    stores = pd.DataFrame(stores, columns=["store_id", "brand", "city", "store_type"])

    # ---------------- Kişiler ve ilişkiler ----------------
    pool = _Pool()
    rel = {k: [] for k in ["person", "brand", "acq", "corp"]}
    brand_person_idx = {}
    reg_only = {"person": [], "brand": [], "month": []}   # kayıtlı ama hiç alışveriş yapmamış

    for bi, bp in enumerate(cfg.brands):
        s = cfg.scale
        n_stock = rng.poisson(bp.customers_at_start * s)
        growth = (1 + bp.new_customer_growth) ** (np.arange(M) / 12)
        seas = np.array(bp.seasonality)[cal.moy - 1] ** 0.5
        n_new = rng.poisson(bp.new_customers_per_month * s * growth * seas * cal.demand)
        acq = np.r_[np.full(n_stock, -1), np.repeat(np.arange(M), n_new)]
        n = len(acq)

        # Çapraz marka: bu markanın bazı müşterileri diğer markaların mevcut kişileri
        person = np.full(n, -1)
        free = np.arange(n)
        for (tgt, src), share in cfg.cross_brand.items():
            if tgt != bp.code or src not in brand_person_idx:
                continue
            src_idx = brand_person_idx[src]
            k = min(int(n * share), len(src_idx) // 2, len(free))
            if bp.code == "ATL":
                w = np.where(pool.get("gender")[src_idx] == "M", 6.0, 1.0)
            else:
                w = np.where(pool.get("age")[src_idx] < 40, 5.0, 1.0)
            chosen = rng.choice(src_idx, k, replace=False, p=w / w.sum())
            slots = rng.choice(free, k, replace=False)
            person[slots] = chosen
            free = np.setdiff1d(free, slots)
        need = person == -1
        person[need] = pool.add(**_new_persons(rng, need.sum(), bp, cfg, city_p))
        brand_person_idx[bp.code] = np.unique(person)

        # Kurumsal
        n_cs = rng.poisson(bp.corporate_at_start * s)
        n_cn = rng.poisson(bp.new_corporate_per_month * s, M)
        cacq = np.r_[np.full(n_cs, -1), np.repeat(np.arange(M), n_cn)]
        cperson = pool.add(**_new_persons(rng, len(cacq), bp, cfg, city_p, corporate=True))

        # Kayıtlı ama hiç alışveriş yapmamış kişiler: sadece customers ve segment_history'de (no_tx) görünür
        n_reg = rng.poisson(bp.new_customers_per_month * s * cfg.registered_no_purchase_ratio * growth)
        reg_only["person"].append(pool.add(**_new_persons(rng, n_reg.sum(), bp, cfg, city_p)))
        reg_only["brand"].append(np.full(n_reg.sum(), bi))
        reg_only["month"].append(np.repeat(np.arange(M), n_reg))

        rel["person"] += [person, cperson]
        rel["brand"] += [np.full(n, bi), np.full(len(cacq), bi)]
        rel["acq"] += [acq, cacq]
        rel["corp"] += [np.zeros(n, bool), np.ones(len(cacq), bool)]

    R_person = np.concatenate(rel["person"])
    R_brand = np.concatenate(rel["brand"])
    R_acq = np.concatenate(rel["acq"])
    R_corp = np.concatenate(rel["corp"])
    R = len(R_person)
    P = {k: pool.get(k) for k in pool.cols}
    if verbose:
        print(f"kişi: {pool.n:,}  ilişki: {R:,}  ay: {M}")

    # ---------------- Gizli parametreler ----------------
    lam = np.empty(R); p_raw = np.empty(R); h0 = np.empty(R); q0 = np.empty(R); bts = np.ones(len(cfg.brands))
    d = np.empty(R); o = np.empty(R); plevel = np.empty(R); zage = np.zeros(R); age_eff = np.empty(R)
    whale = np.zeros(R, bool); has_store = np.zeros(R, bool); home_store = np.zeros(R, int)
    seas_mat = np.zeros((len(cfg.brands), 12))
    pi2025 = cal.price_index[cal.year == 2025].mean()       # fiyatlar config'de 2025 TL
    avg_order_2019 = np.array([                              # markanın ortalama sepeti (2019 TL, ~1.55 ürün)
        sum(v[0] * v[1] for v in bp.categories.values()) / sum(v[0] for v in bp.categories.values())
        / pi2025 * 1.55 for bp in cfg.brands])

    for bi, bp in enumerate(cfg.brands):
        m = R_brand == bi
        n = m.sum()
        seas_mat[bi] = np.array(bp.seasonality) / np.mean(bp.seasonality)
        bts[bi] = bp.back_to_school_mult
        # Her müşteriye kendi değeri: ortalama marka parametresi, yayılım dağılımdan
        lam[m] = rng.gamma(bp.purchase_rate_shape, bp.purchases_per_year_mean / bp.purchase_rate_shape, n)
        pm, pv = bp.dropout_per_purchase_mean, bp.dropout_variety
        p_raw[m] = rng.beta(pm * pv, (1 - pm) * pv, n)
        h0[m] = bp.monthly_dropout
        q0[m] = bp.one_and_done
        dv, ov = cfg.discount_affinity_variety, cfg.online_affinity_variety
        d[m] = rng.beta(bp.discount_affinity_mean * dv, (1 - bp.discount_affinity_mean) * dv, n)
        o[m] = rng.beta(bp.online_affinity_mean * ov, (1 - bp.online_affinity_mean) * ov, n)
        plevel[m] = rng.lognormal(0, bp.price_level_spread, n)   # müşterinin fiyat seviyesi (medyan 1)
        ages = P["age"][R_person[m]]
        zage[m] = np.nan_to_num((ages - bp.age_mean) / bp.age_sd)
        age_eff[m] = np.log(bp.age_dropout_mult)
        whale[m] = (rng.random(n) < bp.whale_share) & ~R_corp[m]

        # Mağaza: ikamet şehrinde mağaza var mı? Yoksa İstanbul'dan bir mağaza
        bst = stores[stores.brand == bp.code]
        idx_b = np.flatnonzero(m)
        cities_b = P["city"][R_person[idx_b]]
        ist = bst[bst.city == "İstanbul"].store_id.to_numpy()
        home_store[idx_b] = rng.choice(ist, n)
        for ci, cname in enumerate(city_names):
            sids = bst[bst.city == cname].store_id.to_numpy()
            sel = idx_b[cities_b == ci]
            if len(sids) and len(sel):
                home_store[sel] = rng.choice(sids, len(sel))
                has_store[sel] = True

    # Yaş: gençler daha online
    o = np.clip(o - 0.08 * zage, 0.01, 0.99)
    o = np.where(has_store, o, o + (1 - o) * 0.5)          # mağaza yoksa online'a kay
    ret = rng.lognormal(0, 0.6, R)
    optin = P["sms"][R_person] | P["email"][R_person]

    # Gözlenebilir etkilerin kopma logit'ine katkısı
    # (çarpanlar log'a çevrilip logit ölçeğinde toplanır; küçük olasılıklarda ≈ olasılık çarpanı)
    dm = {k: np.log(v) for k, v in cfg.dropout_mult.items()}
    obs = (dm["optin"] * optin + dm["store_city"] * has_store + dm["discount"] * (d - 0.5)
           + dm["return_x2"] / np.log(2) * np.log(ret) + dm["online"] * (o - 0.5) + age_eff * zage)
    lp = _logit(p_raw) + obs
    h = h0 * np.exp(cfg.monthly_dropout_sensitivity * obs)

    # Kurumsal: düşük online, iade yok, sadık ama hediye dönemine yoğun
    o[R_corp] = rng.beta(1, 8, R_corp.sum())
    lam[R_corp] = rng.gamma(2.0, cfg.corporate_purchases_per_year / 2.0, R_corp.sum())
    lp[R_corp] = _logit(p_raw[R_corp]) - 0.8
    h[R_corp] = h0[R_corp] * 0.6
    q0[R_corp] = 0.15
    ret[R_corp] = 0.0

    # Balinalar: çok sık, çok pahalı, online ağırlıklı, sadık
    nw = whale.sum()
    lam[whale] = rng.uniform(15, 50, nw)
    plevel[whale] *= rng.uniform(9, 24, nw)
    o[whale] = rng.beta(6, 2, nw)
    lp[whale] -= 2.5
    h[whale] *= 0.2
    q0[whale] = 0.0

    bday_known = (P["bstate"][R_person] == 0) & ~R_corp
    bmonth = P["bmonth"][R_person]
    bday_day = P["bday"][R_person]
    # Doğum günü hediyesine tepki heterojen: bir kısmı hiç tepki vermez; mağazaya gelmeyi
    # seven (düşük online eğilimi) daha çok tepki verir; segment büyüdükçe hediye büyür.
    bresp = np.where(rng.random(R) < cfg.birthday_nonresponder, 0.0,
                     rng.gamma(2.0, cfg.birthday_response_mean / 2.0, R)) * (1 + 0.5 * (1 - o))
    bresp[R_corp] = 0.0
    gift_mult = np.array([cfg.birthday_tier_mult[t] for t in IND_TIERS] + [0.0])

    # ---------------- Kategori sözlüğü ----------------
    cat_vocab = sorted({c for bp in cfg.brands for c in list(bp.categories) + list(bp.corporate_categories)})
    cat_id = {c: i for i, c in enumerate(cat_vocab)}

    def _cat_tables(cats):
        ids = np.array([cat_id[c] for c in cats])
        w = np.array([v[0] for v in cats.values()]); w = w / w.sum()
        med = np.array([v[1] for v in cats.values()])
        spr = np.array([v[2] for v in cats.values()])
        return ids, w, med, spr

    cat_ind = [_cat_tables(bp.categories) for bp in cfg.brands]
    cat_corp = [_cat_tables(bp.corporate_categories) for bp in cfg.brands]
    sneakers = cat_id.get("sneakers", -99)
    brand_store_ids = [stores[stores.brand == bp.code].store_id.to_numpy() for bp in cfg.brands]

    # ---------------- Segment başlangıcı (görünmeyen 2018 baremi) ----------------
    tier = np.zeros(R, np.int8)                  # 0 = no_tx
    tier[R_corp] = 4
    thr = np.zeros((len(cfg.brands), 2))        # o yılın baremi (TL): [massclusive_min, exclusive_min]
    seg_rows, thr_rows = [], []

    def _annual_reset(spend, year, record_rev, infl, first=False):
        """Ocak: önceki yılın cirosuna göre sıralama (düşüş de olabilir) + yeni yılın TL baremleri."""
        old = tier.copy()
        for bi in range(len(cfg.brands)):
            ind_b = (R_brand == bi) & ~R_corp
            tier[ind_b] = np.where(ever[ind_b], 1, 0)     # daha önce almış = mass, hiç almamış = no_tx
            idx = np.flatnonzero(ind_b & (spend > 0))
            if len(idx) == 0:
                continue
            rank = (-spend[idx]).argsort().argsort() / len(idx)   # 0 = en yüksek
            tier[idx] = np.where(rank < cfg.exclusive_q, 3, np.where(rank < cfg.massclusive_q, 2, 1))
            # Barem: geçen yılın %85 / %99 dilim sınırı, bu yılın beklenen fiyat artışıyla güncellenir
            thr[bi] = np.quantile(spend[idx], [1 - cfg.massclusive_q, 1 - cfg.exclusive_q]) * infl
            thr_rows.append((cfg.brands[bi].code, year, round(thr[bi, 0], -2), round(thr[bi, 1], -2)))
        # Kayıt: geçen yıl harcayanlar + segmenti değişenler (ilk yılda tüm mevcut müşteriler)
        changed = np.flatnonzero(~R_corp & (ever if first else ((spend > 0) | (old != tier))))
        seg_rows.append(pd.DataFrame({
            "rel": changed, "valid_from": pd.Timestamp(f"{year}-01-01"), "segment": TIERS[tier[changed]],
            "reason": "annual_reset", "basis_net_revenue": spend[changed] if record_rev else np.nan}))

    # 2019 başı: 2018 verisi görünmüyor, beklenen yıllık harcama ile yaklaşık segment.
    # 2.3 çarpanı: proxy dağılımının dilim sınırlarını gerçekleşen 2019 cirosuna hizalar.
    # 2018'de alışveriş yapmış olma olasılığı 1 - e^(-2λ) (2019'a "hayatta" girenler zaten aktif
    # müşterilerdir, bu yüzden 2 çarpanı); yapmamışlar 2019'a no_tx başlar.
    bought_2018 = (R_acq == -1) & (rng.random(R) < 1 - np.exp(-2 * lam))
    proxy = np.where(bought_2018, lam * plevel * avg_order_2019[R_brand] * 1.5, 0.0)
    ever = (R_acq == -1).copy()                      # o markadan daha önce alışveriş yapmış mı
    _annual_reset(proxy, 2019, record_rev=False, infl=1.0, first=True)
    month_ts = cal.months.to_timestamp()

    # ---------------- Aylık simülasyon ----------------
    alive = np.ones(R, bool)
    death_month = np.full(R, -1)
    fading = np.zeros(R, bool)                 # kopma kararı verilmiş, yavaş yavaş uzaklaşıyor
    fade_t = np.zeros(R, np.int16)             # kaç aydır uzaklaşıyor
    fade_left = np.zeros(R, np.int16)          # kaç ay daha sürecek
    n_react = np.zeros(R, np.int16)            # kaç kez geri kazanıldı
    year_rev = np.zeros(R)
    tier_logit = np.log([cfg.tier_dropout_mult[t] for t in IND_TIERS] + [1.0])
    tier_rate = np.array([cfg.tier_purchase_mult[t] for t in IND_TIERS] + [1.0])
    card_disc = np.array([cfg.card_discount[t] for t in IND_TIERS] + [0.0])
    cw = cfg.corporate_month_weights
    chunks = []

    for mi in range(M):
        moy = cal.moy[mi]
        if moy == 1 and mi > 0:
            y = cal.year[mi]
            _annual_reset(year_rev, y, record_rev=True, infl=1 + cfg.price_growth[y])
            year_rev[:] = 0
            sd = cfg.rate_drift_sigma            # hayat değişir: sıklık rastgele kayar (ortalama korunur)
            drift = ~whale & ~R_corp
            lam[drift] *= rng.lognormal(-sd ** 2 / 2, sd, drift.sum())

        # Geri kazanım: kopmuş müşteri bu ay geri dönüyor mu?
        back = np.zeros(R, bool)
        gone = np.flatnonzero(~alive & (death_month >= 0))
        if len(gone):
            rr = (cfg.winback_monthly * 0.5 ** ((mi - death_month[gone]) / cfg.winback_halflife_months)
                  * np.where(optin[gone], cfg.winback_optin_mult, 1.0)
                  * (cfg.winback_sale_mult if (cal.is_sale[mi] or cal.is_bf[mi]) else 1.0))
            ret_idx = gone[rng.random(len(gone)) < rr]
            back[ret_idx] = True
            alive[ret_idx] = True
            n_react[ret_idx] += 1

        el = np.flatnonzero(alive & (R_acq <= mi))
        b = R_brand[el]
        rate = lam[el] / 12 * seas_mat[b, moy - 1] * cal.demand[mi] * tier_rate[tier[el]]
        de = d[el]
        pe = cfg.purchase_rate_effects
        if cal.is_sale[mi]:
            rate *= 1 + pe["sale_month"] * de
        elif cal.is_bf[mi]:
            rate *= 1 + pe["black_friday"] * de
        else:
            rate *= 1 + pe["full_price_month"] * de
        if cal.is_launch[mi]:
            rate *= 1 + pe["season_launch"] * (1 - de)
        if cal.is_gift[mi]:
            rate *= 1 + pe["gift_month"]
        if cal.bts_weight[mi] > 0:          # okula dönüş
            rate *= 1 + (bts[b] - 1) * cal.bts_weight[mi]
        hit = np.zeros(len(el), bool)
        boost = np.ones(len(el))
        if cal.birthday_on[mi]:
            # Pencere: doğum günü ayı; doğum günü ayın 20'sinden sonraysa ertesi ay da
            bm = bmonth[el]
            win = (bm == moy) | ((bm % 12 + 1 == moy) & (bday_day[el] >= 20))
            hit = bday_known[el] & optin[el] & win & (bresp[el] > 0)
            boost = 1 + bresp[el] * gift_mult[tier[el]] * hit
            rate = rate * boost
        rate = np.where(fading[el], rate * cfg.fade_decay ** fade_t[el], rate)   # uzaklaşan seyrekleşir
        corp = R_corp[el]
        # Kurumsal: siparişlerin büyük kısmı yılbaşında, sonra bayramlarda
        w = cw["new_year"] if cal.is_new_year[mi] else (cw["bayram"] if cal.is_bayram[mi] else cw["other"])
        rate = np.where(corp, lam[el] * w, rate)

        k = rng.poisson(rate)
        new = R_acq[el] == mi
        forced = new | back[el]                  # yeni müşteri ve geri dönen bu ay mutlaka alır
        k[forced] = np.maximum(k[forced], 1)

        # ---- İşlem detayları ----
        has = k > 0
        idx = np.repeat(el[has], k[has])
        thit = np.repeat(hit[has], k[has])
        tboost = np.repeat(boost[has], k[has])
        nt = len(idx)
        tb = R_brand[idx]
        tcorp = R_corp[idx]
        td = d[idx]

        # Kanal: COVID sonrası kalıcı online kayma. Üst segment online'ı da dener ama mağazayı
        # bırakmaz -> hibrit olur (online olasılığı tavanla sınırlı)
        top = tier[idx] >= 2
        shift = cal.online_trend[mi] + cal.covid_ramp[mi] * np.where(
            top, cfg.online_shift_top_tiers, cfg.online_shift_after_covid)
        po = np.clip(o[idx] + shift, 0.01, 0.99)
        po = np.where(top & ~tcorp, np.minimum(po, np.maximum(o[idx], cfg.top_tier_online_cap)), po)
        po = 1 - (1 - po) * cal.store_open[mi]           # mağazalar kapalıyken zorunlu online
        online = rng.random(nt) < po

        key = "sale_month" if cal.is_sale[mi] else ("black_friday" if cal.is_bf[mi] else "other")
        base, slope, (lo, hi) = cfg.discount_probability[key]
        pdisc = base + slope * td
        disc_flag = (rng.random(nt) < pdisc) & ~tcorp
        camp = np.where(disc_flag, np.round(rng.uniform(lo, hi, nt), 2), 0.0)

        day = rng.integers(1, cal.days[mi] + 1, nt)
        if cal.is_bf[mi]:
            day = np.where(disc_flag, rng.integers(20, cal.days[mi] + 1, nt), day)
        if thit.any():
            # hediyenin getirdiği ekstra alımlar doğum gününden sonraki ~1 haftaya düşer
            extra = thit & (rng.random(nt) < 1 - 1 / tboost)
            near = np.where(bmonth[idx] == moy, bday_day[idx] + rng.integers(0, 8, nt), rng.integers(1, 8, nt))
            day = np.where(extra, np.minimum(near, cal.days[mi]), day)

        # Müşteri içinde tarih sırası: segment yükseltmesi işlem işlem ilerler
        perm = np.lexsort((day, idx))
        idx, day, online, disc_flag, camp, tb, tcorp = (
            a[perm] for a in (idx, day, online, disc_flag, camp, tb, tcorp))
        tier0 = tier[idx]
        card = np.where(disc_flag, 0.0, card_disc[tier0])

        cat = np.empty(nt, int); cmed = np.empty(nt); cspr = np.empty(nt)
        for bi in range(len(cfg.brands)):
            for corp_flag, tbl in ((False, cat_ind[bi]), (True, cat_corp[bi])):
                sel = np.flatnonzero((tb == bi) & (tcorp == corp_flag))
                if len(sel):
                    j = rng.choice(len(tbl[0]), len(sel), p=tbl[1])
                    cat[sel] = tbl[0][j]; cmed[sel] = tbl[2][j]; cspr[sel] = tbl[3][j]

        n_items = np.where(tcorp,
                           np.round(rng.lognormal(np.log(cfg.corporate_items_median), 0.8, nt)) + 5,
                           1 + rng.poisson(0.55 + cfg.discount_extra_items * d[idx] * disc_flag, nt)).astype(int)
        # kategori medyanı × kategori içi fark (çorap ↔ ceket) × müşterinin fiyat seviyesi × enflasyon
        unit_price = cmed * np.exp(rng.normal(0, 1, nt) * cspr) * plevel[idx] * cal.price_index[mi] / pi2025
        gross = np.round(unit_price * n_items, 2)
        net = np.round(gross * (1 - camp) * (1 - card), 2)

        pret = np.where(online, cfg.return_base["online"], cfg.return_base["store"]) * ret[idx]
        returned = rng.random(nt) < np.clip(pret, 0, 0.7)
        rshare = np.where((n_items > 1) & (rng.random(nt) < 0.35), rng.uniform(0.3, 0.7, nt), 1.0)
        ret_amt = np.where(returned, np.round(net * rshare, 2), 0.0)

        store_id = np.where(rng.random(nt) < 0.85, home_store[idx], 0)
        for bi in range(len(cfg.brands)):
            sel = np.flatnonzero((store_id == 0) & (tb == bi))
            store_id[sel] = rng.choice(brand_store_ids[bi], len(sel))
        store_id = np.where(online, 0, store_id)

        # ---- Yıl içi segment yükseltmesi ----
        # YTD net ciro barem eşiğini geçtiği işlemle segment hemen yükselir (düşüş sadece Ocak'ta).
        # Yeni kart indirimi bir SONRAKİ alışverişten itibaren uygulanır.
        starts = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]]) if nt else np.array([], int)
        rev_t = net - ret_amt
        cs = np.cumsum(rev_t)
        off = np.repeat(cs[starts] - rev_t[starts], np.diff(np.r_[starts, nt]))
        total = year_rev[idx] + cs - off
        # no_tx -> ilk alışverişte mass; barem eşiklerini geçince massclusive / exclusive
        lvl = np.select([total >= thr[tb, 1], total >= thr[tb, 0]], [3, 2], 1)
        lvl = np.where(tcorp, 4, np.maximum(tier0, lvl)).astype(np.int8)
        prev = np.r_[0, lvl[:-1]].astype(np.int8)
        prev[starts] = tier0[starts]                     # işlem anında geçerli segment
        upg = (prev > tier0) & ~disc_flag & ~tcorp
        if upg.any():
            card = np.where(upg, card_disc[prev], card)
            net = np.round(gross * (1 - camp) * (1 - card), 2)
            ret_amt = np.where(returned, np.round(net * rshare, 2), 0.0)
        up = np.flatnonzero((lvl > prev) & ~tcorp)
        if len(up):
            seg_rows.append(pd.DataFrame({
                "rel": idx[up], "valid_from": month_ts[mi] + pd.to_timedelta(day[up].astype("int64") - 1, "D"),
                "segment": TIERS[lvl[up]], "reason": np.where(prev[up] == 0, "first_purchase", "upgrade"),
                "basis_net_revenue": total[up]}))
            last = np.r_[starts[1:] - 1, nt - 1]
            tier[idx[last]] = lvl[last]

        np.add.at(year_rev, idx, net - ret_amt)
        ever[idx] = True
        chunks.append(dict(rel=idx, month=np.full(nt, mi, np.int16), day=day.astype(np.int8),
                           online=online, store_id=store_id.astype(np.int16), cat=cat.astype(np.int16),
                           n_items=n_items.astype(np.int32), gross=gross, camp=camp, card=card,
                           net=net, returned=returned, ret_amt=ret_amt))

        # ---- Kopma ----
        p_eff = _sigmoid(lp[el] + tier_logit[tier[el]])
        p_eff = np.where(hit, p_eff * cfg.birthday_dropout_mult, p_eff)   # hediyeyle gelen daha az kopar
        fad = fading[el]
        decide = (rng.random(len(el)) < 1 - (1 - p_eff) ** k) & ~fad   # alışveriş sonrası kopma kararı
        to_fade = decide & (rng.random(len(el)) < cfg.fade_share)       # bir kısmı yavaş uzaklaşır
        die = decide & ~to_fade                                          # kalanı aniden
        die |= rng.random(len(el)) < h[el]                               # taşınma, rakip... (ani)
        if new.any():
            # ilk işlemin özellikleri "tek seferlik" kopmayı etkiler (Rive sneaker etkisi)
            first_pos = np.searchsorted(idx, el[new])
            e = cfg.one_and_done_effects
            q = (q0[el[new]] + e["sneakers"] * (cat[first_pos] == sneakers) + e["discounted"] * disc_flag[first_pos]
                 + e["single_item"] * (n_items[first_pos] == 1) + e["returned"] * returned[first_pos]
                 + e["optin"] * optin[el[new]])
            die[new] |= rng.random(new.sum()) < np.clip(q, 0, 0.95)
        # uzaklaşma sürecini ilerlet; süresi dolan kopar
        fe = el[fad]
        fade_t[fe] += 1
        fade_left[fe] -= 1
        start = el[to_fade & ~die]
        fading[start] = True
        fade_t[start] = 0
        fade_left[start] = rng.geometric(1 / cfg.fade_months_mean, len(start))
        dead = np.union1d(el[die], fe[fade_left[fe] <= 0])
        alive[dead] = False
        fading[dead] = False
        death_month[dead] = mi

        if verbose and moy == 12:
            print(f"  {cal.year[mi]}: aktif ilişki {len(el):,}  işlem (son ay) {nt:,}")

    # ---------------- Tabloları kur ----------------
    T = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    month_start = cal.months.to_timestamp().to_numpy()
    order_date = month_start[T["month"]] + (T["day"].astype("int64") - 1) * np.timedelta64(1, "D")
    tx = pd.DataFrame({
        "customer_id": R_person[T["rel"]] + 100_001,
        "brand": np.array(brand_codes)[R_brand[T["rel"]]],
        "order_date": order_date,
        "channel": np.where(T["online"], "online", "store"),
        "store_id": pd.array(np.where(T["store_id"] == 0, pd.NA, T["store_id"]), dtype="Int16"),
        "category": np.array(cat_vocab)[T["cat"]],
        "n_items": T["n_items"],
        "gross_amount": T["gross"],
        "campaign_discount_rate": T["camp"],
        "card_discount_rate": T["card"],
        "net_amount": T["net"],
        "is_returned": T["returned"],
        "returned_amount": T["ret_amt"],
    })
    tx = tx.sort_values(["order_date", "customer_id"], kind="stable").reset_index(drop=True)
    tx.insert(0, "order_id", np.arange(1, len(tx) + 1) + 10_000_000)

    # Müşteriler: alışveriş yapmış kişiler + kayıtlı ama hiç almamış kişiler
    ro_person = np.concatenate(reg_only["person"])
    ro_brand = np.concatenate(reg_only["brand"])
    ro_date = (month_ts[np.concatenate(reg_only["month"])].to_numpy()
               + rng.integers(0, 28, len(ro_person)) * np.timedelta64(1, "D"))
    seen = np.union1d(np.unique(R_person[T["rel"]]), ro_person)
    first = (tx.groupby("customer_id").agg(first_date=("order_date", "min"), first_channel=("channel", "first"))
               .reindex(seen + 100_001))
    reg = first.first_date.to_numpy(dtype="datetime64[ns]").copy()
    reg_ch = first.first_channel.to_numpy(dtype=object).copy()
    stock_person = np.zeros(pool.n, bool)
    stock_person[R_person[R_acq == -1]] = True
    pre = stock_person[seen]                          # 2019 öncesi müşteri: kayıt tarihi 2008-2018
    reg[pre] = (pd.Timestamp("2008-01-01") + pd.to_timedelta(rng.integers(0, 4017, pre.sum()), "D")).to_numpy()
    reg_ch[pre] = np.where(rng.random(pre.sum()) < 0.25, "online", "store")
    pos = np.searchsorted(seen, ro_person)
    reg[pos] = ro_date
    reg_ch[pos] = np.where(rng.random(len(pos)) < 0.7, "online", "store")

    age = P["age"][seen]
    by = 2024 - age
    bstate = P["bstate"][seen]
    birth = pd.to_datetime(pd.DataFrame(dict(year=np.nan_to_num(by, nan=2000).astype(int),
                                month=P["bmonth"][seen].clip(1), day=P["bday"][seen].clip(1))))
    birth = birth.where(bstate == 0, pd.NaT)
    birth = birth.where(bstate != 2, pd.Timestamp("1900-01-01"))
    gender = np.where(P["gmissing"][seen] | P["is_corp"][seen], None, P["gender"][seen])

    customers = pd.DataFrame({
        "customer_id": seen + 100_001,
        "customer_type": np.where(P["is_corp"][seen], "corporate", "individual"),
        "gender": gender,
        "birth_date": birth.to_numpy(),
        "city": np.array(city_names)[P["city"][seen]],
        "registration_date": reg,
        "registration_channel": reg_ch,
        "sms_optin": P["sms"][seen],
        "email_optin": P["email"][seen],
    })

    # Segment geçmişi: her satır bir geçerlilik aralığı [valid_from, valid_to]
    seg = pd.concat(seg_rows, ignore_index=True)
    seg["valid_from"] = pd.to_datetime(seg.valid_from)
    seg["_o"] = np.arange(len(seg))
    seg = (seg.sort_values(["rel", "valid_from", "_o"])
              .drop_duplicates(["rel", "valid_from"], keep="last"))   # aynı gün: yükseltme sıfırlamayı ezer
    nxt = seg.groupby("rel").valid_from.shift(-1)
    seg["valid_to"] = (nxt - pd.Timedelta(days=1)).fillna(pd.Timestamp(cfg.end))
    segments = pd.DataFrame({
        "customer_id": R_person[seg.rel] + 100_001, "brand": np.array(brand_codes)[R_brand[seg.rel]],
        "segment": seg.segment.to_numpy(), "valid_from": seg.valid_from.to_numpy(),
        "valid_to": seg.valid_to.to_numpy(), "reason": seg.reason.to_numpy(),
        "basis_net_revenue": seg.basis_net_revenue.round(2).to_numpy(),
    })
    segments = segments[segments.customer_id.isin(customers.customer_id)].reset_index(drop=True)
    segments = pd.concat([segments, pd.DataFrame({
        "customer_id": ro_person + 100_001, "brand": np.array(brand_codes)[ro_brand], "segment": "no_tx",
        "valid_from": ro_date, "valid_to": pd.Timestamp(cfg.end), "reason": "registration",
        "basis_net_revenue": np.nan})], ignore_index=True)
    thresholds = pd.DataFrame(thr_rows, columns=["brand", "year", "massclusive_min_tl", "exclusive_min_tl"])

    # Gerçek (gizli) parametreler — sadece doğrulama için, modelde KULLANILMAZ
    truth = pd.DataFrame({
        "customer_id": R_person + 100_001, "brand": np.array(brand_codes)[R_brand],
        "acq_month": R_acq, "is_corporate": R_corp, "is_whale": whale,
        "rate": lam, "p_dropout": _sigmoid(lp), "monthly_hazard": h, "discount_affinity": d,
        "online_affinity": o, "return_affinity": ret, "birthday_response": bresp,
        "n_reactivations": n_react, "fading_at_end": fading,
        "death_month": np.where(death_month >= 0, cal.months[np.maximum(death_month, 0)].astype(str), None),
    })
    truth = truth[truth.customer_id.isin(customers.customer_id)].reset_index(drop=True)

    return dict(transactions=tx, customers=customers, stores=stores, segment_history=segments,
                segment_thresholds=thresholds, _truth=truth)
