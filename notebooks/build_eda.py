"""notebooks/01_eda.ipynb defterini üretir ve çalıştırır (çıktılar defterin içine kaydedilir).

    .venv/bin/python notebooks/build_eda.py
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Keşifsel analiz: üç markalı moda perakendesi

Bu defter sentetik veriyi (`generate_data.py`) modelden önce tanımak için hazırlandı. Her bölüm bir soruya cevap verir
ve sonunda **modelleme için ne anlama geldiği** yazılıdır. Markalar kurgusaldır: **Aurelle** (köklü lüks),
**Rive** (genç, trend), **Atlas Men** (erkek giyim).
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import sys; sys.path.insert(0, "..")
from churnsim import Config
from churnsim.calendar import build_calendar

# Renkler: marka kimliği sabit sırayla (mavi, turuncu, su yeşili) — her grafikte aynı marka aynı renk
BRAND = {"AUR": "#257de0", "RIV": "#f47230", "ATL": "#00b894"}
NAME = {"AUR": "Aurelle", "RIV": "Rive", "ATL": "Atlas Men"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "figure.figsize": (9, 4), "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2, "font.size": 10,
})
tl = mt.FuncFormatter(lambda v, _: f"{v/1e6:,.1f}M" if abs(v) >= 1e6 else f"{v/1e3:,.0f}K" if abs(v) >= 1e3 else f"{v:,.0f}")

tx = pd.read_parquet("../data/transactions.parquet")
cust = pd.read_parquet("../data/customers.parquet")
seg = pd.read_parquet("../data/segment_history.parquet")
tx = tx.merge(cust[["customer_id", "customer_type"]], on="customer_id")
ind = tx[tx.customer_type == "individual"].copy()
print(f"{len(tx):,} sipariş · {tx.customer_id.nunique():,} müşteri · {tx.order_date.min().date()} → {tx.order_date.max().date()}")
""")

md("## 1. Hacim: yılda kaç sipariş, COVID ne yaptı?")
code("""
m = tx.groupby([tx.order_date.dt.to_period("M"), "brand"]).size().unstack()
m.index = m.index.to_timestamp()
fig, ax = plt.subplots()
for b in ["AUR", "RIV", "ATL"]:
    ax.plot(m.index, m[b].rolling(3, center=True).mean(), color=BRAND[b], label=NAME[b])
    ax.annotate(NAME[b], (m.index[-2], m[b].rolling(3, center=True).mean().iloc[-2]), xytext=(6, 0),
                textcoords="offset points", color=INK, va="center", fontsize=9)
ax.axvspan(pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-01"), color=GRID, alpha=.8, lw=0)
ax.text(pd.Timestamp("2020-03-20"), ax.get_ylim()[1]*.95, "mağazalar kapalı", color=INK2, fontsize=8, va="top")
ax.yaxis.set_major_formatter(tl); ax.set_ylabel("aylık sipariş (3 ay ort.)")
ax.set_title("Aylık sipariş sayısı"); ax.legend(loc="upper left")
plt.show()
print(tx.groupby(tx.order_date.dt.year).size().rename("yıllık sipariş").to_frame().T.to_string())
""")
md("""
**Modelleme için:** 2020 ve 2021 baharı olağan dışı. Bu dönemlerde "gelmedi" sinyali müşteri davranışından değil
kapanmadan geliyor; snapshot seçerken ve özellik pencerelerini yorumlarken buna dikkat.
""")

md("## 2. Enflasyon: nominal tutarlar neden doğrudan kullanılamaz?")
code("""
cal = build_calendar(Config())
pi = pd.Series(cal.price_index, index=cal.months.to_timestamp())
base = pi[pi.index.year == 2025].mean()
ind["ay"] = ind.order_date.dt.to_period("M").dt.to_timestamp()
ind["net_real"] = ind.net_amount * base / ind.ay.map(pi)
aov = ind[ind.brand == "AUR"].groupby("ay")[["net_amount", "net_real"]].mean()

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
axes[0].plot(aov.index, aov.net_amount, color=BRAND["AUR"]); axes[0].set_title("Aurelle ortalama sepet — nominal TL")
axes[1].plot(aov.index, aov.net_real, color=BRAND["AUR"]); axes[1].set_title("Aynısı — 2025 fiyatlarıyla (reel)")
for a in axes: a.yaxis.set_major_formatter(tl)
axes[1].set_ylim(0, aov.net_real.max() * 1.2)
plt.tight_layout(); plt.show()
print(f"2025 fiyat seviyesi 2019'un {pi[pi.index.year==2025].mean()/pi[pi.index.year==2019].mean():.1f} katı")
""")
md("""
**Modelleme için:** Nominal sepet 2019'dan 2025'e ~9 kat büyüyor ama reel sepet neredeyse sabit. Ham TL ile eğitilen bir
model "harcaması artan müşteri" sanıp yanılır; tüm tutar özellikleri **reel TL** ile hesaplandı.
""")

md("## 3. Çarpıklık: ciro birkaç müşteride mi?")
code("""
y25 = ind[ind.order_date.dt.year == 2025].groupby(["brand", "customer_id"]).net_amount.sum().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
bins = np.logspace(2.5, 7.8, 60)
for b in ["AUR", "RIV", "ATL"]:
    v = y25[y25.brand == b].net_amount.clip(lower=300)
    axes[0].hist(v, bins=bins, histtype="step", lw=2, color=BRAND[b], label=NAME[b], weights=np.full(len(v), 100/len(v)))
    s = np.sort(v.to_numpy())[::-1]
    axes[1].plot(np.arange(1, len(s)+1)/len(s)*100, np.cumsum(s)/s.sum()*100, color=BRAND[b], label=NAME[b])
axes[0].set_xscale("log"); axes[0].xaxis.set_major_formatter(tl); axes[0].set_ylabel("müşterilerin %'si")
axes[0].set_title("2025 müşteri başı ciro (log ölçek)"); axes[0].legend()
axes[1].axvline(15, color=INK2, lw=1, ls="--"); axes[1].text(16, 8, "ilk %15", color=INK2, fontsize=8)
axes[1].set_xlabel("müşterilerin en çok harcayan %'si"); axes[1].set_ylabel("cironun %'si")
axes[1].set_title("Kümülatif ciro payı"); axes[1].set_xlim(0, 100); axes[1].set_ylim(0, 100)
plt.tight_layout(); plt.show()
top = y25.groupby("brand").net_amount.apply(lambda s: s.nlargest(int(len(s)*.15)).sum()/s.sum())
print("ilk %15'in ciro payı:", (top*100).round(0).to_dict())
""")
md("""
**Modelleme için:** Harcama lognormal'e benzer, uzun bir sağ kuyrukla. En çok harcayan %15 cironun yarısından fazlası.
Ağaç modelleri bu çarpıklıktan etkilenmez; lojistik regresyonda tutarlar **log** dönüşümüyle girildi. Kampanya
hesabında ise bu kuyruk belirleyici: birkaç müşteriyi kaybetmek binlerce tek siparişliden pahalı.
""")

md("## 4. Tek sipariş ve kaybolma: Rive gerçekten farklı mı?")
code("""
n = ind.groupby(["brand", "customer_id"]).size()
one = (n == 1).groupby("brand").mean()
first = ind.sort_values("order_date").groupby(["brand", "customer_id"]).category.first()
fc = pd.DataFrame(dict(tek=(n == 1), kategori=first)).reset_index()
riv = fc[fc.brand == "RIV"].groupby("kategori").tek.mean().sort_values()

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1, 1.4]))
order = ["AUR", "ATL", "RIV"]
axes[0].bar([NAME[b] for b in order], one[order]*100, color=[BRAND[b] for b in order], width=.55)
for i, b in enumerate(order): axes[0].text(i, one[b]*100+1, f"%{one[b]*100:.0f}", ha="center", color=INK)
axes[0].set_title("Tek siparişte kalan müşteri"); axes[0].set_ylim(0, 75); axes[0].grid(axis="x", visible=False)
axes[1].barh(riv.index, riv*100, color=BRAND["RIV"], height=.55)
for i, v in enumerate(riv): axes[1].text(v*100+1, i, f"%{v*100:.0f}", va="center", color=INK, fontsize=9)
axes[1].set_title("Rive: ilk alınan kategoriye göre tek siparişte kalma"); axes[1].set_xlim(0, 85)
axes[1].grid(axis="y", visible=False)
plt.tight_layout(); plt.show()
""")
md("""
**Modelleme için:** Rive müşterilerinin çoğu bir daha gelmiyor ve ilk alımı sneaker olanlarda bu oran en yüksek.
Bu yüzden `first_category` özelliği eklendi; SHAP analizinde de en riskli kategori sneaker çıktı.
""")

md("## 5. Kanal: hibrit müşteri kim?")
code("""
r = ind[ind.order_date >= "2023-11-01"]
g = r.groupby(["brand", "customer_id"]).agg(n=("order_id", "size"), online=("channel", lambda s: (s == "online").mean()))
g = g[g.n >= 2].reset_index()
fig, ax = plt.subplots(figsize=(9, 3.4))
bins = np.linspace(0, 1, 11)
for b in ["AUR", "RIV", "ATL"]:
    v = g[g.brand == b].online.clip(upper=.9999)
    ax.hist(v, bins=bins, histtype="step", lw=2, color=BRAND[b], label=NAME[b], weights=np.full(len(v), 100/len(v)))
ax.axvspan(.2, .8, color=GRID, alpha=.6, lw=0); ax.text(.5, ax.get_ylim()[1]*.97, "katı hibrit (%20–%80)", ha="center", va="top", color=INK2, fontsize=8)
ax.xaxis.set_major_formatter(mt.PercentFormatter(1)); ax.set_ylabel("müşterilerin %'si")
ax.set_xlabel("online sipariş payı (son 3 yıl, 2+ siparişli)"); ax.set_title("Kanal tercihi kutuplu")
ax.legend(loc="upper left", bbox_to_anchor=(0.03, 1))
plt.show()
loose = ((g.online > 0) & (g.online < 1)).mean(); strict = g.online.between(.2, .8).mean()
print(f"gevşek hibrit (her kanaldan ≥1): %{loose*100:.0f} · katı hibrit (%20–%80): %{strict*100:.0f}")
""")
md("""
**Modelleme için:** Müşterilerin çoğu ya ağırlıkla online ya ağırlıkla mağazadan alıyor. "Bir kez mağaza + 100 kez online"
da gevşek tanımla hibrit sayılır. (%50–60 dilimindeki tepe, 2 siparişin biri online biri mağaza olan müşterilerden.)
Bu yüzden etiket yerine **online sipariş oranı** (`online_share`) sürekli bir özellik olarak kullanıldı.
""")

md("## 6. Segment: kart seviyesi elde tutmayla ilişkili mi?")
code("""
F = pd.read_parquet("../data/features.parquet", columns=["brand", "snapshot", "segment", "group", "churn"])
F = F[F.snapshot == "2022-10-31"]
t = F.groupby(["brand", "segment"]).churn.mean().unstack()[["mass", "massclusive", "exclusive"]]
fig, ax = plt.subplots(figsize=(9, 3.4))
w = .26
for i, b in enumerate(["AUR", "RIV", "ATL"]):
    x = np.arange(3) + (i-1)*w
    ax.bar(x, t.loc[b]*100, width=w-.02, color=BRAND[b], label=NAME[b])
ax.set_xticks(range(3), ["mass", "massclusive", "exclusive"]); ax.grid(axis="x", visible=False)
ax.set_ylabel("churn oranı %"); ax.set_title("Segmente göre churn (2022-10 snapshot)"); ax.legend()
plt.show()
print((t*100).round(0).to_string())
""")
md("""
**Modelleme için:** Üst segmentte churn yarı yarıya düşüyor. Bunun bir kısmı nedensel (kart indirimi, simülatörde
gömülü), bir kısmı seçilim (çok harcayan zaten sadık). Model ikisini ayıramaz; segmentin "etkisi" diye yorumlanmamalı.
""")

md("## 7. Dönüş süresi: churn eşiği nereden geliyor?")
code("""
o = ind.sort_values(["brand", "customer_id", "order_date"])
gg = o.groupby(["brand", "customer_id"])
o["k"] = gg.cumcount() + 1
o["gap"] = (gg.order_date.shift(-1) - o.order_date).dt.days / 30.44
o = o[(o.order_date <= "2023-10-31") & (o.gap <= 36) & (o.brand == "AUR")]
o["grup"] = pd.cut(o.k, [0, 1, 3, 9, np.inf], labels=["1", "2-3", "4-9", "10+"])
thr = pd.read_csv("../outputs/churn_thresholds.csv").query("brand == 'AUR'").set_index("group").threshold_months
seq = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]   # sıralı tek ton: az sipariş açık, çok sipariş koyu
fig, ax = plt.subplots(figsize=(9, 3.6))
for c, gname in zip(seq, ["1", "2-3", "4-9", "10+"]):
    v = np.sort(o[o.grup == gname].gap.to_numpy())
    ax.plot(v, np.arange(1, len(v)+1)/len(v)*100, color=c, label=f"{gname} sipariş — eşik {thr[gname]:.1f} ay")
ax.axhline(95, color=INK2, lw=1, ls="--"); ax.text(35.5, 96, "%95", color=INK2, ha="right", fontsize=8)
ax.set_xlim(0, 36); ax.set_ylim(0, 100); ax.set_xlabel("bir sonraki siparişe kadar geçen ay")
ax.set_ylabel("geri dönenlerin kümülatif %'si"); ax.set_title("Aurelle: geri dönenler ne kadar sürede dönüyor?")
ax.legend(loc="lower right")
plt.show()
""")
md("""
**Modelleme için:** Sık gelen müşteri hızlı döner; tek siparişli müşteri yavaş. Eğrinin %95 çizgisini kestiği yer o grubun
churn eşiği. Sabit 24 ay yerine bu grup bazlı eşik kullanıldı (`churnmodel/labels.py`).
""")

md("## 8. Mevsimsellik: hangi ay ne satılıyor?")
code("""
mm = tx.groupby([tx.order_date.dt.month, "brand"]).size().unstack()
mm = mm / mm.mean()
fig, ax = plt.subplots(figsize=(9, 3.4))
for b in ["AUR", "RIV", "ATL"]:
    ax.plot(mm.index, mm[b], color=BRAND[b], marker="o", ms=5, label=NAME[b])
ax.axhline(1, color=INK2, lw=1)
ax.set_xticks(range(1, 13), ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"])
ax.set_ylabel("ortalamaya göre"); ax.set_title("Aylara göre sipariş (1 = yıllık ortalama)"); ax.legend(ncol=3)
plt.show()
""")
md("""
**Modelleme için:** Ocak/Temmuz indirimleri, Kasım Black Friday, Aralık yılbaşı ve Eylül sezon açılışı belirgin; Ağustos ve Şubat en sakin aylar.
Snapshot'lar Nisan ve Ekim sonuna konduğu için her snapshot'ın önündeki pencere bir indirim dönemi içerir;
`sale_month_share` müşterinin bu dönemlere bağımlılığını ölçer.
""")

md("""
## Özet

| Bulgu | Modelde karşılığı |
|---|---|
| COVID kapanmaları | snapshot ve pencere yorumu |
| ~10 kat nominal fiyat artışı | tüm tutarlar reel TL |
| Ağır sağ kuyruk | log dönüşüm, kampanyada değer ağırlığı |
| Rive'de tek seferlik müşteri, sneaker | `first_category`, `is_single_order` |
| Kutuplu kanal tercihi | `online_share` (hibrit etiketi yerine) |
| Segment ile churn ilişkisi | `segment`, ama nedensel yorum yok |
| Gruba göre farklı dönüş süreleri | grup bazlı %95 churn eşiği |
| Güçlü mevsimsellik | `sale_month_share`, snapshot zamanlaması |
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "churn-model", "display_name": "churn-model", "language": "python"}})
here = Path(__file__).parent
NotebookClient(nb, timeout=900, kernel_name="churn-model", resources={"metadata": {"path": str(here)}}).execute()
nbf.write(nb, here / "01_eda.ipynb")
print("yazıldı:", here / "01_eda.ipynb")
