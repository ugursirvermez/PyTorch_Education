# Bölüm 1 — Yapay zekâ, makine öğrenmesi ve derin öğrenme
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Bu bölüm kod bilgisi gerektirmez. Defter, bölümdeki şekilleri ve 1.3'teki küçük örneği üretir.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 13 Aralık 2026'da üretildi.

# %% 1.1 Yapay zekâ, makine öğrenmesi ve derin öğrenme: iç içe alanlar
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

fig, eksen = plt.subplots(figsize=(7, 4.6))
katmanlar = [("Yapay zekâ", 6.4, 4.2, "#c6dbef", 3.85),
             ("Makine öğrenmesi", 4.6, 3.0, "#9ecae1", 2.75),
             ("Derin öğrenme", 2.8, 1.8, "#6baed6", 1.4)]
for ad, gen, yuk, renk, metin_y in katmanlar:
    eksen.add_patch(Ellipse((0, 2.2 - (4.2 - yuk) / 2), gen, yuk, facecolor=renk,
                            edgecolor="black"))
    eksen.text(0, metin_y, ad, ha="center", va="center", fontsize=12, weight="bold")
eksen.text(0, 0.95, "Çok katmanlı sinir ağları", ha="center", fontsize=9)
eksen.text(0, 2.35, "Veriden öğrenen yöntemler", ha="center", fontsize=9)
eksen.text(0, 3.5, "Akıllı davranış gösteren her sistem", ha="center", fontsize=9)
eksen.set_xlim(-3.4, 3.4); eksen.set_ylim(-0.1, 4.4); eksen.axis("off")
eksen.set_title("Şekil 1.1 Yapay zekâ, makine öğrenmesi ve derin öğrenme")
fig.savefig("sekil_1_1_ic_ice_alanlar.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# %% 1.2 Geleneksel programlama ve makine öğrenmesi
fig, eksenler = plt.subplots(1, 2, figsize=(10, 3))
for eksen, baslik, girdiler, cikti in [
        (eksenler[0], "Geleneksel programlama", ["Kurallar", "Veri"], "Cevaplar"),
        (eksenler[1], "Makine öğrenmesi", ["Veri", "Cevaplar"], "Kurallar (model)")]:
    for i, girdi in enumerate(girdiler):
        y = 1.6 - i * 1.0
        eksen.text(0.6, y, girdi, ha="center", va="center", fontsize=11,
                   bbox=dict(boxstyle="round,pad=0.4", facecolor="#e5e5e5"))
        eksen.annotate("", xy=(1.92, 1.1), xytext=(1.15, y),
                       arrowprops=dict(arrowstyle="->"))
    eksen.text(2.6, 1.1, "Bilgisayar", ha="center", va="center", fontsize=11,
               bbox=dict(boxstyle="round,pad=0.5", facecolor="#fdd0a2"))
    eksen.annotate("", xy=(4.05, 1.1), xytext=(3.25, 1.1), arrowprops=dict(arrowstyle="->"))
    eksen.text(4.15, 1.1, cikti, ha="left", va="center", fontsize=11,
               bbox=dict(boxstyle="round,pad=0.4", facecolor="#9ecae1"))
    eksen.set_xlim(0, 6.0); eksen.set_ylim(0.2, 2.1); eksen.axis("off")
    eksen.set_title(baslik)
fig.suptitle("Şekil 1.2 Geleneksel programlama ile makine öğrenmesinin karşılaştırması", y=1.1)
fig.savefig("sekil_1_2_programlama_ogrenme.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# %% 1.3 Kuralı yazmak mı, veriden öğrenmek mi?
import torch

def giris_verisi_uret(n=60, tohum=1):
    """Haftalık sisteme giriş sayısı (0-12) ve dersten geçme (1) ya da kalma (0)."""
    g = torch.Generator().manual_seed(tohum)
    giris = torch.randint(0, 13, (n,), generator=g)
    gecme_olasiligi = torch.sigmoid((giris.float() - 5.5) * 0.9)
    gecti = (torch.rand(n, generator=g) < gecme_olasiligi).long()
    return giris, gecti

giris, gecti = giris_verisi_uret()
print("Öğrenci sayısı:", len(giris), "| geçen:", gecti.sum().item())

def dogruluk(esik, giris, gecti):
    """'esik' ve üstü giriş yapan öğrenci geçer diyen kuralın doğruluğu."""
    tahmin = (giris >= esik).long()
    return (tahmin == gecti).float().mean().item()

print(f"Öğretmenin kuralı (3 ve üstü geçer): doğruluk {dogruluk(3, giris, gecti):.2f}")
sonuclar = {esik: dogruluk(esik, giris, gecti) for esik in range(0, 13)}
en_iyi = max(sonuclar, key=sonuclar.get)
print(f"Veriden öğrenilen kural ({en_iyi} ve üstü geçer): doğruluk {sonuclar[en_iyi]:.2f}")

yeni_giris, yeni_gecti = giris_verisi_uret(n=60, tohum=2)
print(f"Yeni sınıfta | öğretmenin kuralı: {dogruluk(3, yeni_giris, yeni_gecti):.2f} "
      f"| öğrenilen kural: {dogruluk(en_iyi, yeni_giris, yeni_gecti):.2f}")

plt.figure(figsize=(7, 3.8))
plt.plot(list(sonuclar.keys()), list(sonuclar.values()), "o-")
plt.axvline(3, color="gray", linestyle="--", label="Öğretmenin eşiği (3)")
plt.axvline(en_iyi, color="#d62728", linestyle="--", label=f"Öğrenilen eşik ({en_iyi})")
plt.xlabel("Eşik (haftalık giriş sayısı)"); plt.ylabel("Doğruluk"); plt.legend()
plt.title("Şekil 1.3 Eşiğe göre kuralın doğruluğu")
plt.savefig("sekil_1_3_esik_dogruluk.png", dpi=200, bbox_inches="tight"); plt.close()

# %% 1.4 Kısa bir zaman çizelgesi
olaylar = [(1955, "Dartmouth önerisi:\n'yapay zekâ' terimi", 1, "center"),
           (1959, "Samuel: dama\noynayan program", -1, "center"),
           (1986, "Geri yayılımın\nyaygınlaşması", 1, "center"),
           (2012, "Derin evrişimli ağ\nImageNet'te öne geçer", -1, "right"),
           (2016, "KVKK (6698)\nyayımlanır", 1, "right"),
           (2017, "Dönüştürücü\n(transformer)", -1, "left"),
           (2024, "AB Yapay Zekâ\nYasası", 1, "left")]
fig, eksen = plt.subplots(figsize=(11, 3.2))
eksen.axhline(0, color="black", linewidth=1)
for yil, olay, yon, hiza in olaylar:
    eksen.plot([yil, yil], [0, yon * 0.6], color="#6baed6")
    eksen.plot(yil, 0, "o", color="#08519c")
    eksen.text(yil, yon * 0.68, f"{yil}\n{olay}" if yon > 0 else f"{olay}\n{yil}", ha=hiza,
               va="bottom" if yon > 0 else "top", fontsize=8.5)
eksen.set_xlim(1948, 2031); eksen.set_ylim(-1.6, 1.6); eksen.axis("off")
eksen.set_title("Şekil 1.4 Yapay zekâ, derin öğrenme ve düzenlemelerde seçilmiş dönüm noktaları")
fig.savefig("sekil_1_4_zaman_cizelgesi.png", dpi=200, bbox_inches="tight"); plt.close(fig)
