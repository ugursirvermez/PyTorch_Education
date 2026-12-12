# Bölüm 3 — Tensörler: bir sınıfın not çizelgesini tensörle çözümlemek
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 12 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.

# %% 3.1 Tensör nedir?
import torch

sinif_ortalamasi = torch.tensor(71.5)                        # skaler
bir_ogrenci = torch.tensor([62.0, 80.0, 75.0, 58.0])         # vektör: 4 değerlendirme
uc_ogrenci = torch.tensor([[62.0, 80.0, 75.0, 58.0],
                           [88.0, 95.0, 90.0, 84.0],
                           [45.0, 70.0, 60.0, 41.0]])        # matris: 3 öğrenci x 4
iki_sube = torch.stack([uc_ogrenci, uc_ogrenci + 5])         # 3 boyutlu: 2 şube

for ad, t in [("skaler", sinif_ortalamasi), ("vektör", bir_ogrenci),
              ("matris", uc_ogrenci), ("3B tensör", iki_sube)]:
    print(f"{ad:<10} | ndim = {t.ndim} | shape = {tuple(t.shape)}")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

fig, eksenler = plt.subplots(1, 4, figsize=(11, 3))
basliklar = ["Skaler\nshape ()", "Vektör\nshape (4,)", "Matris\nshape (3, 4)",
             "3B tensör\nshape (2, 3, 4)"]
for eksen, (satir, sutun, katman), baslik in zip(
        eksenler, [(1, 1, 1), (1, 4, 1), (3, 4, 1), (3, 4, 2)], basliklar):
    for k in reversed(range(katman)):
        for i in range(satir):
            for j in range(sutun):
                eksen.add_patch(Rectangle((j + 0.35 * k, satir - 1 - i + 0.35 * k), 0.9, 0.9,
                                          facecolor=["#9ecae1", "#fdd0a2"][k],
                                          edgecolor="black"))
    eksen.set_xlim(-0.3, 5); eksen.set_ylim(-0.3, 4.2)
    eksen.set_aspect("equal"); eksen.axis("off"); eksen.set_title(baslik)
fig.suptitle("Şekil 3.1 Tensörün boyut sayısı ve şekli")
fig.savefig("sekil_3_1_tensor_boyutlari.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# %% 3.2 Tensör oluşturmak ve veri türleri
print(torch.zeros(2, 3))
print(torch.full((2, 3), 50.0))
print(torch.arange(0, 100, 20))
print(torch.linspace(0, 1, 5))

uretec = torch.Generator().manual_seed(3)
print(torch.rand(2, 3, generator=uretec))

print(torch.tensor([1, 2, 3]).dtype, torch.tensor([1.0, 2.0]).dtype)
notlar_tam = torch.tensor([62, 80, 75])
print(notlar_tam / 2, (notlar_tam / 2).dtype)
print(notlar_tam.to(torch.float32).dtype)

# %% 3.3 Not çizelgesini üretmek
def not_cizelgesi_uret(n=32, tohum=3):
    """n öğrenci x 4 değerlendirme (vize, ödev, proje, final); 0-100 arası tam puan."""
    g = torch.Generator().manual_seed(tohum)
    hazirlik = torch.randn(n, 1, generator=g)               # gözlenmeyen ortak etken
    taban = torch.tensor([60.0, 75.0, 70.0, 55.0])          # her değerlendirmenin ortalaması
    etki = torch.tensor([12.0, 8.0, 6.0, 14.0])             # hazırlığın etkisi
    yayilim = torch.tensor([8.0, 10.0, 12.0, 10.0])         # değerlendirmeye özgü gürültü
    notlar = taban + etki * hazirlik + yayilim * torch.randn(n, 4, generator=g)
    return notlar.clamp(0, 100).round()

notlar = not_cizelgesi_uret()
sutunlar = ["vize", "ödev", "proje", "final"]
print("Çizelge:", notlar.shape, notlar.dtype)
print(notlar[:5])

# %% 3.4 İndeksleme ve dilimleme
print("İlk öğrenci          :", notlar[0])
print("İlk öğrencinin finali:", notlar[0, 3], "->", notlar[0, 3].item())
print("Tüm finaller (ilk 8) :", notlar[:8, 3])
print("Son iki sütun, 2 satır:\n", notlar[:2, -2:])

final_kaldi = notlar[:, 3] < 50
print("Finalden 50 altı alan:", final_kaldi.sum().item(), "öğrenci")
print("Sıra numaraları      :", torch.nonzero(final_kaldi).flatten().tolist())
print("Onların vize notları :", notlar[final_kaldi, 0])

secilenler = torch.tensor([2, 7, 11])
print("Seçilen öğrenciler:\n", notlar[secilenler])

# %% 3.5 Eleman düzeyinde işlemler ve yayınlama
bonuslu_final = (notlar[:, 3] + 5).clamp(max=100)
print("Bonuslu finaller (ilk 8):", bonuslu_final[:8])

ortalama = notlar.mean(dim=0)              # shape (4,)
sapma = notlar.std(dim=0)                  # shape (4,)
z = (notlar - ortalama) / sapma            # (32, 4) ile (4,) yayınlanır
print("ortalama:", ortalama.shape, "| notlar:", notlar.shape, "| z:", z.shape)
print("z puanları (ilk 3 öğrenci):\n", z[:3])
print("En büyük mutlak sütun ortalaması:", z.mean(dim=0).abs().max().item())

try:
    notlar + torch.tensor([1.0, 2.0, 3.0])
except RuntimeError as hata:
    print("Hata:", str(hata).split("\n")[0])

# %% 3.6 İndirgeme işlemleri
print("Tüm notların ortalaması :", notlar.mean().item())
print("Değerlendirme ortalaması:", notlar.mean(dim=0))
print("Öğrenci ortalaması (ilk 5):", notlar.mean(dim=1)[:5])
print("keepdim ile şekil       :", notlar.mean(dim=1, keepdim=True).shape)

en_yuksek, kimde = notlar.max(dim=0)
for ad, deger, sira in zip(sutunlar, en_yuksek, kimde):
    print(f"{ad:<6} en yüksek: {deger.item():5.1f} (öğrenci {sira.item()})")

# %% 3.7 Matris çarpımı: ağırlıklı ders notu
agirliklar = torch.tensor([0.30, 0.10, 0.20, 0.40])     # vize, ödev, proje, final
ders_notu = notlar @ agirliklar                         # (32, 4) @ (4,) -> (32,)
print("Ders notu şekli:", ders_notu.shape)
print("İlk 5 ders notu:", ders_notu[:5])
print("Elle, ilk öğrenci:", (notlar[0] * agirliklar).sum().item())

sinirlar = torch.tensor([50.0, 60.0, 70.0, 80.0, 90.0])
harfler = ["FF", "DD", "CC", "BB", "BA", "AA"]
harf_idx = torch.bucketize(ders_notu, sinirlar, right=True)
sayilar = torch.bincount(harf_idx, minlength=len(harfler))
print(" | ".join(f"{h}: {s}" for h, s in zip(harfler, sayilar.tolist())))

plt.figure(figsize=(7, 4))
plt.hist(ders_notu.numpy(), bins=torch.arange(30, 101, 5).numpy(), edgecolor="black")
for s in sinirlar:
    plt.axvline(s.item(), color="gray", linestyle="--")
plt.xlabel("Ağırlıklı ders notu"); plt.ylabel("Öğrenci sayısı")
plt.title("Şekil 3.2 Ders notlarının dağılımı ve harf sınırları")
plt.savefig("sekil_3_2_ders_notu.png", dpi=200, bbox_inches="tight"); plt.close()

# %% 3.8 Şekil değiştirmek: reshape, unsqueeze, permute, cat, stack
print(notlar.T.shape, notlar.reshape(8, 4, 4).shape, notlar.reshape(-1).shape)
print(ders_notu.unsqueeze(1).shape, ders_notu.unsqueeze(1).squeeze().shape)

genis = torch.cat([notlar, ders_notu.unsqueeze(1)], dim=1)   # yeni sütun ekle
print("Ders notu sütunu eklenmiş çizelge:", genis.shape)

sube_b = not_cizelgesi_uret(tohum=4)
iki_sube = torch.stack([notlar, sube_b])                     # yeni boyut ekle
print("İki şube:", iki_sube.shape)
print("Şube ortalamaları:\n", iki_sube.mean(dim=1))
print("permute sonrası:", iki_sube.permute(2, 0, 1).shape)

# %% 3.9 NumPy ile köprü
import numpy as np

dizi = np.array([[70.0, 80.0], [55.0, 65.0]])
t = torch.from_numpy(dizi)                 # belleği paylaşır
dizi[0, 0] = 99.0
print(t, t.dtype)

t2 = torch.tensor(dizi)                    # kopyalar
dizi[0, 0] = 1.0
print(t2[0, 0].item(), "| float32 için:", torch.from_numpy(dizi).float().dtype)
print(type(notlar[:2, :2].numpy()), notlar[:2, :2].tolist())

# %% 3.10 Aygıtlar: CPU, CUDA ve MPS
if torch.cuda.is_available():
    aygit = "cuda"
elif torch.backends.mps.is_available():
    aygit = "mps"
else:
    aygit = "cpu"
print("Kullanılan aygıt:", aygit)

notlar_aygitta = notlar.to(aygit)
agirliklar_aygitta = agirliklar.to(aygit)
print((notlar_aygitta @ agirliklar_aygitta).device)
print("Grafik çizmek için geri:", (notlar_aygitta @ agirliklar_aygitta).cpu().device)

# %% 3.11 Bölüm projesi: değerlendirmeler arasındaki ilişki
z = (notlar - notlar.mean(dim=0)) / notlar.std(dim=0)
korelasyon = (z.T @ z) / (len(notlar) - 1)                  # (4, 32) @ (32, 4) -> (4, 4)
print(korelasyon.round(decimals=2))
print("torch.corrcoef ile fark:", (korelasyon - torch.corrcoef(notlar.T)).abs().max().item())

fig, eksen = plt.subplots(figsize=(5, 4))
resim = eksen.imshow(korelasyon.numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
eksen.set_xticks(range(4), sutunlar); eksen.set_yticks(range(4), sutunlar)
for i in range(4):
    for j in range(4):
        eksen.text(j, i, f"{korelasyon[i, j]:.2f}", ha="center", va="center",
                    color="white" if korelasyon[i, j] > 0.7 else "black")
fig.colorbar(resim); eksen.set_title("Şekil 3.3 Değerlendirmeler arası korelasyon")
fig.savefig("sekil_3_3_korelasyon.png", dpi=200, bbox_inches="tight"); plt.close(fig)

risk = (ders_notu < 60) | (notlar[:, 3] < 45)
print(f"Destek önerilecek öğrenci: {risk.sum().item()} / {len(notlar)}")
for i in torch.nonzero(risk).flatten().tolist():
    print(f"  öğrenci {i:2d} | ders notu {ders_notu[i]:5.1f} | final {notlar[i, 3]:5.1f}")
