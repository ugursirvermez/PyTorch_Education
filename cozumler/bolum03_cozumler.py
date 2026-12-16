# Bölüm 3 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Bölüm 3'teki altı alıştırmanın hepsinin kodu burada. Alıştırma 6'nın son
# sorusu (adalet tartışması) yazılı bir yanıttır; dosyanın sonunda yorum olarak durur.
# Çalıştırma: cd pytorch_education && python3 cozumler/bolum03_cozumler.py

import torch

torch.set_num_threads(1)

# Bölüm 3'ten kopyalanan işlev ve sabitler
def not_cizelgesi_uret(n=32, tohum=3):
    """n öğrenci x 4 değerlendirme (vize, ödev, proje, final); 0-100 arası tam puan."""
    g = torch.Generator().manual_seed(tohum)
    hazirlik = torch.randn(n, 1, generator=g)               # gözlenmeyen ortak etken
    taban = torch.tensor([60.0, 75.0, 70.0, 55.0])          # her değerlendirmenin ortalaması
    etki = torch.tensor([12.0, 8.0, 6.0, 14.0])             # hazırlığın etkisi
    yayilim = torch.tensor([8.0, 10.0, 12.0, 10.0])         # değerlendirmeye özgü gürültü
    notlar = taban + etki * hazirlik + yayilim * torch.randn(n, 4, generator=g)
    return notlar.clamp(0, 100).round()

sutunlar = ["vize", "ödev", "proje", "final"]
agirliklar = torch.tensor([0.30, 0.10, 0.20, 0.40])
sinirlar = torch.tensor([50.0, 60.0, 70.0, 80.0, 90.0])
harfler = ["FF", "DD", "CC", "BB", "BA", "AA"]

def harf_dagilimi(ders_notu):
    harf_idx = torch.bucketize(ders_notu.contiguous(), sinirlar, right=True)
    sayilar = torch.bincount(harf_idx, minlength=len(harfler))
    return " | ".join(f"{h}: {s}" for h, s in zip(harfler, sayilar.tolist()))

notlar = not_cizelgesi_uret()   # bölümdeki 32 öğrencilik sınıf (tohum 3)

# %% Alıştırma 1: yeni sınıfın özet tablosu
print("Alıştırma 1")
yeni_sinif = not_cizelgesi_uret(n=40, tohum=10)
ozet = torch.stack([yeni_sinif.mean(dim=0), yeni_sinif.min(dim=0).values,
                    yeni_sinif.max(dim=0).values], dim=1)      # (4, 3)
print(f"{'':<6} | {'ortalama':>8} | {'en düşük':>8} | {'en yüksek':>9}")
for ad, (ort, en_dusuk, en_yuksek) in zip(sutunlar, ozet.tolist()):
    print(f"{ad:<6} | {ort:8.2f} | {en_dusuk:8.0f} | {en_yuksek:9.0f}")

# %% Alıştırma 2: iki koşulu "ve" ile birleştirmek
print("\nAlıştırma 2")
secim = (notlar[:, 2] < 60) & (notlar[:, 1] > 80)
print(f"Proje < 60 ve ödev > 80: {secim.sum().item()} öğrenci")
print("Sıra numaraları:", torch.nonzero(secim).flatten().tolist())
print("Notları (vize, ödev, proje, final):\n", notlar[secim])

# %% Alıştırma 3: iki ağırlık şeması, tek matris çarpımı
print("\nAlıştırma 3")
semalar = torch.tensor([[0.30, 0.40],
                        [0.10, 0.00],
                        [0.20, 0.00],
                        [0.40, 0.60]])                       # (4, 2): sütun başına bir şema
iki_not = notlar @ semalar                                    # (32, 4) @ (4, 2) -> (32, 2)
print("Sonuç şekli:", iki_not.shape)
harf_iki = torch.bucketize(iki_not, sinirlar, right=True)     # (32, 2)
print("Şema 1:", harf_dagilimi(iki_not[:, 0]))
print("Şema 2:", harf_dagilimi(iki_not[:, 1]))
degisen = torch.nonzero(harf_iki[:, 0] != harf_iki[:, 1]).flatten().tolist()
print(f"Harf notu değişen öğrenci sayısı: {len(degisen)}")
for i in degisen:
    print(f"  öğrenci {i:2d} | şema 1: {iki_not[i, 0]:5.1f} {harfler[harf_iki[i, 0]]} "
          f"| şema 2: {iki_not[i, 1]:5.1f} {harfler[harf_iki[i, 1]]}")

# %% Alıştırma 4: her öğrencinin en güçlü ve en zayıf değerlendirmesi
print("\nAlıştırma 4")
kendi_ortalamasina_gore = notlar - notlar.mean(dim=1, keepdim=True)   # (32, 4) - (32, 1)
en_guclu = kendi_ortalamasina_gore.argmax(dim=1)
en_zayif = kendi_ortalamasina_gore.argmin(dim=1)
for i in range(len(notlar)):
    print(f"öğrenci {i:2d} | en güçlü: {sutunlar[en_guclu[i]]:<5} "
          f"({kendi_ortalamasina_gore[i, en_guclu[i]]:+5.1f}) "
          f"| en zayıf: {sutunlar[en_zayif[i]]:<5} ({kendi_ortalamasina_gore[i, en_zayif[i]]:+5.1f})")
print("En güçlü değerlendirme sayımı:",
      {s: int((en_guclu == j).sum()) for j, s in enumerate(sutunlar)})
print("En zayıf değerlendirme sayımı:",
      {s: int((en_zayif == j).sum()) for j, s in enumerate(sutunlar)})
# Not: Eşitlikte argmax/argmin ilk sütunu seçer.

# %% Alıştırma 5: iki şubenin korelasyon matrisi tek işlemde
print("\nAlıştırma 5")
sube_b = not_cizelgesi_uret(tohum=4)
iki_sube = torch.stack([notlar, sube_b])                              # (2, 32, 4)
z = (iki_sube - iki_sube.mean(dim=1, keepdim=True)) / iki_sube.std(dim=1, keepdim=True)
korelasyonlar = z.transpose(1, 2) @ z / (iki_sube.shape[1] - 1)       # (2, 4, 32) @ (2, 32, 4)
print("Sonuç şekli:", korelasyonlar.shape)
for k, ad in enumerate(["A şubesi", "B şubesi"]):
    fark = (korelasyonlar[k] - torch.corrcoef(iki_sube[k].T)).abs().max().item()
    print(f"{ad} (torch.corrcoef ile en büyük fark {fark:.1e}):\n", korelasyonlar[k].round(decimals=2))

# %% Alıştırma 6: finale doğrusal "eğri" uygulamak
print("\nAlıştırma 6")
final = notlar[:, 3]
egri_final = ((final - final.mean()) / final.std() * 12 + 65).clamp(0, 100)
print(f"Eski final: ortalama {final.mean():.2f}, sapma {final.std():.2f}")
print(f"Eğrili final (sınırlamadan sonra): ortalama {egri_final.mean():.2f}, "
      f"sapma {egri_final.std():.2f}")
print(f"100'e çekilen öğrenci: {(egri_final == 100).sum().item()}, "
      f"0'a çekilen öğrenci: {(egri_final == 0).sum().item()}")
eski_ders_notu = notlar @ agirliklar
yeni_notlar = notlar.clone()
yeni_notlar[:, 3] = egri_final
yeni_ders_notu = yeni_notlar @ agirliklar
print("3.7'deki dağılım :", harf_dagilimi(eski_ders_notu))
print("Eğriden sonra    :", harf_dagilimi(yeni_ders_notu))
print("Her öğrencinin ders notu değişimi (en az, en çok):",
      f"{(yeni_ders_notu - eski_ders_notu).min():+.1f}, {(yeni_ders_notu - eski_ders_notu).max():+.1f}")
# Sınırlama neden ortalamayı kaydırır? 100'ün üstüne çıkan notlar 100'e çekilirse ortalama
# 65'in biraz altına iner; 0'ın altına düşenler 0'a çekilirse biraz üstüne çıkar.
# Bu sınıfta hiçbir not sınıra değmediyse ortalama 65'te kalır (yukarıdaki satıra bakın).
# Adalet (yazılı yanıt, örnek): Dönüşüm sıralamayı korur ve herkese aynı kuralı uygular.
# Ama sapma 15,9'dan 12'ye indiği için finali çok yüksek olanın notu biraz düşer, düşük
# olanınki çok artar; harf sınırına yakın öğrenciler bu farktan en çok etkilenir.
