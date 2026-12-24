# Ek B — Python ve NumPy hızlı tekrar
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar Python 3.13, NumPy 2.5.3 ve PyTorch 2.15.0 (CPU) ile 15 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır.

# %% B.1 Listeler, sözlükler ve döngüler
puanlar = [72, 85, 58, 91]                    # liste: sıralı, değiştirilebilir
ogrenci = {"ad": "Ece", "sinif": 10, "puan": 85}   # sözlük: anahtar → değer

puanlar.append(66)
print("Puan sayısı:", len(puanlar), "| ilk iki:", puanlar[:2], "| son:", puanlar[-1])
for i, p in enumerate(puanlar, start=1):
    if p < 60:
        print(f"{i}. öğrencinin puanı {p}: destek önerilir")
for anahtar, deger in ogrenci.items():
    print(f"{anahtar:>5}: {deger}")

# %% B.2 Liste üreteçleri ve işlevler
def harf_notu(puan, esikler=(50, 70, 85)):
    """Puanı örnek bir ölçeğe göre harfe çevirir (FF, CC, BB, AA)."""
    harfler = ["FF", "CC", "BB", "AA"]
    return harfler[sum(puan >= e for e in esikler)]

print([harf_notu(p) for p in puanlar])
gecenler = [p for p in puanlar if p >= 50]
print("Geçen sayısı:", len(gecenler), "| ortalama:", round(sum(gecenler) / len(gecenler), 1))
print(harf_notu(72, esikler=(60, 75, 90)))     # adlandırılmış argüman

# %% B.3 Sınıflar
class Sube:
    def __init__(self, ad, puanlar):
        self.ad = ad
        self.puanlar = list(puanlar)

    def ortalama(self):
        return sum(self.puanlar) / len(self.puanlar)

    def __len__(self):
        return len(self.puanlar)

a_subesi = Sube("10-A", puanlar)
print(a_subesi.ad, "| öğrenci:", len(a_subesi), "| ortalama:", a_subesi.ortalama())

# %% B.4 NumPy dizileri
import numpy as np

notlar = np.array([[70, 80, 65],
                   [55, 90, 75],
                   [88, 72, 94]], dtype=np.float64)   # 3 öğrenci x 3 değerlendirme
print("şekil:", notlar.shape, "| veri türü:", notlar.dtype, "| boyut sayısı:", notlar.ndim)
print("2. öğrenci:", notlar[1])
print("final sütunu:", notlar[:, 2])
print("finali 70'ten büyük olanlar:", notlar[notlar[:, 2] > 70])

# %% B.5 Vektörleştirme ve yayınlama
print("Değerlendirme ortalamaları:", notlar.mean(axis=0))
print("Öğrenci ortalamaları      :", notlar.mean(axis=1).round(2))
merkezli = notlar - notlar.mean(axis=0)          # (3, 3) - (3,) → yayınlama
print("Merkezlenmiş sütun ortalamaları:", merkezli.mean(axis=0).round(6) + 0.0)
agirlik = np.array([0.3, 0.3, 0.4])
print("Ağırlıklı not:", notlar @ agirlik)

# %% B.6 Rastgele sayılar ve tekrarlanabilirlik
uretec = np.random.default_rng(42)
ornek = uretec.normal(loc=65, scale=10, size=5).round(1)
print("1. çekiliş:", ornek)
print("Aynı tohumla:", np.random.default_rng(42).normal(65, 10, 5).round(1))

# %% B.7 NumPy ile PyTorch arasında köprü
import torch

t = torch.from_numpy(notlar)            # belleği paylaşır
notlar[0, 0] = 100.0
print("Tensördeki değer:", t[0, 0].item(), "| veri türü:", t.dtype)
t32 = torch.tensor(notlar, dtype=torch.float32)  # kopya, model için float32
print("Kopya veri türü:", t32.dtype, "| NumPy'a dönüş:", type(t32.numpy()).__name__)
