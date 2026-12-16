# Bölüm 1 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Bölüm 1'in Alıştırma 1, 2, 4, 5 ve 6'sı yazılı çalışmadır; burada yalnızca
# Alıştırma 3'ün kodu var. Çalıştırma: cd pytorch_education && python3 cozumler/bolum01_cozumler.py

import torch

torch.set_num_threads(1)

# Bölüm 1.3'ten kopyalanan işlevler (bölüm betiği içe aktarılınca her şeyi çalıştırdığı için)
def giris_verisi_uret(n=60, tohum=1):
    """Haftalık sisteme giriş sayısı (0-12) ve dersten geçme (1) ya da kalma (0)."""
    g = torch.Generator().manual_seed(tohum)
    giris = torch.randint(0, 13, (n,), generator=g)
    gecme_olasiligi = torch.sigmoid((giris.float() - 5.5) * 0.9)
    gecti = (torch.rand(n, generator=g) < gecme_olasiligi).long()
    return giris, gecti

def dogruluk(esik, giris, gecti):
    """'esik' ve üstü giriş yapan öğrenci geçer diyen kuralın doğruluğu."""
    tahmin = (giris >= esik).long()
    return (tahmin == gecti).float().mean().item()

def esik_ogren(giris, gecti):
    """0-12 arasındaki her eşiği dener, doğruluğu en yüksek olanı döndürür."""
    sonuclar = {esik: dogruluk(esik, giris, gecti) for esik in range(0, 13)}
    en_iyi = max(sonuclar, key=sonuclar.get)
    return en_iyi, sonuclar[en_iyi]

# %% Alıştırma 3: tohumu değiştirip öğrenilen eşiği gözlemlemek
# Her tohum için kuralı o sınıftan öğreniyoruz, sonra hiç görmediği bir sınıfta
# (tohum + 100) sınıyoruz. Öğretmenin kuralı (3 ve üstü) karşılaştırma için yanında.
print("Alıştırma 3: tohuma göre öğrenilen eşik")
print(f"{'tohum':>5} | {'geçen':>5} | {'eşik':>4} | {'eğitim doğr.':>12} | "
      f"{'yeni sınıf doğr.':>16} | {'öğretmen (3), yeni sınıf':>24}")
esikler = []
for tohum in range(1, 11):
    giris, gecti = giris_verisi_uret(tohum=tohum)
    esik, egitim_dogrulugu = esik_ogren(giris, gecti)
    yeni_giris, yeni_gecti = giris_verisi_uret(tohum=tohum + 100)
    esikler.append(esik)
    print(f"{tohum:>5} | {gecti.sum().item():>5} | {esik:>4} | {egitim_dogrulugu:>12.2f} | "
          f"{dogruluk(esik, yeni_giris, yeni_gecti):>16.2f} | "
          f"{dogruluk(3, yeni_giris, yeni_gecti):>24.2f}")

sayim = {e: esikler.count(e) for e in sorted(set(esikler))}
print("Öğrenilen eşiklerin dağılımı:", sayim)

# Karşılaştırma: veriyi üreten kuralın kendisi (sigmoid 5,5'te 0,5'i geçer) "6 ve üstü
# geçer" demektir. 60 öğrencilik küçük sınıflarda öğrenilen eşik bu değerin çevresinde
# oynar; yeni sınıftaki doğruluk ise eğitim sınıfındakinden biraz düşük kalabilir.
# Yorum (genelleme): eşik tohumla birlikte biraz değişiyorsa, kural verinin rastgele
# ayrıntılarını da yakalıyor demektir. Asıl ölçüt, kuralın görmediği sınıftaki doğruluğudur.
