# Bölüm 2 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Alıştırma 1-3 Colab, GPU ya da yerel kurulum gerektirir; Alıştırma 6 yazılı
# çalışmadır. Burada Alıştırma 4 ve 5'in kodu var. Şekil cozumler/ciktilar/ altına yazılır.
# Çalıştırma: cd pytorch_education && python3 cozumler/bolum02_cozumler.py

import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(1)
CIKTI_KLASORU = Path(__file__).resolve().parent / "ciktilar"

# %% Alıştırma 4: np.random.seed satırı olmadan tohumlamak
# Bölüm 2.5'teki işlevler; tohumla_eksik, np.random.seed(tohum) satırı silinmiş sürümdür.
def tohumla(tohum=42):
    """Python, NumPy ve PyTorch üreteçlerini aynı tohumla başlatır."""
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)

def tohumla_eksik(tohum=42):
    """Alıştırma 4: NumPy satırı geçici olarak silinmiş."""
    random.seed(tohum)
    torch.manual_seed(tohum)

def kucuk_deney():
    katman = torch.nn.Linear(4, 1)
    x = torch.rand(8, 4)
    return [round(random.random(), 4), round(np.random.rand(), 4),
            round(katman(x).sum().item(), 4)]

# NumPy üreteci bu dosyanın başında bir kez tohumlanıyor; böylece bu çözüm dosyası her
# çalıştırmada aynı çıktıyı verir. Deneyin kendisinde NumPy yeniden tohumlanmıyor.
np.random.seed(2026)
print("Alıştırma 4")
tohumla(7); tam_1 = kucuk_deney()
tohumla(7); tam_2 = kucuk_deney()
tohumla_eksik(7); eksik_1 = kucuk_deney()
tohumla_eksik(7); eksik_2 = kucuk_deney()
print("Üç üreteç tohumlu   :", tam_1, tam_2, "aynı mı?", tam_1 == tam_2)
print("NumPy tohumsuz, 1.  :", eksik_1)
print("NumPy tohumsuz, 2.  :", eksik_2)
for ad, a, b in zip(["random", "NumPy", "PyTorch"], eksik_1, eksik_2):
    print(f"  {ad:<7}: {'aynı kaldı' if a == b else 'değişti'}")
# Yorum: Python random ve PyTorch üreteçleri yeniden tohumlandığı için aynı sayıyı verdi.
# NumPy üreteci tohumlanmadığı için önceki çağrının kaldığı yerden devam etti ve değişti.

# %% Alıştırma 5: matris çarpımı süresi ve boyut
# Süreler makineye, iş parçacığı sayısına (burada 1) ve o anki yüke bağlıdır;
# bu yüzden yalnızca bu bölümün sayıları çalıştırmadan çalıştırmaya değişir.
print("\nAlıştırma 5 (1 iş parçacığı, CPU)")
uretec = torch.Generator().manual_seed(0)
boyutlar = [250, 500, 1000, 2000]
sureler = []
for n in boyutlar:
    a = torch.rand(n, n, generator=uretec)
    b = torch.rand(n, n, generator=uretec)
    c = a @ b                                    # ısınma
    tekrar = 20 if n <= 1000 else 5
    baslangic = time.perf_counter()
    for _ in range(tekrar):
        c = a @ b
    sureler.append((time.perf_counter() - baslangic) / tekrar)

onceki = None
for n, sure in zip(boyutlar, sureler):
    oran = "" if onceki is None else f" | önceki boyuta göre {sure / onceki:4.1f} kat"
    print(f"{n:5d} x {n:<5d}: {sure * 1000:8.2f} ms{oran}")
    onceki = sure
print("Kuramsal oran: n x n çarpımında yaklaşık 2n³ işlem var; n iki katına çıkınca 2³ = 8 kat.")

CIKTI_KLASORU.mkdir(exist_ok=True)
plt.figure(figsize=(6, 4))
plt.loglog(boyutlar, [s * 1000 for s in sureler], "o-", label="Ölçülen süre")
referans = [sureler[-1] * 1000 * (n / boyutlar[-1]) ** 3 for n in boyutlar]
plt.loglog(boyutlar, referans, "--", color="gray", label="n³ ile orantılı")
plt.xlabel("Matris boyutu n"); plt.ylabel("Süre (ms)"); plt.legend()
plt.title("Alıştırma 2.5: n x n matris çarpımının süresi")
plt.savefig(CIKTI_KLASORU / "bolum02_alistirma5_sure.png", dpi=150, bbox_inches="tight")
plt.close()
print("Şekil:", CIKTI_KLASORU / "bolum02_alistirma5_sure.png")
