# Bölüm 2 — Çalışma ortamı: kurulum, aygıt seçimi ve tekrarlanabilirlik
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU, Linux) ile 14 Aralık 2026'da üretildi; sürüm, süre ve tohumsuz satırlar sizde farklı olacaktır.
# Not: Kod kitaptaki kod bloklarıyla aynıdır.

# %% 2.1 Sürümleri okumak
import sys
import platform
import torch
import numpy as np
import matplotlib

print("Python     :", sys.version.split()[0])
print("İşletim sis.:", platform.system(), platform.machine())
print("PyTorch    :", torch.__version__)
print("NumPy      :", np.__version__)
print("Matplotlib :", matplotlib.__version__)

# %% 2.2 Hangi aygıtlar var?
print("CUDA var mı?:", torch.cuda.is_available())
print("MPS var mı? :", torch.backends.mps.is_available())
print("CPU çekirdek:", torch.get_num_threads(), "iş parçacığı")

def aygit_sec():
    """Varsa NVIDIA GPU'yu, yoksa Apple MPS'i, o da yoksa CPU'yu seçer."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

aygit = aygit_sec()
print("Seçilen aygıt:", aygit)

# %% 2.3 Aygıtta ilk hesap
import time

a = torch.rand(1000, 1000, device=aygit)
b = torch.rand(1000, 1000, device=aygit)
c = a @ b
print("Sonucun şekli:", tuple(c.shape), "| aygıtı:", c.device)

fark = (c.cpu().numpy() - a.cpu().numpy() @ b.cpu().numpy())
print(f"NumPy ile en büyük fark: {np.abs(fark).max():.2e}")

baslangic = time.perf_counter()
for _ in range(20):
    c = a @ b
sure = (time.perf_counter() - baslangic) / 20
print(f"1000x1000 matris çarpımı: ortalama {sure * 1000:.1f} ms")

# %% 2.4 Tohum olmadan ve tohumla
print("Tohumsuz 1:", torch.rand(3))
print("Tohumsuz 2:", torch.rand(3))

torch.manual_seed(42)
print("Tohum 42 a:", torch.rand(3))
torch.manual_seed(42)
print("Tohum 42 b:", torch.rand(3))

# %% 2.5 Tekrarlanabilirlik için tek işlev
import random

def tohumla(tohum=42):
    """Python, NumPy ve PyTorch üreteçlerini aynı tohumla başlatır."""
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)  # CPU ile birlikte bütün GPU'ları da tohumlar

def kucuk_deney():
    katman = torch.nn.Linear(4, 1)
    x = torch.rand(8, 4)
    return [round(random.random(), 4), round(np.random.rand(), 4),
            round(katman(x).sum().item(), 4)]

tohumla(7); birinci = kucuk_deney()
tohumla(7); ikinci = kucuk_deney()
print("Birinci çalıştırma:", birinci)
print("İkinci çalıştırma :", ikinci)
print("Aynı mı?", birinci == ikinci)

# %% 2.6 Belirlenimci algoritmalar
torch.use_deterministic_algorithms(True)
print("Belirlenimci kip:", torch.are_deterministic_algorithms_enabled())
torch.use_deterministic_algorithms(False)

# %% 2.7 Bölüm projesi: kurulum doğrulama betiği
def kurulum_dogrula():
    """Kitabın kodu için gereken ortamı denetler; her satır bir denetimdir."""
    sonuclar = []
    sonuclar.append(("Python 3.10 ya da üstü", sys.version_info >= (3, 10)))
    surum = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    sonuclar.append(("PyTorch 2.0 ya da üstü", surum >= (2, 0)))
    w = torch.tensor(3.0, requires_grad=True)
    (w ** 2).backward()
    sonuclar.append(("autograd çalışıyor", w.grad.item() == 6.0))
    aygit = aygit_sec()
    x = torch.ones(2, 2, device=aygit)
    sonuclar.append((f"{aygit} aygıtında hesap", (x @ x).sum().item() == 8.0))
    tohumla(1); ilk = torch.rand(5)
    tohumla(1); son = torch.rand(5)
    sonuclar.append(("Tohumla aynı sayılar", torch.equal(ilk, son)))
    for ad, gecti in sonuclar:
        print(("✓ " if gecti else "✗ ") + ad)
    return all(gecti for _, gecti in sonuclar)

print("Ortam hazır." if kurulum_dogrula() else "Ortamda eksik var; yukarıdaki ✗ satırlarına bakın.")
