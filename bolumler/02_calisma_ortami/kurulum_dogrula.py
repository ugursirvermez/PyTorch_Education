#!/usr/bin/env python3
"""Kurulum doğrulama betiği (Bölüm 2).

Kullanım:  python kurulum_dogrula.py
Kitabın kodunu çalıştırmak için gereken ortamı denetler. Kod MIT lisanslıdır.
"""
import random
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

def tohumla(tohum=42):
    """Python, NumPy ve PyTorch üreteçlerini aynı tohumla başlatır."""
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)  # CPU ile birlikte bütün GPU'ları da tohumlar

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
