"""Kitaptaki veri setlerini üreten, bölen ve ölçekleyen işlevler."""
import io
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import torch

SINIFLAR = ["terk", "devam", "mezun"]
SUTUNLAR = ["yas", "burslu", "harc_borcu", "calisan",
            "ilk_donem_ort", "ilk_donem_gecme", "devam_orani", "lms_giris"]


def terk_verisi_uret(n=3000, tohum=7):
    """Sekiz gözlenen sütun ve üç sınıflı sonuç üretir (0 terk, 1 devam, 2 mezun).

    Bölüm 7'deki üreteçle aynıdır; veri sentetiktir.
    """
    g = torch.Generator().manual_seed(tohum)
    r = lambda: torch.randn(n, generator=g)
    b = lambda p: (torch.rand(n, generator=g) < p).float()
    calisan = b(0.3)
    yas = 18 - 4 * torch.log(torch.rand(n, generator=g)) + 3 * calisan
    burslu, harc_borcu = b(0.25), b(0.10 + 0.08 * calisan)
    hazirlik, motivasyon = r(), r()                 # gözlenmeyen iki etken
    ilk_ort = (60 + 12 * hazirlik + 6 * r()).clamp(0, 100)
    ilk_gecme = torch.sigmoid(1.5 + 1.2 * hazirlik + 0.6 * r())
    devam_orani = (0.78 + 0.08 * motivasyon - 0.15 * calisan + 0.08 * r()).clamp(0.2, 1)
    lms = (10 + 3 * motivasyon - 3 * calisan + 3 * r()).round().clamp(min=0)
    basari = (hazirlik + 0.8 * motivasyon - 1.3 * harc_borcu + 0.4 * burslu
              - 0.04 * (yas - 20) + (0.6 + 0.4 * calisan) * r())
    esik = torch.quantile(basari, torch.tensor([0.32, 0.50]))
    y = torch.bucketize(basari, esik)               # 0 terk, 1 devam, 2 mezun
    X = torch.stack([yas, burslu, harc_borcu, calisan,
                     ilk_ort, ilk_gecme, devam_orani, lms], dim=1)
    return X, y


def tabakali_bol(y, oranlar=(0.6, 0.2, 0.2), tohum=0):
    """Her sınıfı ayrı karıştırıp aynı oranlarda üç kümeye dağıtır (Bölüm 7)."""
    g = torch.Generator().manual_seed(tohum)
    parcalar = [[], [], []]
    for k in y.unique():
        idx = (y == k).nonzero().squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=g)]
        n1 = round(oranlar[0] * len(idx)); n2 = n1 + round(oranlar[1] * len(idx))
        for parca, dilim in zip(parcalar, (idx[:n1], idx[n1:n2], idx[n2:])):
            parca.append(dilim)
    return [torch.cat(p)[torch.randperm(sum(map(len, p)), generator=g)] for p in parcalar]


class Olcekleyici:
    """Eğitim kümesinin ortalamasını ve standart sapmasını öğrenir, her kümeye uygular."""

    def fit(self, X):
        self.ort, self.std = X.mean(dim=0), X.std(dim=0)
        return self

    def __call__(self, X):
        return (X - self.ort) / self.std

    def state_dict(self):
        return {"ort": self.ort, "std": self.std}

    def load_state_dict(self, durum):
        self.ort, self.std = durum["ort"], durum["std"]
        return self


QD_ADRES = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
QD_SINIFLAR = {"circle": "daire", "triangle": "ucgen", "square": "kare", "hexagon": "altigen",
               "octagon": "sekizgen", "star": "yildiz", "line": "cizgi", "zigzag": "zikzak",
               "moon": "hilal", "lightning": "simsek"}


def quickdraw_indir(sinif, kok, adet=3000):
    """Quick, Draw! sınıf dosyasının yalnızca ilk `adet` çizimini indirir (Bölüm 9)."""
    hedef = Path(kok) / f"{sinif}_{adet}.npy"
    if not hedef.exists():
        hedef.parent.mkdir(parents=True, exist_ok=True)
        bayt_sayisi = 1024 + 28 * 28 * adet               # başlık için 1 KB pay
        istek = urllib.request.Request(QD_ADRES + urllib.parse.quote(sinif) + ".npy",
                                       headers={"Range": f"bytes=0-{bayt_sayisi - 1}"})
        akim = io.BytesIO(urllib.request.urlopen(istek, timeout=60).read())
        np.lib.format.read_magic(akim)
        np.lib.format.read_array_header_1_0(akim)
        dizi = np.frombuffer(akim.read(28 * 28 * adet), dtype=np.uint8)
        np.save(hedef, dizi.reshape(adet, 28, 28))
    return np.load(hedef)


def quickdraw_yukle(kok, adet=3000):
    """On sınıfın çizimlerini 0-1 aralığında (N, 1, 28, 28) tensör ve etiket olarak döndürür."""
    diziler = [quickdraw_indir(s, kok, adet) for s in QD_SINIFLAR]
    X = torch.from_numpy(np.concatenate(diziler)).float().div(255).unsqueeze(1)
    Y = torch.arange(len(QD_SINIFLAR)).repeat_interleave(adet)
    return X, Y
