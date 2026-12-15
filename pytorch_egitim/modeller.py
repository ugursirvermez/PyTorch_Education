"""Kitap boyunca kullanılan modeller."""
from torch import nn


class TerkRiskiAgi(nn.Module):
    """Okul terki riski için tam bağlantılı ağ (Bölüm 7).

    `genislik` ilk gizli katmanın boyudur; ikinci katman bunun yarısıdır.
    Bölüm 7'deki ağ genislik=32 ile aynıdır.
    """

    def __init__(self, girdi=8, genislik=32, cikis=1):
        super().__init__()
        self.katmanlar = nn.Sequential(
            nn.Linear(girdi, genislik), nn.ReLU(),
            nn.Linear(genislik, genislik // 2), nn.ReLU(),
            nn.Linear(genislik // 2, cikis),
        )

    def forward(self, x):
        return self.katmanlar(x)


class CizimCNN(nn.Module):
    """Üç evrişim bloğu, küresel ortalama havuzlama ve tek doğrusal katman (Bölüm 9)."""

    def __init__(self, sinif_sayisi, kanallar=(16, 32, 64)):
        super().__init__()
        bloklar, giris = [], 1
        for k in kanallar:
            bloklar += [nn.Conv2d(giris, k, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            giris = k
        self.oznitelik = nn.Sequential(*bloklar)
        self.havuz = nn.AdaptiveAvgPool2d(1)
        self.siniflandirici = nn.Linear(giris, sinif_sayisi)

    def forward(self, x):
        x = self.havuz(self.oznitelik(x))
        return self.siniflandirici(x.flatten(1))


def parametre_sayisi(model):
    """Modeldeki öğrenilen parametrelerin toplam sayısı."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
