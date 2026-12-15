"""pytorch_egitim paketinin temel sınamaları (Bölüm 13). Çalıştırma: python -m pytest -q"""
from dataclasses import replace

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pytorch_egitim import egitim, metrikler, modeller, veri


def kucuk_yukleyiciler():
    X, y3 = veri.terk_verisi_uret(n=300)
    olcek = veri.Olcekleyici().fit(X)
    kume = TensorDataset(olcek(X), (y3 == 0).float().unsqueeze(1))
    e = DataLoader(kume, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0))
    return e, DataLoader(kume, batch_size=300)


def calistir(yap, kontrol=None):
    egitim.tohum_ayarla(yap.tohum)
    model = modeller.TerkRiskiAgi(genislik=yap.genislik)
    e, d = kucuk_yukleyiciler()
    return model, egitim.egit(model, e, d, nn.BCEWithLogitsLoss(), yap, kontrol=kontrol)


def test_tabakali_bol_oranlari_korur():
    _, y3 = veri.terk_verisi_uret()
    parcalar = veri.tabakali_bol(y3)
    assert sum(map(len, parcalar)) == len(y3)
    for p in parcalar:
        assert abs((y3[p] == 0).float().mean() - (y3 == 0).float().mean()) < 0.01


def test_olcekleyici_egitim_kumesini_standartlastirir():
    X, _ = veri.terk_verisi_uret()
    Z = veri.Olcekleyici().fit(X)(X)
    assert torch.allclose(Z.mean(dim=0), torch.zeros(8), atol=1e-4)
    assert torch.allclose(Z.std(dim=0), torch.ones(8), atol=1e-4)


def test_egitim_kaybi_duser():
    _, gecmis = calistir(egitim.Yapilandirma(donem=10))
    assert gecmis["egitim"][-1] < gecmis["egitim"][0]


def test_kontrol_noktasindan_surdurmek_ayni_sonucu_verir(tmp_path):
    yap = egitim.Yapilandirma(donem=6)
    tam, _ = calistir(yap)
    calistir(replace(yap, donem=3), kontrol=tmp_path / "k.pt")
    devam, _ = calistir(yap, kontrol=tmp_path / "k.pt")
    for a, b in zip(tam.state_dict().values(), devam.state_dict().values()):
        assert torch.equal(a, b)


def test_makro_f1_kusursuz_tahminde_bir():
    y = torch.tensor([0, 1, 2, 2, 1, 0])
    assert metrikler.makro_f1(y, y, 3) == 1.0
