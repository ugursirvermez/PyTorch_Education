"""Sınıflandırma ölçütleri (Bölüm 7 ve 9)."""
import torch


def dogruluk(tahmin, gercek):
    """Doğru tahminlerin oranı."""
    return (tahmin == gercek).float().mean().item()


def ikili_olcutler(olasilik, gercek, esik=0.5):
    """İkili sınıflandırmada kesinlik, duyarlılık ve F1 (pozitif sınıf = 1)."""
    tahmin = (olasilik >= esik).float()
    dp = (tahmin * gercek).sum().item()
    kesinlik = dp / max(tahmin.sum().item(), 1)
    duyarlilik = dp / max(gercek.sum().item(), 1)
    f1 = 2 * kesinlik * duyarlilik / max(kesinlik + duyarlilik, 1e-12)
    return {"kesinlik": kesinlik, "duyarlilik": duyarlilik, "f1": f1}


def karisiklik_matrisi(tahmin, gercek, sinif_sayisi):
    """Satırlar gerçek sınıf, sütunlar tahmin edilen sınıf."""
    m = torch.zeros(sinif_sayisi, sinif_sayisi, dtype=torch.long)
    m.index_put_((gercek, tahmin), torch.ones_like(gercek), accumulate=True)
    return m


def makro_f1(tahmin, gercek, sinif_sayisi):
    """Her sınıfın F1 değerinin ağırlıksız ortalaması."""
    m = karisiklik_matrisi(tahmin, gercek, sinif_sayisi).float()
    kesinlik = m.diag() / m.sum(dim=0).clamp(min=1)
    duyarlilik = m.diag() / m.sum(dim=1).clamp(min=1)
    f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik).clamp(min=1e-12)
    return f1.mean().item()
