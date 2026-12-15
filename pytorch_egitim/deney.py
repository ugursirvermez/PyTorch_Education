"""Deney klasörleri ve TensorBoard kayıtları."""
import json
from pathlib import Path

import torch


class Deney:
    """Bir çalışmanın yapılandırmasını, kayıtlarını ve en iyi modelini tek klasörde tutar."""

    def __init__(self, kok, yap):
        from torch.utils.tensorboard import SummaryWriter
        self.klasor = Path(kok) / yap.ad
        self.klasor.mkdir(parents=True, exist_ok=False)   # eski deneyin üstüne yazmaz
        yap.kaydet(self.klasor / "yapilandirma.json")
        self.yazici = SummaryWriter(log_dir=str(self.klasor))
        self.en_iyi_kayip, self.en_iyi_donem = float("inf"), 0

    def donem_sonu(self, donem, olcumler, model):
        for etiket, deger in olcumler.items():
            self.yazici.add_scalar(etiket, deger, donem)
        if olcumler["kayip/dogrulama"] < self.en_iyi_kayip:
            self.en_iyi_kayip, self.en_iyi_donem = olcumler["kayip/dogrulama"], donem
            torch.save(model.state_dict(), self.klasor / "en_iyi.pt")

    def kapat(self, **ek):
        sonuc = {"en_iyi_kayip": self.en_iyi_kayip, "en_iyi_donem": self.en_iyi_donem, **ek}
        (self.klasor / "sonuc.json").write_text(json.dumps(sonuc, indent=2))
        self.yazici.close()


def deneyleri_oku(kok):
    """Her deney klasöründen yapılandırmayı ve sonucu okuyup birleştirir."""
    satirlar = []
    for klasor in sorted(Path(kok).iterdir()):
        yap = json.loads((klasor / "yapilandirma.json").read_text())
        sonuc = json.loads((klasor / "sonuc.json").read_text())
        satirlar.append({**yap, **sonuc})
    return satirlar


def tensorboard_oku(klasor, etiket):
    """Bir deneyin TensorBoard olay dosyasından tek bir ölçümün adımlarını ve değerlerini okur."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    olaylar = EventAccumulator(str(klasor)).Reload()
    kayitlar = olaylar.Scalars(etiket)
    return [k.step for k in kayitlar], [k.value for k in kayitlar]
