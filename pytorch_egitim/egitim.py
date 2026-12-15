"""Yapılandırma, eğitim döngüsü ve kontrol noktaları."""
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass
class Yapilandirma:
    """Bir eğitim çalışmasını tanımlayan ayarların tamamı."""
    ad: str = "deneme"
    donem: int = 60
    yigin: int = 64
    ogrenme_orani: float = 1e-3
    agirlik_azaltma: float = 0.0
    genislik: int = 32
    tohum: int = 0
    amp: bool = False

    def kaydet(self, yol):
        Path(yol).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))

    @classmethod
    def oku(cls, yol):
        return cls(**json.loads(Path(yol).read_text()))


def tohum_ayarla(tohum):
    """Python ve PyTorch üreteçlerini aynı tohumla başlatır."""
    random.seed(tohum)
    torch.manual_seed(tohum)


def bir_donem(model, yukleyici, kayip_fn, iyilestirici=None, amp=False):
    """Yükleyiciden bir kez geçer; iyileştirici verilirse eğitir. Ortalama kaybı döndürür."""
    egitiyor = iyilestirici is not None
    model.train(egitiyor)
    cihaz = next(model.parameters()).device.type
    toplam, adet = 0.0, 0
    with torch.set_grad_enabled(egitiyor):
        for X, Y in yukleyici:
            with torch.autocast(cihaz, dtype=torch.bfloat16, enabled=amp):
                kayip = kayip_fn(model(X), Y)
            if egitiyor:
                iyilestirici.zero_grad()
                kayip.backward()
                iyilestirici.step()
            toplam += kayip.item() * len(X); adet += len(X)
    return toplam / adet


def kontrol_kaydet(yol, model, iyilestirici, donem, gecmis, yap, yukleyici):
    """Eğitimi kaldığı yerden sürdürmek için gereken her şeyi tek dosyaya yazar."""
    torch.save({
        "donem": donem,
        "model": model.state_dict(),
        "iyilestirici": iyilestirici.state_dict(),
        "gecmis": gecmis,
        "yapilandirma": asdict(yap),
        "rng": torch.get_rng_state(),
        "karistirma": yukleyici.generator.get_state(),
    }, yol)


def kontrol_yukle(yol, model, iyilestirici, yukleyici):
    """kontrol_kaydet'in yazdığı dosyayı okur; tamamlanan dönemi ve geçmişi döndürür."""
    durum = torch.load(yol, weights_only=True)
    model.load_state_dict(durum["model"])
    iyilestirici.load_state_dict(durum["iyilestirici"])
    torch.set_rng_state(durum["rng"])
    yukleyici.generator.set_state(durum["karistirma"])
    return durum["donem"], durum["gecmis"]


def egit(model, egitim_yuk, dogr_yuk, kayip_fn, yap, kayitci=None, kontrol=None):
    """yap.donem döneme kadar eğitir; kontrol dosyası varsa kaldığı yerden sürdürür."""
    iyilestirici = torch.optim.AdamW(model.parameters(), lr=yap.ogrenme_orani,
                                     weight_decay=yap.agirlik_azaltma)
    baslangic, gecmis = 0, {"egitim": [], "dogrulama": []}
    if kontrol is not None and Path(kontrol).exists():
        baslangic, gecmis = kontrol_yukle(kontrol, model, iyilestirici, egitim_yuk)
    for donem in range(baslangic + 1, yap.donem + 1):
        e = bir_donem(model, egitim_yuk, kayip_fn, iyilestirici, amp=yap.amp)
        d = bir_donem(model, dogr_yuk, kayip_fn, amp=yap.amp)
        gecmis["egitim"].append(e); gecmis["dogrulama"].append(d)
        if kayitci is not None:
            kayitci.donem_sonu(donem, {"kayip/egitim": e, "kayip/dogrulama": d}, model)
    if kontrol is not None:
        kontrol_kaydet(kontrol, model, iyilestirici, yap.donem, gecmis, yap, egitim_yuk)
    return gecmis


def tahmin_et(model, yukleyici):
    """Bütün yükleyici için modelin ham çıktılarını (logit) ve gerçek etiketleri döndürür."""
    model.eval()
    with torch.inference_mode():
        cift = [(model(X), Y) for X, Y in yukleyici]
    return torch.cat([c for c, _ in cift]).float(), torch.cat([y for _, y in cift])
