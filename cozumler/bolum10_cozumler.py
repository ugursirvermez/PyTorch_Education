# Bölüm 10 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çalıştırma: cd pytorch_education && python3 cozumler/bolum10_cozumler.py
# Not: Bölüm betiği içe aktarılınca her şeyi çalıştırdığı için gereken işlevler ve sınıflar
#      buraya kopyalandı. Bölüm 8 çizimleri ve Quick, Draw! alt kümesi
#      bolumler/10_transfer_ogrenme/veri altından, hazır ağırlıklar (Bölüm 9'da kaydedilen
#      cizimcnn_quickdraw.pt) bolumler/09_evrisimli_aglar/veri altından okunur. Veri ya da
#      ağırlık yoksa ilgili alıştırma atlanır; hiçbir şey indirilmez.
# Not: Süre sınırı için tekrarlı deneylerde tekrar sayısı 5 yerine 3'tür (Alıştırma 2 ve 3);
#      Alıştırma 5'te Quick, Draw! eğitim kümesinin bir alt kümesi kullanılır.
# Not: Alıştırma 6 torchvision ve ImageNet ağırlıklarını indirmeyi gerektirdiği için atlandı.

import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(1)
torch.manual_seed(0)
DEPO = Path(__file__).resolve().parents[1]
VERI = DEPO / "bolumler" / "10_transfer_ogrenme" / "veri"
KOK = VERI / "cizimler"
QD_KOK = VERI / "quickdraw"
HAZIR_YOL = DEPO / "bolumler" / "09_evrisimli_aglar" / "veri" / "cizimcnn_quickdraw.pt"
CIKTI = Path(__file__).resolve().parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
BASLANGIC = time.time()
TEKRAR = 3                                     # bölümde 5; süre sınırı için 3

def sure():
    print(f"[geçen süre: {time.time() - BASLANGIC:.0f} sn]")

# %% Bölüm 8, 9 ve 10'dan kopyalanan işlevler ve sınıflar
SINIFLAR = ["daire", "ucgen", "kare", "yildiz"]
QD_SINIFLAR = {"circle": "daire", "triangle": "ucgen", "square": "kare", "hexagon": "altigen",
               "octagon": "sekizgen", "star": "yildiz", "line": "cizgi", "zigzag": "zikzak",
               "moon": "hilal", "lightning": "simsek"}

_ONBELLEK = {}

class CizimVeriSeti(Dataset):
    """etiketler.csv dosyasını okuyup (görüntü, etiket) çiftleri döndürür.
    Tek fark: süre sınırı için açılan PNG'ler bellekte tutulur; sonuçlar değişmez."""
    def __init__(self, kok, ogrenciler=None, donusum=None):
        self.kok, self.donusum = Path(kok), donusum
        with open(self.kok / "etiketler.csv", encoding="utf-8") as f:
            satirlar = list(csv.DictReader(f))
        if ogrenciler is not None:
            satirlar = [s for s in satirlar if s["ogrenci"] in ogrenciler]
        self.satirlar = satirlar

    def __len__(self):
        return len(self.satirlar)

    def __getitem__(self, i):
        satir = self.satirlar[i]
        yol = self.kok / satir["dosya"]
        if yol not in _ONBELLEK:
            _ONBELLEK[yol] = Image.open(yol).convert("L")
        goruntu = _ONBELLEK[yol]
        x = self.donusum(goruntu) if self.donusum else goruntu
        return x, SINIFLAR.index(satir["sinif"])

class TensoreCevir:
    """PIL görüntüsünü [1, 64, 64] biçiminde, mürekkep 1 zemin 0 olan tensöre çevirir."""
    def __call__(self, goruntu):
        x = torch.from_numpy(np.array(goruntu, dtype=np.float32)) / 255
        return (1 - x).unsqueeze(0)

class Normallestir:
    def __init__(self, ort, ss):
        self.ort, self.ss = ort, ss
    def __call__(self, x):
        return (x - self.ort) / self.ss

class RastgeleAfin:
    """Rastgele döndürme ve kaydırma; yalnızca eğitim verisinde kullanılır."""
    def __init__(self, derece=15, kaydirma=4):
        self.derece, self.kaydirma = derece, kaydirma
    def __call__(self, goruntu):
        aci = (2 * torch.rand(1).item() - 1) * self.derece
        dx, dy = torch.randint(-self.kaydirma, self.kaydirma + 1, (2,)).tolist()
        return goruntu.rotate(aci, translate=(dx, dy), fillcolor=255)

class Birlestir:
    def __init__(self, donusumler):
        self.donusumler = donusumler
    def __call__(self, x):
        for d in self.donusumler:
            x = d(x)
        return x

class Kucult:
    """[1, 64, 64] tensörü alan ortalamasıyla [1, boyut, boyut] boyuna indirir."""
    def __init__(self, boyut=28):
        self.boyut = boyut
    def __call__(self, x):
        return F.interpolate(x.unsqueeze(0), size=self.boyut, mode="area")[0]

class CizimCNN(nn.Module):
    """Üç evrişim bloğu, küresel ortalama havuzlama ve tek doğrusal katman."""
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

def egit(model, yukleyici, donem, iyilestirici=None):
    if iyilestirici is None:
        iyilestirici = torch.optim.Adam(model.parameters(), lr=1e-3)
    kayip_fn = nn.CrossEntropyLoss()
    for _ in range(donem):
        model.train()
        for X, Y in yukleyici:
            kayip = kayip_fn(model(X), Y)
            iyilestirici.zero_grad(); kayip.backward(); iyilestirici.step()
    return iyilestirici

def tahmin_et(model, yukleyici):
    model.eval()
    with torch.no_grad():
        cift = [(model(X).argmax(1), Y) for X, Y in yukleyici]
    return torch.cat([t for t, _ in cift]), torch.cat([y for _, y in cift])

def dogruluk(model, yukleyici):
    tahmin, gercek = tahmin_et(model, yukleyici)
    return (tahmin == gercek).float().mean().item()

QD_AD = list(QD_SINIFLAR.values())
ORTAK = [QD_AD.index(s) for s in SINIFLAR]

def ortak_sinif_dogrulugu(model, veri):
    """Modelin 10 puanından yalnızca ortak dört sınıfınkine bakarak doğruluğu ölçer."""
    model.eval()
    with torch.no_grad():
        dogru = sum((model(X)[:, ORTAK].argmax(1) == Y).sum().item()
                    for X, Y in DataLoader(veri, batch_size=64))
    return dogru / len(veri)

CIZIM_VAR = (KOK / "etiketler.csv").exists()
QD_VAR = all((QD_KOK / f"{s}_3000.npy").exists() for s in QD_SINIFLAR)
HAZIR_VAR = HAZIR_YOL.exists()
for var, ad in [(CIZIM_VAR, "Bölüm 8 çizimleri (bolumler/10_transfer_ogrenme/veri/cizimler)"),
                (QD_VAR, "Quick, Draw! alt kümesi (bolumler/10_transfer_ogrenme/veri/quickdraw)"),
                (HAZIR_VAR, "hazır ağırlıklar (bolumler/09_evrisimli_aglar/veri/cizimcnn_quickdraw.pt)")]:
    if not var:
        print(f"Bulunamadı: {ad}; buna bağlı alıştırmalar atlanacak.")
HEPSI_VAR = CIZIM_VAR and QD_VAR and HAZIR_VAR

if CIZIM_VAR:
    # Bölüm 8'in öğrenciye göre bölmesi ve normalleştirmesi
    ham = CizimVeriSeti(KOK)
    ogrenciler = sorted({s["ogrenci"] for s in ham.satirlar})
    sira = torch.randperm(len(ogrenciler), generator=torch.Generator().manual_seed(1)).tolist()
    egitim_ogr = [ogrenciler[i] for i in sira[:8]]
    dogrulama_ogr = [ogrenciler[i] for i in sira[8:10]]
    yigin = torch.stack([x for x, _ in CizimVeriSeti(KOK, egitim_ogr, TensoreCevir())])
    ORT, SS = yigin.mean().item(), yigin.std().item()
if QD_VAR:
    # Quick, Draw! normalleştirmesi (Bölüm 9.9'daki bölme, tohum 9)
    X_qd = torch.from_numpy(np.concatenate([np.load(QD_KOK / f"{s}_3000.npy")
                                            for s in QD_SINIFLAR])).float().div(255).unsqueeze(1)
    Y_qd = torch.arange(len(QD_SINIFLAR)).repeat_interleave(3000)
    qsira = torch.randperm(len(Y_qd), generator=torch.Generator().manual_seed(9))
    e_i, d_i = qsira[:20000], qsira[20000:25000]
    ORT_QD, SS_QD = X_qd[e_i].mean().item(), X_qd[e_i].std().item()
if HEPSI_VAR:
    # Hazır model ve 10.3'teki dönüşümler
    durum = torch.load(HAZIR_YOL, weights_only=True)
    hazir = CizimCNN(sinif_sayisi=10)
    hazir.load_state_dict(durum)
    a_egitim_donusum = Birlestir([RastgeleAfin(15, 4), TensoreCevir(), Kucult(), Normallestir(ORT_QD, SS_QD)])
    a_deg_donusum = Birlestir([TensoreCevir(), Kucult(), Normallestir(ORT_QD, SS_QD)])
    a_dogrulama = CizimVeriSeti(KOK, dogrulama_ogr, a_deg_donusum)
    a_dogrulama_yuk = DataLoader(a_dogrulama, batch_size=64)

def aktarim_modeli(dondur):
    """10.5'teki işlev. dondur: True (bütün gövde), "ilk_blok" (Alıştırma 2) ya da False."""
    model = CizimCNN(sinif_sayisi=10)
    model.load_state_dict(durum)
    if dondur is True:
        for p in model.oznitelik.parameters():
            p.requires_grad = False
    elif dondur == "ilk_blok":
        for p in model.oznitelik[0].parameters():      # ilk Conv2d (ReLU ve havuzda parametre yok)
            p.requires_grad = False
    model.siniflandirici = nn.Linear(model.siniflandirici.in_features, len(SINIFLAR))
    return model

def kur(yontem, govde_lr=1e-4):
    """10.7'deki kur; 'ilk_blok' yöntemi ve gövde öğrenme hızı Alıştırma 2 ve 3 için eklendi."""
    if yontem == "sifirdan":
        model = CizimCNN(sinif_sayisi=len(SINIFLAR))
        return model, torch.optim.Adam(model.parameters(), lr=1e-3)
    if yontem == "ozc":
        model = aktarim_modeli(dondur=True)
        return model, torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    model = aktarim_modeli(dondur="ilk_blok" if yontem == "ilk_blok" else False)
    govde = [p for p in model.oznitelik.parameters() if p.requires_grad]
    return model, torch.optim.Adam([{"params": govde, "lr": govde_lr},
                                    {"params": model.siniflandirici.parameters(), "lr": 1e-3}])

def deney(yontem, ogrenci_sayisi, tekrar, govde_lr=1e-4):
    """Rastgele seçilen öğrencilerle eğitir; doğrulama doğruluğunu döndürür (10.7)."""
    sec = torch.randperm(8, generator=torch.Generator().manual_seed(10 + tekrar))[:ogrenci_sayisi]
    veri = CizimVeriSeti(KOK, [egitim_ogr[i] for i in sec.tolist()], a_egitim_donusum)
    yuk = DataLoader(veri, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(2))
    torch.manual_seed(tekrar)
    model, iyilestirici = kur(yontem, govde_lr)
    egit(model, yuk, donem=250 // len(yuk), iyilestirici=iyilestirici)
    return dogruluk(model, a_dogrulama_yuk)

# %% Alıştırma 1: Boyut mu, normalleştirme mi?
print("=== Alıştırma 1: Ön işlemenin iki parçası ===")
if HEPSI_VAR:
    print("Boyut | normalleştirme | ortak sınıf doğruluğu")
    for boyut in [28, 64]:
        for ad, (o, s) in [("Quick, Draw!", (ORT_QD, SS_QD)), ("Bölüm 8", (ORT, SS))]:
            adimlar = [TensoreCevir()] + ([Kucult()] if boyut == 28 else []) + [Normallestir(o, s)]
            veri = CizimVeriSeti(KOK, dogrulama_ogr, Birlestir(adimlar))
            print(f"{boyut:5d} | {ad:<14} | {ortak_sinif_dogrulugu(hazir, veri):.3f}")
    print("Bölümde: 28 + Quick, Draw! = 0.675, 64 + Bölüm 8 = 0.275.")
    sure()

# %% Alıştırma 2: Yalnızca ilk evrişim bloğunu dondurmak
# Yeni yöntem 10.7'deki deney işleviyle, aynı tohumlarla koşulur. Süre sınırı için 3 tekrar
# yapılır ve bölümdeki üç yöntem yeniden koşulmaz; onların bölümdeki (5 tekrarlı) ortalamaları
# başvuru olarak yazılır. İnce ayar, 1 ve 8 öğrencide aynı 3 tekrarla yeniden koşulur
# (Alıştırma 3 bu koşuları da kullanır).
print(f"\n=== Alıştırma 2: Dördüncü yöntem 'ilk blok donuk' ({TEKRAR} tekrar) ===")
SAYILAR = [1, 2, 4, 8]
if HEPSI_VAR:
    ilk_blok = [[deney("ilk_blok", n, r) for r in range(TEKRAR)] for n in SAYILAR]
    ince_3 = {n: [deney("ince", n, r) for r in range(TEKRAR)] for n in [1, 8]}
    print("Öğrenci sayısı:          " + "".join(f"{n:>7}" for n in SAYILAR))
    for ad, deger in [("Sıfırdan (bölüm, 5 t.)", [0.475, 0.593, 0.648, 0.598]),
                      ("Öznitelik ç. (bölüm, 5 t.)", [0.597, 0.688, 0.713, 0.723]),
                      ("İnce ayar (bölüm, 5 t.)", [0.580, 0.692, 0.680, 0.707])]:
        print(f"{ad:<26}" + "".join(f"{d:7.3f}" for d in deger))
    print(f"{'İnce ayar (' + str(TEKRAR) + ' t.)':<26}"
          + "".join(f"{sum(ince_3[n]) / TEKRAR:7.3f}" if n in ince_3 else f"{'-':>7}" for n in SAYILAR))
    print(f"{'İlk blok donuk (' + str(TEKRAR) + ' t.)':<26}"
          + "".join(f"{sum(a) / TEKRAR:7.3f}" for a in ilk_blok))
    print("Not: 3 tekrarlı ortalamalar 5 tekrarlılarla birebir karşılaştırılamaz; aynı tekrarlarla")
    print("koşulan 'İnce ayar (3 t.)' satırı, ilk blok donuk yöntemi için doğrudan karşılaştırmadır.")
    sure()

# %% Alıştırma 3: Gövdenin öğrenme hızı
print(f"\n=== Alıştırma 3: Gövde öğrenme hızı ({TEKRAR} tekrar) ===")
if HEPSI_VAR:
    print("Gövde lr | 1 öğrenci: ortalama (tek tek) | 8 öğrenci: ortalama (tek tek)")
    for lr in [1e-3, 1e-4, 1e-5]:
        satir = []
        for n in [1, 8]:
            d = ince_3[n] if lr == 1e-4 else [deney("ince", n, r, govde_lr=lr) for r in range(TEKRAR)]
            satir.append(f"{sum(d) / TEKRAR:.3f} ({' '.join(f'{x:.2f}' for x in d)})")
        print(f"{lr:8.0e} | " + " | ".join(f"{s:<29}" for s in satir))
    print("Yorum: Tek öğrenciyle büyük gövde hızı (1e-3) koşuları oynaklaştırıyor; üç koşudan ikisi")
    print("0.36 dolayında kalıyor. Sekiz öğrencide ise büyük hız zarar vermiyor.")
    sure()

# %% Alıştırma 4: Özniteliklerin iki boyutlu görünümü
print("\n=== Alıştırma 4: 64 sayılık öznitelikler, ilk iki temel bileşen ===")
def oznitelikler(model, veri):
    model.eval()
    with torch.no_grad():
        cift = [(model.havuz(model.oznitelik(X)).flatten(1), Y) for X, Y in DataLoader(veri, batch_size=64)]
    return torch.cat([o for o, _ in cift]), torch.cat([y for _, y in cift])

def en_yakin_merkez(Oe, Ye, Od, Yd):
    """Eğitim özniteliklerinin sınıf ortalamalarına en yakın merkez ile doğruluk."""
    merkez = torch.stack([Oe[Ye == k].mean(0) for k in range(len(SINIFLAR))])
    return (torch.cdist(Od, merkez).argmin(1) == Yd).float().mean().item()

if HEPSI_VAR:
    torch.manual_seed(3)
    rastgele = CizimCNN(sinif_sayisi=10)                  # eğitilmemiş, rastgele başlatılmış
    a_egitim_sabit = CizimVeriSeti(KOK, egitim_ogr, a_deg_donusum)   # artırmasız eğitim çizimleri
    fig, eksen = plt.subplots(1, 2, figsize=(9, 4))
    for e, (ad, model) in zip(eksen, [("Hazır model (Quick, Draw!)", hazir), ("Rastgele CizimCNN", rastgele)]):
        Od, Yd = oznitelikler(model, a_dogrulama)
        Oe, Ye = oznitelikler(model, a_egitim_sabit)
        ort = Od.mean(0)
        _, _, V = torch.linalg.svd(Od - ort, full_matrices=False)
        iki = (Od - ort) @ V[:2].T
        for k, s in enumerate(SINIFLAR):
            e.scatter(iki[Yd == k, 0], iki[Yd == k, 1], s=14, label=s)
        e.set_title(ad, fontsize=10); e.set_xlabel("1. temel bileşen"); e.set_ylabel("2. temel bileşen")
        print(f"{ad:<27}: en yakın merkez doğruluğu (merkezler 8 eğitim öğrencisinden) "
              f"{en_yakin_merkez(Oe, Ye, Od, Yd):.3f}")
    eksen[0].legend(fontsize=8)
    fig.suptitle("Alıştırma 10.4: Doğrulama öğrencilerinin öznitelikleri")
    fig.tight_layout()
    fig.savefig(CIKTI / "bolum10_alistirma4_oznitelikler.png", dpi=150)
    plt.close(fig)
    print("Şekil: cozumler/ciktilar/bolum10_alistirma4_oznitelikler.png")
    sure()

# %% Alıştırma 5: Ters yönde aktarım
# Bölüm 9.8'deki gibi CizimCNN Bölüm 8 verisiyle (64x64, artırmalı, 25 dönem) sıfırdan eğitilir.
# Sonra Quick, Draw!'ın 10 sınıfına aktarılır. Ön işleme hazır modelinkine uyar: Quick, Draw!
# çizimleri 64x64'e büyütülür ve Bölüm 8'in istatistikleriyle normalleştirilir. Süre sınırı
# için Quick, Draw! eğitiminde sınıf başına 100 çizim (1.000 çizim) ve 150 adım kullanılır;
# ölçüm 1.000 doğrulama çiziminde yapılır.
print("\n=== Alıştırma 5: Sanal öğrencilerden Quick, Draw!'a aktarım ===")
if CIZIM_VAR and QD_VAR:
    egitim_veri = CizimVeriSeti(KOK, egitim_ogr, Birlestir([RastgeleAfin(15, 4), TensoreCevir(),
                                                            Normallestir(ORT, SS)]))
    # Bölüm 9.8'de CizimCNN, tam bağlantılı ağın 25 dönem kullandığı yükleyiciyle eğitildi; yani
    # karıştırma üreteci 25 dönem ilerlemişti. Aynı sırayı elde etmek için üreteç, aynı boyda
    # (320) hafif bir veri setiyle 25 dönem ilerletilir; görüntü yüklenmez, model eğitilmez.
    uretec = torch.Generator().manual_seed(2)
    hafif = DataLoader(TensorDataset(torch.zeros(320)), batch_size=32, shuffle=True, generator=uretec)
    for _ in range(25):
        for _ in hafif:
            pass
    yuk8 = DataLoader(egitim_veri, batch_size=32, shuffle=True, generator=uretec)
    torch.manual_seed(3)
    b8_model = CizimCNN(sinif_sayisi=4)
    egit(b8_model, yuk8, donem=25)
    b8_durum = {k: v.clone() for k, v in b8_model.state_dict().items()}
    dogr8 = CizimVeriSeti(KOK, dogrulama_ogr, Birlestir([TensoreCevir(), Normallestir(ORT, SS)]))
    print(f"Bölüm 8 verisiyle eğitilen kaynak model, doğrulama doğruluğu: "
          f"{dogruluk(b8_model, DataLoader(dogr8, batch_size=64)):.3f} (bölüm 9.8: 0.738)")

    def qd64(idx):
        return (F.interpolate(X_qd[idx], size=64, mode="bilinear", align_corners=False) - ORT) / SS
    ilk100 = torch.cat([e_i[Y_qd[e_i] == k][:100] for k in range(10)])
    qd_e = DataLoader(TensorDataset(qd64(ilk100), Y_qd[ilk100]), batch_size=32, shuffle=True,
                      generator=torch.Generator().manual_seed(2))
    qd_d = DataLoader(TensorDataset(qd64(d_i[:1000]), Y_qd[d_i[:1000]]), batch_size=256)
    adim = 150
    for ad in ["sifirdan", "ozc", "ince"]:
        torch.manual_seed(3)
        model = CizimCNN(sinif_sayisi=10)
        if ad == "sifirdan":
            iyilestirici = torch.optim.Adam(model.parameters(), lr=1e-3)
        else:
            model.oznitelik.load_state_dict({k.split(".", 1)[1]: v for k, v in b8_durum.items()
                                             if k.startswith("oznitelik.")})
            if ad == "ozc":
                for p in model.oznitelik.parameters():
                    p.requires_grad = False
                iyilestirici = torch.optim.Adam(model.siniflandirici.parameters(), lr=1e-3)
            else:
                iyilestirici = torch.optim.Adam([{"params": model.oznitelik.parameters(), "lr": 1e-4},
                                                 {"params": model.siniflandirici.parameters(), "lr": 1e-3}])
        egit(model, qd_e, donem=adim // len(qd_e), iyilestirici=iyilestirici)
        ad_tr = {"sifirdan": "Sıfırdan", "ozc": "Öznitelik çıkarıcı", "ince": "İnce ayar"}[ad]
        print(f"{ad_tr:<19}: Quick, Draw! doğrulama doğruluğu {dogruluk(model, qd_d):.3f}")
    print("Karşılaştırma: Quick, Draw! ile 20.000 çizimde eğitilen model 0.842 (bölüm 9.9).")
    print("Yorum: Dört basit şekilden öğrenilen gövde, on sınıflı gerçek çizimlere iyi taşınmıyor;")
    print("bu kısa eğitimde aktarım sıfırdan eğitimi geçemedi. Kaynak veri hem dar hem küçük.")
    sure()

# %% Alıştırma 6: ImageNet'te eğitilmiş ResNet-18
print("\n=== Alıştırma 6 ===")
print("Atlandı: veri indirme gerekiyor (torchvision ve ImageNet ağırlıkları).")
print(f"\nToplam süre: {time.time() - BASLANGIC:.0f} sn")
