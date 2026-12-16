# Bölüm 9 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çalıştırma: cd pytorch_education && python3 cozumler/bolum09_cozumler.py
# Not: Bölüm betiği içe aktarılınca her şeyi çalıştırdığı için gereken işlevler ve sınıflar
#      buraya kopyalandı. Veri bolumler/09_evrisimli_aglar/veri altından okunur (Bölüm 8
#      çizimleri, Quick, Draw! alt kümesi ve kaydedilmiş cizimcnn_quickdraw.pt). Quick, Draw!
#      verisi Google'ındır (CC BY 4.0). Veri yoksa ilgili alıştırma atlanır; hiçbir şey indirilmez.
# Not: Süre sınırı için Alıştırma 3, 4 ve 5'teki Quick, Draw! eğitimleri 8 yerine 4 dönem
#      sürer. Karşılaştırmalar hep aynı 4 dönemlik temel modelle yapılır (bölüm 9.9'da
#      4. dönemin doğrulama doğruluğu 0,784 idi).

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
VERI = Path(__file__).resolve().parents[1] / "bolumler" / "09_evrisimli_aglar" / "veri"
KOK = VERI / "cizimler"
QD_KOK = VERI / "quickdraw"
HAZIR_YOL = VERI / "cizimcnn_quickdraw.pt"
CIKTI = Path(__file__).resolve().parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
BASLANGIC = time.time()
QD_DONEM = 4                                   # bölümde 8; süre sınırı için 4

def sure():
    print(f"[geçen süre: {time.time() - BASLANGIC:.0f} sn]")

# %% Bölüm 8 ve 9'dan kopyalanan işlevler ve sınıflar
SINIFLAR = ["daire", "ucgen", "kare", "yildiz"]
QD_SINIFLAR = {"circle": "daire", "triangle": "ucgen", "square": "kare", "hexagon": "altigen",
               "octagon": "sekizgen", "star": "yildiz", "line": "cizgi", "zigzag": "zikzak",
               "moon": "hilal", "lightning": "simsek"}

class CizimVeriSeti(Dataset):
    """etiketler.csv dosyasını okuyup (görüntü, etiket) çiftleri döndürür."""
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
        goruntu = Image.open(self.kok / satir["dosya"]).convert("L")
        x = self.donusum(goruntu) if self.donusum else goruntu
        return x, SINIFLAR.index(satir["sinif"])

class TensoreCevir:
    """PIL görüntüsünü [1, 64, 64] biçiminde, mürekkep 1 zemin 0 olan tensöre çevirir."""
    def __call__(self, goruntu):
        x = torch.from_numpy(np.array(goruntu, dtype=np.float32)) / 255
        return (1 - x).unsqueeze(0)

class RastgeleAfin:
    """Bölüm 8'deki dönüşüm. Tek ek: zemin rengi parametre (Quick, Draw!'da zemin 0)."""
    def __init__(self, derece=15, kaydirma=4, zemin=255):
        self.derece, self.kaydirma, self.zemin = derece, kaydirma, zemin
    def __call__(self, goruntu):
        aci = (2 * torch.rand(1).item() - 1) * self.derece
        dx, dy = torch.randint(-self.kaydirma, self.kaydirma + 1, (2,)).tolist()
        return goruntu.rotate(aci, translate=(dx, dy), fillcolor=self.zemin)

class CizimCNN(nn.Module):
    """Üç evrişim bloğu, küresel ortalama havuzlama ve tek doğrusal katman.
    havuz_turu: "max" (bölümdeki), "ort" (nn.AvgPool2d) ya da "adim" (havuz yok, stride=2)."""
    def __init__(self, sinif_sayisi, kanallar=(16, 32, 64), havuz_turu="max"):
        super().__init__()
        bloklar, giris = [], 1
        for k in kanallar:
            if havuz_turu == "adim":
                bloklar += [nn.Conv2d(giris, k, kernel_size=3, padding=1, stride=2), nn.ReLU()]
            else:
                havuz = nn.MaxPool2d(2) if havuz_turu == "max" else nn.AvgPool2d(2)
                bloklar += [nn.Conv2d(giris, k, kernel_size=3, padding=1), nn.ReLU(), havuz]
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

def karisiklik(model, yukleyici, n):
    tahmin, gercek = tahmin_et(model, yukleyici)
    m = torch.zeros(n, n, dtype=torch.long)
    for g_, t_ in zip(gercek, tahmin):
        m[g_, t_] += 1
    return m

def evrisim2d(goruntu, cekirdek, adim=1):
    """Dolgusuz iki boyutlu evrişim (çapraz ilinti); Alıştırma 1 ile adım parametresi eklendi."""
    k = cekirdek.shape[0]
    y = (goruntu.shape[0] - k) // adim + 1
    x = (goruntu.shape[1] - k) // adim + 1
    cikti = torch.zeros(y, x)
    for i in range(y):
        for j in range(x):
            r, c = i * adim, j * adim
            cikti[i, j] = (goruntu[r:r + k, c:c + k] * cekirdek).sum()
    return cikti

CIZIM_VAR = (KOK / "etiketler.csv").exists()
QD_VAR = all((QD_KOK / f"{s}_3000.npy").exists() for s in QD_SINIFLAR)
if not CIZIM_VAR:
    print("Bölüm 8 çizimleri bulunamadı (bolumler/09_evrisimli_aglar/veri/cizimler); 2. ve 6. alıştırma atlanacak.")
if not QD_VAR:
    print("Quick, Draw! alt kümesi bulunamadı (bolumler/09_evrisimli_aglar/veri/quickdraw); 3-6. alıştırmalar atlanacak.")

if QD_VAR:
    diziler = [np.load(QD_KOK / f"{s}_3000.npy") for s in QD_SINIFLAR]
    QD_HAM = torch.from_numpy(np.concatenate(diziler))                 # uint8, [30000, 28, 28]
    X_qd = QD_HAM.float().div(255).unsqueeze(1)
    Y_qd = torch.arange(len(QD_SINIFLAR)).repeat_interleave(3000)
    sira = torch.randperm(len(Y_qd), generator=torch.Generator().manual_seed(9))
    e_i, d_i, t_i = sira[:20000], sira[20000:25000], sira[25000:]
    ORT_QD, SS_QD = X_qd[e_i].mean().item(), X_qd[e_i].std().item()
    normal = lambda X: (X - ORT_QD) / SS_QD
    QD_AD = list(QD_SINIFLAR.values())

    def qd_yukleyiciler(Y=Y_qd):
        e = DataLoader(TensorDataset(normal(X_qd[e_i]), Y[e_i]), batch_size=64, shuffle=True,
                       generator=torch.Generator().manual_seed(2))
        d = DataLoader(TensorDataset(normal(X_qd[d_i]), Y[d_i]), batch_size=256)
        return e, d

    def qd_egit(havuz_turu="max", yukleyici=None, sinif_sayisi=10):
        """9.9'daki eğitim: tohum 4, Adam, QD_DONEM dönem."""
        torch.manual_seed(4)
        model = CizimCNN(sinif_sayisi=sinif_sayisi, havuz_turu=havuz_turu)
        egit(model, yukleyici, donem=QD_DONEM)
        return model

    qd_e, qd_d = qd_yukleyiciler()

# %% Alıştırma 1: evrisim2d'ye adım parametresi
print("=== Alıştırma 1: Adımlı evrişim ===")
kucuk = torch.zeros(6, 6)
kucuk[:, 2] = 1
dikey_kenar = torch.tensor([[1., 0., -1.], [1., 0., -1.], [1., 0., -1.]])
elle = evrisim2d(kucuk, dikey_kenar, adim=2)
hazir = F.conv2d(kucuk.view(1, 1, 6, 6), dikey_kenar.view(1, 1, 3, 3), stride=2)[0, 0]
print(elle)
print("6x6, adım 2: F.conv2d ile aynı mı?", torch.equal(elle, hazir))
g = torch.Generator().manual_seed(1)
rastgele, cek = torch.randn(64, 64, generator=g), torch.randn(5, 5, generator=g)
for adim in [1, 2, 3]:
    a = evrisim2d(rastgele, cek, adim)
    b = F.conv2d(rastgele.view(1, 1, 64, 64), cek.view(1, 1, 5, 5), stride=adim)[0, 0]
    print(f"64x64, 5x5 çekirdek, adım {adim}: biçim {tuple(a.shape)}, "
          f"F.conv2d ile aynı mı? {torch.allclose(a, b, atol=1e-4)}")
sure()

# %% Alıştırma 2: Çapraz kenar çekirdeği
print("\n=== Alıştırma 2: Sol üstten sağ alta inen çapraz kenar çekirdeği ===")
if CIZIM_VAR:
    capraz = torch.tensor([[0., -1., -1.], [1., 0., -1.], [1., 1., 0.]])   # köşegenin altı +, üstü −
    print("Çekirdek:\n", capraz)
    veri = CizimVeriSeti(KOK, donusum=TensoreCevir())
    fig, eksen = plt.subplots(2, 2, figsize=(6, 6))
    for satir, i in enumerate([155, 170]):                 # ogr04'ün yıldızı, ogr05'in üçgeni
        x, etiket = veri[i]
        harita = F.conv2d(x.unsqueeze(0), capraz.view(1, 1, 3, 3), padding=1)[0, 0]
        eksen[satir, 0].imshow(x[0], cmap="gray_r"); eksen[satir, 0].set_title(SINIFLAR[etiket])
        s = harita.abs().max().item()
        eksen[satir, 1].imshow(harita, cmap="bwr", vmin=-s, vmax=s)
        eksen[satir, 1].set_title("çapraz kenar haritası")
        print(f"{SINIFLAR[etiket]:>6} (örnek {i}): en güçlü tepki {s:.1f}")
    for e in eksen.flat:
        e.set_xticks([]); e.set_yticks([])
    fig.tight_layout()
    fig.savefig(CIKTI / "bolum09_alistirma2_capraz_kenar.png", dpi=150)
    plt.close(fig)
    print("Şekil: cozumler/ciktilar/bolum09_alistirma2_capraz_kenar.png. Çekirdek, sol üstten sağ")
    print("alta inen kenarlarda güçlü tepki verir; bu yöne dik inen kenarlarda tepki zayıftır.")
    sure()

# %% Alıştırma 3: MaxPool, AvgPool ve stride=2
print(f"\n=== Alıştırma 3: Havuzlama türleri ({QD_DONEM} dönem) ===")
if QD_VAR:
    modeller3 = {}
    print("Sürüm                     | parametre | doğrulama doğruluğu")
    for ad, tur in [("MaxPool2d (bölümdeki)", "max"), ("AvgPool2d", "ort"),
                    ("havuz yok, stride=2", "adim")]:
        m = modeller3[tur] = qd_egit(tur, qd_e)
        print(f"{ad:<25} | {sum(p.numel() for p in m.parameters()):9d} | {dogruluk(m, qd_d):.3f}")
        sure()

# %% Alıştırma 4: Quick, Draw! eğitimine veri artırma
# RastgeleAfin Bölüm 8'deki gibi ±15 derece döndürür. Kaydırma 64x64'te 4 piksel idi;
# 28x28 görüntüde aynı orana karşılık gelmesi için 2 piksel kullanıldı. Zemin burada 0.
print(f"\n=== Alıştırma 4: Artırmalı Quick, Draw! eğitimi ({QD_DONEM} dönem) ===")
class ArtirmaliQD(Dataset):
    """uint8 Quick, Draw! dizilerine eğitim sırasında RastgeleAfin uygular."""
    def __init__(self, ham, etiket, donusum):
        self.ham, self.etiket, self.donusum = ham, etiket, donusum
    def __len__(self):
        return len(self.etiket)
    def __getitem__(self, i):
        goruntu = self.donusum(Image.fromarray(self.ham[i].numpy()))
        x = torch.from_numpy(np.array(goruntu, dtype=np.float32)).div(255).unsqueeze(0)
        return normal(x), self.etiket[i]

if QD_VAR:
    torch.manual_seed(0)
    artirmali_e = DataLoader(ArtirmaliQD(QD_HAM[e_i], Y_qd[e_i], RastgeleAfin(15, 2, zemin=0)),
                             batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(2))
    artirmali = qd_egit("max", artirmali_e)
    temel = modeller3["max"]
    print(f"Doğrulama doğruluğu: artırmasız {dogruluk(temel, qd_d):.3f} | artırmalı {dogruluk(artirmali, qd_d):.3f}")
    m_t, m_a = karisiklik(temel, qd_d, 10), karisiklik(artirmali, qd_d, 10)
    fark = m_a - m_t
    print("Sınıf doğruluğu (artırmasız -> artırmalı):")
    for k, ad in enumerate(QD_AD):
        print(f"  {ad:>9}: {m_t[k, k] / m_t[k].sum():.2f} -> {m_a[k, k] / m_a[k].sum():.2f}")
    disi = fark.clone(); disi.fill_diagonal_(0)
    print("Köşegen dışında en çok değişen hücreler (gerçek -> tahmin: artırmasız, artırmalı):")
    for idx in disi.abs().flatten().argsort(descending=True)[:4].tolist():
        g_, t_ = divmod(idx, 10)
        print(f"  {QD_AD[g_]} -> {QD_AD[t_]}: {m_t[g_, t_].item()}, {m_a[g_, t_].item()}")
    print("Not: Artırılmış veri daha zor olduğu için 4 dönemlik kısa eğitimde yararı görünmeyebilir;")
    print("döndürme özellikle daireyi çokgenlerden ayıran ipuçlarını bulanıklaştırıyor.")
    sure()

# %% Alıştırma 5: Altıgen ve sekizgeni birleştirmek
print(f"\n=== Alıştırma 5: Dokuz sınıf, 'cokgen' = altıgen + sekizgen ({QD_DONEM} dönem) ===")
if QD_VAR:
    Y9 = Y_qd.clone()
    Y9[Y_qd == 4] = 3                       # sekizgen -> altıgenin numarası
    Y9[Y_qd > 4] -= 1                       # sonraki sınıfları bir öne kaydır
    e9, d9 = qd_yukleyiciler(Y9)
    model9 = qd_egit("max", e9, sinif_sayisi=9)
    tahmin10, gercek10 = tahmin_et(modeller3["max"], qd_d)
    birlestir = lambda t: torch.where(t == 4, 3, torch.where(t > 4, t - 1, t))
    print(f"10 sınıflı model, doğrulama doğruluğu       : {(tahmin10 == gercek10).float().mean():.3f}")
    print(f"10 sınıflı model, iki sınıf sonradan birleşik: "
          f"{(birlestir(tahmin10) == birlestir(gercek10)).float().mean():.3f}")
    print(f"9 sınıfla yeniden eğitilen model              : {dogruluk(model9, d9):.3f}")
    print("Yorum: Kazancın neredeyse tamamı altıgen-sekizgen karışmasının ortadan kalkmasından")
    print("geliyor; yeniden eğitmek, iki sınıfı sonradan birleştirmekten pek fazla kazandırmıyor.")
    sure()

# %% Alıştırma 6: Quick, Draw! modelini Bölüm 8 çizimlerinde denemek
# Kaydedilmiş model bölümdeki 8 dönemlik modeldir. Çizimler alan ortalamasıyla 28x28'e
# küçültülür ve Quick, Draw! eğitim kümesinin istatistikleriyle normalleştirilir.
print("\n=== Alıştırma 6: Quick, Draw! modeli sanal öğrencilerde ===")
if QD_VAR and CIZIM_VAR and HAZIR_YOL.exists():
    hazir = CizimCNN(sinif_sayisi=10)
    hazir.load_state_dict(torch.load(HAZIR_YOL, weights_only=True))
    hazir.eval()
    print(f"Kayıtlı model, Quick, Draw! doğrulama doğruluğu: {dogruluk(hazir, qd_d):.3f}")
    ortak = [QD_AD.index(s) for s in SINIFLAR]
    veri = CizimVeriSeti(KOK, donusum=TensoreCevir())
    X8 = torch.stack([x for x, _ in veri])
    Y8 = torch.tensor([SINIFLAR.index(s["sinif"]) for s in veri.satirlar])
    X8_28 = normal(F.interpolate(X8, size=28, mode="area"))
    with torch.no_grad():
        puan = hazir(X8_28)
    tahmin4 = puan[:, ortak].argmax(1)
    print(f"480 çizim, yalnızca ortak dört sınıfın puanı: doğruluk {(tahmin4 == Y8).float().mean():.3f}")
    m6 = torch.zeros(4, 4, dtype=torch.long)
    for g_, t_ in zip(Y8, tahmin4):
        m6[g_, t_] += 1
    print("Karışıklık matrisi (satır gerçek, sütun tahmin; daire, ucgen, kare, yildiz):\n", m6)
    disari = (~torch.isin(puan.argmax(1), torch.tensor(ortak))).float().mean().item()
    print(f"10 sınıfın hepsine bakılsa çizimlerin %{100 * disari:.1f}'i ortak dört sınıfın dışına atanıyor.")
    print("Yorum: Model hiç sanal öğrenci görmeden şansın (0.25) belirgin üstünde, ama kendi")
    print("verisindeki başarısının altında. Çizgi kalınlığı, şeklin boyu ve konumu, titreme gibi")
    print("farklar girdi dağılımını değiştirir; buna dağılım kayması denir.")
    sure()
else:
    print("Gerekli veri ya da kaydedilmiş model yok; alıştırma atlandı.")

print(f"\nToplam süre: {time.time() - BASLANGIC:.0f} sn")
