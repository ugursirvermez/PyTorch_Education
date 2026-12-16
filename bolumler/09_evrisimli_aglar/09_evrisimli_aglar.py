# Bölüm 9 — Evrişimli sinir ağları: el çizimi şekil ve sembolleri tanımak
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 14 Aralık 2026'da üretildi.
# Not: 9.1 hücresi Bölüm 8'in veri hattını aynen yeniden kurar ve kitapta gösterilmez.
#      Diğer hücreler kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.
# Not: Quick, Draw! verisi Google'ındır (CC BY 4.0) ve depoya konmaz; 9.9 hücresi indirir.

# %% 9.1 Bölüm 8'in veri hattı (kitapta gösterilmez)
import csv, io, math, urllib.parse, urllib.request
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

SINIFLAR = ["daire", "ucgen", "kare", "yildiz"]
BOYUT = 64

def ogrenci_stili(g):
    """Her sanal öğrencinin kendine özgü çizim alışkanlıkları."""
    u = lambda a, b: a + (b - a) * torch.rand(1, generator=g).item()
    return {"kalinlik": int(torch.randint(2, 5, (1,), generator=g)),
            "titreme": u(0.3, 1.5), "boyut": u(14, 24),
            "kayma_x": u(-7, 7), "kayma_y": u(-7, 7), "egim": u(-25, 25),
            "acik_birakma": u(0.0, 0.25)}

def sekil_ciz(sinif, stil, g):
    """Bir şekli titrek elle çizilmiş gibi 64x64 gri bir görüntüye çizer."""
    n = lambda s: s * torch.randn(1, generator=g).item()
    cx, cy = BOYUT / 2 + stil["kayma_x"] + n(3), BOYUT / 2 + stil["kayma_y"] + n(3)
    r = stil["boyut"] * (1 + n(0.08))
    a0 = math.radians(stil["egim"] + n(8))
    if sinif == "daire":
        koseler = [(r, 2 * math.pi * k / 40) for k in range(40)]
    else:
        k_say = {"ucgen": 3, "kare": 4, "yildiz": 10}[sinif]
        koseler = [((r if k % 2 == 0 or sinif != "yildiz" else 0.45 * r),
                    -math.pi / 2 + 2 * math.pi * k / k_say) for k in range(k_say)]
    xy = [(cx + rr * math.cos(t + a0), cy + rr * math.sin(t + a0)) for rr, t in koseler]
    noktalar = []                                   # kenarları sık noktalara böl
    for (x1, y1), (x2, y2) in zip(xy, xy[1:] + xy[:1]):
        adim = 1 if sinif == "daire" else 8
        noktalar += [(x1 + (x2 - x1) * s / adim, y1 + (y2 - y1) * s / adim) for s in range(adim)]
    noktalar = [(x + n(stil["titreme"]), y + n(stil["titreme"])) for x, y in noktalar]
    kes = int(len(noktalar) * stil["acik_birakma"] * torch.rand(1, generator=g).item())
    noktalar = noktalar + noktalar[:1] if kes == 0 else noktalar[:len(noktalar) - kes]
    goruntu = Image.new("L", (BOYUT, BOYUT), color=255)
    ImageDraw.Draw(goruntu).line(noktalar, fill=0, width=stil["kalinlik"], joint="curve")
    return goruntu

def veri_setini_yaz(kok, ogrenci_sayisi=12, cizim_basina=10, tohum=8):
    """Her öğrenci için sınıf başına cizim_basina çizim üretir, PNG ve etiketler.csv yazar."""
    g = torch.Generator().manual_seed(tohum)
    kok = Path(kok)
    satirlar = []
    for o in range(1, ogrenci_sayisi + 1):
        ogrenci, stil = f"ogr{o:02d}", ogrenci_stili(g)
        for sinif in SINIFLAR:
            (kok / sinif).mkdir(parents=True, exist_ok=True)
            for i in range(cizim_basina):
                dosya = f"{sinif}/{ogrenci}_{i:02d}.png"
                sekil_ciz(sinif, stil, g).save(kok / dosya)
                satirlar.append({"dosya": dosya, "sinif": sinif, "ogrenci": ogrenci})
    with open(kok / "etiketler.csv", "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=["dosya", "sinif", "ogrenci"])
        yazici.writeheader()
        yazici.writerows(satirlar)
    return len(satirlar)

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

KOK = Path("veri/cizimler")
if not (KOK / "etiketler.csv").exists():
    veri_setini_yaz(KOK)
ham = CizimVeriSeti(KOK)
ogrenciler = sorted({s["ogrenci"] for s in ham.satirlar})
sira = torch.randperm(len(ogrenciler), generator=torch.Generator().manual_seed(1)).tolist()
egitim_ogr = [ogrenciler[i] for i in sira[:8]]
dogrulama_ogr = [ogrenciler[i] for i in sira[8:10]]
test_ogr = [ogrenciler[i] for i in sira[10:]]
yigin = torch.stack([x for x, _ in CizimVeriSeti(KOK, egitim_ogr, TensoreCevir())])
ORT, SS = yigin.mean().item(), yigin.std().item()
egitim_donusum = Birlestir([RastgeleAfin(15, 4), TensoreCevir(), Normallestir(ORT, SS)])
deg_donusum = Birlestir([TensoreCevir(), Normallestir(ORT, SS)])
egitim_veri = CizimVeriSeti(KOK, egitim_ogr, egitim_donusum)
dogrulama_veri = CizimVeriSeti(KOK, dogrulama_ogr, deg_donusum)
test_veri = CizimVeriSeti(KOK, test_ogr, deg_donusum)
print("Bölüm 8 verisi hazır:", len(egitim_veri), len(dogrulama_veri), len(test_veri),
      "| test öğrencileri:", sorted(test_ogr))

# %% 9.2 Tam bağlantılı ağın iki sorunu
mlp = nn.Sequential(nn.Flatten(), nn.Linear(64 * 64, 128), nn.ReLU(), nn.Linear(128, 4))
print("Bölüm 8'deki ağın parametre sayısı:", sum(p.numel() for p in mlp.parameters()))

x = CizimVeriSeti(KOK, donusum=TensoreCevir())[155][0]      # bir yıldız, [1, 64, 64]
kaymis = torch.roll(x, shifts=(0, 6), dims=(1, 2))            # 6 piksel sağa kaydır
benzerlik = F.cosine_similarity(x.flatten(), kaymis.flatten(), dim=0)
print(f"Aynı yıldız, 6 piksel kaymış: piksel vektörlerinin kosinüs benzerliği {benzerlik:.3f}")

# %% 9.3 Evrişimi elle hesaplamak
def evrisim2d(goruntu, cekirdek):
    """Dolgusuz, adımı 1 olan iki boyutlu evrişim (çapraz ilinti)."""
    k = cekirdek.shape[0]
    y, x = goruntu.shape[0] - k + 1, goruntu.shape[1] - k + 1
    cikti = torch.zeros(y, x)
    for i in range(y):
        for j in range(x):
            cikti[i, j] = (goruntu[i:i + k, j:j + k] * cekirdek).sum()
    return cikti

kucuk = torch.zeros(6, 6)
kucuk[:, 2] = 1                                  # dikey bir çizgi
dikey_kenar = torch.tensor([[1., 0., -1.], [1., 0., -1.], [1., 0., -1.]])
elle = evrisim2d(kucuk, dikey_kenar)
print(elle)
hazir = F.conv2d(kucuk.view(1, 1, 6, 6), dikey_kenar.view(1, 1, 3, 3))
print("F.conv2d ile aynı mı?", torch.equal(elle, hazir[0, 0]))

# %% 9.3 Çıktının boyu
def cikti_boyu(n, k, dolgu=0, adim=1):
    return (n + 2 * dolgu - k) // adim + 1

for k, dolgu, adim in [(3, 0, 1), (3, 1, 1), (5, 2, 1), (3, 1, 2)]:
    katman = nn.Conv2d(1, 1, kernel_size=k, padding=dolgu, stride=adim)
    gercek = katman(torch.zeros(1, 1, 64, 64)).shape[-1]
    print(f"k={k} dolgu={dolgu} adım={adim}: formül {cikti_boyu(64, k, dolgu, adim)}, PyTorch {gercek}")

# %% 9.4 Elle tasarlanmış çekirdekler
kare = CizimVeriSeti(KOK, donusum=TensoreCevir())[180][0]    # ogr05'in bir karesi
yatay_kenar = dikey_kenar.T
haritalar = F.conv2d(kare.unsqueeze(0), torch.stack([dikey_kenar, yatay_kenar]).unsqueeze(1),
                     padding=1)
print("Girdi:", tuple(kare.unsqueeze(0).shape), "→ öznitelik haritaları:", tuple(haritalar.shape))
print("Dikey çekirdek en güçlü tepki:", round(haritalar[0, 0].abs().max().item(), 2),
      "| yatay çekirdek:", round(haritalar[0, 1].abs().max().item(), 2))

fig, eksen = plt.subplots(1, 3, figsize=(7.5, 2.7))
for e, resim, baslik in zip(eksen, [kare[0], haritalar[0, 0], haritalar[0, 1]],
                            ["girdi (kare)", "dikey kenar çekirdeği", "yatay kenar çekirdeği"]):
    e.imshow(resim, cmap="gray_r" if baslik.startswith("girdi") else "RdBu_r")
    e.set_title(baslik, fontsize=9); e.set_xticks([]); e.set_yticks([])
fig.tight_layout()
fig.savefig("sekil_9_1_cekirdekler.png", dpi=150)
plt.close(fig)

# %% 9.5 nn.Conv2d katmanı
conv1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1)
print("Ağırlık:", tuple(conv1.weight.shape), " sapma:", tuple(conv1.bias.shape),
      " parametre:", sum(p.numel() for p in conv1.parameters()))
print("Çıktı:", tuple(conv1(torch.zeros(32, 1, 64, 64)).shape))
conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
print("İkinci katman ağırlığı:", tuple(conv2.weight.shape),
      " parametre:", sum(p.numel() for p in conv2.parameters()))

# %% 9.6 Havuzlama
harita = torch.tensor([[1., 3., 0., 2.],
                       [4., 2., 1., 0.],
                       [0., 1., 5., 6.],
                       [2., 0., 7., 1.]])
print(nn.MaxPool2d(2)(harita.view(1, 1, 4, 4))[0, 0])
kaymis_harita = torch.roll(harita, shifts=1, dims=1)
print(nn.MaxPool2d(2)(kaymis_harita.view(1, 1, 4, 4))[0, 0])

# %% 9.7 CizimCNN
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

model = CizimCNN(sinif_sayisi=4)
print("CizimCNN parametre sayısı:", sum(p.numel() for p in model.parameters()))
x = torch.zeros(1, 1, 64, 64)
for katman in list(model.oznitelik) + [model.havuz]:
    x = katman(x)
    if not isinstance(katman, nn.ReLU):
        print(f"{type(katman).__name__:>17} → {tuple(x.shape)}")

# %% 9.8 Eğitim ve ölçme işlevleri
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

# %% 9.8 Bölüm 8'in verisinde CNN
egitim_yukleyici = DataLoader(egitim_veri, batch_size=32, shuffle=True,
                              generator=torch.Generator().manual_seed(2))
dogrulama_yukleyici = DataLoader(dogrulama_veri, batch_size=64)
modeller = {}
for ad, kur in [("Tam bağlantılı ağ", lambda: nn.Sequential(nn.Flatten(), nn.Linear(64 * 64, 128),
                                                           nn.ReLU(), nn.Linear(128, 4))),
                ("CizimCNN", lambda: CizimCNN(sinif_sayisi=4))]:
    torch.manual_seed(3)
    m = modeller[ad] = kur()
    egit(m, egitim_yukleyici, donem=25)
    print(f"{ad:>17}: doğrulama doğruluğu {dogruluk(m, dogrulama_yukleyici):.3f}")

# %% 9.8 Saklanan test kümesi
test_yukleyici = DataLoader(test_veri, batch_size=64)
print("Test öğrencileri:", sorted(test_ogr))
cnn = modeller["CizimCNN"]
print(f"CizimCNN test doğruluğu: {dogruluk(cnn, test_yukleyici):.3f}")

# %% 9.9 Quick, Draw! verisinden bir alt küme
QD_ADRES = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
QD_KOK = Path("veri/quickdraw")
QD_SINIFLAR = {"circle": "daire", "triangle": "ucgen", "square": "kare", "hexagon": "altigen",
               "octagon": "sekizgen", "star": "yildiz", "line": "cizgi", "zigzag": "zikzak",
               "moon": "hilal", "lightning": "simsek"}

def quickdraw_indir(sinif, adet=3000):
    """Sınıf dosyasının yalnızca ilk `adet` çizimini indirir ve veri/quickdraw altına kaydeder."""
    hedef = QD_KOK / f"{sinif}_{adet}.npy"
    if not hedef.exists():
        QD_KOK.mkdir(parents=True, exist_ok=True)
        bayt_sayisi = 1024 + 28 * 28 * adet               # başlık için 1 KB pay
        istek = urllib.request.Request(QD_ADRES + urllib.parse.quote(sinif) + ".npy",
                                       headers={"Range": f"bytes=0-{bayt_sayisi - 1}"})
        akim = io.BytesIO(urllib.request.urlopen(istek, timeout=60).read())
        np.lib.format.read_magic(akim)
        np.lib.format.read_array_header_1_0(akim)
        dizi = np.frombuffer(akim.read(28 * 28 * adet), dtype=np.uint8)
        np.save(hedef, dizi.reshape(adet, 28, 28))
    return np.load(hedef)

diziler = [quickdraw_indir(s) for s in QD_SINIFLAR]
X_qd = torch.from_numpy(np.concatenate(diziler)).float().div(255).unsqueeze(1)
Y_qd = torch.arange(len(QD_SINIFLAR)).repeat_interleave(3000)
print("X:", tuple(X_qd.shape), X_qd.dtype, " Y:", tuple(Y_qd.shape), " sınıf:", len(QD_SINIFLAR))
print("Zemin değeri:", X_qd[0, 0, 0, 0].item(), " mürekkep oranı:", round((X_qd > 0.5).float().mean().item(), 3))

# %% 9.9 Örneklere bakmak
fig, eksen = plt.subplots(len(QD_SINIFLAR), 8, figsize=(6.4, 8.4))
for s, ad in enumerate(QD_SINIFLAR.values()):
    for j in range(8):
        eksen[s, j].imshow(X_qd[s * 3000 + j, 0], cmap="gray_r")
        eksen[s, j].set_xticks([]); eksen[s, j].set_yticks([])
    eksen[s, 0].set_ylabel(ad, fontsize=9)
fig.tight_layout()
fig.savefig("sekil_9_2_quickdraw.png", dpi=150)
plt.close(fig)

# %% 9.9 Bölmek ve yükleyiciler
sira = torch.randperm(len(Y_qd), generator=torch.Generator().manual_seed(9))
e_i, d_i, t_i = sira[:20000], sira[20000:25000], sira[25000:]
ORT_QD, SS_QD = X_qd[e_i].mean().item(), X_qd[e_i].std().item()
normal = lambda X: (X - ORT_QD) / SS_QD
qd_egitim = DataLoader(TensorDataset(normal(X_qd[e_i]), Y_qd[e_i]), batch_size=64,
                       shuffle=True, generator=torch.Generator().manual_seed(2))
qd_dogrulama = DataLoader(TensorDataset(normal(X_qd[d_i]), Y_qd[d_i]), batch_size=256)
qd_test = DataLoader(TensorDataset(normal(X_qd[t_i]), Y_qd[t_i]), batch_size=256)
print("Eğitim/doğrulama/test:", len(e_i), len(d_i), len(t_i))
print("Eğitimdeki sınıf sayıları:", torch.bincount(Y_qd[e_i]).tolist())

# %% 9.9 Quick, Draw! ile eğitmek
torch.manual_seed(4)
qd_model = CizimCNN(sinif_sayisi=len(QD_SINIFLAR))
iyilestirici = torch.optim.Adam(qd_model.parameters(), lr=1e-3)
for donem in range(1, 9):
    egit(qd_model, qd_egitim, donem=1, iyilestirici=iyilestirici)
    if donem % 2 == 0:
        print(f"Dönem {donem}: doğrulama doğruluğu {dogruluk(qd_model, qd_dogrulama):.3f}")

# %% 9.10 Hangi şekiller karışıyor?
tahmin, gercek = tahmin_et(qd_model, qd_dogrulama)
ad = list(QD_SINIFLAR.values())
karisiklik = torch.zeros(len(ad), len(ad), dtype=torch.long)
for g_, t_ in zip(gercek, tahmin):
    karisiklik[g_, t_] += 1
sinif_dogrulugu = karisiklik.diag() / karisiklik.sum(1)
for i in sinif_dogrulugu.argsort()[:3].tolist():
    j = karisiklik[i].clone(); j[i] = 0
    print(f"{ad[i]:>9}: doğruluk {sinif_dogrulugu[i]:.2f}, en çok karıştığı {ad[j.argmax()]} ({j.max()} çizim)")

fig, e = plt.subplots(figsize=(5.6, 4.8))
e.imshow(karisiklik, cmap="Blues")
e.set_xticks(range(len(ad)), ad, rotation=60, fontsize=8); e.set_yticks(range(len(ad)), ad, fontsize=8)
e.set_xlabel("tahmin"); e.set_ylabel("gerçek")
for i in range(len(ad)):
    for j in range(len(ad)):
        e.text(j, i, int(karisiklik[i, j]), ha="center", va="center", fontsize=6,
               color="white" if karisiklik[i, j] > 250 else "black")
fig.tight_layout()
fig.savefig("sekil_9_3_karisiklik.png", dpi=150)
plt.close(fig)

# %% 9.11 Öznitelik haritalarına bakmak
X_d, Y_d = qd_dogrulama.dataset.tensors
sira_no = (Y_d == ad.index("yildiz")).nonzero()[0].item()   # doğrulamadaki ilk yıldız
ornek = X_d[sira_no].unsqueeze(0)                              # [1, 1, 28, 28]
qd_model.eval()
with torch.no_grad():
    ilk_harita = qd_model.oznitelik[1](qd_model.oznitelik[0](ornek))   # Conv2d + ReLU
print("Tahmin:", ad[qd_model(ornek).argmax(1).item()], "| ilk katmanın haritaları:", tuple(ilk_harita.shape))
print("Hiç tepki vermeyen harita sayısı:", int((ilk_harita[0].amax(dim=(1, 2)) == 0).sum()))

fig, eksen = plt.subplots(2, 9, figsize=(9, 2.4))
eksen[0, 0].imshow(ornek[0, 0], cmap="gray_r"); eksen[0, 0].set_title("girdi", fontsize=8)
eksen[1, 0].axis("off")
for k in range(16):
    e = eksen[k // 8, k % 8 + 1]
    e.imshow(ilk_harita[0, k], cmap="gray_r"); e.set_title(f"kanal {k}", fontsize=7)
for e in eksen.flat:
    e.set_xticks([]); e.set_yticks([])
fig.tight_layout()
fig.savefig("sekil_9_4_haritalar.png", dpi=150)
plt.close(fig)

# %% 9.12 Test kümesi
print(f"Quick, Draw! test doğruluğu ({len(t_i)} çizim): {dogruluk(qd_model, qd_test):.3f}")
torch.save(qd_model.state_dict(), "veri/cizimcnn_quickdraw.pt")
