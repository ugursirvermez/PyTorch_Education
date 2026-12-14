# Bölüm 10 — Transfer öğrenme: hazır bir modeli yeni bir işe uyarlamak
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 14 Aralık 2026'da üretildi.
# Not: 10.0 hücresi Bölüm 8'in veri hattını, Bölüm 9'un CizimCNN'ini, eğitim işlevlerini ve
#      Quick, Draw! alt kümesini aynen yeniden kurar ve kitapta gösterilmez. Bölüm 9'da kaydedilen
#      ağırlıklar yoksa Bölüm 9'daki eğitimi aynı tohumlarla yeniden yapar.
#      Diğer hücreler kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.
# Not: Quick, Draw! verisi Google'ındır (CC BY 4.0) ve depoya konmaz.

# %% 10.0 Bölüm 8 ve 9'dan gelenler (kitapta gösterilmez)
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
sira = torch.randperm(len(Y_qd), generator=torch.Generator().manual_seed(9))
e_i, d_i, t_i = sira[:20000], sira[20000:25000], sira[25000:]
ORT_QD, SS_QD = X_qd[e_i].mean().item(), X_qd[e_i].std().item()
normal = lambda X: (X - ORT_QD) / SS_QD
qd_egitim = DataLoader(TensorDataset(normal(X_qd[e_i]), Y_qd[e_i]), batch_size=64,
                       shuffle=True, generator=torch.Generator().manual_seed(2))
qd_test = DataLoader(TensorDataset(normal(X_qd[t_i]), Y_qd[t_i]), batch_size=256)

HAZIR_YOL = Path("../09_evrisimli_aglar/veri/cizimcnn_quickdraw.pt")
if not HAZIR_YOL.exists():                       # Bölüm 9'daki eğitimi aynen yinele
    HAZIR_YOL = Path("veri/cizimcnn_quickdraw.pt")
    torch.manual_seed(4)
    qd_model = CizimCNN(sinif_sayisi=len(QD_SINIFLAR))
    iyilestirici = torch.optim.Adam(qd_model.parameters(), lr=1e-3)
    for donem in range(1, 9):
        egit(qd_model, qd_egitim, donem=1, iyilestirici=iyilestirici)
    torch.save(qd_model.state_dict(), HAZIR_YOL)
print("Hazır ağırlıklar:", HAZIR_YOL)

# %% 10.1 Hazır modeli yüklemek
durum = torch.load(HAZIR_YOL, weights_only=True)
print("Kayıttaki tensörler:", len(durum), "|", list(durum)[:2], "...")
hazir = CizimCNN(sinif_sayisi=10)
print(hazir.load_state_dict(durum))
print(f"Quick, Draw! test doğruluğu: {dogruluk(hazir, qd_test):.3f}")

# %% 10.2 Çizimleri hazır modelin biçimine getirmek
class Kucult:
    """[1, 64, 64] tensörü alan ortalamasıyla [1, boyut, boyut] boyuna indirir."""
    def __init__(self, boyut=28):
        self.boyut = boyut
    def __call__(self, x):
        return F.interpolate(x.unsqueeze(0), size=self.boyut, mode="area")[0]

a_egitim_donusum = Birlestir([RastgeleAfin(15, 4), TensoreCevir(), Kucult(), Normallestir(ORT_QD, SS_QD)])
a_deg_donusum = Birlestir([TensoreCevir(), Kucult(), Normallestir(ORT_QD, SS_QD)])
a_egitim = CizimVeriSeti(KOK, egitim_ogr, a_egitim_donusum)
a_dogrulama = CizimVeriSeti(KOK, dogrulama_ogr, a_deg_donusum)
x, y = a_dogrulama[0]
print("Bir örnek:", tuple(x.shape), SINIFLAR[y], "| zemin:", round(x.min().item(), 3))

# %% 10.2 İki veriyi yan yana görmek
qd_ad = list(QD_SINIFLAR.values())
kucuk = CizimVeriSeti(KOK, dogrulama_ogr, Birlestir([TensoreCevir(), Kucult()]))
print("Mürekkep oranı, Quick, Draw!:", round((X_qd > 0.5).float().mean().item(), 3),
      "| Bölüm 8 (28x28):", round(torch.stack([x for x, _ in kucuk]).gt(0.5).float().mean().item(), 3))
fig, eksen = plt.subplots(2, 4, figsize=(6.4, 3.4))
for j, s in enumerate(SINIFLAR):
    eksen[0, j].imshow(X_qd[(Y_qd == qd_ad.index(s)).nonzero()[0].item(), 0], cmap="gray_r")
    eksen[1, j].imshow(kucuk[[k for k in range(len(kucuk)) if kucuk[k][1] == j][0]][0][0], cmap="gray_r")
    eksen[0, j].set_title(s, fontsize=9)
for e in eksen.flat:
    e.set_xticks([]); e.set_yticks([])
eksen[0, 0].set_ylabel("Quick, Draw!", fontsize=9); eksen[1, 0].set_ylabel("Bölüm 8", fontsize=9)
fig.tight_layout()
fig.savefig("sekil_10_1_iki_veri.png", dpi=150)
plt.close(fig)

# %% 10.3 Hiç eğitmeden denemek
ortak = [qd_ad.index(s) for s in SINIFLAR]
print("Ortak sınıfların Quick, Draw! sıraları:", ortak)

def ortak_sinif_dogrulugu(model, veri):
    """Modelin 10 puanından yalnızca ortak dört sınıfınkine bakarak doğruluğu ölçer."""
    model.eval()
    with torch.no_grad():
        dogru = sum((model(X)[:, ortak].argmax(1) == Y).sum().item()
                    for X, Y in DataLoader(veri, batch_size=64))
    return dogru / len(veri)

print(f"Hazır model, 28x28 ve Quick, Draw! normalleştirmesi: {ortak_sinif_dogrulugu(hazir, a_dogrulama):.3f}")
print(f"Hazır model, 64x64 ve Bölüm 8 normalleştirmesi:      {ortak_sinif_dogrulugu(hazir, dogrulama_veri):.3f}")

# %% 10.4 Hazır modeli öznitelik çıkarıcı olarak kullanmak
def aktarim_modeli(dondur):
    """Hazır ağırlıkları yükler, son katmanı dört sınıflı yeni bir katmanla değiştirir."""
    model = CizimCNN(sinif_sayisi=10)
    model.load_state_dict(durum)
    if dondur:
        for p in model.oznitelik.parameters():
            p.requires_grad = False
    model.siniflandirici = nn.Linear(model.siniflandirici.in_features, len(SINIFLAR))
    return model

torch.manual_seed(3)
ozc = aktarim_modeli(dondur=True)
egitilecek = [p for p in ozc.parameters() if p.requires_grad]
print("Eğitilecek parametre:", sum(p.numel() for p in egitilecek), "/", sum(p.numel() for p in ozc.parameters()))
a_egitim_yuk = DataLoader(a_egitim, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(2))
a_dogrulama_yuk = DataLoader(a_dogrulama, batch_size=64)
egit(ozc, a_egitim_yuk, donem=25, iyilestirici=torch.optim.Adam(egitilecek, lr=1e-3))
print(f"Öznitelik çıkarıcı: doğrulama doğruluğu {dogruluk(ozc, a_dogrulama_yuk):.3f}")

# %% 10.5 İnce ayar
torch.manual_seed(3)
ince = aktarim_modeli(dondur=False)
iyilestirici = torch.optim.Adam([{"params": ince.oznitelik.parameters(), "lr": 1e-4},
                                 {"params": ince.siniflandirici.parameters(), "lr": 1e-3}])
egit(ince, a_egitim_yuk, donem=25, iyilestirici=iyilestirici)
print(f"İnce ayar:          doğrulama doğruluğu {dogruluk(ince, a_dogrulama_yuk):.3f}")

# %% 10.6 Üç yöntemi kuran işlev
def kur(yontem):
    """'sifirdan', 'ozc' (öznitelik çıkarıcı) ya da 'ince' (ince ayar) için model ve iyileştirici."""
    if yontem == "sifirdan":
        model = CizimCNN(sinif_sayisi=len(SINIFLAR))
        return model, torch.optim.Adam(model.parameters(), lr=1e-3)
    model = aktarim_modeli(dondur=(yontem == "ozc"))
    if yontem == "ozc":
        return model, torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    return model, torch.optim.Adam([{"params": model.oznitelik.parameters(), "lr": 1e-4},
                                    {"params": model.siniflandirici.parameters(), "lr": 1e-3}])

def deney(yontem, ogrenci_sayisi, tekrar):
    """Rastgele seçilen öğrencilerle eğitir; doğrulama doğruluğunu döndürür."""
    sec = torch.randperm(8, generator=torch.Generator().manual_seed(10 + tekrar))[:ogrenci_sayisi]
    veri = CizimVeriSeti(KOK, [egitim_ogr[i] for i in sec.tolist()], a_egitim_donusum)
    yuk = DataLoader(veri, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(2))
    torch.manual_seed(tekrar)
    model, iyilestirici = kur(yontem)
    egit(model, yuk, donem=250 // len(yuk), iyilestirici=iyilestirici)
    return dogruluk(model, a_dogrulama_yuk)

# %% 10.6 Az veride karşılaştırma
YONTEMLER = {"sifirdan": "Sıfırdan", "ozc": "Öznitelik çıkarıcı", "ince": "İnce ayar"}
SAYILAR = [1, 2, 4, 8]
sonuc = {y: [[deney(y, n, r) for r in range(5)] for n in SAYILAR] for y in YONTEMLER}
print("Öğrenci sayısı:      " + "".join(f"{n:>7}" for n in SAYILAR))
for y, ad in YONTEMLER.items():
    print(f"{ad:<20} " + "".join(f"{sum(a) / 5:7.3f}" for a in sonuc[y]))
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for (y, ad), isaret in zip(YONTEMLER.items(), "os^"):
    ort = [sum(a) / 5 for a in sonuc[y]]
    ax.plot(SAYILAR, ort, marker=isaret, label=ad)
    for n, a in zip(SAYILAR, sonuc[y]):
        ax.scatter([n] * 5, a, s=8, alpha=0.3, color=ax.lines[-1].get_color())
ax.set_xscale("log", base=2); ax.set_xticks(SAYILAR, [str(n) for n in SAYILAR])
ax.set_xlabel("Eğitimdeki öğrenci sayısı"); ax.set_ylabel("Doğrulama doğruluğu")
ax.legend()
fig.tight_layout()
fig.savefig("sekil_10_2_az_veri.png", dpi=150)
plt.close(fig)

# %% 10.7 torchvision'daki hazır modeller (bu ortamda çalıştırılmadı)
def resnet_hazirla(sinif_sayisi):
    """ImageNet'te eğitilmiş ResNet-18'i öznitelik çıkarıcı olarak hazırlar."""
    from torchvision.models import resnet18, ResNet18_Weights
    agirliklar = ResNet18_Weights.DEFAULT
    model = resnet18(weights=agirliklar)          # ağırlıkları internetten indirir
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, sinif_sayisi)
    return model, agirliklar.transforms()

# %% 10.8 Test kümesi
a_test = CizimVeriSeti(KOK, test_ogr, a_deg_donusum)
print("Test öğrencileri:", sorted(test_ogr))
print(f"Öznitelik çıkarıcı, test doğruluğu: {dogruluk(ozc, DataLoader(a_test, batch_size=64)):.3f}")
torch.save(ozc.state_dict(), "veri/cizimcnn_aktarim.pt")
