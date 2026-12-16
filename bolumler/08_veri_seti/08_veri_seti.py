# Bölüm 8 — Kendi veri setini kurmak: öğrenci çizimlerinden şekiller
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 14 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.
# Not: "Öğrenci çizimleri" kodla üretilmiştir; gerçek öğrencilere ait değildir.

# %% 8.2 Sanal öğrencilerin çizimleri
import csv, math
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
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

g = torch.Generator().manual_seed(8)
ornek_stil = ogrenci_stili(g)
print({k: round(v, 2) if isinstance(v, float) else v for k, v in ornek_stil.items()})
cizim = sekil_ciz("yildiz", ornek_stil, g)
print(cizim.size, cizim.mode, "mürekkepli piksel:", int((np.array(cizim) < 128).sum()))

# %% 8.3 Veri setini diske yazmak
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

KOK = Path("veri/cizimler")
print("Yazılan çizim:", veri_setini_yaz(KOK))
print(sorted(p.name for p in KOK.iterdir()))
print((KOK / "etiketler.csv").read_text(encoding="utf-8").splitlines()[:4])

# %% 8.4 Dataset sınıfı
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

ham = CizimVeriSeti(KOK)
print("Örnek sayısı:", len(ham))
print(Counter(s["sinif"] for s in ham.satirlar))
goruntu, etiket = ham[155]
print(type(goruntu).__name__, goruntu.size, goruntu.mode, "etiket:", etiket, SINIFLAR[etiket])

# %% 8.4 Örnekleri görmek
fig, eksen = plt.subplots(4, 6, figsize=(7.5, 5.2))
for satir, sinif in enumerate(SINIFLAR):
    for sutun, ogr in enumerate(["ogr01", "ogr03", "ogr05", "ogr07", "ogr09", "ogr11"]):
        eksen[satir, sutun].imshow(Image.open(KOK / f"{sinif}/{ogr}_00.png"), cmap="gray")
        eksen[satir, sutun].set_xticks([]); eksen[satir, sutun].set_yticks([])
        if satir == 0: eksen[satir, sutun].set_title(ogr, fontsize=9)
    eksen[satir, 0].set_ylabel(sinif)
fig.tight_layout()
fig.savefig("sekil_8_1_ornekler.png", dpi=150)
plt.close(fig)

# %% 8.5 Dönüşümler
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

x, y = CizimVeriSeti(KOK, donusum=TensoreCevir())[155]
print(x.shape, x.dtype, "en küçük", x.min().item(), "en büyük", x.max().item())
print("Mürekkep oranı:", round(x.mean().item(), 3))

# %% 8.5 Veri artırmayı görmek
torch.manual_seed(0)
kaynak = ham[155][0]
fig, eksen = plt.subplots(1, 6, figsize=(9, 1.8))
eksen[0].imshow(kaynak, cmap="gray"); eksen[0].set_title("özgün", fontsize=9)
artir = RastgeleAfin(derece=15, kaydirma=4)
for i in range(1, 6):
    eksen[i].imshow(artir(kaynak), cmap="gray"); eksen[i].set_title(f"artırılmış {i}", fontsize=9)
for e in eksen:
    e.set_xticks([]); e.set_yticks([])
fig.tight_layout()
fig.savefig("sekil_8_2_artirma.png", dpi=150)
plt.close(fig)

# %% 8.6 Öğrenciye göre bölmek
ogrenciler = sorted({s["ogrenci"] for s in ham.satirlar})
sira = torch.randperm(len(ogrenciler), generator=torch.Generator().manual_seed(1)).tolist()
egitim_ogr = [ogrenciler[i] for i in sira[:8]]
dogrulama_ogr = [ogrenciler[i] for i in sira[8:10]]
test_ogr = [ogrenciler[i] for i in sira[10:]]
print("Eğitim:", sorted(egitim_ogr))
print("Doğrulama:", sorted(dogrulama_ogr), "Test:", sorted(test_ogr))
print("Ortak öğrenci:", set(egitim_ogr) & (set(dogrulama_ogr) | set(test_ogr)))

yigin = torch.stack([x for x, _ in CizimVeriSeti(KOK, egitim_ogr, TensoreCevir())])
ORT, SS = yigin.mean().item(), yigin.std().item()
print(f"Eğitim yığını {tuple(yigin.shape)}, ortalama {ORT:.4f}, std {SS:.4f}")

# %% 8.6 Eğitim ve değerlendirme dönüşümleri
egitim_donusum = Birlestir([RastgeleAfin(15, 4), TensoreCevir(), Normallestir(ORT, SS)])
deg_donusum = Birlestir([TensoreCevir(), Normallestir(ORT, SS)])
egitim_veri = CizimVeriSeti(KOK, egitim_ogr, egitim_donusum)
dogrulama_veri = CizimVeriSeti(KOK, dogrulama_ogr, deg_donusum)
test_veri = CizimVeriSeti(KOK, test_ogr, deg_donusum)
print(len(egitim_veri), len(dogrulama_veri), len(test_veri))

# %% 8.7 DataLoader
egitim_yukleyici = DataLoader(egitim_veri, batch_size=32, shuffle=True,
                              generator=torch.Generator().manual_seed(2))
dogrulama_yukleyici = DataLoader(dogrulama_veri, batch_size=64)
test_yukleyici = DataLoader(test_veri, batch_size=64)
print("Eğitim yığın sayısı:", len(egitim_yukleyici))
X, Y = next(iter(egitim_yukleyici))
print("X:", tuple(X.shape), X.dtype, " Y:", tuple(Y.shape), Y.dtype)
print("İlk yığındaki sınıf sayıları:", torch.bincount(Y, minlength=4).tolist())
print("Doğrulama yığınlarının boyu:", [len(y) for _, y in dogrulama_yukleyici])

# %% 8.8 Hattı uçtan uca sınamak
def egit_ve_olc(egitim_yukleyici, olcum_yukleyici, donem=25, tohum=3):
    torch.manual_seed(tohum)
    model = nn.Sequential(nn.Flatten(), nn.Linear(BOYUT * BOYUT, 128), nn.ReLU(),
                          nn.Linear(128, len(SINIFLAR)))
    iyilestirici = torch.optim.Adam(model.parameters(), lr=1e-3)
    kayip_fn = nn.CrossEntropyLoss()
    for _ in range(donem):
        model.train()
        for X, Y in egitim_yukleyici:
            kayip = kayip_fn(model(X), Y)
            iyilestirici.zero_grad(); kayip.backward(); iyilestirici.step()
    model.eval()
    dogru = toplam = 0
    with torch.no_grad():
        for X, Y in olcum_yukleyici:
            dogru += (model(X).argmax(1) == Y).sum().item(); toplam += len(Y)
    return model, dogru / toplam

model, dogruluk = egit_ve_olc(egitim_yukleyici, dogrulama_yukleyici)
print(f"Doğrulama doğruluğu (yeni öğrenciler): {dogruluk:.3f}")

# %% 8.9 Rastgele bölmenin yanılttığı yer
tum = CizimVeriSeti(KOK, donusum=deg_donusum)
r_egitim, r_dogrulama, _ = random_split(tum, [320, 80, 80], generator=torch.Generator().manual_seed(1))
ogr_r_egitim = {tum.satirlar[i]["ogrenci"] for i in r_egitim.indices}
ogr_r_dogrulama = {tum.satirlar[i]["ogrenci"] for i in r_dogrulama.indices}
print("Rastgele bölmede iki tarafta da bulunan öğrenci:", len(ogr_r_egitim & ogr_r_dogrulama))

deg_egitim = CizimVeriSeti(KOK, egitim_ogr, deg_donusum)
sonuclar = {}
for ad, e_veri, d_veri in [("rastgele bölme", r_egitim, r_dogrulama),
                           ("öğrenciye göre", deg_egitim, dogrulama_veri)]:
    e_y = DataLoader(e_veri, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(2))
    _, sonuclar[ad] = egit_ve_olc(e_y, DataLoader(d_veri, batch_size=64))
    print(f"{ad:>15}: doğrulama doğruluğu {sonuclar[ad]:.3f}")

# %% 8.10 Veri kartı
kart = f"""# Veri kartı: Sanal öğrenci çizimleri (sürüm 1.0, 14 Aralık 2026)
- Amaç: Bölüm 8-9'da veri hattı ve görüntü sınıflandırma alıştırması.
- Oluşturan: kitabın 08_veri_seti.py kodu (tohum 8); gerçek öğrenci çizimi içermez.
- İçerik: {len(ham)} PNG, {BOYUT}x{BOYUT} gri; sınıflar {", ".join(SINIFLAR)}; {len(ogrenciler)} sanal öğrenci.
- Etiketleme: etiket çizimi üreten koddan gelir, hatasızdır; gerçek veride etiket hatası beklenir.
- Bölme: öğrenciye göre {len(egitim_ogr)}/{len(dogrulama_ogr)}/{len(test_ogr)} öğrenci (eğitim/doğrulama/test).
- Kişisel veri: yok. Dosya adındaki ogrNN bir takma addır.
- Sınırlılıklar: yalnızca dört basit şekil; gerçek çocuk çizimlerindeki çeşitliliği temsil etmez.
- Lisans: CC BY 4.0.
"""
(KOK / "VERI_KARTI.md").write_text(kart, encoding="utf-8")
print(kart)
