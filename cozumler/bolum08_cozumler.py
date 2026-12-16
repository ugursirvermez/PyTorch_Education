# Bölüm 8 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çalıştırma: cd pytorch_education && python3 cozumler/bolum08_cozumler.py
# Not: Bölüm betiği içe aktarılınca her şeyi çalıştırdığı için gereken işlevler ve sınıflar
#      buraya kopyalandı. Çizimler bolumler/08_veri_seti/veri/cizimler klasöründen okunur;
#      klasör yoksa 1-4. alıştırmalar atlanır. Alıştırma 5 kendi verisini bellekte üretir.
# Not: Alıştırma 6 yazılı bir çalışmadır (aydınlatma metni, rıza formu, veri kartı); kodu yok.

import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(1)
torch.manual_seed(0)
DEPO = Path(__file__).resolve().parents[1]
KOK = DEPO / "bolumler" / "08_veri_seti" / "veri" / "cizimler"
CIKTI = Path(__file__).resolve().parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
BASLANGIC = time.time()

def sure():
    print(f"[geçen süre: {time.time() - BASLANGIC:.0f} sn]")

# %% Bölüm 8'den kopyalanan işlevler ve sınıflar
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

def ogrenciye_gore_bol(ogrenciler):
    """8.5'teki bölme: tohum 1 ile 8/2/2 öğrenci."""
    sira = torch.randperm(len(ogrenciler), generator=torch.Generator().manual_seed(1)).tolist()
    return ([ogrenciler[i] for i in sira[:8]], [ogrenciler[i] for i in sira[8:10]],
            [ogrenciler[i] for i in sira[10:]])

def bolme_karsilastir(tum, egitim_ogr, dogrulama_ogr, deg_donusum, tohum_bolme=1, tohum_egitim=3,
                      veri_kur=None):
    """8.8'deki karşılaştırma: artırmasız, 320/80 örnekli iki eğitim."""
    r_egitim, r_dogrulama, _ = random_split(tum, [320, 80, 80],
                                            generator=torch.Generator().manual_seed(tohum_bolme))
    deg_egitim = veri_kur(egitim_ogr, deg_donusum)
    dogrulama_veri = veri_kur(dogrulama_ogr, deg_donusum)
    sonuc = {}
    for ad, e_veri, d_veri in [("rastgele bölme", r_egitim, r_dogrulama),
                               ("öğrenciye göre", deg_egitim, dogrulama_veri)]:
        e_y = DataLoader(e_veri, batch_size=32, shuffle=True,
                         generator=torch.Generator().manual_seed(2))
        _, sonuc[ad] = egit_ve_olc(e_y, DataLoader(d_veri, batch_size=64), tohum=tohum_egitim)
    return sonuc

VERI_VAR = (KOK / "etiketler.csv").exists()
if VERI_VAR:
    ham = CizimVeriSeti(KOK)
    ogrenciler = sorted({s["ogrenci"] for s in ham.satirlar})
    egitim_ogr, dogrulama_ogr, test_ogr = ogrenciye_gore_bol(ogrenciler)
    yigin = torch.stack([x for x, _ in CizimVeriSeti(KOK, egitim_ogr, TensoreCevir())])
    ORT, SS = yigin.mean().item(), yigin.std().item()
    egitim_donusum = Birlestir([RastgeleAfin(15, 4), TensoreCevir(), Normallestir(ORT, SS)])
    deg_donusum = Birlestir([TensoreCevir(), Normallestir(ORT, SS)])
    egitim_veri = CizimVeriSeti(KOK, egitim_ogr, egitim_donusum)
    dogrulama_veri = CizimVeriSeti(KOK, dogrulama_ogr, deg_donusum)
    egitim_yukleyici = DataLoader(egitim_veri, batch_size=32, shuffle=True,
                                  generator=torch.Generator().manual_seed(2))
    dogrulama_yukleyici = DataLoader(dogrulama_veri, batch_size=64)
    print(f"Bölüm 8 verisi: {len(ham)} çizim | ORT {ORT:.4f}, SS {SS:.4f}")
else:
    print("Bölüm 8 verisi bulunamadı (bolumler/08_veri_seti/veri/cizimler); 1-4. alıştırmalar atlanıyor.")

# %% Alıştırma 1: Bir yığını ızgarada çizmek
print("\n=== Alıştırma 1: Bir eğitim yığınının ilk 16 görüntüsü ===")
if VERI_VAR:
    torch.manual_seed(0)                     # RastgeleAfin'in rastgeleliği için
    X, Y = next(iter(egitim_yukleyici))
    fig, eksen = plt.subplots(4, 4, figsize=(6, 6.4))
    for i, e in enumerate(eksen.flat):
        e.imshow((X[i, 0] * SS + ORT).numpy(), cmap="gray_r", vmin=0, vmax=1)
        e.set_title(SINIFLAR[Y[i]], fontsize=9); e.set_xticks([]); e.set_yticks([])
    fig.suptitle("Alıştırma 8.1: Artırılmış eğitim yığını (geri çevrilmiş)")
    fig.tight_layout()
    fig.savefig(CIKTI / "bolum08_alistirma1_yigin.png", dpi=150)
    plt.close(fig)
    print("Etiketler:", [SINIFLAR[k] for k in Y[:16].tolist()])
    print("Şekil: cozumler/ciktilar/bolum08_alistirma1_yigin.png (etiketleri gözle denetleyin)")
    sure()

# %% Alıştırma 2: batch_size=48 ve drop_last=True
print("\n=== Alıştırma 2: batch_size=48, drop_last=True ===")
if VERI_VAR:
    yuk48 = DataLoader(egitim_veri, batch_size=48, shuffle=True, drop_last=True,
                       generator=torch.Generator().manual_seed(2))
    hesap_yigin, hesap_atlanan = len(egitim_veri) // 48, len(egitim_veri) % 48
    gorulen = sum(len(y) for _, y in yuk48)
    print(f"Hesap: {len(egitim_veri)} // 48 = {hesap_yigin} yığın, {len(egitim_veri)} % 48 = "
          f"{hesap_atlanan} örnek atlanır")
    print(f"Kod  : len(yükleyici) = {len(yuk48)}, bir dönemde görülen örnek = {gorulen}, "
          f"atlanan = {len(egitim_veri) - gorulen}")
    sure()

# %% Alıştırma 3: Artırmaya rastgele ölçekleme eklemek
print("\n=== Alıştırma 3: Döndürme + kaydırma + %90-%110 ölçekleme ===")
class RastgeleAfinOlcekli(RastgeleAfin):
    """RastgeleAfin'e ek olarak görüntüyü rastgele %90-%110 arasında ölçekler."""
    def __init__(self, derece=15, kaydirma=4, olcek=(0.9, 1.1)):
        super().__init__(derece, kaydirma)
        self.olcek = olcek
    def __call__(self, goruntu):
        a, b = self.olcek
        o = a + (b - a) * torch.rand(1).item()
        yeni = max(1, round(BOYUT * o))
        kucuk = goruntu.resize((yeni, yeni), Image.BILINEAR)
        zemin = Image.new("L", (BOYUT, BOYUT), color=255)
        if yeni <= BOYUT:                            # küçüldüyse beyaz zeminin ortasına yapıştır
            zemin.paste(kucuk, ((BOYUT - yeni) // 2, (BOYUT - yeni) // 2))
        else:                                        # büyüdüyse ortadan 64x64 kes
            k = (yeni - BOYUT) // 2
            zemin = kucuk.crop((k, k, k + BOYUT, k + BOYUT))
        return super().__call__(zemin)

if VERI_VAR:
    olcekli_donusum = Birlestir([RastgeleAfinOlcekli(15, 4), TensoreCevir(), Normallestir(ORT, SS)])
    sonuc3 = {}
    for ad, donusum in [("döndürme + kaydırma (8.7)", egitim_donusum),
                        ("+ ölçekleme", olcekli_donusum)]:
        torch.manual_seed(0)
        yuk = DataLoader(CizimVeriSeti(KOK, egitim_ogr, donusum), batch_size=32, shuffle=True,
                         generator=torch.Generator().manual_seed(2))
        _, sonuc3[ad] = egit_ve_olc(yuk, dogrulama_yukleyici)
        print(f"{ad:<27}: doğrulama doğruluğu {sonuc3[ad]:.3f}")
    print("Not: 80 çizimlik doğrulamada her çizim 0.0125 eder; küçük farklar tohuma bağlıdır.")
    print("Not: Bölümdeki 0.512, 8.6'da next(iter(...)) ile bir kez ilerletilmiş yükleyiciden")
    print("geliyor; burada iki eğitim de yeni kurulan (tohum 2) yükleyiciyle başlıyor.")
    sure()

# %% Alıştırma 4: 8.8'i beş tohumla tekrarlamak
print("\n=== Alıştırma 4: Rastgele bölme ve öğrenciye göre bölme, beş tohum ===")
if VERI_VAR:
    tum = CizimVeriSeti(KOK, donusum=deg_donusum)
    kur = lambda ogr, d: CizimVeriSeti(KOK, ogr, d)
    sonuclar4 = {"rastgele bölme": [], "öğrenciye göre": []}
    for tohum in range(5):              # tohum 0, bölümdeki ayarlar: random_split 1, eğitim 3
        s = bolme_karsilastir(tum, egitim_ogr, dogrulama_ogr, deg_donusum, tohum_bolme=1 + tohum,
                              tohum_egitim=3 + tohum, veri_kur=kur)
        for ad in s:
            sonuclar4[ad].append(s[ad])
        print(f"Tohum {tohum}: rastgele {s['rastgele bölme']:.3f} | öğrenciye göre {s['öğrenciye göre']:.3f}")
    for ad, d in sonuclar4.items():
        d = torch.tensor(d)
        print(f"{ad:>15}: ortalama {d.mean():.3f}, en küçük {d.min():.3f}, en büyük {d.max():.3f}")
    farklar = [a - b for a, b in zip(sonuclar4["rastgele bölme"], sonuclar4["öğrenciye göre"])]
    print(f"Fark (rastgele − öğrenciye göre): en küçük {min(farklar):.3f}, en büyük {max(farklar):.3f}")
    sure()

# %% Alıştırma 5: Öğrenciler arasındaki farkı azaltmak
# Veri diske yazılmaz; aynı üretici kodla bellekte üretilir (480 çizim, tohum 8).
print("\n=== Alıştırma 5: Öğrenci stilleri birbirine yaklaştırıldı ===")
def ogrenci_stili_esit(g):
    """Kalem kalınlığı herkes için 3, kayma 0; diğer alışkanlıklar bölümdeki gibi rastgele."""
    stil = ogrenci_stili(g)
    stil.update({"kalinlik": 3, "kayma_x": 0.0, "kayma_y": 0.0})
    return stil

class BellekVeriSeti(Dataset):
    """CizimVeriSeti ile aynı arayüz; görüntüler diskte değil bellekte durur."""
    def __init__(self, ornekler, ogrenciler=None, donusum=None):
        self.satirlar = [s for s in ornekler if ogrenciler is None or s["ogrenci"] in ogrenciler]
        self.donusum = donusum
    def __len__(self):
        return len(self.satirlar)
    def __getitem__(self, i):
        s = self.satirlar[i]
        return (self.donusum(s["goruntu"]) if self.donusum else s["goruntu"]), SINIFLAR.index(s["sinif"])

def bellekte_uret(stil_fn, ogrenci_sayisi=12, cizim_basina=10, tohum=8):
    """veri_setini_yaz ile aynı sıra ve tohum; dosya yerine bellek listesi döndürür."""
    g = torch.Generator().manual_seed(tohum)
    ornekler = []
    for o in range(1, ogrenci_sayisi + 1):
        ogrenci, stil = f"ogr{o:02d}", stil_fn(g)
        for sinif in SINIFLAR:
            for i in range(cizim_basina):
                ornekler.append({"goruntu": sekil_ciz(sinif, stil, g), "sinif": sinif, "ogrenci": ogrenci})
    return ornekler

for ad, stil_fn in [("bölümdeki stiller", ogrenci_stili), ("eşitlenmiş stiller", ogrenci_stili_esit)]:
    ornekler = bellekte_uret(stil_fn)
    ogr = sorted({s["ogrenci"] for s in ornekler})
    e_ogr, d_ogr, _ = ogrenciye_gore_bol(ogr)
    yg = torch.stack([x for x, _ in BellekVeriSeti(ornekler, e_ogr, TensoreCevir())])
    d_don = Birlestir([TensoreCevir(), Normallestir(yg.mean().item(), yg.std().item())])
    s = bolme_karsilastir(BellekVeriSeti(ornekler, donusum=d_don), e_ogr, d_ogr, d_don,
                          veri_kur=lambda o, d: BellekVeriSeti(ornekler, o, d))
    print(f"{ad:<18}: rastgele bölme {s['rastgele bölme']:.3f} | öğrenciye göre {s['öğrenciye göre']:.3f}"
          f" | fark {s['rastgele bölme'] - s['öğrenciye göre']:.3f}")
print("Yorum: Öğrenciyi tanıtan ipuçları (kalınlık, konum) azalınca rastgele bölmenin")
print("'tanıdık öğrenci' avantajı küçülür; iki bölmenin farkı daralır.")
sure()

# %% Alıştırma 6: Aydınlatma metni, rıza formu, veri kartı
print("\n=== Alıştırma 6 ===")
print("Yazılı çalışma: kod çözümü yok.")
print(f"\nToplam süre: {time.time() - BASLANGIC:.0f} sn")
