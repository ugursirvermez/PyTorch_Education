# Bölüm 12 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Bölüm 12'nin betiği içe aktarıldığında her şeyi çalıştırdığı için gereken işlevler
#      buraya kopyalandı. Geri bildirim cümleleri kodla üretilir (sentetik); Quick, Draw!
#      çizimleri bölüm klasöründeki veri/quickdraw dosyalarından okunur (Google, CC BY 4.0).
# Not: Çalıştırmak için deponun kökünde: python3 cozumler/bolum12_cozumler.py
# Not: Dört dakikalık süre sınırı için Alıştırma 4 ve 5 küçültüldü (eğitim alt kümesi ve
#      dönem sayısı aşağıda yazıyor). Sayılar bu yüzden kitaptaki 8 dönemlik ViT'le
#      doğrudan karşılaştırılamaz; yalnızca aynı koşuldaki modeller birbiriyle karşılaştırılır.

# %% Hazırlık: bölümün veri hatları ve modelleri
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
KOK = Path(__file__).resolve().parents[1]           # deponun kökü
CIKTI = KOK / "cozumler" / "ciktilar"
CIKTI.mkdir(parents=True, exist_ok=True)
BASLANGIC = time.perf_counter()

KONULAR = ["ders", "anlatım", "ödevler", "sınav", "içerik", "laboratuvar", "örnekler",
           "proje", "sunumlar", "kaynaklar", "ısınma etkinlikleri", "hocanın açıklamaları"]
OLUMLU = [("anlaşılır", "anlaşılırdı"), ("faydalı", "faydalıydı"), ("eğlenceli", "eğlenceliydi"),
          ("düzenli", "düzenliydi"), ("öğretici", "öğreticiydi"), ("açık", "açıktı"),
          ("ilgi çekici", "ilgi çekiciydi"), ("güzel", "güzeldi")]
OLUMSUZ = [("sıkıcı", "sıkıcıydı"), ("karışık", "karışıktı"), ("zor", "zordu"),
           ("yorucu", "yorucuydu"), ("dağınık", "dağınıktı"), ("gereksiz", "gereksizdi"),
           ("yetersiz", "yetersizdi"), ("ağır", "ağırdı")]
ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def _sec(liste, g):
    return liste[torch.randint(len(liste), (1,), generator=g).item()]


def _yan_cumle(kutup, g, olumsuzlama_olasiligi):
    konu = _sec(KONULAR, g)
    if torch.rand(1, generator=g).item() < olumsuzlama_olasiligi:
        sifat = _sec(OLUMSUZ if kutup == 1 else OLUMLU, g)[0]
        zarf = _sec(["hiç ", ""] if kutup == 1 else ["pek ", ""], g)
        return f"{konu} {zarf}{sifat} değildi", True
    sifat = _sec(OLUMLU if kutup == 1 else OLUMSUZ, g)[1]
    return f"{konu} {_sec(['çok ', 'oldukça ', 'biraz ', '', ''], g)}{sifat}", False


def _buyuk_harfle(s):
    return {"i": "İ", "ı": "I"}.get(s[0], s[0].upper()) + s[1:]


def geri_bildirim_uret(n=1500, tohum=5, gurultu=0.03, ascii_orani=0.1):
    """Bölüm 11'in üreteci: (cümle, etiket, tür) üçlüleri."""
    g = torch.Generator().manual_seed(tohum)
    veri = []
    for _ in range(n):
        u = torch.rand(1, generator=g).item()
        kutup = int(torch.rand(1, generator=g).item() < 0.5)
        if u < 0.40:
            c, _ = _yan_cumle(kutup, g, 0.0); tur = "basit"
        elif u < 0.65:
            c, _ = _yan_cumle(kutup, g, 1.0); tur = "olumsuzlama"
        elif u < 0.75:
            a, _ = _yan_cumle(kutup, g, 0.2); b, _ = _yan_cumle(kutup, g, 0.2)
            c, tur = f"{a} ve {b}", "ve"
        else:
            a, _ = _yan_cumle(1 - kutup, g, 0.2); b, _ = _yan_cumle(kutup, g, 0.2)
            c, tur = f"{a} ama {b}", "ama"
        c = _sec(["", "", "bence ", "bu dönem ", "genel olarak "], g) + c
        c = _buyuk_harfle(c) + "."
        if torch.rand(1, generator=g).item() < ascii_orani:
            c = c.translate(ASCII)
        if torch.rand(1, generator=g).item() < gurultu:
            kutup = 1 - kutup
        veri.append((c, kutup, tur))
    return veri


GERI_BILDIRIM = geri_bildirim_uret()
cumleler = [c for c, _, _ in GERI_BILDIRIM]
etiketler = torch.tensor([e for _, e, _ in GERI_BILDIRIM])
turler = [t for _, _, t in GERI_BILDIRIM]
sira = torch.randperm(len(cumleler), generator=torch.Generator().manual_seed(0)).tolist()
egitim_i, dogr_i, test_i = sira[:1000], sira[1000:1250], sira[1250:]


def turkce_kucuk(metin):
    return metin.replace("I", "ı").replace("İ", "i").lower()


def parcala(metin):
    return re.findall(r"\w+", turkce_kucuk(metin))


sayac = Counter(p for i in egitim_i for p in parcala(cumleler[i]))
SOZLUK = ["<dolgu>", "<bilinmeyen>"] + sorted(s for s, n in sayac.items() if n >= 2)
SIRA = {s: i for i, s in enumerate(SOZLUK)}


def kodla(metin):
    return torch.tensor([SIRA.get(p, SIRA["<bilinmeyen>"]) for p in parcala(metin)])


def yigin_yap(ornekler):
    diziler, ets = zip(*ornekler)
    uzunluk = torch.tensor([len(d) for d in diziler])
    x = pad_sequence(diziler, batch_first=True, padding_value=SIRA["<dolgu>"])
    return x, uzunluk, torch.tensor(ets)


def kume(indeksler):
    return [(kodla(cumleler[i]), etiketler[i].item()) for i in indeksler]


def egitim_yukleyici():
    """Her model kendi taze yükleyicisini alır (tohum 1); karşılaştırmalar böylece adil olur."""
    return DataLoader(kume(egitim_i), batch_size=32, shuffle=True,
                      collate_fn=yigin_yap, generator=torch.Generator().manual_seed(1))


dogr_yuk = DataLoader(kume(dogr_i), batch_size=250, collate_fn=yigin_yap)
dogr_y, dogr_tur = etiketler[dogr_i], [turler[i] for i in dogr_i]
TURLER = ["basit", "olumsuzlama", "ve", "ama"]


def egit(model, yuk, donem=30, lr=3e-3):
    iyilestirici = torch.optim.Adam(model.parameters(), lr=lr)
    kayip_fn = nn.BCEWithLogitsLoss()
    for _ in range(donem):
        model.train()
        for x, uzunluk, y in yuk:
            kayip = kayip_fn(model(x, uzunluk), y.float())
            iyilestirici.zero_grad(); kayip.backward(); iyilestirici.step()


def tahminler(model, yuk):
    model.eval()
    with torch.no_grad():
        return torch.cat([(model(x, u) > 0).long() for x, u, _ in yuk])


def ture_gore(model):
    dogru = (tahminler(model, dogr_yuk) == dogr_y).float()
    return [dogru[[k for k, t in enumerate(dogr_tur) if t == tur]].mean().item() for tur in TURLER]


class SinusKonum(nn.Module):
    """Vaswani vd. (2017) sinüs-kosinüs konum kodlaması; öğrenilmez, her uzunlukta hesaplanır."""
    def __init__(self, boyut):
        super().__init__()
        self.register_buffer("frekans", torch.exp(torch.arange(0, boyut, 2) * (-math.log(10000.0) / boyut)))

    def forward(self, konumlar):
        aci = konumlar[:, None].float() * self.frekans[None]
        kod = torch.zeros(len(konumlar), 2 * len(self.frekans))
        kod[:, 0::2], kod[:, 1::2] = torch.sin(aci), torch.cos(aci)
        return kod


class DuyguDonusturucu(nn.Module):
    """12.5'teki model; konum türü ("yok", "ogrenilen", "sinus") ve özet ("ortalama", "ilk") seçilebilir.
    konum="ogrenilen", ozet="ortalama" bölümdeki modelin aynısıdır."""
    def __init__(self, sozluk_boyu, boyut=32, bas=4, katman=2, konum="ogrenilen", ozet="ortalama"):
        super().__init__()
        self.gomme = nn.Embedding(sozluk_boyu, boyut, padding_idx=0)
        self.konum = {"yok": None, "ogrenilen": nn.Embedding(32, boyut),
                      "sinus": SinusKonum(boyut)}[konum]
        tek = nn.TransformerEncoderLayer(boyut, bas, dim_feedforward=2 * boyut, dropout=0.1,
                                         batch_first=True, norm_first=True)
        self.kodlayici = nn.TransformerEncoder(tek, katman, enable_nested_tensor=False)
        self.cikis = nn.Linear(boyut, 1)
        self.ozet_turu = ozet

    def girdi(self, x):
        h = self.gomme(x)
        if self.konum is not None:
            h = h + self.konum(torch.arange(x.shape[1]))
        return h

    def ozet(self, h, gercek):
        if self.ozet_turu == "ilk":
            return h[:, 0]                                  # yalnızca ilk parçanın çıktısı
        return (h * gercek[..., None]).sum(1) / gercek.sum(1, keepdim=True)

    def forward(self, x, uzunluk):
        gercek = x != 0
        h = self.kodlayici(self.girdi(x), src_key_padding_mask=~gercek)
        return self.cikis(self.ozet(h, gercek)).squeeze(1)


def donusturucu_egit(**ayar):
    torch.manual_seed(2)
    model = DuyguDonusturucu(len(SOZLUK), **ayar)
    egit(model, egitim_yukleyici())
    return model


def olasilik(model, metinler):
    x, u, _ = yigin_yap([(kodla(c), 0) for c in metinler])
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(x, u))


def tablo_yaz(sonuc):
    print(f"{'':26}" + "".join(f"{t:>12}" for t in TURLER) + f"{'toplam':>9}")
    for ad, m in sonuc.items():
        toplam = (tahminler(m, dogr_yuk) == dogr_y).float().mean().item()
        print(f"{ad:<26}" + "".join(f"{v:12.3f}" for v in ture_gore(m)) + f"{toplam:9.3f}")


# %% Alıştırma 1: √d'ye bölmenin etkisi
print("=" * 70)
print("Alıştırma 1: √d'ye bölmek")
torch.manual_seed(0)
Q = torch.randn(1, 2, 4)
K = torch.randn(1, 5, 4)
V = torch.randn(1, 5, 3)


def agirliklar(Q, K, bol=True):
    skor = Q @ K.transpose(1, 2)
    if bol:
        skor = skor / K.shape[-1] ** 0.5
    return skor.softmax(dim=-1)[0].numpy().round(2)


print("Kitaptaki (√d'ye bölünmüş):\n", agirliklar(Q, K))
print("Bölmeden:\n", agirliklar(Q, K, bol=False))
print("Q ve K 10 ile çarpılınca, bölmeden:\n", agirliklar(10 * Q, 10 * K, bol=False))
print("Q ve K 10 ile çarpılınca, √d'ye bölünmüş:\n", agirliklar(10 * Q, 10 * K))
# Boyut büyüdükçe ne oluyor? Rastgele sorgu ve anahtarlarda en büyük ağırlığın ortalaması.
g = torch.Generator().manual_seed(1)
print(f"{'d':>5} {'bölmeden':>10} {'√d ile':>8}  (her satırdaki en büyük ağırlığın ortalaması, 10 anahtar)")
for d in (4, 16, 64, 256):
    q, k = torch.randn(200, 1, d, generator=g), torch.randn(200, 10, d, generator=g)
    skor = q @ k.transpose(1, 2)
    print(f"{d:>5} {skor.softmax(-1).max(-1).values.mean():10.2f} "
          f"{(skor / d ** 0.5).softmax(-1).max(-1).values.mean():8.2f}")
print("Yorum: Bölmeden ağırlıklar daha sivri; Q ve K büyüyünce satırlar tek bir öğeye kilitleniyor")
print("(neredeyse 1 ve 0'lar). Rastgele vektörlerde iç çarpımın ölçeği √d ile büyüdüğü için")
print("bölmeden softmax d büyüdükçe tek öğeye kilitleniyor; √d'ye bölmek ölçeği boyuttan bağımsız")
print("tutuyor. Kilitlenen softmax'ın gradyanı da çok küçük olur ve öğrenme yavaşlar.")

# %% Alıştırma 2: Ortalama yerine ilk parçanın çıktısı
print("=" * 70)
print("Alıştırma 2: İlk parçanın çıktısıyla sınıflandırmak")
modeller = {
    "Konumsuz, ortalama": donusturucu_egit(konum="yok"),
    "Konumlu, ortalama": donusturucu_egit(konum="ogrenilen"),
    "Konumsuz, ilk parça": donusturucu_egit(konum="yok", ozet="ilk"),
    "Konumlu, ilk parça": donusturucu_egit(konum="ogrenilen", ozet="ilk"),
}
tablo_yaz(modeller)
# Konumsuz modelin sıraya körlüğünü sınamak: ilk parçayı yerinde bırakıp geri kalanını karıştırmak.
m = modeller["Konumsuz, ilk parça"]
ornek = "Anlatım açıktı ama sınav çok karışıktı."
x = kodla(ornek)[None]
karis = torch.cat([torch.tensor([0]), 1 + torch.randperm(x.shape[1] - 1, generator=torch.Generator().manual_seed(3))])
m.eval()
with torch.no_grad():
    p1 = torch.sigmoid(m(x, None)).item()
    p2 = torch.sigmoid(m(x[:, karis], None)).item()
print(f"Konumsuz, ilk parça: '{ornek}' -> {p1:.3f}; ilk parça yerinde, geri kalanı karışık -> {p2:.3f}")
ters = ["Anlatım açıktı ama sınav çok karışıktı.", "Sınav çok karışıktı ama anlatım açıktı."]
for ad in modeller:
    print(f"  {ad:<22} ters sıralı iki cümle: {[round(v, 2) for v in olasilik(modeller[ad], ters).tolist()]}")
print("Yorum: Konumsuz modelde ilk parçanın çıktısı da geri kalan parçaların sırasına bakmıyor;")
print("ilk parça yerinde kalınca karıştırma sonucu hiç değiştirmiyor. Model artık yalnızca hangi")
print("parçanın başta olduğunu biliyor; bu bilgi 'ama' cümlelerinin yükünü taşımıyor, yani model")
print("büyük ölçüde hâlâ sıraya kör. Konumlu modelde ilk parça, kendi dikkatiyle bütün cümleyi")
print("özetlemeyi öğrenebiliyor; 'ama' cümlelerinde ortalamalı modele yakın bir sonuç çıkıyor.")

# %% Alıştırma 3: Sinüs-kosinüs konum kodlaması
print("=" * 70)
print("Alıştırma 3: Sinüs-kosinüs konum kodlaması")
modeller3 = {"Öğrenilen konum": modeller["Konumlu, ortalama"],
             "Sinüs-kosinüs": donusturucu_egit(konum="sinus")}
tablo_yaz(modeller3)
egitim_uzunlugu = max(len(kodla(cumleler[i])) for i in egitim_i)
print("Eğitimdeki en uzun cümle:", egitim_uzunlugu, "parça")
# Eğitimde görülmemiş uzunlukta cümleler: üç yan cümle "ve" ile, sonuncusu "ama" ile bağlanıyor.
# Etiket, kuralımıza göre "ama"dan sonraki yan cümlenin kutbu.
g = torch.Generator().manual_seed(7)
uzun, uzun_y = [], []
for _ in range(200):
    kutup = int(torch.rand(1, generator=g).item() < 0.5)
    on = [_yan_cumle(1 - kutup, g, 0.0)[0] for _ in range(3)]
    son = _yan_cumle(kutup, g, 0.0)[0]
    uzun.append(_buyuk_harfle(" ve ".join(on) + " ama " + son) + ".")
    uzun_y.append(kutup)
uzun_y = torch.tensor(uzun_y)
boylar = [len(kodla(c)) for c in uzun]
print(f"Uzun cümleler: 200 tane, {min(boylar)}-{max(boylar)} parça; örnek: '{uzun[0]}'")
for ad, model in modeller3.items():
    dogru = ((olasilik(model, uzun) > 0.5).long() == uzun_y).float().mean().item()
    print(f"  {ad:<16} uzun cümlelerde doğruluk: {dogru:.3f}")
cok_uzun = " ve ".join(["ders çok anlaşılırdı"] * 9) + " ama sınav çok karışıktı."
print("Çok uzun cümle:", len(kodla(cok_uzun)), "parça")
for ad, model in modeller3.items():
    try:
        print(f"  {ad:<16} olumlu olasılığı: {olasilik(model, [cok_uzun]).item():.3f}")
    except IndexError as hata:
        print(f"  {ad:<16} hata: {type(hata).__name__} (32'den fazla konum yok)")
print("Yorum: İki kodlama doğrulamada aynı toplam doğruluğu verdi (0.928); Vaswani vd. (2017) de")
print("benzer sonuç bildirmişti. Öğrenilen gömme 32 konumdan uzun bir cümlede hata veriyor; sinüs")
print("kodlaması her uzunlukta hesaplanıyor. Ama çalışmak doğru karar vermek demek değil: Eğitimde")
print("görülmemiş uzunluktaki 'A ve B ve C ama D' cümlelerinde iki model de yazı turasından çok kötü")
print("(0.135 ve 0.090). İkisi de çoğunluktaki üç yan cümlenin kutbuna uyuyor; 39 parçalık cümleye")
print("sinüs modeli 1.000 olumlu diyor. Uzun cümleye genelleme konum kodlamasından fazlasını istiyor.")

# %% Alıştırma 4: Yama boyutu
# Süre sınırı için küçültüldü: 4.000 eğitim çizimi (tohumlu alt küme), 3 dönem, doğrulama
# kümesinin ilk 2.000 çizimi. Kitaptaki ViT 20.000 çizimde 8 dönem eğitilmişti.
print("=" * 70)
print("Alıştırma 4: Yama boyutu")
QD_KOK = KOK / "bolumler" / "12_dikkat_ve_donusturuculer" / "veri" / "quickdraw"
QD_SINIFLAR = {"circle": "daire", "triangle": "ucgen", "square": "kare", "hexagon": "altigen",
               "octagon": "sekizgen", "star": "yildiz", "line": "cizgi", "zigzag": "zikzak",
               "moon": "hilal", "lightning": "simsek"}
qd_var = all((QD_KOK / f"{s}_3000.npy").exists() for s in QD_SINIFLAR)
if not qd_var:
    print("Quick, Draw! dosyaları bulunamadı (bolumler/12_*/veri/quickdraw); Alıştırma 4 ve 5 atlandı.")
else:
    X_qd = torch.from_numpy(np.concatenate([np.load(QD_KOK / f"{s}_3000.npy") for s in QD_SINIFLAR])
                            ).float().div(255).unsqueeze(1)
    Y_qd = torch.arange(len(QD_SINIFLAR)).repeat_interleave(3000)
    sira_qd = torch.randperm(len(Y_qd), generator=torch.Generator().manual_seed(9))
    e_i, d_i = sira_qd[:20000], sira_qd[20000:25000]           # bölümdeki bölme; teste dokunmuyoruz
    ORT_QD, SS_QD = X_qd[e_i].mean().item(), X_qd[e_i].std().item()
    alt_e = e_i[torch.randperm(20000, generator=torch.Generator().manual_seed(11))[:4000]]
    alt_d = d_i[:2000]
    X_dogr = (X_qd[alt_d] - ORT_QD) / SS_QD
    qd_dogrulama = DataLoader(TensorDataset(X_dogr, Y_qd[alt_d]), batch_size=256)

    class CizimViT(nn.Module):
        """12.8'deki model."""
        def __init__(self, sinif_sayisi, boyut=64, bas=4, katman=4, yama=7):
            super().__init__()
            self.yama_gomme = nn.Conv2d(1, boyut, kernel_size=yama, stride=yama)
            yama_sayisi = (28 // yama) ** 2
            self.cls = nn.Parameter(torch.zeros(1, 1, boyut))
            self.konum = nn.Parameter(torch.randn(1, yama_sayisi + 1, boyut) * 0.02)
            kat = nn.TransformerEncoderLayer(boyut, bas, dim_feedforward=2 * boyut, dropout=0.1,
                                             batch_first=True, norm_first=True)
            self.kodlayici = nn.TransformerEncoder(kat, katman, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(boyut)
            self.cikis = nn.Linear(boyut, sinif_sayisi)

        def gomme(self, x):
            p = self.yama_gomme(x).flatten(2).transpose(1, 2)
            cls = self.cls.expand(len(x), -1, -1)
            return torch.cat([cls, p], dim=1) + self.konum

        def forward(self, x):
            return self.cikis(self.norm(self.kodlayici(self.gomme(x))[:, 0]))

    class CizimCNN(nn.Module):
        """Bölüm 9'daki model."""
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
            return self.siniflandirici(self.havuz(self.oznitelik(x)).flatten(1))

    def rastgele_afin(X, g, derece=15, kaydirma=4):
        """Bölüm 9'daki artırmanın tensör hâli: ±15° döndürme, ±4 piksel kaydırma (ham 0-1 görüntüde)."""
        n = len(X)
        aci = (2 * torch.rand(n, generator=g) - 1) * derece * math.pi / 180
        dx, dy = (torch.randint(-kaydirma, kaydirma + 1, (2, n), generator=g).float() * 2 / 28)
        A = torch.stack([torch.stack([aci.cos(), -aci.sin(), dx], 1),
                         torch.stack([aci.sin(), aci.cos(), dy], 1)], 1)
        izgara = F.affine_grid(A, X.shape, align_corners=False)
        return F.grid_sample(X, izgara, align_corners=False, padding_mode="zeros")   # arka plan 0

    def dogruluk(model, yuk):
        model.eval()
        with torch.no_grad():
            return sum((model(X).argmax(1) == Y).sum().item() for X, Y in yuk) / len(yuk.dataset)

    def cizim_egit(model, donem, artirma=False, adamw=True, tohum=4):
        """Alt kümede eğitir; artırma ham görüntüde yapılır, sonra ölçeklenir. Süreyi de döndürür."""
        g = torch.Generator().manual_seed(tohum)
        iyilestirici = (torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05) if adamw
                        else torch.optim.Adam(model.parameters(), lr=1e-3))
        bas = time.perf_counter()
        for _ in range(donem):
            model.train()
            for parca in torch.randperm(len(alt_e), generator=g).split(64):
                X = X_qd[alt_e[parca]]
                if artirma:
                    X = rastgele_afin(X, g)
                kayip = F.cross_entropy(model((X - ORT_QD) / SS_QD), Y_qd[alt_e[parca]])
                iyilestirici.zero_grad(); kayip.backward(); iyilestirici.step()
        return time.perf_counter() - bas

    print(f"{'yama':>6} {'dizi':>5} {'parametre':>10} {'süre (sn)':>10} {'doğrulama':>10}")
    for yama in (4, 7, 14):
        torch.manual_seed(4)
        vit = CizimViT(len(QD_SINIFLAR), yama=yama)
        sure = cizim_egit(vit, donem=3)
        print(f"{yama:>4}x{yama:<2}{(28 // yama) ** 2 + 1:>5} {sum(p.numel() for p in vit.parameters()):>10}"
              f" {sure:>10.1f} {dogruluk(vit, qd_dogrulama):>10.3f}")
    print("Yorum: Parametre sayısı yamadan az etkileniyor; yalnızca yama gömmesi ve konum vektörleri")
    print("değişiyor (4x4 ile 7x7'de toplam tesadüfen aynı). Süreyi dizi uzunluğu belirliyor: 4x4")
    print("yamada 50 konum, 7x7'de 17, 14x14'te 5; öz-dikkat bütün konum çiftlerine baktığı için 4x4")
    print("yamalı model en yavaşı. Bu kısa eğitimde en iyi doğruluk 14x14 yamada çıktı: Az veriyle büyük")
    print("yamalar kolaylık sağlıyor. Uzun eğitimde sıralama değişebilir; bunu burada ölçmedik.")

# %% Alıştırma 5: Veri artırma ve CNN ile karşılaştırma
# Süre sınırı için küçültüldü: 20 dönem yerine 6 dönem, 4.000 çizimlik aynı alt küme.
# CNN Bölüm 9'daki gibi Adam ile, ViT 12.8'deki gibi AdamW ile eğitiliyor.
if qd_var:
    print("=" * 70)
    print("Alıştırma 5: Veri artırma (6 dönem, 4.000 çizim)")
    sonuc5 = {}
    for ad, sinif, artirma in [("CizimViT", CizimViT, False), ("CizimViT + artırma", CizimViT, True),
                               ("CizimCNN", CizimCNN, False), ("CizimCNN + artırma", CizimCNN, True)]:
        torch.manual_seed(4)
        model = sinif(len(QD_SINIFLAR))
        sure = cizim_egit(model, donem=6, artirma=artirma, adamw=(sinif is CizimViT))
        sonuc5[ad] = dogruluk(model, qd_dogrulama)
        print(f"  {ad:<20} doğrulama {sonuc5[ad]:.3f} | süre {sure:.0f} sn")
    print(f"ViT ile CNN arasındaki fark: artırmasız {sonuc5['CizimCNN'] - sonuc5['CizimViT']:+.3f}, "
          f"artırmalı {sonuc5['CizimCNN + artırma'] - sonuc5['CizimViT + artırma']:+.3f}")
    print("Yorum: Artırma, öteleme ve küçük dönmelere dayanıklılığı veriyle öğretmeye çalışır; ViT'in")
    print("yapısında olmayan önyargının bir kısmını veriye koymak ister. Bu kısa koşuda artırma iki")
    print("modelin doğruluğunu da düşürdü ve fark kapanmadı, tersine açıldı. Artırılmış görevi öğrenmek")
    print("daha çok dönem istiyor; altı dönem buna yetmiyor. Alıştırmanın istediği 20 dönemlik tam")
    print("koşuyu süre sınırı yüzünden yapmadık; sonuç orada farklı çıkabilir.")

# %% Alıştırma 6: "ama" sözcüğünün dikkati ve dikkat karıştırma deneyi
# Konumlu modelin son katmanında öz-dikkati elle hesaplıyoruz; böylece "ama" satırını
# değiştirip modelin tahmininin nasıl değiştiğine bakabiliyoruz.
print("=" * 70)
print("Alıştırma 6: Dikkat bir açıklama mı?")
model6 = modeller["Konumlu, ortalama"]
model6.eval()
son = model6.kodlayici.layers[-1]
BAS = son.self_attn.num_heads


def son_katman_dikkatli(x, karistir=None):
    """Tek cümle için modeli çalıştırır; son katmanda dikkat ağırlıklarını döndürür.
    karistir=(sorgu_konumu, permütasyon) verilirse o sorgunun dikkat satırı karıştırılır."""
    with torch.no_grad():
        h = model6.girdi(x)
        for katman in model6.kodlayici.layers[:-1]:
            h = katman(h)
        n = son.norm1(h)
        boyut = n.shape[-1]
        qkv = n @ son.self_attn.in_proj_weight.T + son.self_attn.in_proj_bias
        q, k, v = (t.view(1, -1, BAS, boyut // BAS).transpose(1, 2) for t in qkv.split(boyut, -1))
        agirlik = (q @ k.transpose(-1, -2) / (boyut // BAS) ** 0.5).softmax(-1)   # [1, baş, L, L]
        if karistir is not None:
            konum, perm = karistir
            agirlik = agirlik.clone()
            agirlik[:, :, konum] = agirlik[:, :, konum][..., perm]
        dikkat = (agirlik @ v).transpose(1, 2).reshape(1, -1, boyut)
        h = h + son.self_attn.out_proj(dikkat)
        h = h + son.linear2(F.relu(son.linear1(son.norm2(h))))
        p = torch.sigmoid(model6.cikis(h.mean(1))).item()
    return p, agirlik[0].mean(0)


ama_idx = [k for k, t in enumerate(dogr_tur) if t == "ama"]
ama_cumleleri = [cumleler[dogr_i[k]] for k in ama_idx]
# Önce elle hesabın modelin kendisiyle aynı sonucu verdiğini doğrulayalım.
x0 = kodla(ama_cumleleri[0])[None]
print("Elle hesap modelle aynı mı?",
      abs(son_katman_dikkatli(x0)[0] - torch.sigmoid(model6(x0, None)).item()) < 1e-5)
sonra, once, degisim, cevrilen = [], [], [], 0
g = torch.Generator().manual_seed(12)
for c in ama_cumleleri:
    x = kodla(c)[None]
    j = parcala(c).index("ama")
    p, agirlik = son_katman_dikkatli(x)
    sonra.append(agirlik[j, j + 1:].sum().item()); once.append(agirlik[j, :j].sum().item())
    for _ in range(10):                                   # 10 rastgele karıştırma
        p_k, _ = son_katman_dikkatli(x, (j, torch.randperm(x.shape[1], generator=g)))
        degisim.append(abs(p_k - p)); cevrilen += (p_k > 0.5) != (p > 0.5)
print(f"{len(ama_cumleleri)} 'ama' cümlesi, son katman (başların ortalaması):")
print(f"  'ama'nın sonraki sözcüklere verdiği toplam ağırlık: ortalama {np.mean(sonra):.2f}")
print(f"  'ama'nın önceki sözcüklere verdiği toplam ağırlık : ortalama {np.mean(once):.2f}")
print(f"  (kalan {1 - np.mean(sonra) - np.mean(once):.2f} 'ama'nın kendisine)")
print(f"'ama' satırı karıştırılınca ({len(degisim)} deneme): olasılıktaki değişim ortalama "
      f"{np.mean(degisim):.3f}, en çok {np.max(degisim):.3f}; kararı değişen {cevrilen} deneme")
print("Yorum: 'Ama' ağırlığının çoğunu kendisinden sonraki sözcüklere veriyor; bu, 'ama'dan sonraki")
print("yargının belirleyici olduğu kuralıyla uyumlu görünüyor. Ama bu satırı karıştırmak tahmini")
print("neredeyse hiç değiştirmiyor: Tek bir satır, iki katman ve dört başlı bir modelde kararın")
print("küçük bir parçası. Jain ve Wallace (2019) gibi biz de dikkat ağırlıklarının kararın nedenini")
print("tek başına göstermediğini görüyoruz; dikkat haritası kanıt değil, bir ipucu olarak okunmalı.")
print(f"Toplam süre: {time.perf_counter() - BASLANGIC:.0f} sn")
