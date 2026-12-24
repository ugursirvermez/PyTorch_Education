# Bölüm 12 — Dikkat ve dönüştürücüler: geri bildirimler ve çizimler için dönüştürücü
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 15 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.
# Not: 12.1 hücresi kitapta gösterilmez; Bölüm 11'in geri bildirim üretecini ve veri hattını,
#      Bölüm 9'un Quick, Draw! alt kümesini aynı tohumlarla yeniden kurar.
# Not: Geri bildirim cümleleri kodla üretilmiştir (sentetik). Quick, Draw! verisi Google'ındır
#      (CC BY 4.0) ve depoya konmaz; 12.1 hücresi indirir.

# %% 12.1 Bölüm 11 ve Bölüm 9'un veri hatları (kitapta gösterilmez)
import io, re, urllib.parse, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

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
    """İstenen kutupta (1 olumlu, 0 olumsuz) tek bir yan cümle kurar."""
    konu = _sec(KONULAR, g)
    if torch.rand(1, generator=g).item() < olumsuzlama_olasiligi:     # "X değildi" kutbu çevirir
        sifat = _sec(OLUMSUZ if kutup == 1 else OLUMLU, g)[0]
        zarf = _sec(["hiç ", ""] if kutup == 1 else ["pek ", ""], g)
        return f"{konu} {zarf}{sifat} değildi", True
    sifat = _sec(OLUMLU if kutup == 1 else OLUMSUZ, g)[1]
    return f"{konu} {_sec(['çok ', 'oldukça ', 'biraz ', '', ''], g)}{sifat}", False

def _buyuk_harfle(s):
    return {"i": "İ", "ı": "I"}.get(s[0], s[0].upper()) + s[1:]

def geri_bildirim_uret(n=1500, tohum=5, gurultu=0.03, ascii_orani=0.1):
    """Kodla üretilmiş Türkçe ders geri bildirimleri: (cümle, etiket, tür) üçlüleri."""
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

# Bölüm 11: cümleler, kümeler, sözlük, yükleyiciler, eğitim işlevleri, LSTM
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

egitim_yuk = DataLoader(kume(egitim_i), batch_size=32, shuffle=True,
                        collate_fn=yigin_yap, generator=torch.Generator().manual_seed(1))
dogr_yuk = DataLoader(kume(dogr_i), batch_size=250, collate_fn=yigin_yap)
test_yuk = DataLoader(kume(test_i), batch_size=250, collate_fn=yigin_yap)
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

class DuyguLSTM(nn.Module):
    def __init__(self, sozluk_boyu, gomme_boyu=32, gizli_boyu=64):
        super().__init__()
        self.gomme = nn.Embedding(sozluk_boyu, gomme_boyu, padding_idx=0)
        self.lstm = nn.LSTM(gomme_boyu, gizli_boyu, batch_first=True)
        self.cikis = nn.Linear(gizli_boyu, 1)
    def forward(self, x, uzunluk):
        paket = pack_padded_sequence(self.gomme(x), uzunluk, batch_first=True,
                                     enforce_sorted=False)
        _, (h_son, _) = self.lstm(paket)
        return self.cikis(h_son[-1]).squeeze(1)

torch.manual_seed(2)
lstm = DuyguLSTM(len(SOZLUK))
egit(lstm, egitim_yuk)

# Bölüm 9: Quick, Draw! alt kümesi, aynı bölme ve ölçekleme
QD_ADRES = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
QD_KOK = Path("veri/quickdraw")
QD_SINIFLAR = {"circle": "daire", "triangle": "ucgen", "square": "kare", "hexagon": "altigen",
               "octagon": "sekizgen", "star": "yildiz", "line": "cizgi", "zigzag": "zikzak",
               "moon": "hilal", "lightning": "simsek"}

def quickdraw_indir(sinif, adet=3000):
    hedef = QD_KOK / f"{sinif}_{adet}.npy"
    if not hedef.exists():
        QD_KOK.mkdir(parents=True, exist_ok=True)
        bayt_sayisi = 1024 + 28 * 28 * adet
        istek = urllib.request.Request(QD_ADRES + urllib.parse.quote(sinif) + ".npy",
                                       headers={"Range": f"bytes=0-{bayt_sayisi - 1}"})
        akim = io.BytesIO(urllib.request.urlopen(istek, timeout=60).read())
        np.lib.format.read_magic(akim)
        np.lib.format.read_array_header_1_0(akim)
        dizi = np.frombuffer(akim.read(28 * 28 * adet), dtype=np.uint8)
        np.save(hedef, dizi.reshape(adet, 28, 28))
    return np.load(hedef)

X_qd = torch.from_numpy(np.concatenate([quickdraw_indir(s) for s in QD_SINIFLAR])).float().div(255).unsqueeze(1)
Y_qd = torch.arange(len(QD_SINIFLAR)).repeat_interleave(3000)
sira_qd = torch.randperm(len(Y_qd), generator=torch.Generator().manual_seed(9))
e_i, d_i, t_i = sira_qd[:20000], sira_qd[20000:25000], sira_qd[25000:]
ORT_QD, SS_QD = X_qd[e_i].mean().item(), X_qd[e_i].std().item()
normal = lambda X: (X - ORT_QD) / SS_QD
qd_egitim = DataLoader(TensorDataset(normal(X_qd[e_i]), Y_qd[e_i]), batch_size=64,
                       shuffle=True, generator=torch.Generator().manual_seed(2))
qd_dogrulama = DataLoader(TensorDataset(normal(X_qd[d_i]), Y_qd[d_i]), batch_size=256)
qd_test = DataLoader(TensorDataset(normal(X_qd[t_i]), Y_qd[t_i]), batch_size=256)
print("Cümle:", len(cumleler), "| sözlük:", len(SOZLUK), "| çizim:", tuple(X_qd.shape),
      f"| LSTM doğrulama: {(tahminler(lstm, dogr_yuk) == dogr_y).float().mean():.3f}")


class CizimCNN(nn.Module):
    """Bölüm 9'daki model: üç evrişim bloğu, küresel ortalama havuzlama, doğrusal katman."""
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

# %% 12.2 Dikkat: ağırlıklı bir ortalama
torch.manual_seed(0)
Q = torch.randn(1, 2, 4)                  # 2 sorgu (query)
K = torch.randn(1, 5, 4)                  # 5 anahtar (key)
V = torch.randn(1, 5, 3)                  # 5 değer (value)
skor = Q @ K.transpose(1, 2) / K.shape[-1] ** 0.5       # [1, 2, 5]
agirlik = skor.softmax(dim=-1)
cikti = agirlik @ V                                     # [1, 2, 3]
print("Ağırlıklar:\n", agirlik[0].numpy().round(2))
print("Satır toplamları:", agirlik[0].sum(-1).numpy().round(3))
print("Çıktı:", tuple(cikti.shape), "| hazır işlevle aynı mı?",
      torch.allclose(cikti, F.scaled_dot_product_attention(Q, K, V), atol=1e-6))

# %% 12.3 Öz-dikkat ve dolgu maskesi
class OzDikkat(nn.Module):
    """Tek başlı öz-dikkat: sorgu, anahtar ve değer aynı diziden üretilir."""
    def __init__(self, boyut):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(boyut, boyut) for _ in range(3))
    def forward(self, h, gercek):                       # gercek: [yığın, uzunluk], dolgu False
        skor = self.q(h) @ self.k(h).transpose(1, 2) / h.shape[-1] ** 0.5
        skor = skor.masked_fill(~gercek[:, None, :], float("-inf"))
        agirlik = skor.softmax(dim=-1)
        return agirlik @ self.v(h), agirlik

x, uzunluk, _ = next(iter(dogr_yuk))
torch.manual_seed(0)
gomme = nn.Embedding(len(SOZLUK), 8, padding_idx=0)
oz = OzDikkat(8)
cikti, agirlik = oz(gomme(x[:4]), x[:4] != 0)
print("Girdi:", tuple(x[:4].shape), "| çıktı:", tuple(cikti.shape), "| ağırlık:", tuple(agirlik.shape))
print("İlk cümlenin uzunluğu:", uzunluk[0].item(), "| ilk sözcüğün ağırlıkları:",
      agirlik[0, 0].detach().numpy().round(2))

# %% 12.4 Sıra bilgisi nerede?
karis = torch.randperm(5, generator=torch.Generator().manual_seed(1))
h = gomme(x[:1, :5])                                    # ilk cümlenin ilk 5 parçası
tam = torch.ones(1, 5, dtype=torch.bool)
c1, _ = oz(h, tam)
c2, _ = oz(h[:, karis], tam)
print("Karıştırma:", karis.tolist())
print("Çıktı da aynı biçimde karıştı mı?", torch.allclose(c1[:, karis], c2, atol=1e-6))
print("Ortalamaları aynı mı?", torch.allclose(c1.mean(1), c2.mean(1), atol=1e-6))

konum = nn.Embedding(32, 8)                             # her sıra numarasına bir vektör
konumlu = lambda h: h + konum(torch.arange(h.shape[1]))
c1, _ = oz(konumlu(h), tam)
c2, _ = oz(konumlu(h[:, karis]), tam)
print("Konum eklenince ortalamalar aynı mı?", torch.allclose(c1.mean(1), c2.mean(1), atol=1e-6))

# %% 12.5 Çok başlı dikkat
torch.manual_seed(0)
cok_basli = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)
h = gomme(x[:4])
cikti, agirlik = cok_basli(h, h, h, key_padding_mask=(x[:4] == 0),
                           need_weights=True, average_attn_weights=False)
print("Çıktı:", tuple(cikti.shape), "| ağırlık [yığın, baş, sorgu, anahtar]:", tuple(agirlik.shape))
print("Parametre:", sum(p.numel() for p in cok_basli.parameters()),
      "| her başın boyutu:", 8 // 2)
print("İlk cümle, iki başın ilk sözcük ağırlıkları:\n", agirlik[0, :, 0].detach().numpy().round(2))

# %% 12.6 Dönüştürücü kodlayıcı ile duygu
class DuyguDonusturucu(nn.Module):
    """Gömme + konum + dönüştürücü kodlayıcı; gerçek parçaların ortalamasından duygu kestirir."""
    def __init__(self, sozluk_boyu, boyut=32, bas=4, katman=2, konum_kullan=True):
        super().__init__()
        self.gomme = nn.Embedding(sozluk_boyu, boyut, padding_idx=0)
        self.konum = nn.Embedding(32, boyut) if konum_kullan else None
        tek = nn.TransformerEncoderLayer(boyut, bas, dim_feedforward=2 * boyut, dropout=0.1,
                                         batch_first=True, norm_first=True)
        self.kodlayici = nn.TransformerEncoder(tek, katman, enable_nested_tensor=False)
        self.cikis = nn.Linear(boyut, 1)

    def forward(self, x, uzunluk):
        h = self.gomme(x)
        if self.konum is not None:
            h = h + self.konum(torch.arange(x.shape[1]))
        gercek = x != 0
        h = self.kodlayici(h, src_key_padding_mask=~gercek)
        ozet = (h * gercek[..., None]).sum(1) / gercek.sum(1, keepdim=True)
        return self.cikis(ozet).squeeze(1)

# %% 12.6 Konumlu ve konumsuz dönüştürücüyü eğitmek
modeller = {}
for ad, konum_kullan in [("Konumsuz", False), ("Konumlu", True)]:
    torch.manual_seed(2)
    modeller[ad] = DuyguDonusturucu(len(SOZLUK), konum_kullan=konum_kullan)
    egit(modeller[ad], egitim_yuk)
modeller["LSTM (Bölüm 11)"] = lstm
for ad, m in modeller.items():
    print(f"{ad:<16} doğruluk {(tahminler(m, dogr_yuk) == dogr_y).float().mean():.3f}"
          f" | parametre {sum(p.numel() for p in m.parameters())}")

# %% 12.6 Cümle türüne göre doğruluk
sonuc = {ad: ture_gore(m) for ad, m in modeller.items()}
print(f"{'':16}" + "".join(f"{t:>13}" for t in TURLER))
for ad, d in sonuc.items():
    print(f"{ad:<16}" + "".join(f"{v:13.3f}" for v in d))
fig, ax = plt.subplots(figsize=(6.0, 3.2))
for j, (ad, d) in enumerate(sonuc.items()):
    ax.bar([k + 0.27 * j for k in range(4)], d, width=0.27, label=ad)
ax.set_xticks([k + 0.27 for k in range(4)], TURLER); ax.set_ylim(0, 1.05)
ax.set_ylabel("Doğrulama doğruluğu")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig("sekil_12_1_cumle_turleri.png", dpi=150)
plt.close(fig)

# %% 12.7 Dikkat ağırlıklarına bakmak
def ilk_katman_dikkati(model, metin):
    """Kodlayıcının ilk katmanında, başların ortalaması alınmış dikkat ağırlıkları."""
    x = kodla(metin)[None]
    h = model.gomme(x) + model.konum(torch.arange(x.shape[1]))
    katman = model.kodlayici.layers[0]
    model.eval()
    with torch.no_grad():
        n = katman.norm1(h)
        _, agirlik = katman.self_attn(n, n, n, need_weights=True, average_attn_weights=True)
    return parcala(metin), agirlik[0]

donusturucu = modeller["Konumlu"]
parcalar, agirlik = ilk_katman_dikkati(donusturucu, "Anlatım açıktı ama sınav çok karışıktı.")
print("Parçalar:", parcalar)
print("'ama' sözcüğünün dikkati:", agirlik[parcalar.index("ama")].numpy().round(2))
model_p = torch.sigmoid(donusturucu(kodla("Anlatım açıktı ama sınav çok karışıktı.")[None], None))
print(f"Olumlu olasılığı: {model_p.item():.2f}")

# %% 12.7 Dikkat haritası
fig, ax = plt.subplots(figsize=(4.2, 3.6))
ax.imshow(agirlik, cmap="Blues")
ax.set_xticks(range(len(parcalar)), parcalar, rotation=60, fontsize=8)
ax.set_yticks(range(len(parcalar)), parcalar, fontsize=8)
ax.set_xlabel("anahtar (bakılan)"); ax.set_ylabel("sorgu (bakan)")
fig.tight_layout()
fig.savefig("sekil_12_2_dikkat.png", dpi=150)
plt.close(fig)

# %% 12.8 Görüntüyü yamalara bölmek
x = next(iter(qd_dogrulama))[0][:8]                    # 8 çizim, (8, 1, 28, 28)
yamalar = F.unfold(x, kernel_size=7, stride=7)        # (8, 49, 16): 16 yama, her biri 7×7
print("Çizim:", tuple(x.shape), "→ yamalar:", tuple(yamalar.transpose(1, 2).shape))
torch.manual_seed(0)
yama_gomme = nn.Conv2d(1, 64, kernel_size=7, stride=7)
gomulu = yama_gomme(x).flatten(2).transpose(1, 2)     # (8, 16, 64)
dogrusal = yamalar.transpose(1, 2) @ yama_gomme.weight.view(64, -1).T + yama_gomme.bias
print("Gömülü yamalar:", tuple(gomulu.shape))
print("Evrişim = yamala + doğrusal katman:", torch.allclose(gomulu, dogrusal, atol=1e-5))

# %% 12.9 CizimViT
class CizimViT(nn.Module):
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
        p = self.yama_gomme(x).flatten(2).transpose(1, 2)            # (B, 16, boyut)
        cls = self.cls.expand(len(x), -1, -1)
        return torch.cat([cls, p], dim=1) + self.konum                # (B, 17, boyut)

    def forward(self, x):
        h = self.kodlayici(self.gomme(x))
        return self.cikis(self.norm(h[:, 0]))                         # yalnızca CLS jetonu

# %% 12.9 Parametre sayıları
vit = CizimViT(sinif_sayisi=len(QD_SINIFLAR))
cnn = CizimCNN(sinif_sayisi=len(QD_SINIFLAR))
for ad, m in [("CizimViT", vit), ("CizimCNN (Bölüm 9)", cnn)]:
    print(f"{ad:>18}: {sum(p.numel() for p in m.parameters())} parametre")

# %% 12.9 CizimViT'i eğitmek
def egit_sinif(model, yuk, iyilestirici):
    model.train()
    for X, Y in yuk:
        kayip = F.cross_entropy(model(X), Y)
        iyilestirici.zero_grad(); kayip.backward(); iyilestirici.step()

def dogruluk(model, yuk):
    model.eval()
    with torch.no_grad():
        dogru = sum((model(X).argmax(1) == Y).sum().item() for X, Y in yuk)
    return dogru / len(yuk.dataset)

torch.manual_seed(4)
vit = CizimViT(sinif_sayisi=len(QD_SINIFLAR))
iyilestirici = torch.optim.AdamW(vit.parameters(), lr=1e-3, weight_decay=0.05)
for donem in range(1, 9):
    egit_sinif(vit, qd_egitim, iyilestirici)
    if donem % 2 == 0:
        print(f"Dönem {donem}: doğrulama doğruluğu {dogruluk(vit, qd_dogrulama):.3f}")

# %% 12.10 CLS jetonu çizimin neresine bakıyor?
def cls_dikkati(model, x):
    """Son katmanda CLS jetonunun 16 yamaya verdiği dikkat, başların ortalaması."""
    model.eval()
    with torch.no_grad():
        h = model.gomme(x)
        for katman in model.kodlayici.layers[:-1]:
            h = katman(h)
        son = model.kodlayici.layers[-1]
        n = son.norm1(h)
        _, agirlik = son.self_attn(n, n, n, need_weights=True, average_attn_weights=True)
    return agirlik[:, 0, 1:].reshape(-1, 4, 4)

X_d, Y_d = qd_dogrulama.dataset.tensors
ornek = [int((Y_d == s).nonzero()[0]) for s in range(0, 10, 2)]   # beş sınıftan birer çizim
harita = cls_dikkati(vit, X_d[ornek])
print("Her haritanın toplamı:", harita.sum((1, 2)).numpy().round(2))
print("En çok bakılan yama (satır, sütun):",
      [divmod(int(h.argmax()), 4) for h in harita])

# %% 12.10 Dikkat haritaları şekli
fig, eksen = plt.subplots(2, 5, figsize=(8.0, 3.4))
adlar = ["daire", "üçgen", "kare", "altıgen", "sekizgen",      # QD_SINIFLAR sırasıyla,
         "yıldız", "çizgi", "zikzak", "hilal", "şimşek"]       # Türkçe harflerle
for j, i in enumerate(ornek):
    eksen[0, j].imshow(X_qd[d_i[i], 0], cmap="gray_r")
    eksen[0, j].set_title(adlar[Y_d[i]], fontsize=9)
    eksen[1, j].imshow(X_qd[d_i[i], 0], cmap="gray_r")
    eksen[1, j].imshow(harita[j].repeat_interleave(7, 0).repeat_interleave(7, 1),
                       cmap="Reds", alpha=0.55)
for e in eksen.flat:
    e.axis("off")
fig.tight_layout()
fig.savefig("sekil_12_3_cls_dikkati.png", dpi=150)
plt.close(fig)

# %% 12.11 Saklanan test kümeleri
test_y = torch.cat([y for _, _, y in test_yuk])
for ad in ["Konumlu", "LSTM (Bölüm 11)"]:
    dogru = (tahminler(modeller[ad], test_yuk) == test_y).float().mean().item()
    print(f"Duygu, {ad:<16}: test doğruluğu {dogru:.3f}")
print(f"Quick, Draw!, CizimViT        : test doğruluğu {dogruluk(vit, qd_test):.3f}")
