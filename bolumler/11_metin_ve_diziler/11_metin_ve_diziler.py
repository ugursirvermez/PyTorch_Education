# Bölüm 11 — Metin ve diziler: ders geri bildirimlerinde duygu analizi ve haftalık etkinlikten ders bırakma riski
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 14 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.
# Not: 11.1 hücresi kitapta gösterilmez; iki veri üretecini içerir.
# Not: Geri bildirim cümleleri ve haftalık etkinlik dizileri kodla üretilmiştir (sentetik);
#      gerçek öğrencilere ait değildir.

# %% 11.1 Kodla üretilen iki veri seti (kitapta gösterilmez)
import re
from collections import Counter
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.data import DataLoader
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

def etkinlik_uret(n=3000, hafta=20, tohum=11):
    """OULAD'ın yapısına benzeyen haftalık etkinlik dizileri.
    Döndürür: tik [n, hafta], teslim [n, hafta], birakir [n], birakma_haftasi [n] (0'dan sayılır)."""
    g = torch.Generator().manual_seed(tohum)
    r = lambda *b: torch.randn(*b, generator=g)
    ilgi = r(n)
    birakir = torch.rand(n, generator=g) < torch.sigmoid(-1.2 - 1.3 * ilgi)
    W = torch.randint(3, hafta, (n,), generator=g)                  # bırakma haftası
    W = torch.where(birakir, W, torch.full_like(W, hafta))
    t = torch.arange(hafta)
    odev = (t % 4 == 3).float()
    sure = torch.randint(2, 9, (n,), generator=g)                    # sönme kaç hafta sürer
    sonme = ((t[None] - (W - sure)[:, None]).clamp(min=0) / sure[:, None]).clamp(max=1)
    dusus = torch.ones(n, hafta)                                     # geçici düşüşler (hastalık, sınav)
    dus = torch.rand(n, generator=g) < 0.35
    bas = torch.randint(0, hafta - 2, (n,), generator=g)
    for k in range(2):
        dusus[dus, (bas + k)[dus]] = 0.25
    log_lam = 2.6 + 0.6 * ilgi[:, None] + 0.5 * odev + 0.35 * r(n, hafta)
    lam = log_lam.exp() * torch.exp(-2.0 * sonme) * dusus
    aktif = t[None] < W[:, None]
    tik = torch.poisson(lam, generator=g) * aktif
    p_teslim = torch.sigmoid(1.6 + 1.0 * ilgi[:, None] - 2.5 * sonme)
    teslim = (torch.rand(n, hafta, generator=g) < p_teslim).float() * odev * aktif
    return tik, teslim, birakir.float(), W

GERI_BILDIRIM = geri_bildirim_uret()
TIK, TESLIM, BIRAKIR, BIRAKMA_HAFTASI = etkinlik_uret()
print("Geri bildirim:", len(GERI_BILDIRIM), "| etkinlik dizisi:", tuple(TIK.shape))

# %% 11.2 Geri bildirim cümlelerine bakmak
cumleler = [c for c, _, _ in GERI_BILDIRIM]
etiketler = torch.tensor([e for _, e, _ in GERI_BILDIRIM])
turler = [t for _, _, t in GERI_BILDIRIM]
print("Olumlu oranı:", round(etiketler.float().mean().item(), 3))
print("Türler:", dict(Counter(turler)))
for i in [0, 1, 2, 3, 7, 12]:
    print(f"{'olumlu ' if etiketler[i] else 'olumsuz'} | {turler[i]:<11} | {cumleler[i]}")

# %% 11.2 Eğitim, doğrulama ve test kümeleri
g = torch.Generator().manual_seed(0)
sira = torch.randperm(len(cumleler), generator=g).tolist()
egitim_i, dogr_i, test_i = sira[:1000], sira[1000:1250], sira[1250:]
print("Kümeler:", len(egitim_i), len(dogr_i), len(test_i))

# %% 11.3 Türkçe küçük harf ve parçalama
print("Python lower():", "IŞIK İÇİN".lower(), "| uzunluk:", len("İ".lower()))

def turkce_kucuk(metin):
    """Türkçe kurallarla küçük harfe çevirir: I -> ı, İ -> i."""
    return metin.replace("I", "ı").replace("İ", "i").lower()

def parcala(metin):
    """Metni küçük harfli sözcük parçalarına (token) ayırır; noktalamayı atar."""
    return re.findall(r"\w+", turkce_kucuk(metin))

print("turkce_kucuk():  ", turkce_kucuk("IŞIK İÇİN"))
print(parcala(cumleler[3]))

# %% 11.3 Sözlük kurmak
sayac = Counter(p for i in egitim_i for p in parcala(cumleler[i]))
SOZLUK = ["<dolgu>", "<bilinmeyen>"] + sorted(s for s, n in sayac.items() if n >= 2)
SIRA = {s: i for i, s in enumerate(SOZLUK)}
print("Farklı sözcük (eğitim):", len(sayac), "| sözlükte:", len(SOZLUK))
print("En sık 8:", sayac.most_common(8))
print("Bir kez geçenler:", sorted(s for s, n in sayac.items() if n == 1))

def kodla(metin):
    """Metni sözlük sıra numaralarından oluşan bir tensöre çevirir."""
    return torch.tensor([SIRA.get(p, SIRA["<bilinmeyen>"]) for p in parcala(metin)])

print(cumleler[3], "->", kodla(cumleler[3]).tolist())
print(kodla("Ders çok heyecan vericiydi.").tolist())

# %% 11.4 Dolgu ve yığın
def yigin_yap(ornekler):
    """(tensör, etiket) çiftlerini dolgulu bir yığına ve uzunluklara çevirir."""
    diziler, ets = zip(*ornekler)
    uzunluk = torch.tensor([len(d) for d in diziler])
    x = pad_sequence(diziler, batch_first=True, padding_value=SIRA["<dolgu>"])
    return x, uzunluk, torch.tensor(ets)

def kume(indeksler):
    return [(kodla(cumleler[i]), etiketler[i].item()) for i in indeksler]

egitim_yuk = DataLoader(kume(egitim_i), batch_size=32, shuffle=True,
                        collate_fn=yigin_yap, generator=torch.Generator().manual_seed(1))
dogr_yuk = DataLoader(kume(dogr_i), batch_size=250, collate_fn=yigin_yap)
x, uzunluk, y = next(iter(egitim_yuk))
print("x:", tuple(x.shape), "| uzunluklar:", uzunluk[:6].tolist(), "| y:", y[:6].tolist())
print(x[:3])

# %% 11.5 Gömme katmanı
torch.manual_seed(0)
gomme = nn.Embedding(len(SOZLUK), 4, padding_idx=0)
print(gomme(x[:2]).shape)
print(gomme.weight[0], gomme.weight[2])

# %% 11.5 Sözcük torbası modeli
class TorbaModeli(nn.Module):
    """Sözcük gömmelerinin ortalamasından duygu kestirir; sözcük sırasını görmez."""
    def __init__(self, sozluk_boyu, gomme_boyu=32):
        super().__init__()
        self.torba = nn.EmbeddingBag(sozluk_boyu, gomme_boyu, mode="mean", padding_idx=0)
        self.cikis = nn.Linear(gomme_boyu, 1)
    def forward(self, x, uzunluk):
        return self.cikis(self.torba(x)).squeeze(1)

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

torch.manual_seed(2)
torba = TorbaModeli(len(SOZLUK))
egit(torba, egitim_yuk)
dogr_y = etiketler[dogr_i]
print(f"Torba modeli, doğrulama doğruluğu: {(tahminler(torba, dogr_yuk) == dogr_y).float().mean():.3f}")

# %% 11.6 Tekrarlayan ağın içine bakmak
torch.manual_seed(0)
rnn = nn.RNN(input_size=4, hidden_size=3, batch_first=True)
girdi = torch.randn(1, 5, 4)                    # 1 cümle, 5 adım, 4 boyutlu gömme
cikti, h_son = rnn(girdi)
print("çıktı:", tuple(cikti.shape), "| son gizli durum:", tuple(h_son.shape))

h = torch.zeros(3)
for t in range(5):                                # aynı hesap, adım adım
    h = torch.tanh(rnn.weight_ih_l0 @ girdi[0, t] + rnn.bias_ih_l0
                   + rnn.weight_hh_l0 @ h + rnn.bias_hh_l0)
print("elle:", h.detach().numpy().round(4))
print("nn.RNN:", h_son[0, 0].detach().numpy().round(4))

# %% 11.7 LSTM sınıflandırıcı
class DuyguLSTM(nn.Module):
    """Sözcükleri sırayla okuyan LSTM; son gizli durumdan duygu kestirir."""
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
print(f"LSTM, doğrulama doğruluğu: {(tahminler(lstm, dogr_yuk) == dogr_y).float().mean():.3f}")
print("Parametre sayısı: torba", sum(p.numel() for p in torba.parameters()),
      "| LSTM", sum(p.numel() for p in lstm.parameters()))

# %% 11.8 Hatalar nerede
dogr_tur = [turler[i] for i in dogr_i]
TURLER = ["basit", "olumsuzlama", "ve", "ama"]
sonuc = {}
for ad, model in [("Torba", torba), ("LSTM", lstm)]:
    dogru = (tahminler(model, dogr_yuk) == dogr_y).float()
    sonuc[ad] = [dogru[[k for k, t in enumerate(dogr_tur) if t == tur]].mean().item() for tur in TURLER]
print(f"{'':6}" + "".join(f"{t:>13}" for t in TURLER))
for ad, d in sonuc.items():
    print(f"{ad:6}" + "".join(f"{v:13.3f}" for v in d))
print("Örnek sayısı:", [dogr_tur.count(t) for t in TURLER])
fig, ax = plt.subplots(figsize=(5.6, 3.2))
for j, (ad, d) in enumerate(sonuc.items()):
    ax.bar([k + 0.38 * j for k in range(4)], d, width=0.38, label=ad)
ax.set_xticks([k + 0.19 for k in range(4)], TURLER); ax.set_ylim(0, 1.05)
ax.set_ylabel("Doğrulama doğruluğu"); ax.legend(loc="lower left")
fig.tight_layout()
fig.savefig("sekil_11_1_cumle_turleri.png", dpi=150)
plt.close(fig)

# %% 11.8 Kendi cümlelerimizle denemek
DENEME = ["Örnekler çok faydalıydı.", "Ödevler hiç zor değildi.",
          "Anlatım açıktı ama sınav çok karışıktı.", "Sınav çok karışıktı ama anlatım açıktı.",
          "Laboratuvar dersleri harikaydı."]
x_d = [kodla(c) for c in DENEME]
paket = yigin_yap([(k, 0) for k in x_d])
for ad, model in [("Torba", torba), ("LSTM", lstm)]:
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(paket[0], paket[1]))
    print(ad, [round(v, 2) for v in p.tolist()])

# %% 11.9 Haftalık etkinlik dizileri
print("Öğrenci:", TIK.shape[0], "| hafta:", TIK.shape[1], "| bırakan oranı:", round(BIRAKIR.mean().item(), 3))
print("Bir öğrencinin ilk 8 haftası, tık:", TIK[0, :8].int().tolist(), "teslim:", TESLIM[0, :8].int().tolist())
ODEV = (torch.arange(20) % 4 == 3).float()
X_dizi = torch.stack([torch.log1p(TIK), TESLIM, ODEV.expand_as(TIK)], dim=2)
print("X_dizi:", tuple(X_dizi.shape))
g = torch.Generator().manual_seed(3)
s = torch.randperm(len(BIRAKIR), generator=g)
d_egitim, d_dogr, d_test = s[:1800], s[1800:2400], s[2400:]
ort, ss = X_dizi[d_egitim, :, 0].mean(), X_dizi[d_egitim, :, 0].std()
X_dizi[:, :, 0] = (X_dizi[:, :, 0] - ort) / ss
fig, eksen = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for e, deger, baslik in [(eksen[0], 0, "Dersi sürdürenler"), (eksen[1], 1, "Dersi bırakanlar")]:
    for i in (BIRAKIR == deger).nonzero()[:6, 0]:
        e.plot(range(1, 21), torch.log1p(TIK[i]), alpha=0.8)
    e.set_title(baslik, fontsize=10); e.set_xlabel("Hafta")
eksen[0].set_ylabel("log(1 + haftalık tık)")
fig.tight_layout()
fig.savefig("sekil_11_2_etkinlik.png", dpi=150)
plt.close(fig)

# %% 11.10 Her hafta tahmin eden LSTM
class ErkenUyariLSTM(nn.Module):
    """Her haftanın sonunda o haftaya kadar okuduklarından bırakma riskini kestirir."""
    def __init__(self, girdi_boyu=3, gizli_boyu=32):
        super().__init__()
        self.lstm = nn.LSTM(girdi_boyu, gizli_boyu, batch_first=True)
        self.cikis = nn.Linear(gizli_boyu, 1)
    def forward(self, x):
        h, _ = self.lstm(x)                       # [yığın, hafta, gizli]
        return self.cikis(h).squeeze(2)           # [yığın, hafta]

def aktif_maske(idx):
    """O haftanın sonunda hâlâ derste olan öğrenciler için 1."""
    return (torch.arange(20)[None] < BIRAKMA_HAFTASI[idx, None]).float()

print("Maske, bırakan bir öğrenci:", aktif_maske(BIRAKIR.nonzero()[0])[0].int().tolist())

# %% 11.10 Maskeli kayıpla eğitmek
torch.manual_seed(4)
uyari = ErkenUyariLSTM()
iyilestirici = torch.optim.Adam(uyari.parameters(), lr=3e-3)
kayip_fn = nn.BCEWithLogitsLoss(reduction="none")
yuk = DataLoader(d_egitim, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(5))
for donem in range(40):
    uyari.train()
    for idx in yuk:
        logit = uyari(X_dizi[idx])
        hedef = BIRAKIR[idx, None].expand_as(logit)
        maske = aktif_maske(idx)
        kayip = (kayip_fn(logit, hedef) * maske).sum() / maske.sum()
        iyilestirici.zero_grad(); kayip.backward(); iyilestirici.step()
uyari.eval()
with torch.no_grad():
    logit = uyari(X_dizi[d_dogr]); maske = aktif_maske(d_dogr)
    kayip = (kayip_fn(logit, BIRAKIR[d_dogr, None].expand_as(logit)) * maske).sum() / maske.sum()
print(f"Doğrulama kümesinde maskeli kayıp: {kayip.item():.3f}")

# %% 11.11 Erken uyarı: hafta hafta F1
def f1(gercek, tahmin):
    dp = ((tahmin == 1) & (gercek == 1)).sum().item()
    return 2 * dp / max((tahmin == 1).sum().item() + (gercek == 1).sum().item(), 1)

def ozet(idx, hafta):
    """İlk 'hafta' haftanın sırasız özeti: ortalama etkinlik ve teslim oranı."""
    x = X_dizi[idx, :hafta]
    return torch.stack([x[:, :, 0].mean(1), x[:, :, 1].sum(1) / x[:, :, 2].sum(1).clamp(min=1)], 1)

def ozet_modeli(hafta):
    """İki özet sütunuyla lojistik regresyon (Bölüm 7)."""
    torch.manual_seed(6)
    m = nn.Linear(2, 1); opt = torch.optim.Adam(m.parameters(), lr=0.05)
    aktif = d_egitim[aktif_maske(d_egitim)[:, hafta - 1] == 1]
    for _ in range(300):
        kayip = nn.functional.binary_cross_entropy_with_logits(m(ozet(aktif, hafta)).squeeze(1), BIRAKIR[aktif])
        opt.zero_grad(); kayip.backward(); opt.step()
    return m

# %% 11.11 İki yöntemi karşılaştırmak
HAFTALAR = list(range(2, 17, 2))
uyari.eval()
with torch.no_grad():
    lstm_p = uyari(X_dizi[d_dogr]) > 0
sonuc_f1 = {"Özet + lojistik": [], "LSTM": []}
for k in HAFTALAR:
    aktif = aktif_maske(d_dogr)[:, k - 1] == 1
    gercek = BIRAKIR[d_dogr][aktif]
    m = ozet_modeli(k)
    with torch.no_grad():
        oz = m(ozet(d_dogr[aktif], k)).squeeze(1) > 0
    sonuc_f1["Özet + lojistik"].append(f1(gercek, oz.long()))
    sonuc_f1["LSTM"].append(f1(gercek, lstm_p[aktif, k - 1].long()))
print("Hafta:          " + "".join(f"{k:>6}" for k in HAFTALAR))
for ad, d in sonuc_f1.items():
    print(f"{ad:<16}" + "".join(f"{v:6.2f}" for v in d))
fig, ax = plt.subplots(figsize=(5.6, 3.4))
for (ad, d), isaret in zip(sonuc_f1.items(), "os"):
    ax.plot(HAFTALAR, d, marker=isaret, label=ad)
ax.set_xlabel("Gözlenen hafta sayısı"); ax.set_ylabel("F1 (bırakma, doğrulama)")
ax.set_ylim(0, 1); ax.legend()
fig.tight_layout()
fig.savefig("sekil_11_3_erken_uyari.png", dpi=150)
plt.close(fig)

# %% 11.12 Test kümeleri
test_yuk = DataLoader(kume(test_i), batch_size=250, collate_fn=yigin_yap)
print(f"Duygu, LSTM, test doğruluğu: {(tahminler(lstm, test_yuk) == etiketler[test_i]).float().mean():.3f}")
with torch.no_grad():
    p_test = uyari(X_dizi[d_test]) > 0
for k in (6, 10):
    aktif = aktif_maske(d_test)[:, k - 1] == 1
    print(f"Erken uyarı, {k}. hafta, test F1: {f1(BIRAKIR[d_test][aktif], p_test[aktif, k - 1].long()):.2f}"
          f" ({aktif.sum().item()} öğrenci)")
