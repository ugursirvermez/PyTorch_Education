# Bölüm 11 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Bölüm 11'in betiği içe aktarıldığında her şeyi çalıştırdığı için gereken işlevler
#      buraya kopyalandı. Veri setleri bölümdeki gibi kodla üretilir (sentetik).
# Not: Çalıştırmak için deponun kökünde: python3 cozumler/bolum11_cozumler.py
# Not: Alıştırma 6 (gerçek OULAD verisi) internet gerektirdiği için burada çözülmedi.

# %% Hazırlık: bölümün veri üreteçleri ve yardımcı işlevleri
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    """OULAD'ın yapısına benzeyen haftalık etkinlik dizileri (Bölüm 11.1)."""
    g = torch.Generator().manual_seed(tohum)
    r = lambda *b: torch.randn(*b, generator=g)
    ilgi = r(n)
    birakir = torch.rand(n, generator=g) < torch.sigmoid(-1.2 - 1.3 * ilgi)
    W = torch.randint(3, hafta, (n,), generator=g)
    W = torch.where(birakir, W, torch.full_like(W, hafta))
    t = torch.arange(hafta)
    odev = (t % 4 == 3).float()
    sure = torch.randint(2, 9, (n,), generator=g)
    sonme = ((t[None] - (W - sure)[:, None]).clamp(min=0) / sure[:, None]).clamp(max=1)
    dusus = torch.ones(n, hafta)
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


def turkce_kucuk(metin):
    """Türkçe kurallarla küçük harfe çevirir: I -> ı, İ -> i."""
    return metin.replace("I", "ı").replace("İ", "i").lower()


def parcala(metin):
    """Bölümdeki sözcük parçalayıcı."""
    return re.findall(r"\w+", turkce_kucuk(metin))


# Kümeler bütün alıştırmalarda bölümdeki gibi aynı tohumla ayrılır (1.000/250/250).
SIRA_KUME = torch.randperm(1500, generator=torch.Generator().manual_seed(0)).tolist()
EGITIM_I, DOGR_I, TEST_I = SIRA_KUME[:1000], SIRA_KUME[1000:1250], SIRA_KUME[1250:]
TURLER = ["basit", "olumsuzlama", "ve", "ama"]


class MetinHatti:
    """Bir veri seti ve bir parçalayıcı için sözlük, kodlama ve yükleyicileri bir arada tutar."""

    def __init__(self, veri, parcalayici=parcala):
        self.cumleler = [c for c, _, _ in veri]
        self.etiketler = torch.tensor([e for _, e, _ in veri])
        self.turler = [t for _, _, t in veri]
        self.parcala = parcalayici
        sayac = Counter(p for i in EGITIM_I for p in self.parcala(self.cumleler[i]))
        self.sozluk = ["<dolgu>", "<bilinmeyen>"] + sorted(s for s, n in sayac.items() if n >= 2)
        self.sira = {s: i for i, s in enumerate(self.sozluk)}
        self.dogr_y = self.etiketler[DOGR_I]
        self.dogr_tur = [self.turler[i] for i in DOGR_I]
        self.dogr_yuk = DataLoader(self.kume(DOGR_I), batch_size=250, collate_fn=self.yigin_yap)

    def kodla(self, metin):
        return torch.tensor([self.sira.get(p, 1) for p in self.parcala(metin)])

    def yigin_yap(self, ornekler):
        diziler, ets = zip(*ornekler)
        uzunluk = torch.tensor([len(d) for d in diziler])
        return pad_sequence(diziler, batch_first=True, padding_value=0), uzunluk, torch.tensor(ets)

    def kume(self, indeksler):
        return [(self.kodla(self.cumleler[i]), self.etiketler[i].item()) for i in indeksler]

    def egitim_yukleyici(self, kitaptaki_gibi=False):
        """Tohumlu eğitim yükleyicisi. kitaptaki_gibi=True, 11.4'teki gibi bir yığını önceden çeker."""
        yuk = DataLoader(self.kume(EGITIM_I), batch_size=32, shuffle=True,
                         collate_fn=self.yigin_yap, generator=torch.Generator().manual_seed(1))
        if kitaptaki_gibi:
            next(iter(yuk))            # 11.4'teki hücre bir yığını gösterip karıştırıcıyı ilerletir
        return yuk

    def dogruluk(self, model):
        return (tahminler(model, self.dogr_yuk) == self.dogr_y).float().mean().item()

    def ture_gore(self, model):
        dogru = (tahminler(model, self.dogr_yuk) == self.dogr_y).float()
        return [dogru[[k for k, t in enumerate(self.dogr_tur) if t == tur]].mean().item()
                for tur in TURLER]

    def olasiliklar(self, model, metinler):
        x, u, _ = self.yigin_yap([(self.kodla(c), 0) for c in metinler])
        model.eval()
        with torch.no_grad():
            return [round(v, 2) for v in torch.sigmoid(model(x, u)).tolist()]


class TorbaModeli(nn.Module):
    """Sözcük gömmelerinin ortalamasından duygu kestirir; sözcük sırasını görmez."""
    def __init__(self, sozluk_boyu, gomme_boyu=32):
        super().__init__()
        self.torba = nn.EmbeddingBag(sozluk_boyu, gomme_boyu, mode="mean", padding_idx=0)
        self.cikis = nn.Linear(gomme_boyu, 1)

    def forward(self, x, uzunluk):
        return self.cikis(self.torba(x)).squeeze(1)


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


def parametre(model):
    return sum(p.numel() for p in model.parameters())


def kitaptaki_sirayla(hat):
    """11.4-11.7'deki sıra: aynı yükleyiciyle önce torba, sonra LSTM eğitilir."""
    yuk = hat.egitim_yukleyici(kitaptaki_gibi=True)
    torch.manual_seed(2); torba = TorbaModeli(len(hat.sozluk)); egit(torba, yuk)
    torch.manual_seed(2); lstm = DuyguLSTM(len(hat.sozluk)); egit(lstm, yuk)
    return torba, lstm


def tek_model(hat, sinif, **ayar):
    """Bir modeli kendi taze yükleyicisiyle (tohum 1) ve tohum 2 ile eğitir."""
    torch.manual_seed(2)
    model = sinif(len(hat.sozluk), **ayar)
    egit(model, hat.egitim_yukleyici())
    return model


def tur_tablosu(satirlar):
    print(f"{'':22}" + "".join(f"{t:>12}" for t in TURLER) + f"{'toplam':>9}{'parametre':>11}")
    for ad, (turler_d, toplam, p) in satirlar.items():
        print(f"{ad:<22}" + "".join(f"{v:12.3f}" for v in turler_d) + f"{toplam:9.3f}{p:11d}")


DENEME = ["Örnekler çok faydalıydı.", "Ödevler hiç zor değildi.",
          "Anlatım açıktı ama sınav çok karışıktı.", "Sınav çok karışıktı ama anlatım açıktı.",
          "Laboratuvar dersleri harikaydı."]

# %% Alıştırma 1: ASCII yazımlar ve sözlük boyu
# Üç düzen karşılaştırılıyor. Her düzende modeller kitaptaki sırayla (önce torba, sonra LSTM,
# aynı yükleyici) eğitiliyor; böylece ilk satır bölümdeki 0,812 ve 0,928'i yeniden üretiyor.
# Not: ascii_orani değişse de üreteç aynı rastgele sayıları çeker; cümleler ve etiketler aynı
#      kalır, yalnızca ASCII'ye çevrilen cümleler Türkçe karakterli kalır.
print("=" * 70)
print("Alıştırma 1: ASCII yazımlar")


def parcala_ascii(metin):
    """Bölümdeki parçalayıcı + Türkçe karakterleri ASCII'ye çeviren tek satır."""
    return re.findall(r"\w+", turkce_kucuk(metin).translate(ASCII))


duzenler = {
    "kitap (ascii_orani=0.1)": (geri_bildirim_uret(), parcala),
    "ascii_orani=0": (geri_bildirim_uret(ascii_orani=0), parcala),
    "0.1 + ASCII'ye çevirme": (geri_bildirim_uret(), parcala_ascii),
}
print(f"{'düzen':<26}{'sözlük':>7}{'torba':>8}{'LSTM':>8}{'torba ama':>11}{'LSTM ama':>10}")
for ad, (veri, parcalayici) in duzenler.items():
    hat = MetinHatti(veri, parcalayici)
    torba, lstm = kitaptaki_sirayla(hat)
    print(f"{ad:<26}{len(hat.sozluk):>7}{hat.dogruluk(torba):8.3f}{hat.dogruluk(lstm):8.3f}"
          f"{hat.ture_gore(torba)[3]:11.3f}{hat.ture_gore(lstm)[3]:10.3f}")
print("Yorum: ASCII yazımlar kalkınca ya da parçalamada ASCII'ye çevrilince sözlük 97'den 62")
print("parçaya iniyor; 'guzel' ile 'güzel' gibi iki yazım tek parçada birleşiyor. Torba modeli")
print("değişmiyor (0,812), LSTM 0,928'den 0,94 dolayına çıkıyor: 250 cümlede üç-dört cümlelik fark.")

# %% Alıştırma 2: LSTM yerine GRU
# GRU'nun hücre durumu yoktur: nn.GRU son durum olarak (h_son, c_son) ikilisi değil,
# yalnızca h_son döndürür. forward içinde değişen tek satır bu.
print("=" * 70)
print("Alıştırma 2: GRU")


class DuyguGRU(nn.Module):
    """DuyguLSTM'in GRU'lu hâli."""
    def __init__(self, sozluk_boyu, gomme_boyu=32, gizli_boyu=64):
        super().__init__()
        self.gomme = nn.Embedding(sozluk_boyu, gomme_boyu, padding_idx=0)
        self.gru = nn.GRU(gomme_boyu, gizli_boyu, batch_first=True)
        self.cikis = nn.Linear(gizli_boyu, 1)

    def forward(self, x, uzunluk):
        paket = pack_padded_sequence(self.gomme(x), uzunluk, batch_first=True,
                                     enforce_sorted=False)
        _, h_son = self.gru(paket)                    # hücre durumu yok: tek tensör
        return self.cikis(h_son[-1]).squeeze(1)


# Adil karşılaştırma için LSTM, GRU (ve Alıştırma 3'teki iki yönlü LSTM) aynı koşulda,
# her biri kendi taze yükleyicisiyle eğitiliyor. Bu yüzden buradaki LSTM sayısı
# kitaptaki 0,928'den biraz farklı olabilir.
hat = MetinHatti(geri_bildirim_uret())
lstm_taze = tek_model(hat, DuyguLSTM)
gru = tek_model(hat, DuyguGRU)
satirlar = {"LSTM (taze yükleyici)": (hat.ture_gore(lstm_taze), hat.dogruluk(lstm_taze), parametre(lstm_taze)),
            "GRU": (hat.ture_gore(gru), hat.dogruluk(gru), parametre(gru))}
tur_tablosu(satirlar)
print("Yorum: GRU'da üç değil iki kapı ve hücre durumu olmadığı için tekrarlayan katmanın")
print("parametresi yaklaşık dörtte bir azalıyor; 'ama' cümlelerinde de sırayı okuyabiliyor.")

# %% Alıştırma 3: İki yönlü LSTM
print("=" * 70)
print("Alıştırma 3: İki yönlü LSTM")


class IkiYonluLSTM(nn.Module):
    """İki yönün son gizli durumlarını birleştirip sınıflandırır."""
    def __init__(self, sozluk_boyu, gomme_boyu=32, gizli_boyu=64):
        super().__init__()
        self.gomme = nn.Embedding(sozluk_boyu, gomme_boyu, padding_idx=0)
        self.lstm = nn.LSTM(gomme_boyu, gizli_boyu, batch_first=True, bidirectional=True)
        self.cikis = nn.Linear(2 * gizli_boyu, 1)

    def forward(self, x, uzunluk):
        paket = pack_padded_sequence(self.gomme(x), uzunluk, batch_first=True,
                                     enforce_sorted=False)
        _, (h_son, _) = self.lstm(paket)              # h_son: [2 yön, yığın, gizli]
        return self.cikis(torch.cat([h_son[-2], h_son[-1]], dim=1)).squeeze(1)


iki_yonlu = tek_model(hat, IkiYonluLSTM)
satirlar["İki yönlü LSTM"] = (hat.ture_gore(iki_yonlu), hat.dogruluk(iki_yonlu), parametre(iki_yonlu))
tur_tablosu(satirlar)
print("Kendi cümlelerimiz, LSTM     :", hat.olasiliklar(lstm_taze, DENEME))
print("Kendi cümlelerimiz, iki yönlü:", hat.olasiliklar(iki_yonlu, DENEME))
print("Yorum: Cümleler kısa (eğitimde en çok 12 parça) ve karar 'ama'dan sonraki yan cümlede; ileri")
print("yönde okuyan LSTM bu bilgiyi son gizli durumunda zaten taşıyor. Geri yön yeni bir bilgi")
print("eklemiyor, parametre sayısını ise ikiye katlıyor; doğruluk farkı birkaç cümle düzeyinde.")

# %% Alıştırma 4: Harf parçaları
# Boşluk da bir parça olarak tutuluyor; yoksa sözcük sınırları kaybolurdu. Noktalama atılıyor.
print("=" * 70)
print("Alıştırma 4: Harf parçaları")


def parcala_harf(metin):
    """Metni harflere ve boşluklara ayırır; noktalamayı atar."""
    return re.findall(r"\w| ", turkce_kucuk(metin))


hat_harf = MetinHatti(geri_bildirim_uret(), parcala_harf)
print("Sözlük boyu (harf):", len(hat_harf.sozluk), "| sözlük:", "".join(hat_harf.sozluk[2:]))
print("Örnek:", hat_harf.parcala("Ders harikaydı.")[:15])
uzunluklar = [len(hat_harf.parcala(hat_harf.cumleler[i])) for i in EGITIM_I]
print("Eğitim cümlelerinin uzunluğu (parça): ortalama", round(sum(uzunluklar) / len(uzunluklar), 1),
      "| en uzun", max(uzunluklar))
bilinmeyen = sum(int(k) == 1 for k in hat_harf.kodla("Laboratuvar dersleri harikaydı."))
print("'harikaydı' cümlesindeki bilinmeyen parça sayısı:", bilinmeyen)
torba_h, lstm_h = kitaptaki_sirayla(hat_harf)
satirlar_h = {"Torba (harf)": (hat_harf.ture_gore(torba_h), hat_harf.dogruluk(torba_h), parametre(torba_h)),
              "LSTM (harf)": (hat_harf.ture_gore(lstm_h), hat_harf.dogruluk(lstm_h), parametre(lstm_h))}
tur_tablosu(satirlar_h)
print("Kendi cümlelerimiz (olumlu olasılığı), sırası:", "| ".join(c[:18] for c in DENEME))
print("  Torba (harf):", hat_harf.olasiliklar(torba_h, DENEME))
print("  LSTM (harf) :", hat_harf.olasiliklar(lstm_h, DENEME))
print("  Kitap, sözcük parçaları: Torba [0.97, 1.0, 0.31, 0.31, 0.1] | LSTM [1.0, 1.0, 0.0, 1.0, 0.79]")
print("Yorum: Sözlük 97 sözcükten 32 harfe iniyor ve 'harikaydı' artık bilinmeyen parça içermiyor.")
print("Harf torbası sözcükleri de kaybettiği için çok zayıf (0,656). Harf LSTM'i sözcükleri harflerden")
print("kuruyor; dizi yaklaşık yedi kat uzun (39,8'e karşı 5,5 parça), ama doğruluğu sözcük LSTM'i")
print("kadar iyi. 'harikaydı'yı ise harf LSTM'i olumsuz (0,08) buluyor: Parçaları tanıdık olsa da")
print("'harika' sözcüğünü hiç görmediği için anlamını bilemiyor; harf benzerliğinden tahmin yürütüyor.")

# %% Alıştırma 5: Özet modeline son iki haftanın etkinliği
# Erken uyarı LSTM'i bölümdeki tohumlarla ve 40 dönemle aynen eğitiliyor; ilk iki satır
# kitaptaki tabloyu yeniden üretmeli.
print("=" * 70)
print("Alıştırma 5: Son iki haftanın etkinliği")
TIK, TESLIM, BIRAKIR, BIRAKMA_HAFTASI = etkinlik_uret()
ODEV = (torch.arange(20) % 4 == 3).float()
X_dizi = torch.stack([torch.log1p(TIK), TESLIM, ODEV.expand_as(TIK)], dim=2)
s = torch.randperm(len(BIRAKIR), generator=torch.Generator().manual_seed(3))
d_egitim, d_dogr, d_test = s[:1800], s[1800:2400], s[2400:]
ort, ss = X_dizi[d_egitim, :, 0].mean(), X_dizi[d_egitim, :, 0].std()
X_dizi[:, :, 0] = (X_dizi[:, :, 0] - ort) / ss


class ErkenUyariLSTM(nn.Module):
    """Her haftanın sonunda o haftaya kadar okuduklarından bırakma riskini kestirir."""
    def __init__(self, girdi_boyu=3, gizli_boyu=32):
        super().__init__()
        self.lstm = nn.LSTM(girdi_boyu, gizli_boyu, batch_first=True)
        self.cikis = nn.Linear(gizli_boyu, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.cikis(h).squeeze(2)


def aktif_maske(idx):
    return (torch.arange(20)[None] < BIRAKMA_HAFTASI[idx, None]).float()


torch.manual_seed(4)
uyari = ErkenUyariLSTM()
iyilestirici = torch.optim.Adam(uyari.parameters(), lr=3e-3)
kayip_fn = nn.BCEWithLogitsLoss(reduction="none")
yuk = DataLoader(d_egitim, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(5))
for donem in range(40):
    uyari.train()
    for idx in yuk:
        logit = uyari(X_dizi[idx])
        maske = aktif_maske(idx)
        kayip = (kayip_fn(logit, BIRAKIR[idx, None].expand_as(logit)) * maske).sum() / maske.sum()
        iyilestirici.zero_grad(); kayip.backward(); iyilestirici.step()


def f1(gercek, tahmin):
    dp = ((tahmin == 1) & (gercek == 1)).sum().item()
    return 2 * dp / max((tahmin == 1).sum().item() + (gercek == 1).sum().item(), 1)


def ozet(idx, hafta, son_iki=False):
    """Sırasız özet: ortalama etkinlik, teslim oranı; istenirse son iki haftanın ortalaması."""
    x = X_dizi[idx, :hafta]
    sutunlar = [x[:, :, 0].mean(1), x[:, :, 1].sum(1) / x[:, :, 2].sum(1).clamp(min=1)]
    if son_iki:
        sutunlar.append(x[:, -2:, 0].mean(1))           # son iki haftanın ortalama etkinliği
    return torch.stack(sutunlar, 1)


def ozet_modeli(hafta, son_iki=False):
    """Özet sütunlarıyla lojistik regresyon (Bölüm 7, 11.11)."""
    torch.manual_seed(6)
    m = nn.Linear(3 if son_iki else 2, 1); opt = torch.optim.Adam(m.parameters(), lr=0.05)
    aktif = d_egitim[aktif_maske(d_egitim)[:, hafta - 1] == 1]
    for _ in range(300):
        kayip = nn.functional.binary_cross_entropy_with_logits(
            m(ozet(aktif, hafta, son_iki)).squeeze(1), BIRAKIR[aktif])
        opt.zero_grad(); kayip.backward(); opt.step()
    return m


HAFTALAR = list(range(2, 17, 2))
uyari.eval()
with torch.no_grad():
    lstm_p = uyari(X_dizi[d_dogr]) > 0
sonuc_f1 = {"Özet + lojistik": [], "Özet + son 2 hafta": [], "LSTM": []}
for k in HAFTALAR:
    aktif = aktif_maske(d_dogr)[:, k - 1] == 1
    gercek = BIRAKIR[d_dogr][aktif]
    for ad, son_iki in (("Özet + lojistik", False), ("Özet + son 2 hafta", True)):
        m = ozet_modeli(k, son_iki)
        with torch.no_grad():
            oz = m(ozet(d_dogr[aktif], k, son_iki)).squeeze(1) > 0
        sonuc_f1[ad].append(f1(gercek, oz.long()))
    sonuc_f1["LSTM"].append(f1(gercek, lstm_p[aktif, k - 1].long()))
print("Hafta:              " + "".join(f"{k:>6}" for k in HAFTALAR))
for ad, d in sonuc_f1.items():
    print(f"{ad:<20}" + "".join(f"{v:6.2f}" for v in d))
fig, ax = plt.subplots(figsize=(5.6, 3.4))
for (ad, d), isaret in zip(sonuc_f1.items(), "o^s"):
    ax.plot(HAFTALAR, d, marker=isaret, label=ad)
ax.set_xlabel("Gözlenen hafta sayısı"); ax.set_ylabel("F1 (bırakma, doğrulama)")
ax.set_ylim(0, 1); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "bolum11_alistirma5_f1.png", dpi=150)
plt.close(fig)
print("Şekil:", (CIKTI / "bolum11_alistirma5_f1.png").relative_to(KOK))
print("Yorum: Son iki haftanın ortalaması, ortalamanın erittiği düşüşü özete geri getiriyor.")
print("Dönemin ikinci yarısında fark büyük ölçüde kapanıyor ama tamamen kapanmıyor (16. hafta:")
print("0,44'e karşı 0,48). Doğru özniteliği elle bulursak basit bir model de iş görüyor; dizi")
print("modeli ise bu bilgiyi kimse söylemeden veriden kendisi öğreniyor.")

# %% Alıştırma 6: Gerçek OULAD verisi
print("=" * 70)
print("Alıştırma 6: atlandı (OULAD'ı indirmek internet gerektiriyor; bu ortamda ağ yok).")
print(f"Toplam süre: {time.perf_counter() - BASLANGIC:.0f} sn")
