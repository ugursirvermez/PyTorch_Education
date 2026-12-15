# Bölüm 15 — Pekiştirmeli öğrenme: uyarlanabilir alıştırma seçen etmen
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 15 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.
# Not: Gerçek öğrenci verisi yoktur; "sanal öğrenci" ortamı bu bölümde yazılmıştır.

# %% 15.1 Hazırlık
import random
import sys
from collections import deque, namedtuple
from pathlib import Path

import numpy as np
import torch
from torch import nn
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import matplotlib.pyplot as plt

KOK = Path.cwd().resolve().parents[1]          # deponun kökü
sys.path.insert(0, str(KOK))
from pytorch_egitim import egitim

print("PyTorch:", torch.__version__, "| Gymnasium:", gym.__version__)

# %% 15.2 Çok kollu haydut: dört alıştırma türü
KOLLAR = ["video", "çözümlü örnek", "alıştırma", "oyun"]
GERCEK_P = np.array([0.30, 0.45, 0.55, 0.50])  # etmen bunları bilmez


def haydut_oyna(secim, tur=2000, rng=None):
    """Bir seçim kuralını 'tur' öğrenci boyunca oynatır; pişmanlığı döndürür."""
    sayi = np.zeros(4)
    ortalama = np.zeros(4)
    pisman = np.zeros(tur)
    for t in range(tur):
        k = secim(t, sayi, ortalama, rng)
        odul = float(rng.random() < GERCEK_P[k])   # öğrenci ilerledi mi?
        sayi[k] += 1
        ortalama[k] += (odul - ortalama[k]) / sayi[k]  # artımlı ortalama
        pisman[t] = GERCEK_P.max() - GERCEK_P[k]
    return np.cumsum(pisman), sayi

# %% 15.2 Üç seçim kuralı: açgözlü, ε-açgözlü ve UCB
def acgozlu(t, sayi, ortalama, rng, eps=0.0):
    if (sayi == 0).any():                       # her kolu bir kez dene
        return int(np.argmin(sayi))
    if rng.random() < eps:                      # keşif
        return int(rng.integers(4))
    return int(np.argmax(ortalama))             # sömürü


def eps_acgozlu(t, sayi, ortalama, rng):
    return acgozlu(t, sayi, ortalama, rng, eps=0.1)


def ucb(t, sayi, ortalama, rng, c=2.0):
    if (sayi == 0).any():
        return int(np.argmin(sayi))
    bonus = np.sqrt(c * np.log(t + 1) / sayi)   # az denenen kola fırsat
    return int(np.argmax(ortalama + bonus))

# %% 15.2 Kuralları 200 kez tekrarlayıp karşılaştırmak
kurallar = {"açgözlü (ε=0)": acgozlu, "ε-açgözlü (ε=0,1)": eps_acgozlu, "UCB": ucb}
sonuc = {}
for ad, kural in kurallar.items():
    egriler, dogru_kol = [], []
    for tekrar in range(200):
        rng = np.random.default_rng(tekrar)
        egri, sayi = haydut_oyna(kural, rng=rng)
        egriler.append(egri)
        dogru_kol.append(sayi[2] / sayi.sum())
    sonuc[ad] = np.mean(egriler, axis=0)
    print(f"{ad:18s} 2000 öğrenci sonunda pişmanlık: {sonuc[ad][-1]:6.1f}"
          f" | en iyi kolun payı: %{100 * np.mean(dogru_kol):.0f}")

# %% 15.2 Şekil 15.1: birikimli pişmanlık
fig, ax = plt.subplots(figsize=(7, 4))
for ad, egri in sonuc.items():
    ax.plot(egri, label=ad)
ax.set_xlabel("Öğrenci sayısı (tur)")
ax.set_ylabel("Birikimli pişmanlık")
ax.set_title("Şekil 15.1 Üç seçim kuralının pişmanlığı (200 tekrar ortalaması)")
ax.legend()
fig.tight_layout()
fig.savefig("sekil_15_1_pismanlik.png", dpi=150)

# %% 15.3 Sanal öğrenci ortamı
ZORLUK = np.array([0.2, 0.5, 0.8])     # kolay, orta, zor
KAZANC = np.array([0.04, 0.07, 0.10])  # zor soru doğru düzeyde daha çok öğretir
KONULAR = ["kesirler", "ondalık sayılar", "yüzdeler"]


class SanalOgrenci(gym.Env):
    """3 konu x 3 zorluk = 9 eylem. Gizli ustalık, etmenin görmediği durumdur."""

    def __init__(self, odul_turu="ustalik", adim_sayisi=30, birakma=5):
        self.odul_turu = odul_turu
        self.adim_sayisi = adim_sayisi
        self.birakma = birakma          # art arda bu kadar yanlışta öğrenci bırakır
        self.action_space = gym.spaces.Discrete(9)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(8,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        self.ustalik = np.array([r.uniform(0.2, 0.7), r.uniform(0.0, 0.4),
                                 r.uniform(0.0, 0.3)])
        self.basari = np.full(3, 0.5)   # konu başına son başarı (üstel ortalama)
        self.deneme = np.zeros(3)
        self.yanlis_seri, self.t = 0, 0
        return self._gozlem(), {"ustalik": self.ustalik.copy()}

    def _gozlem(self):
        return np.concatenate([self.basari, np.minimum(self.deneme / 10, 1.0),
                               [self.yanlis_seri / self.birakma,
                                self.t / self.adim_sayisi]]).astype(np.float32)

    def dogru_olasiligi(self, konu, zorluk):
        return 1 / (1 + np.exp(-6 * (self.ustalik[konu] - ZORLUK[zorluk]) - 1))

    def step(self, eylem):
        konu, zorluk = divmod(int(eylem), 3)
        p = self.dogru_olasiligi(konu, zorluk)
        dogru = bool(self.np_random.random() < p)
        on_kosul = 1.0 if konu == 0 else min(1.0, self.ustalik[konu - 1] / 0.6)
        uygun_zorluk = np.exp(-((p - 0.65) / 0.2) ** 2)   # en çok p≈0,65'te öğrenir
        artis = KAZANC[zorluk] * uygun_zorluk * on_kosul * (1 - self.ustalik[konu])
        self.ustalik[konu] += artis
        self.basari[konu] = 0.7 * self.basari[konu] + 0.3 * dogru
        self.deneme[konu] += 1
        self.yanlis_seri = 0 if dogru else self.yanlis_seri + 1
        self.t += 1
        birakti = self.yanlis_seri >= self.birakma
        odul = 10 * artis if self.odul_turu == "ustalik" else float(dogru)
        bilgi = {"dogru": dogru, "ustalik": self.ustalik.copy(), "birakti": birakti}
        return self._gozlem(), float(odul), birakti, self.t >= self.adim_sayisi, bilgi

# %% 15.3 Ortamı Gymnasium denetleyicisinden geçirmek
ortam = SanalOgrenci()
check_env(ortam, skip_render_check=True)
gozlem, bilgi = ortam.reset(seed=0)
print("Gözlem:", gozlem.round(2))
print("Gizli ustalık:", bilgi["ustalik"].round(2))
for eylem in [0, 1, 4, 8, 2]:
    gozlem, odul, bitti, kesildi, bilgi = ortam.step(eylem)
    konu, zorluk = divmod(eylem, 3)
    print(f"{KONULAR[konu]:16s} zorluk={zorluk} doğru={bilgi['dogru']!s:5s} "
          f"ödül={odul:.3f} ustalık={bilgi['ustalik'].round(2)}")

# %% 15.4 Politikaları ortak bir değerlendirme işleviyle ölçmek
def degerlendir(politika, n=500, ilk_tohum=10_000, odul_turu="ustalik"):
    """Aynı 500 test öğrencisinde ustalık artışı, bırakma ve doğru oranı."""
    ortam = SanalOgrenci(odul_turu=odul_turu)
    kayit = {"artis": [], "birakti": [], "dogru": [], "baslangic": [], "eylemler": []}
    for i in range(n):
        g, bilgi = ortam.reset(seed=ilk_tohum + i)
        u0 = bilgi["ustalik"].sum()
        dogrular, eylemler, bitti = [], [], False
        while not bitti:
            a = politika(g, ortam)
            g, _, son, kesildi, bilgi = ortam.step(a)
            dogrular.append(bilgi["dogru"])
            eylemler.append(a)
            bitti = son or kesildi
        kayit["artis"].append(bilgi["ustalik"].sum() - u0)
        kayit["birakti"].append(bilgi["birakti"])
        kayit["dogru"].append(np.mean(dogrular))
        kayit["baslangic"].append(u0)
        kayit["eylemler"].append(eylemler)
    return kayit

# %% 15.4 Üç taban politika
rng_rastgele = np.random.default_rng(0)


def rastgele(g, ortam):
    return int(rng_rastgele.integers(9))


def sabit_mufredat(g, ortam):
    """Her konuya 10 soru: 3 kolay, 4 orta, 3 zor. Öğrenciye bakmaz."""
    konu, s = min(ortam.t // 10, 2), ortam.t % 10
    zorluk = 0 if s < 3 else (1 if s < 7 else 2)
    return konu * 3 + zorluk


def ogretmen_kurali(g, ortam):
    """Konuyu, başarı %80'i geçince bırakır; zorluğu başarıya göre ayarlar."""
    basari, deneme = g[:3], g[3:6] * 10
    for konu in range(3):
        if deneme[konu] < 4 or basari[konu] < 0.8:
            break
    zorluk = 0 if basari[konu] < 0.5 else (1 if basari[konu] < 0.8 else 2)
    if deneme[konu] < 2:
        zorluk = 0
    return konu * 3 + zorluk

# %% 15.4 Taban politikaların sonuçları
def ozet(ad, k):
    print(f"{ad:16s} ustalık artışı {np.mean(k['artis']):.3f} | "
          f"bırakma %{100 * np.mean(k['birakti']):4.1f} | "
          f"doğru oranı %{100 * np.mean(k['dogru']):4.1f}")


tabanlar = {"rastgele": rastgele, "sabit müfredat": sabit_mufredat,
            "öğretmen kuralı": ogretmen_kurali}
taban_sonuc = {ad: degerlendir(p) for ad, p in tabanlar.items()}
for ad, k in taban_sonuc.items():
    ozet(ad, k)

# %% 15.5 DQN: Q ağı ve deneyim belleği
Gecis = namedtuple("Gecis", ["durum", "eylem", "odul", "sonraki", "bitti"])


class QAgi(nn.Module):
    """Gözlemi alır, 9 eylemin her biri için bir Q değeri verir."""

    def __init__(self, girdi=8, eylem=9, genislik=64):
        super().__init__()
        self.ag = nn.Sequential(nn.Linear(girdi, genislik), nn.ReLU(),
                                nn.Linear(genislik, genislik), nn.ReLU(),
                                nn.Linear(genislik, eylem))

    def forward(self, x):
        return self.ag(x)


class DeneyimBellegi:
    def __init__(self, kapasite=20_000):
        self.bellek = deque(maxlen=kapasite)   # dolunca en eskisi düşer

    def ekle(self, *gecis):
        self.bellek.append(Gecis(*gecis))

    def orneklem(self, boyut, rnd):
        yigin = Gecis(*zip(*rnd.sample(self.bellek, boyut)))
        return (torch.tensor(np.array(yigin.durum)), torch.tensor(yigin.eylem),
                torch.tensor(yigin.odul, dtype=torch.float32),
                torch.tensor(np.array(yigin.sonraki)),
                torch.tensor(yigin.bitti, dtype=torch.float32))

# %% 15.5 DQN: bir öğrenme adımı
GAMMA = 0.99


def ogrenme_adimi(q, hedef_q, iyilestirici, bellek, rnd, yigin=64):
    d, a, r, s, bitti = bellek.orneklem(yigin, rnd)
    with torch.no_grad():                              # hedef sabit tutulur
        y = r + GAMMA * (1 - bitti) * hedef_q(s).max(dim=1).values
    q_sa = q(d).gather(1, a.unsqueeze(1)).squeeze(1)   # seçilen eylemin Q'su
    kayip = nn.functional.smooth_l1_loss(q_sa, y)      # Huber kaybı
    iyilestirici.zero_grad()
    kayip.backward()
    nn.utils.clip_grad_norm_(q.parameters(), 10.0)
    iyilestirici.step()
    return kayip.item()

# %% 15.5 DQN: eğitim döngüsü
def dqn_egit(odul_turu="ustalik", oturum_sayisi=600, tohum=42):
    egitim.tohum_ayarla(tohum)
    rnd = random.Random(tohum)
    ortam = SanalOgrenci(odul_turu=odul_turu)
    q, hedef_q = QAgi(), QAgi()
    hedef_q.load_state_dict(q.state_dict())
    iyilestirici = torch.optim.Adam(q.parameters(), lr=1e-3)
    bellek, adim, artislar = DeneyimBellegi(), 0, []
    for b in range(oturum_sayisi):
        g, bilgi = ortam.reset(seed=tohum * 1000 + b)   # her oturum yeni öğrenci
        u0, bitti = bilgi["ustalik"].sum(), False
        while not bitti:
            eps = max(0.05, 1 - adim / 8000)            # keşif yavaşça azalır
            if rnd.random() < eps:
                a = rnd.randrange(9)
            else:
                with torch.no_grad():
                    a = int(q(torch.tensor(g)).argmax())
            s, r, son, kesildi, bilgi = ortam.step(a)
            bellek.ekle(g, a, r, s, float(son))
            g, bitti, adim = s, son or kesildi, adim + 1
            if len(bellek.bellek) >= 500:
                ogrenme_adimi(q, hedef_q, iyilestirici, bellek, rnd)
            if adim % 500 == 0:                         # hedef ağı kopyala
                hedef_q.load_state_dict(q.state_dict())
        artislar.append(bilgi["ustalik"].sum() - u0)
    return q, artislar

# %% 15.5 Etmeni eğitmek
q_ustalik, egri = dqn_egit()
print("Eğitimdeki son 50 öğrencinin ortalama ustalık artışı:",
      round(float(np.mean(egri[-50:])), 3))


def acgozlu_politika(q):
    def politika(g, ortam):
        with torch.no_grad():
            return int(q(torch.tensor(g)).argmax())
    return politika

# %% 15.5 Şekil 15.2: öğrenme eğrisi
kayan = np.convolve(egri, np.ones(50) / 50, mode="valid")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.arange(50, len(egri) + 1), kayan, label="DQN (50 öğrencilik kayan ortalama)")
for ad, renk in [("rastgele", "gray"), ("sabit müfredat", "tab:orange"),
                 ("öğretmen kuralı", "tab:green")]:
    ax.axhline(np.mean(taban_sonuc[ad]["artis"]), ls="--", color=renk, label=ad)
ax.set_xlabel("Eğitimdeki öğrenci (oturum)")
ax.set_ylabel("Bir oturumdaki ustalık artışı")
ax.set_title("Şekil 15.2 DQN etmeninin öğrenme eğrisi")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("sekil_15_2_ogrenme_egrisi.png", dpi=150)

# %% 15.6 Aynı test öğrencilerinde karşılaştırma
sonuclar = dict(taban_sonuc)
sonuclar["DQN etmeni"] = degerlendir(acgozlu_politika(q_ustalik))
for ad, k in sonuclar.items():
    ozet(ad, k)

# %% 15.6 Alt gruplar: başlangıçta zayıf ve güçlü öğrenciler
esik = np.median(sonuclar["rastgele"]["baslangic"])   # aynı öğrenciler, aynı eşik
print(f"Başlangıç ustalığı eşiği (ortanca): {esik:.2f}")
for ad, k in sonuclar.items():
    bas, artis = np.array(k["baslangic"]), np.array(k["artis"])
    birakti = np.array(k["birakti"])
    zayif, guclu = bas < esik, bas >= esik
    print(f"{ad:16s} zayıf: artış {artis[zayif].mean():.3f}, bırakma "
          f"%{100 * birakti[zayif].mean():4.1f} | güçlü: artış "
          f"{artis[guclu].mean():.3f}, bırakma %{100 * birakti[guclu].mean():4.1f}")

# %% 15.6 Şekil 15.3: etmen hangi adımda neyi seçiyor?
sayim = np.zeros((9, 30))
for eylemler in sonuclar["DQN etmeni"]["eylemler"]:
    for t, a in enumerate(eylemler):
        sayim[a, t] += 1
oran = sayim / np.maximum(sayim.sum(axis=0, keepdims=True), 1)
etiket = [f"{k}, {z}" for k in KONULAR for z in ["kolay", "orta", "zor"]]
fig, ax = plt.subplots(figsize=(9, 4))
im = ax.imshow(oran, aspect="auto", cmap="Blues", vmin=0, vmax=1)
ax.set_yticks(range(9), etiket, fontsize=8)
ax.set_xlabel("Oturumdaki adım (soru sırası)")
ax.set_title("Şekil 15.3 DQN etmeninin adım adım eylem seçimi (500 test öğrencisi)")
fig.colorbar(im, ax=ax, label="Bu adımda seçilme oranı")
fig.tight_layout()
fig.savefig("sekil_15_3_eylem_haritasi.png", dpi=150)

# %% 15.7 Ödül hilesi: doğru cevabı ödüllendiren etmen
q_dogru, _ = dqn_egit(odul_turu="dogru")
sonuclar["DQN (ödül: doğru)"] = degerlendir(acgozlu_politika(q_dogru))
for ad in ["DQN etmeni", "DQN (ödül: doğru)"]:
    k = sonuclar[ad]
    ozet(ad, k)
    eylemler = np.concatenate([np.array(e) for e in k["eylemler"]])
    print(f"{'':16s} kolay soru payı %{100 * np.mean(eylemler % 3 == 0):.0f}, "
          f"zor soru payı %{100 * np.mean(eylemler % 3 == 2):.0f}")

# %% 15.8 Proje: etmeni paylaşmak için kaydetmek
CIKTI = Path("ciktilar")
CIKTI.mkdir(exist_ok=True)
torch.save({"durum": q_ustalik.state_dict(), "gozlem_boyutu": 8, "eylem_sayisi": 9,
            "not": "Sanal öğrenci ortamında eğitildi; gerçek öğrencide denenmedi."},
           CIKTI / "alistirma_etmeni.pt")
geri = QAgi()
geri.load_state_dict(torch.load(CIKTI / "alistirma_etmeni.pt")["durum"])
k = degerlendir(acgozlu_politika(geri), n=100)
print("Yeniden yüklenen etmen, ilk 100 test öğrencisi: ustalık artışı",
      round(float(np.mean(k["artis"])), 3))
