# Bölüm 15 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Gerçek öğrenci verisi yoktur; "sanal öğrenci" ortamı Bölüm 15'te yazılmıştır ve buraya
#      kopyalandı. Ortama alıştırmalar için üç seçenek eklendi; varsayılan değerlerle bölümdeki
#      ortamın aynısıdır.
# Not: Bir DQN eğitimi (600 oturum) tek çekirdekte yaklaşık 25 saniye sürüyor; dosyada yedi eğitim
#      var. Haydut deneyleri 200 tekrar üzerinde numpy ile vektörleştirildi.
# Not: Çalıştırmak için deponun kökünde: python3 cozumler/bolum15_cozumler.py

# %% Hazırlık: ortam, politikalar ve DQN (15.3-15.5)
import random
import sys
import time
from collections import deque, namedtuple
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch import nn
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(1)
KOK = Path(__file__).resolve().parents[1]           # deponun kökü
CIKTI = KOK / "cozumler" / "ciktilar"
CIKTI.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(KOK))
from pytorch_egitim import egitim

BASLANGIC = time.perf_counter()
ZORLUK = np.array([0.2, 0.5, 0.8])
KAZANC = np.array([0.04, 0.07, 0.10])


class SanalOgrenci(gym.Env):
    """15.3'teki ortam. Ek seçenekler: uygun_p (öğrencinin en çok öğrendiği başarı olasılığı,
    bölümde 0,65), birakma_cezasi (bırakılan adımda ödülden çıkarılan sayı, bölümde 0) ve
    seri_gozlemi (art arda yanlış sayısı gözlemde mi, bölümde evet)."""

    def __init__(self, odul_turu="ustalik", adim_sayisi=30, birakma=5,
                 uygun_p=0.65, birakma_cezasi=0.0, seri_gozlemi=True):
        self.odul_turu = odul_turu
        self.adim_sayisi = adim_sayisi
        self.birakma = birakma
        self.uygun_p, self.birakma_cezasi, self.seri_gozlemi = uygun_p, birakma_cezasi, seri_gozlemi
        self.action_space = gym.spaces.Discrete(9)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(8 if seri_gozlemi else 7,),
                                                dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        self.ustalik = np.array([r.uniform(0.2, 0.7), r.uniform(0.0, 0.4), r.uniform(0.0, 0.3)])
        self.basari = np.full(3, 0.5)
        self.deneme = np.zeros(3)
        self.yanlis_seri, self.t = 0, 0
        return self._gozlem(), {"ustalik": self.ustalik.copy()}

    def _gozlem(self):
        seri = [self.yanlis_seri / self.birakma] if self.seri_gozlemi else []
        return np.concatenate([self.basari, np.minimum(self.deneme / 10, 1.0),
                               seri, [self.t / self.adim_sayisi]]).astype(np.float32)

    def dogru_olasiligi(self, konu, zorluk):
        return 1 / (1 + np.exp(-6 * (self.ustalik[konu] - ZORLUK[zorluk]) - 1))

    def step(self, eylem):
        konu, zorluk = divmod(int(eylem), 3)
        p = self.dogru_olasiligi(konu, zorluk)
        dogru = bool(self.np_random.random() < p)
        on_kosul = 1.0 if konu == 0 else min(1.0, self.ustalik[konu - 1] / 0.6)
        uygun_zorluk = np.exp(-((p - self.uygun_p) / 0.2) ** 2)
        artis = KAZANC[zorluk] * uygun_zorluk * on_kosul * (1 - self.ustalik[konu])
        self.ustalik[konu] += artis
        self.basari[konu] = 0.7 * self.basari[konu] + 0.3 * dogru
        self.deneme[konu] += 1
        self.yanlis_seri = 0 if dogru else self.yanlis_seri + 1
        self.t += 1
        birakti = self.yanlis_seri >= self.birakma
        odul = 10 * artis if self.odul_turu == "ustalik" else float(dogru)
        if birakti:
            odul -= self.birakma_cezasi
        bilgi = {"dogru": dogru, "ustalik": self.ustalik.copy(), "birakti": birakti}
        return self._gozlem(), float(odul), birakti, self.t >= self.adim_sayisi, bilgi


def degerlendir(politika, n=500, ilk_tohum=10_000, **ortam_ayari):
    """15.4'teki işlev; ortam seçenekleri ortam_ayari ile verilir."""
    ortam = SanalOgrenci(**ortam_ayari)
    kayit = {"artis": [], "birakti": [], "dogru": [], "baslangic": [], "eylemler": []}
    for i in range(n):
        g, bilgi = ortam.reset(seed=ilk_tohum + i)
        u0 = bilgi["ustalik"].sum()
        dogrular, eylemler, bitti = [], [], False
        while not bitti:
            a = politika(g, ortam)
            g, _, son, kesildi, bilgi = ortam.step(a)
            dogrular.append(bilgi["dogru"]); eylemler.append(a)
            bitti = son or kesildi
        kayit["artis"].append(bilgi["ustalik"].sum() - u0)
        kayit["birakti"].append(bilgi["birakti"])
        kayit["dogru"].append(np.mean(dogrular))
        kayit["baslangic"].append(u0)
        kayit["eylemler"].append(eylemler)
    return kayit


def ozet(ad, k):
    print(f"{ad:24s} ustalık artışı {np.mean(k['artis']):.3f} | "
          f"bırakma %{100 * np.mean(k['birakti']):4.1f} | doğru oranı %{100 * np.mean(k['dogru']):4.1f}")


def alt_gruplar(ad, k, esik):
    bas, artis, birakti = np.array(k["baslangic"]), np.array(k["artis"]), np.array(k["birakti"])
    zayif, guclu = bas < esik, bas >= esik
    print(f"{ad:24s} zayıf: artış {artis[zayif].mean():.3f}, bırakma %{100 * birakti[zayif].mean():4.1f}"
          f" | güçlü: artış {artis[guclu].mean():.3f}, bırakma %{100 * birakti[guclu].mean():4.1f}")


def ogretmen_kurali(g, ortam):
    """15.4'teki kural (gözlemin ilk altı sayısını kullanır)."""
    basari, deneme = g[:3], g[3:6] * 10
    for konu in range(3):
        if deneme[konu] < 4 or basari[konu] < 0.8:
            break
    zorluk = 0 if basari[konu] < 0.5 else (1 if basari[konu] < 0.8 else 2)
    if deneme[konu] < 2:
        zorluk = 0
    return konu * 3 + zorluk


Gecis = namedtuple("Gecis", ["durum", "eylem", "odul", "sonraki", "bitti"])


class QAgi(nn.Module):
    def __init__(self, girdi=8, eylem=9, genislik=64):
        super().__init__()
        self.ag = nn.Sequential(nn.Linear(girdi, genislik), nn.ReLU(),
                                nn.Linear(genislik, genislik), nn.ReLU(),
                                nn.Linear(genislik, eylem))

    def forward(self, x):
        return self.ag(x)


class DeneyimBellegi:
    def __init__(self, kapasite=20_000):
        self.bellek = deque(maxlen=kapasite)

    def ekle(self, *gecis):
        self.bellek.append(Gecis(*gecis))

    def orneklem(self, boyut, rnd):
        yigin = Gecis(*zip(*rnd.sample(self.bellek, boyut)))
        return (torch.tensor(np.array(yigin.durum)), torch.tensor(yigin.eylem),
                torch.tensor(yigin.odul, dtype=torch.float32),
                torch.tensor(np.array(yigin.sonraki)),
                torch.tensor(yigin.bitti, dtype=torch.float32))


GAMMA = 0.99


def ogrenme_adimi(q, hedef_q, iyilestirici, bellek, rnd, yigin=64):
    d, a, r, s, bitti = bellek.orneklem(yigin, rnd)
    with torch.no_grad():
        y = r + GAMMA * (1 - bitti) * hedef_q(s).max(dim=1).values
    q_sa = q(d).gather(1, a.unsqueeze(1)).squeeze(1)
    kayip = nn.functional.smooth_l1_loss(q_sa, y)
    iyilestirici.zero_grad()
    kayip.backward()
    nn.utils.clip_grad_norm_(q.parameters(), 10.0)
    iyilestirici.step()
    return kayip.item()


def dqn_egit(oturum_sayisi=600, tohum=42, tau=None, **ortam_ayari):
    """15.5'teki döngü. tau verilirse hedef ağ her adımda yumuşak güncellenir (Alıştırma 4)."""
    egitim.tohum_ayarla(tohum)
    rnd = random.Random(tohum)
    ortam = SanalOgrenci(**ortam_ayari)
    girdi = ortam.observation_space.shape[0]
    q, hedef_q = QAgi(girdi=girdi), QAgi(girdi=girdi)
    hedef_q.load_state_dict(q.state_dict())
    iyilestirici = torch.optim.Adam(q.parameters(), lr=1e-3)
    bellek, adim, artislar = DeneyimBellegi(), 0, []
    for b in range(oturum_sayisi):
        g, bilgi = ortam.reset(seed=tohum * 1000 + b)
        u0, bitti = bilgi["ustalik"].sum(), False
        while not bitti:
            eps = max(0.05, 1 - adim / 8000)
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
                if tau is not None:                   # θ_hedef ← τ θ + (1 − τ) θ_hedef
                    with torch.no_grad():
                        for h, p in zip(hedef_q.parameters(), q.parameters()):
                            h.lerp_(p, tau)
            if tau is None and adim % 500 == 0:
                hedef_q.load_state_dict(q.state_dict())
        artislar.append(bilgi["ustalik"].sum() - u0)
    return q, artislar


def acgozlu_politika(q):
    def politika(g, ortam):
        with torch.no_grad():
            return int(q(torch.tensor(g)).argmax())
    return politika


# Bölümdeki etmen (tohum 42) ve öğretmen kuralı: Alıştırma 2, 3, 4 ve 6 bunlarla karşılaştırır.
q42, egri42 = dqn_egit()
dqn42 = degerlendir(acgozlu_politika(q42))
ogretmen = degerlendir(ogretmen_kurali)
ESIK = np.median(ogretmen["baslangic"])            # aynı 500 öğrenci, aynı ortanca (0,79)
print("Bölümdeki sonuçlar yeniden üretildi:")
ozet("öğretmen kuralı", ogretmen)
ozet("DQN (tohum 42)", dqn42)

# %% Alıştırma 1: UCB'nin c değeri ve 20.000 öğrenci
# 200 tekrarı aynı anda yürütüyoruz (satırlar tekrar, sütunlar kol). Rastgele sayı akışı bölümdeki
# tek tek döngüden farklı olduğu için 2000. öğrencideki sayılar kitaptakiyle birebir aynı değil.
print("=" * 70)
print("Alıştırma 1: Haydut kuralları, 20.000 öğrenci")
GERCEK_P = np.array([0.30, 0.45, 0.55, 0.50])


def haydut_vektor(kural, tur=20_000, tekrar=200, tohum=0, eps=0.0, c=2.0):
    rng = np.random.default_rng(tohum)
    sayi = np.zeros((tekrar, 4)); ortalama = np.zeros((tekrar, 4))
    pisman = np.zeros(tur); satir = np.arange(tekrar)
    for t in range(tur):
        if t < 4:                                       # her kolu bir kez dene
            k = np.full(tekrar, t)
        elif kural == "ucb":
            k = np.argmax(ortalama + np.sqrt(c * np.log(t + 1) / sayi), axis=1)
        else:
            k = np.argmax(ortalama, axis=1)
            kesif = rng.random(tekrar) < eps
            k[kesif] = rng.integers(4, size=kesif.sum())
        odul = (rng.random(tekrar) < GERCEK_P[k]).astype(float)
        sayi[satir, k] += 1
        ortalama[satir, k] += (odul - ortalama[satir, k]) / sayi[satir, k]
        pisman[t] = (GERCEK_P.max() - GERCEK_P[k]).mean()
    return np.cumsum(pisman), (sayi[:, 2] / tur).mean()


kurallar1 = {"açgözlü (ε=0)": dict(kural="acgozlu"), "ε-açgözlü (ε=0,1)": dict(kural="acgozlu", eps=0.1),
             "UCB c=0,5": dict(kural="ucb", c=0.5), "UCB c=1": dict(kural="ucb", c=1.0),
             "UCB c=2": dict(kural="ucb", c=2.0)}
egriler1 = {}
print(f"{'kural':>18} {'2000. öğrenci':>14} {'20.000. öğrenci':>16} {'en iyi kolun payı':>18}")
for ad, ayar in kurallar1.items():
    egri, pay = haydut_vektor(**ayar)
    egriler1[ad] = egri
    print(f"{ad:>18} {egri[1999]:14.1f} {egri[-1]:16.1f} {'%' + format(100 * pay, '.0f'):>18}"
          f"   (son 2000 öğrencide +{egri[-1] - egri[-2001]:.1f})")
fig, ax = plt.subplots(figsize=(7, 4))
for ad, egri in egriler1.items():
    ax.plot(egri, label=ad)
ax.axvline(2000, color="gray", lw=0.8, ls=":")
ax.set_xlabel("Öğrenci sayısı (tur)"); ax.set_ylabel("Birikimli pişmanlık"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(CIKTI / "bolum15_alistirma1_pismanlik.png", dpi=150); plt.close(fig)
print("Yorum: 20.000 öğrencide en az pişmanlık UCB c=0,5'te, sonra c=1'de. ε-açgözlü kural her zaman")
print("%10 keşif yaptığı için pişmanlığı doğrusal büyümeye devam ediyor (her 2000 öğrencide yaklaşık")
print("20). UCB'nin keşfi zamanla azalıyor ve eğrisi düzleşiyor. c=2 en iyi iki kol (0,55 ve 0,50)")
print("birbirine yakın olduğu için hâlâ çok keşfediyor; 20.000'de henüz ε-açgözlünün altına")
print("inmedi, ama son 2000 öğrencideki artışı daha küçük ve fark kapanıyor. Açgözlü kural yanlış")
print("kola takılan tekrarlarda hiç kurtulamıyor; pişmanlığı en hızlı büyüyen kural o.")

# %% Alıştırma 2: Farklı tohumlar
print("=" * 70)
print("Alıştırma 2: Tohum 1, 2, 3 ve 42")
tohum_sonuc = {42: dqn42}
egriler = {42: egri42}
for tohum in (1, 2, 3):
    q_t, egriler[tohum] = dqn_egit(tohum=tohum)
    tohum_sonuc[tohum] = degerlendir(acgozlu_politika(q_t))
for tohum, k in tohum_sonuc.items():
    ozet(f"DQN tohum {tohum}", k)
artis = [np.mean(k["artis"]) for k in tohum_sonuc.values()]
birak = [100 * np.mean(k["birakti"]) for k in tohum_sonuc.values()]
print(f"Ustalık artışı: ortalama {np.mean(artis):.3f}, en az {min(artis):.3f}, en çok {max(artis):.3f}")
print(f"Bırakma: ortalama %{np.mean(birak):.1f}, en az %{min(birak):.1f}, en çok %{max(birak):.1f}")
print("Yorum: Aynı algoritma, yalnızca tohum değişince farklı politikalar öğreniyor: ustalık artışı")
print("0,41 ile 0,52 arasında, bırakma %1,6 ile %10,2 arasında. Bölümdeki tohum 42, bırakması en")
print("yüksek tohum çıktı. 'DQN öğretmen kuralına yetişti' sonucu (0,477 ve 0,475) bu yayılımın")
print("içinde kalan bir fark; tek tohumla ne 'yetişti' ne 'geçti' diyebiliriz. Sonucu birden çok")
print("tohumun ortalaması ve yayılımıyla raporlamak gerekiyor.")

# %% Alıştırma 3: Bırakmaya ceza
print("=" * 70)
print("Alıştırma 3: Bırakılan adımda ödülden 2 çıkarmak")
q_ceza, _ = dqn_egit(birakma_cezasi=2.0)
ceza = degerlendir(acgozlu_politika(q_ceza))
for ad, k in (("öğretmen kuralı", ogretmen), ("DQN etmeni", dqn42), ("DQN (bırakma cezası)", ceza)):
    ozet(ad, k)
print(f"Başlangıç ustalığı eşiği (ortanca): {ESIK:.2f}")
for ad, k in (("öğretmen kuralı", ogretmen), ("DQN etmeni", dqn42), ("DQN (bırakma cezası)", ceza)):
    alt_gruplar(ad, k, ESIK)
print("Yorum: Beklentinin tersine, ceza bırakmayı azaltmadı; zayıf öğrencilerde %17,2'den %39,2'ye")
print("çıktı, ustalık artışı da 0,477'den 0,427'ye düştü. Ayrı bir denemede tohum 1 ve 2 ile de ceza")
print("bırakmayı cezasız eğitimin altına indirmedi (%6,6 ve %8,0; cezasız %1,6 ve %3,2). Olası neden")
print("ölçek: Adım başına ödül 0,1 dolayındayken tek adımda -2, Q değerlerini ve Huber kaybını")
print("bu seyrek, büyük olaylar yönetiyor; 600 oturum bunu öğrenmeye yetmiyor. Ceza ilke olarak")
print("doğru yön, ama büyüklüğü bir değer yargısı ve öğrenmeyi zorlaştırabiliyor. Daha küçük bir")
print("ceza, daha uzun eğitim ve birden çok tohum gerekiyor; 15.8'deki eylem sınırı daha doğrudan.")

# %% Alıştırma 4: Yumuşak hedef güncellemesi (τ = 0,005)
print("=" * 70)
print("Alıştırma 4: Yumuşak hedef güncellemesi")
q_yumusak, egri_yumusak = dqn_egit(tau=0.005)
yumusak = degerlendir(acgozlu_politika(q_yumusak))
ozet("DQN (her 500 adımda kopya)", dqn42)
ozet("DQN (yumuşak, τ=0,005)", yumusak)


def kayan(egri, n=50):
    return np.convolve(egri, np.ones(n) / n, mode="valid")


for ad, e in (("kopya", egri42), ("yumuşak", egri_yumusak)):
    k = kayan(e)
    print(f"  {ad:8s} kayan ortalama: son 50 oturum {np.mean(e[-50:]):.3f}; son 300 oturumda kayan "
          f"ortalamanın adım adım değişiminin std'si {np.std(np.diff(k[-300:])):.4f}")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.arange(50, 601), kayan(egri42), label="her 500 adımda kopya (bölüm)")
ax.plot(np.arange(50, 601), kayan(egri_yumusak), label="yumuşak güncelleme, τ=0,005")
ax.axhline(np.mean(ogretmen["artis"]), ls="--", color="tab:green", label="öğretmen kuralı")
ax.set_xlabel("Eğitimdeki öğrenci (oturum)"); ax.set_ylabel("Ustalık artışı (50'lik kayan ortalama)")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(CIKTI / "bolum15_alistirma4_egri.png", dpi=150); plt.close(fig)
print("Yorum: Eğri belirgin biçimde düzleşmedi (kayan ortalamanın adım adım değişimi neredeyse aynı).")
print("Her oturum farklı bir öğrenci olduğu için dalgalanmanın büyük kısmı öğrencilerden geliyor;")
print("hedef ağın güncellenme biçimi bunu değiştirmiyor. Test sonucu iyileşti (0,521, bırakma %2,6),")
print("ama bu, Alıştırma 2'deki tohum yayılımının (0,41-0,52) üst ucunda; tek tohumla yumuşak")
print("güncellemenin daha iyi olduğunu söyleyemeyiz.")

# %% Alıştırma 5: Art arda yanlış sayısı gözlemden çıkarılınca
print("=" * 70)
print("Alıştırma 5: 7 sayılık gözlem")
q_7, _ = dqn_egit(seri_gozlemi=False)
yedi = degerlendir(acgozlu_politika(q_7), seri_gozlemi=False)
ozet("DQN (8 sayı, bölüm)", dqn42)
ozet("DQN (7 sayı)", yedi)
alt_gruplar("DQN (8 sayı, bölüm)", dqn42, ESIK)
alt_gruplar("DQN (7 sayı)", yedi, ESIK)
print("Yorum: Bu tohumda bilgi çıkarılınca bırakma azaldı (%10,2'den %4,8'e). Ayrı bir denemede")
print("tohum 1 ile tersi oldu (8 sayıyla %1,6, 7 sayıyla %5,0). Fark tohum yayılımının içinde;")
print("tek tohumla 'bilgi gereksizmiş' sonucu çıkmaz. Art arda yanlış sayısı, bırakma kuralını")
print("doğrudan taşıyan bilgi; DQN onu kullanmayı her zaman öğrenmiyor, ama kayıtta yoksa hiçbir")
print("politika onu kullanamaz. Bir öğrenme sistemi risk işaretlerini kaydetmeli; politikanın onları")
print("gerçekten kullandığını da birden çok tohum ve alt grupla ayrıca sınamak gerekiyor.")

# %% Alıştırma 6: Yanlış varsayım (öğrenci en çok 0,85 başarıda öğreniyor)
print("=" * 70)
print("Alıştırma 6: Ortam değişti, etmen eski ortamda eğitildi")
yeni = {"öğretmen kuralı": degerlendir(ogretmen_kurali, uygun_p=0.85),
        "DQN (eski ortamda eğitildi)": degerlendir(acgozlu_politika(q42), uygun_p=0.85)}
print("Eski ortam (0,65):")
ozet("öğretmen kuralı", ogretmen); ozet("DQN (eski ortamda eğitildi)", dqn42)
print("Yeni ortam (0,85):")
for ad, k in yeni.items():
    ozet(ad, k)
for ad, eski_k in (("öğretmen kuralı", ogretmen), ("DQN (eski ortamda eğitildi)", dqn42)):
    print(f"  {ad:28s} ustalık artışındaki değişim: {np.mean(yeni[ad]['artis']) - np.mean(eski_k['artis']):+.3f}"
          f" (%{100 * (np.mean(yeni[ad]['artis']) / np.mean(eski_k['artis']) - 1):+.0f})")
print("Yorum: Yeni ortamda iki politika da kaybediyor: Öğrenciler daha yavaş ustalaştığı için")
print("daha çok yanlış yapıyor ve bırakma artıyor. Öğretmen kuralı daha az kaybediyor (%34'e karşı")
print("%44) ve bırakması yine daha düşük. DQN, eski ortamda en iyi olan zorluk dengesini ezberledi;")
print("öğretmen kuralı ise ortamın içindeki bir sayıya değil, başarı oranına bakan basit bir ilkeye")
print("dayanıyor. Tek tohumla da olsa, varsayım hatasına daha dayanıklı olan öğretmen kuralı.")
print("Doroudi vd. (2019) en başarılı çalışmaların etmeni")
print("öğrenme bilimlerinin bulgularıyla sınırlandıranlar olduğunu ve politikanın gerçek öğrenciden")
print("önce çevrim dışı değerlendirilmesini öneriyor. Bu deney de aynı şeyi söylüyor: Benzetimdeki")
print("üstünlük, benzetimin varsayımları kadar güvenilir.")
print(f"Toplam süre: {time.perf_counter() - BASLANGIC:.0f} sn")
