# Bölüm 7 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çalıştırma: cd pytorch_education && python3 cozumler/bolum07_cozumler.py
# Not: Bölüm betiği içe aktarılınca her şeyi çalıştırdığı için gereken işlevler buraya
#      kopyalandı. Veri kodla üretilir (sentetik); gerçek öğrencilere ait değildir.
# Not: Alıştırma 6 (UCI'daki gerçek veri seti) veri indirmeyi gerektirdiği için atlandı.

import copy
import time
from pathlib import Path

import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(1)
torch.manual_seed(0)
CIKTI = Path(__file__).resolve().parent / "ciktilar"
CIKTI.mkdir(exist_ok=True)
BASLANGIC = time.time()

def sure():
    print(f"[geçen süre: {time.time() - BASLANGIC:.0f} sn]")

# %% Bölüm 7'den kopyalanan işlevler
SINIFLAR = ["terk", "devam", "mezun"]
SUTUNLAR = ["yas", "burslu", "harc_borcu", "calisan",
            "ilk_donem_ort", "ilk_donem_gecme", "devam_orani", "lms_giris"]

def terk_verisi_uret(n=3000, tohum=7):
    """Sekiz gözlenen sütun ve üç sınıflı sonuç üretir (0 terk, 1 devam, 2 mezun)."""
    g = torch.Generator().manual_seed(tohum)
    r = lambda: torch.randn(n, generator=g)
    b = lambda p: (torch.rand(n, generator=g) < p).float()
    calisan = b(0.3)
    yas = 18 - 4 * torch.log(torch.rand(n, generator=g)) + 3 * calisan
    burslu, harc_borcu = b(0.25), b(0.10 + 0.08 * calisan)
    hazirlik, motivasyon = r(), r()                 # gözlenmeyen iki etken
    ilk_ort = (60 + 12 * hazirlik + 6 * r()).clamp(0, 100)
    ilk_gecme = torch.sigmoid(1.5 + 1.2 * hazirlik + 0.6 * r())
    devam_orani = (0.78 + 0.08 * motivasyon - 0.15 * calisan + 0.08 * r()).clamp(0.2, 1)
    lms = (10 + 3 * motivasyon - 3 * calisan + 3 * r()).round().clamp(min=0)
    basari = (hazirlik + 0.8 * motivasyon - 1.3 * harc_borcu + 0.4 * burslu
              - 0.04 * (yas - 20) + (0.6 + 0.4 * calisan) * r())
    esik = torch.quantile(basari, torch.tensor([0.32, 0.50]))
    y = torch.bucketize(basari, esik)               # 0 terk, 1 devam, 2 mezun
    X = torch.stack([yas, burslu, harc_borcu, calisan,
                     ilk_ort, ilk_gecme, devam_orani, lms], dim=1)
    return X, y

def tabakali_bol(y, oranlar=(0.6, 0.2, 0.2), tohum=0):
    """Her sınıfı ayrı karıştırıp aynı oranlarda üç kümeye dağıtır."""
    g = torch.Generator().manual_seed(tohum)
    parcalar = [[], [], []]
    for k in y.unique():
        idx = (y == k).nonzero().squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=g)]
        n1 = round(oranlar[0] * len(idx)); n2 = n1 + round(oranlar[1] * len(idx))
        for parca, dilim in zip(parcalar, (idx[:n1], idx[n1:n2], idx[n2:])):
            parca.append(dilim)
    return [torch.cat(p)[torch.randperm(sum(map(len, p)), generator=g)] for p in parcalar]

class TerkRiskiAgi(nn.Module):
    def __init__(self, girdi=8, cikis=1):
        super().__init__()
        self.katmanlar = nn.Sequential(
            nn.Linear(girdi, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, cikis),
        )

    def forward(self, x):
        return self.katmanlar(x)

def egit(model, kayip_fn, X_e, y_e, donem=120, yigin=64, lr=1e-3, tohum=1):
    uretec = torch.Generator().manual_seed(tohum)
    iyilestirici = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(donem):
        for idx in torch.randperm(len(X_e), generator=uretec).split(yigin):
            kayip = kayip_fn(model(X_e[idx]), y_e[idx])
            iyilestirici.zero_grad(); kayip.backward(); iyilestirici.step()
    return model.eval()

def terk_olasiligi(model, X_o):
    with torch.inference_mode():
        return torch.sigmoid(model(X_o)).squeeze(1)

def karisiklik_matrisi(gercek, tahmin, sinif_sayisi=2):
    """Satırlar gerçek sınıf, sütunlar tahmin edilen sınıf."""
    m = torch.zeros(sinif_sayisi, sinif_sayisi, dtype=torch.long)
    m.index_put_((gercek.long(), tahmin.long()), torch.ones(len(gercek), dtype=torch.long),
                 accumulate=True)
    return m

def ikili_olcutler(gercek, tahmin):
    dp = ((tahmin == 1) & (gercek == 1)).sum().item()   # doğru pozitif
    yp = ((tahmin == 1) & (gercek == 0)).sum().item()   # yanlış pozitif
    yn = ((tahmin == 0) & (gercek == 1)).sum().item()   # yanlış negatif
    dn = ((tahmin == 0) & (gercek == 0)).sum().item()   # doğru negatif
    kesinlik = dp / max(dp + yp, 1)
    duyarlilik = dp / max(dp + yn, 1)
    f1 = 2 * kesinlik * duyarlilik / max(kesinlik + duyarlilik, 1e-12)
    return {"dogruluk": (dp + dn) / len(gercek), "kesinlik": kesinlik,
            "duyarlilik": duyarlilik, "f1": f1, "yp_orani": yp / max(yp + dn, 1)}

def yazdir(ad, o):
    print(f"{ad:<22} doğruluk {o['dogruluk']:.3f} | kesinlik {o['kesinlik']:.3f} | "
          f"duyarlılık {o['duyarlilik']:.3f} | F1 {o['f1']:.3f}")

def esik_sec(gercek, olasilik, hedef_duyarlilik=0.85):
    """7.7'deki kural: duyarlılığı hedefin altına düşürmeyen en yüksek eşik."""
    esikler = torch.arange(0.05, 0.96, 0.05)
    uygun = [e.item() for e in esikler
             if ikili_olcutler(gercek, (olasilik >= e).float())["duyarlilik"] >= hedef_duyarlilik]
    return round(max(uygun), 2)

# Bölümdeki veri, bölme ve ikili model
X, y3 = terk_verisi_uret()
y_terk = (y3 == 0).float()

def hazirla(tohum=0, sutunlar=None):
    """Tabakalı bölme ve yalnızca eğitimden hesaplanan ölçekleme."""
    Xs = X if sutunlar is None else X[:, sutunlar]
    e_idx, d_idx, t_idx = tabakali_bol(y3, tohum=tohum)
    ort, std = Xs[e_idx].mean(dim=0), Xs[e_idx].std(dim=0)
    return e_idx, d_idx, t_idx, (Xs[e_idx] - ort) / std, (Xs[d_idx] - ort) / std, (Xs[t_idx] - ort) / std

egitim_idx, dogr_idx, test_idx, X_egitim, X_dogr, X_test = hazirla()
y_dogr = y_terk[dogr_idx]
torch.manual_seed(42)
ikili = egit(TerkRiskiAgi(), nn.BCEWithLogitsLoss(), X_egitim, y_terk[egitim_idx].unsqueeze(1))
p_dogr = terk_olasiligi(ikili, X_dogr)

# %% Alıştırma 1: Mezun olmayı pozitif sınıf yapmak
print("=== Alıştırma 1: Pozitif sınıf = mezun ===")
y_mezun = (y3 == 2).float()
torch.manual_seed(42)
mezun_modeli = egit(TerkRiskiAgi(), nn.BCEWithLogitsLoss(), X_egitim, y_mezun[egitim_idx].unsqueeze(1))
p_mezun = terk_olasiligi(mezun_modeli, X_dogr)           # burada "mezun olma olasılığı"
yazdir("Pozitif: terk", ikili_olcutler(y_dogr, (p_dogr >= 0.5).float()))
yazdir("Pozitif: mezun", ikili_olcutler(y_mezun[dogr_idx], (p_mezun >= 0.5).float()))
print(f"Doğrulamadaki mezun oranı: {y_mezun[dogr_idx].mean():.2f} (terk oranı 0.32)")
print("Yorum: Kesinlik artık 'mezun dediklerimizin kaçı mezun oldu?', duyarlılık ise")
print("'mezun olanların kaçını bulduk?' sorusunu yanıtlıyor. Pozitif sınıf yarı yarıya yaygın")
print("olduğu için iki ölçüt de yükselir; bu sayılar danışmanın terk sorusunu yanıtlamaz.")
sure()

# %% Alıştırma 2: Ağırlıklı modelin karışıklık matrisi ve elle hesap
print("\n=== Alıştırma 2: Ağırlıklı model, eşik 0.5 ===")
pozitif, negatif = y_terk[egitim_idx].sum(), (1 - y_terk[egitim_idx]).sum()
torch.manual_seed(42)
agirlikli = egit(TerkRiskiAgi(), nn.BCEWithLogitsLoss(pos_weight=negatif / pozitif),
                 X_egitim, y_terk[egitim_idx].unsqueeze(1))
tahmin_a = (terk_olasiligi(agirlikli, X_dogr) >= 0.5).float()
m = karisiklik_matrisi(y_dogr, tahmin_a)
print("Karışıklık matrisi (satır gerçek, sütun tahmin):\n", m)
dn, yp, yn, dp = m[0, 0].item(), m[0, 1].item(), m[1, 0].item(), m[1, 1].item()
print(f"Elle: kesinlik = {dp}/({dp}+{yp}) = {dp / (dp + yp):.3f} | "
      f"duyarlılık = {dp}/({dp}+{yn}) = {dp / (dp + yn):.3f}")
yazdir("ikili_olcutler", ikili_olcutler(y_dogr, tahmin_a))
sure()

# %% Alıştırma 3: Eğitim işlevine erken durdurma
# Bölüm 6.9'daki gibi her dönem sonunda doğrulama kaybı ölçülür ve en iyi ağırlıklar
# copy.deepcopy ile saklanır. Üst sınır bölümdeki 120 dönem; sabır 20 dönem.
print("\n=== Alıştırma 3: Erken durdurmalı eğitim ===")
def egit_erken_durdur(model, kayip_fn, X_e, y_e, X_d, y_d, donem=120, yigin=64, lr=1e-3,
                      tohum=1, sabir=20):
    uretec = torch.Generator().manual_seed(tohum)
    iyilestirici = torch.optim.Adam(model.parameters(), lr=lr)
    en_iyi, en_iyi_durum, en_iyi_donem, bekleme = float("inf"), None, -1, 0
    for donem_no in range(donem):
        model.train()
        for idx in torch.randperm(len(X_e), generator=uretec).split(yigin):
            kayip = kayip_fn(model(X_e[idx]), y_e[idx])
            iyilestirici.zero_grad(); kayip.backward(); iyilestirici.step()
        model.eval()
        with torch.inference_mode():
            d_kayip = kayip_fn(model(X_d), y_d).item()
        if d_kayip < en_iyi:
            en_iyi, en_iyi_durum, en_iyi_donem, bekleme = d_kayip, copy.deepcopy(model.state_dict()), donem_no, 0
        else:
            bekleme += 1
            if bekleme >= sabir:
                break
    model.load_state_dict(en_iyi_durum)
    return model.eval(), en_iyi_donem, donem_no + 1

torch.manual_seed(42)
erken, en_iyi_donem, kosulan = egit_erken_durdur(
    TerkRiskiAgi(), nn.BCEWithLogitsLoss(), X_egitim, y_terk[egitim_idx].unsqueeze(1),
    X_dogr, y_dogr.unsqueeze(1))
print(f"Eğitim {kosulan} dönem sürdü; saklanan dönem: {en_iyi_donem}")
for ad, model in [("Bölümdeki (120 dönem)", ikili), ("Erken durdurmalı", erken)]:
    p_d = terk_olasiligi(model, X_dogr)
    esik = esik_sec(y_dogr, p_d)
    o = ikili_olcutler(y_terk[test_idx], (terk_olasiligi(model, X_test) >= esik).float())
    print(f"{ad:<22}: seçilen eşik {esik} | test duyarlılığı {o['duyarlilik']:.3f} | "
          f"test kesinliği {o['kesinlik']:.3f}")
sure()

# %% Alıştırma 4: Beş farklı bölme tohumu
print("\n=== Alıştırma 4: tabakali_bol için beş tohum ===")
print("Tohum | seçilen eşik | doğrulama duyarlılığı | test duyarlılığı")
test_duy = []
for tohum in range(5):
    e_i, d_i, t_i, Xe, Xd, Xt = hazirla(tohum)
    torch.manual_seed(42)
    m4 = egit(TerkRiskiAgi(), nn.BCEWithLogitsLoss(), Xe, y_terk[e_i].unsqueeze(1))
    p_d = terk_olasiligi(m4, Xd)
    esik = esik_sec(y_terk[d_i], p_d)
    d_duy = ikili_olcutler(y_terk[d_i], (p_d >= esik).float())["duyarlilik"]
    t_duy = ikili_olcutler(y_terk[t_i], (terk_olasiligi(m4, Xt) >= esik).float())["duyarlilik"]
    test_duy.append(t_duy)
    print(f"{tohum:5d} | {esik:12.2f} | {d_duy:21.3f} | {t_duy:16.3f}")
td = torch.tensor(test_duy)
print(f"Test duyarlılığı: ortalama {td.mean():.3f}, en küçük {td.min():.3f}, en büyük {td.max():.3f}")
print(f"Beş bölmenin {(td < 0.85).sum().item()} tanesinde test duyarlılığı 0.85 hedefinin altında.")
print("Yorum: Doğrulamada hedefi 'tam sınırda' sağlayan eşik, testte bölmenin şansına göre")
print("hedefin altına da üstüne de düşebiliyor. Bölümdeki bölme (tohum 0) aralığın en kötü")
print("ucunda; 7.11'deki düşüşün bir kısmı bu bölmenin şansından geliyor.")
sure()

# %% Alıştırma 5: calisan sütunu olmadan ve gruplara ayrı eşik
print("\n=== Alıştırma 5: calisan sütunu çıkarıldı ===")
yedi = [i for i, s in enumerate(SUTUNLAR) if s != "calisan"]
_, _, _, Xe7, Xd7, _ = hazirla(0, sutunlar=yedi)
torch.manual_seed(42)
model7 = egit(TerkRiskiAgi(girdi=7), nn.BCEWithLogitsLoss(), Xe7, y_terk[egitim_idx].unsqueeze(1))
p7 = terk_olasiligi(model7, Xd7)
esik7 = esik_sec(y_dogr, p7)
calisan_dogr = X[dogr_idx, SUTUNLAR.index("calisan")] == 1
gruplar = [("Çalışmayan", ~calisan_dogr), ("Çalışan", calisan_dogr)]

def grup_tablosu(baslik, olasilik, esikler):
    print(baslik)
    for (ad, maske), e in zip(gruplar, esikler):
        o = ikili_olcutler(y_dogr[maske], (olasilik[maske] >= e).float())
        print(f"  {ad:<11} eşik {e:.2f} | duyarlılık {o['duyarlilik']:.3f} | "
              f"yanlış pozitif oranı {o['yp_orani']:.3f} | kesinlik {o['kesinlik']:.3f}")

grup_tablosu("8 sütunlu model (bölüm 7.10), tek eşik:", p_dogr, [0.3, 0.3])
grup_tablosu(f"7 sütunlu model (calisan yok), tek eşik {esik7}:", p7, [esik7, esik7])

# Gruplara ayrı eşik: çalışmayanlarda eşik aynı kalır; çalışanlarda yanlış pozitif oranını
# çalışmayanlarınkine en yakın yapan eşik 0.01 adımlı bir taramayla seçilir.
maske0, maske1 = gruplar[0][1], gruplar[1][1]
hedef_yp = ikili_olcutler(y_dogr[maske0], (p7[maske0] >= esik7).float())["yp_orani"]
aday = [round(e, 2) for e in torch.arange(0.05, 0.96, 0.01).tolist()]
esik_calisan = min(aday, key=lambda e: abs(
    ikili_olcutler(y_dogr[maske1], (p7[maske1] >= e).float())["yp_orani"] - hedef_yp))
grup_tablosu("7 sütunlu model, gruplara ayrı eşik:", p7, [esik7, esik_calisan])
print("Artısı: Okulu bırakmayacak çalışan öğrenciler artık daha sık yanlış işaretlenmez.")
print("Eksisi: Çalışan grupta duyarlılık düşer, yani riskli çalışan öğrenciler daha çok kaçar;")
print("ayrıca karar için grup bilgisi gerekir ve aynı olasılıktaki iki öğrenciye farklı karar")
print("verilir. Hangisinin kabul edilebilir olduğu kurumsal ve etik bir karardır.")
sure()

# %% Alıştırma 6: Gerçek UCI veri seti
print("\n=== Alıştırma 6 ===")
print("Atlandı: veri indirme gerekiyor (UCI 'Predict Students' Dropout and Academic Success').")

# %% Şekil: Alıştırma 4'teki test duyarlılıkları
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.bar(range(5), test_duy, color="tab:blue")
ax.axhline(0.85, color="gray", linestyle="--", label="Hedef duyarlılık (0,85)")
ax.set_xticks(range(5), [f"tohum {t}" for t in range(5)])
ax.set_ylim(0.6, 1.0); ax.set_ylabel("Test duyarlılığı"); ax.legend()
ax.set_title("Alıştırma 7.4: Bölme tohumuna göre test duyarlılığı")
fig.tight_layout()
fig.savefig(CIKTI / "bolum07_alistirma4_tohumlar.png", dpi=150)
plt.close(fig)
print(f"\nToplam süre: {time.time() - BASLANGIC:.0f} sn")
