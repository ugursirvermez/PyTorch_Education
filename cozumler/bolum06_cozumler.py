# Bölüm 6 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çalıştırma: cd pytorch_education && python3 cozumler/bolum06_cozumler.py
# Not: Bölüm betiği içe aktarılınca her şeyi çalıştırdığı için gereken işlevler buraya
#      kopyalandı. Bölümdeki işlevler eğitim verisini genel değişkenlerden okuyordu; burada
#      aynı işlevler veriyi argüman olarak alıyor, eğitim adımları değişmedi.
# Not: Süre sınırı için Alıştırma 6'daki çapraz doğrulama katlarında dönem sayısı 200'e
#      indirildi (açıklaması bölümün içinde). Diğer alıştırmalar bölümdeki ayarlarla koşar.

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

# %% Bölüm 6'dan kopyalanan işlevler
def ogrenci_verisi_uret(n=600, tohum=6):
    """Sekiz sütunlu sentetik öğrenci verisi; son dört sütun puanı etkilemez."""
    g = torch.Generator().manual_seed(tohum)
    saat = torch.rand(n, 1, generator=g) * 15                  # haftalık çalışma saati
    devam = 0.4 + torch.rand(n, 1, generator=g) * 0.6          # devam oranı
    odev = torch.rand(n, 1, generator=g)                       # ödev teslim oranı
    onceki = (65 + torch.randn(n, 1, generator=g) * 12).clamp(30, 100)  # önceki ortalama
    forum = torch.randint(0, 41, (n, 1), generator=g).float()  # forum mesajı
    video = torch.rand(n, 1, generator=g) * 600                # video izleme dakikası
    giris = torch.rand(n, 1, generator=g) * 24                 # en sık giriş saati
    mobil = torch.randint(0, 2, (n, 1), generator=g).float()   # mobilden mi bağlanıyor
    puan = (10 + 40 * (1 - torch.exp(-saat / 4))               # azalan getiri
            + 25 * torch.sigmoid(20 * (devam - 0.7))           # devamda eşik etkisi
            + 15 * odev + 0.3 * (onceki - 65)
            + torch.randn(n, 1, generator=g) * 5)              # ölçülemeyen etkenler
    X = torch.cat([saat, devam, odev, onceki, forum, video, giris, mobil], dim=1)
    return X, puan.clamp(0, 100)

def gercek_kural(x):
    """Veriyi ürettiğimiz kuralın gürültüsüz hâli; yalnızca sentetik veride bilinir."""
    saat, devam, odev, onceki = x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:4]
    return (10 + 40 * (1 - torch.exp(-saat / 4)) + 25 * torch.sigmoid(20 * (devam - 0.7))
            + 15 * odev + 0.3 * (onceki - 65)).clamp(0, 100)

class PuanAgi(nn.Module):
    def __init__(self, girdi=8, gizli=128, seyreltme=0.0):
        super().__init__()
        self.katmanlar = nn.Sequential(
            nn.Linear(girdi, gizli), nn.ReLU(), nn.Dropout(seyreltme),
            nn.Linear(gizli, gizli), nn.ReLU(), nn.Dropout(seyreltme),
            nn.Linear(gizli, 1),
        )

    def forward(self, x):
        return self.katmanlar(x)

kayip_fn = nn.MSELoss()

def olcekli_kumeler(X, y, egitim_idx, dogr_idx, test_idx=None, sutunlar=None):
    """6.2'deki ölçekleme: istatistikler yalnızca eğitim kümesinden hesaplanır."""
    if sutunlar is not None:
        X = X[:, sutunlar]
    x_ort, x_std = X[egitim_idx].mean(dim=0), X[egitim_idx].std(dim=0)
    y_ort, y_std = y[egitim_idx].mean(), y[egitim_idx].std()
    v = {"y_std": y_std,
         "Xe": (X[egitim_idx] - x_ort) / x_std, "ye": (y[egitim_idx] - y_ort) / y_std,
         "Xd": (X[dogr_idx] - x_ort) / x_std, "yd": (y[dogr_idx] - y_ort) / y_std}
    if test_idx is not None:
        v["Xt"], v["yt"] = (X[test_idx] - x_ort) / x_std, (y[test_idx] - y_ort) / y_std
    return v

def bir_donem(model, iyilestirici, Xe, ye, yigin=16, uretec=None):
    """Eğitim verisini karıştırır ve mini yığınlar hâlinde bir kez dolaşır."""
    model.train()
    sira = torch.randperm(len(Xe), generator=uretec)
    for idx in sira.split(yigin):
        kayip = kayip_fn(model(Xe[idx]), ye[idx])
        iyilestirici.zero_grad()
        kayip.backward()
        iyilestirici.step()

def kayip_hesapla(model, X_o, y_o):
    model.eval()
    with torch.inference_mode():
        return kayip_fn(model(X_o), y_o).item()

def egit(model, iyilestirici, v, donem_sayisi=600, tohum=1, yigin=16, gecmis_tut=True):
    """6.3'teki egit; gecmis_tut=False ise her dönem sonundaki ölçüm atlanır (yalnızca hız için)."""
    uretec = torch.Generator().manual_seed(tohum)
    gecmis = {"egitim": [], "dogrulama": []}
    for donem in range(donem_sayisi):
        bir_donem(model, iyilestirici, v["Xe"], v["ye"], yigin=yigin, uretec=uretec)
        if gecmis_tut:
            gecmis["egitim"].append(kayip_hesapla(model, v["Xe"], v["ye"]))
            gecmis["dogrulama"].append(kayip_hesapla(model, v["Xd"], v["yd"]))
    return gecmis

def mae_puan(model, X_o, y_o, y_std):
    """Ortalama mutlak hata, puan cinsinden."""
    model.eval()
    with torch.inference_mode():
        return ((model(X_o) - y_o).abs().mean() * y_std).item()

def egit_erken_durdur(model, iyilestirici, zamanlayici, v, sabir=100, en_cok=1000, tohum=1,
                      derin_kopya=True):
    """6.9'daki işlev. derin_kopya=False, Alıştırma 3'teki hatalı sürümü üretir."""
    uretec = torch.Generator().manual_seed(tohum)
    gecmis = {"egitim": [], "dogrulama": [], "lr": []}
    en_iyi_kayip, en_iyi_durum, bekleme = float("inf"), None, 0
    for donem in range(en_cok):
        bir_donem(model, iyilestirici, v["Xe"], v["ye"], uretec=uretec)
        d_kayip = kayip_hesapla(model, v["Xd"], v["yd"])
        gecmis["egitim"].append(kayip_hesapla(model, v["Xe"], v["ye"]))
        gecmis["dogrulama"].append(d_kayip)
        gecmis["lr"].append(iyilestirici.param_groups[0]["lr"])
        zamanlayici.step(d_kayip)
        if d_kayip < en_iyi_kayip:
            en_iyi_kayip, bekleme = d_kayip, 0
            en_iyi_durum = (copy.deepcopy(model.state_dict()) if derin_kopya
                            else model.state_dict())
            gecmis["en_iyi_donem"] = donem
        else:
            bekleme += 1
            if bekleme >= sabir:
                break
    model.load_state_dict(en_iyi_durum)
    return gecmis

def en_iyi_donem(gecmis):
    d = gecmis["dogrulama"]
    i = min(range(len(d)), key=d.__getitem__)
    return i, d[i]

# Bölümdeki veri ve bölme (tohum 0)
X, y = ogrenci_verisi_uret()
karistirma = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
v0 = olcekli_kumeler(X, y, karistirma[:150], karistirma[150:300], karistirma[300:])

# %% Alıştırma 1: Farklı bir bölme tohumu
print("=== Alıştırma 1: Bölme tohumu 0 ve 1 ===")
sonuc1 = {}
for tohum in [0, 1]:
    sira = torch.randperm(len(X), generator=torch.Generator().manual_seed(tohum))
    v = v0 if tohum == 0 else olcekli_kumeler(X, y, sira[:150], sira[150:300], sira[300:])
    torch.manual_seed(42)
    model = PuanAgi()
    gecmis = egit(model, torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0), v)
    i, d = en_iyi_donem(gecmis)
    sonuc1[tohum] = (i, d, mae_puan(model, v["Xe"], v["ye"], v["y_std"]),
                     mae_puan(model, v["Xd"], v["yd"], v["y_std"]))
    print(f"Bölme tohumu {tohum}: en iyi doğrulama dönemi {i} (kayıp {d:.3f}) | "
          f"eğitim MAE {sonuc1[tohum][2]:.2f} | doğrulama MAE {sonuc1[tohum][3]:.2f}")
    if tohum == 0:
        buyuk_v0 = model          # Alıştırma 2'de yığın 16 satırı için yeniden kullanılır
print("Yorum: Yalnızca bölme değişti; veri, model ve tohumlar aynı. En iyi dönem ve doğrulama")
print("hatası bölmeye göre oynuyor. Tek bir bölmeyle verilen bir ayar kararı, o bölmenin")
print("şansını da taşır; bu yüzden ya büyük doğrulama kümesi ya da çapraz doğrulama gerekir.")
sure()

# %% Alıştırma 2: Yığın boyu 4, 16 ve 64
print("\n=== Alıştırma 2: Yığın boyu ===")
print("Yığın | dönem başına güncelleme | 600 dönem sonra doğrulama MAE")
for yigin in [4, 16, 64]:
    guncelleme = -(-150 // yigin)                      # tavana yuvarlama: son yığın da sayılır
    if yigin == 16:
        model = buyuk_v0                               # Alıştırma 1'deki koşu
    else:
        torch.manual_seed(42)
        model = PuanAgi()
        egit(model, torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0), v0,
             yigin=yigin, gecmis_tut=False)
    print(f"{yigin:5d} | {guncelleme:23d} | {mae_puan(model, v0['Xd'], v0['yd'], v0['y_std']):.2f}")
print("Not: 600 dönem sabit tutulduğu için yığın 4 toplam 22.800, yığın 64 ise 1.800 adım atar.")
sure()

# %% Alıştırma 3: copy.deepcopy olmadan erken durdurma
print("\n=== Alıştırma 3: deepcopy ile ve deepcopy olmadan ===")
for derin in [True, False]:
    torch.manual_seed(42)
    model = PuanAgi()
    iyilestirici = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3.0)
    zamanlayici = torch.optim.lr_scheduler.ReduceLROnPlateau(iyilestirici, factor=0.5, patience=20)
    g = egit_erken_durdur(model, iyilestirici, zamanlayici, v0, derin_kopya=derin)
    ad = "copy.deepcopy(state_dict)" if derin else "yalnızca state_dict()"
    print(f"{ad:<26}: {len(g['dogrulama'])} dönem, saklanan dönem {g['en_iyi_donem']}, "
          f"yüklenen modelin doğrulama MAE {mae_puan(model, v0['Xd'], v0['yd'], v0['y_std']):.2f}")
print("Yorum: state_dict() tensörlerin kopyasını değil, modelin kendi tensörlerine bağlantı")
print("döndürür. İyileştirici ağırlıkları yerinde güncellediği için 'saklanan' durum da her")
print("adımda değişir; sonunda en iyi dönemin değil, son dönemin ağırlıkları yüklenir.")
sure()

# %% Alıştırma 4: Dört kat veri
print("\n=== Alıştırma 4: n = 2400, bölme 600/600/1200 ===")
X4, y4 = ogrenci_verisi_uret(n=2400)
sira4 = torch.randperm(len(X4), generator=torch.Generator().manual_seed(0))
v4 = olcekli_kumeler(X4, y4, sira4[:600], sira4[600:1200], sira4[1200:])
torch.manual_seed(42)
model4 = PuanAgi()
egit(model4, torch.optim.AdamW(model4.parameters(), lr=1e-3, weight_decay=0.0), v4,
     gecmis_tut=False)
e4, d4 = (mae_puan(model4, v4["Xe"], v4["ye"], v4["y_std"]),
          mae_puan(model4, v4["Xd"], v4["yd"], v4["y_std"]))
t4 = mae_puan(model4, v4["Xt"], v4["yt"], v4["y_std"])
alt4 = (gercek_kural(X4[sira4[1200:]]) - y4[sira4[1200:]]).abs().mean().item()
e0, d0 = sonuc1[0][2], sonuc1[0][3]
print(f"150 öğrenci : eğitim MAE {e0:.2f} | doğrulama MAE {d0:.2f} | açık {d0 - e0:.2f} puan")
print(f"600 öğrenci : eğitim MAE {e4:.2f} | doğrulama MAE {d4:.2f} | açık {d4 - e4:.2f} puan")
print(f"Test (1200 öğrenci): model {t4:.2f} | gerçek kuralın alt sınırı {alt4:.2f} | "
      f"fark {t4 - alt4:.2f} puan")
print("Not: Düzenlileştirmesiz büyük ağın son dönem ağırlıkları kullanıldı (600 dönem).")
sure()

# %% Alıştırma 5: Yalnızca dört girdi
print("\n=== Alıştırma 5: Yalnızca saat, devam, ödev, önceki ===")
v5 = olcekli_kumeler(X, y, karistirma[:150], karistirma[150:300], karistirma[300:],
                     sutunlar=[0, 1, 2, 3])
sonuc5 = {}
for ad, lam, p in ([(f"λ={l}", l, 0.0) for l in [0.0, 0.3, 1.0, 3.0, 10.0]]
                   + [(f"p={p}", 0.0, p) for p in [0.2, 0.3, 0.5]]):
    torch.manual_seed(42)
    m = PuanAgi(girdi=4, seyreltme=p)
    egit(m, torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=lam), v5, gecmis_tut=False)
    sonuc5[ad] = (mae_puan(m, v5["Xe"], v5["ye"], v5["y_std"]),
                  mae_puan(m, v5["Xd"], v5["yd"], v5["y_std"]))
for ad, (e, d) in sorted(sonuc5.items(), key=lambda s: s[1][1]):
    print(f"{ad:<7} | eğitim MAE {e:5.2f} | doğrulama MAE {d:5.2f}")
en_iyi5 = min(sonuc5, key=lambda k: sonuc5[k][1])
print(f"Dört girdiyle en iyi ayar: {en_iyi5}. Sekiz girdiyle bölümde en iyi ayar λ=3.0 idi "
      f"(doğrulama MAE 4.78).")
sure()

# %% Alıştırma 6: 5 katlı çapraz doğrulama ile λ seçimi
# Süre sınırı için her kat 200 dönem eğitildi (bölümde 600). Bir katın eğitim kümesi 240
# öğrenci (15 güncelleme/dönem), yani 200 dönem 3.000 adım eder (bölümde 6.000 adım).
# Son model de 300 öğrenciyle aynı dönem sayısıyla (200 dönem, 3.800 adım) eğitilir.
print("\n=== Alıştırma 6: 300 öğrenciyle 5 katlı çapraz doğrulama ===")
DONEM6 = 200
havuz = karistirma[:300]                     # eski eğitim + doğrulama kümeleri
katlar = havuz[torch.randperm(300, generator=torch.Generator().manual_seed(6))].chunk(5)
cv = {}
for lam in [0.3, 1.0, 3.0, 10.0]:
    hatalar = []
    for k in range(5):
        e_idx = torch.cat([katlar[j] for j in range(5) if j != k])
        v = olcekli_kumeler(X, y, e_idx, katlar[k])
        torch.manual_seed(42)
        m = PuanAgi()
        egit(m, torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=lam), v,
             donem_sayisi=DONEM6, gecmis_tut=False)
        hatalar.append(mae_puan(m, v["Xd"], v["yd"], v["y_std"]))
    cv[lam] = sum(hatalar) / 5
    print(f"λ = {lam:4.1f} | katların doğrulama MAE: "
          + " ".join(f"{h:.2f}" for h in hatalar) + f" | ortalama {cv[lam]:.2f}")
secilen = min(cv, key=cv.get)
v6 = olcekli_kumeler(X, y, havuz, havuz[:1], karistirma[300:])   # doğrulama kümesi yok
torch.manual_seed(42)
m6 = PuanAgi()
egit(m6, torch.optim.AdamW(m6.parameters(), lr=1e-3, weight_decay=secilen), v6,
     donem_sayisi=DONEM6, gecmis_tut=False)
t6 = mae_puan(m6, v6["Xt"], v6["yt"], v6["y_std"])
print(f"Seçilen λ = {secilen}; 300 öğrenciyle yeniden eğitilen model, test MAE {t6:.2f} puan "
      f"(bölüm 6.10: 5.02)")

# %% Özet şekil: Alıştırma 5'in doğrulama hataları
fig, ax = plt.subplots(figsize=(6.5, 3.5))
adlar = list(sonuc5)
ax.bar(range(len(adlar)), [sonuc5[a][1] for a in adlar], color="tab:blue")
ax.set_xticks(range(len(adlar)), adlar)
ax.set_ylabel("Doğrulama MAE (puan)")
ax.set_ylim(min(sonuc5[a][1] for a in adlar) - 0.5, max(sonuc5[a][1] for a in adlar) + 0.3)
ax.set_title("Alıştırma 6.5: Dört girdiyle düzenlileştirme ayarları")
fig.tight_layout()
fig.savefig(CIKTI / "bolum06_alistirma5_dort_girdi.png", dpi=150)
plt.close(fig)
print(f"\nToplam süre: {time.time() - BASLANGIC:.0f} sn")
