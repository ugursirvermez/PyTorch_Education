# Bölüm 6 — Eğitim döngüsü ve genelleme: aşırı öğrenen bir modeli iyileştirmek
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 12 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.

# %% 6.1 Daha gerçekçi bir öğrenci veri seti
import copy
import torch
from torch import nn
import matplotlib.pyplot as plt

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

X, y = ogrenci_verisi_uret()
print("X boyutu:", X.shape, "| y boyutu:", y.shape)

# %% 6.2 Üç küme: eğitim, doğrulama, test
karistirma = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
egitim_idx = karistirma[:150]
dogr_idx = karistirma[150:300]
test_idx = karistirma[300:]
print(f"Eğitim: {len(egitim_idx)} | Doğrulama: {len(dogr_idx)} | Test: {len(test_idx)}")

x_ort, x_std = X[egitim_idx].mean(dim=0), X[egitim_idx].std(dim=0)
y_ort, y_std = y[egitim_idx].mean(), y[egitim_idx].std()
olcekle_x = lambda x: (x - x_ort) / x_std
olcekle_y = lambda p: (p - y_ort) / y_std

X_egitim_o, y_egitim_o = olcekle_x(X[egitim_idx]), olcekle_y(y[egitim_idx])
X_dogr_o, y_dogr_o = olcekle_x(X[dogr_idx]), olcekle_y(y[dogr_idx])
X_test_o, y_test_o = olcekle_x(X[test_idx]), olcekle_y(y[test_idx])

# %% 6.3 Mini yığınlarla eğitim döngüsü
kayip_fn = nn.MSELoss()

def bir_donem(model, iyilestirici, yigin=16, uretec=None):
    """Eğitim verisini karıştırır ve mini yığınlar hâlinde bir kez dolaşır."""
    model.train()
    sira = torch.randperm(len(X_egitim_o), generator=uretec)
    for idx in sira.split(yigin):
        kayip = kayip_fn(model(X_egitim_o[idx]), y_egitim_o[idx])
        iyilestirici.zero_grad()
        kayip.backward()
        iyilestirici.step()

def kayip_hesapla(model, X_o, y_o):
    model.eval()
    with torch.inference_mode():
        return kayip_fn(model(X_o), y_o).item()

def egit(model, iyilestirici, donem_sayisi=600, tohum=1):
    uretec = torch.Generator().manual_seed(tohum)
    gecmis = {"egitim": [], "dogrulama": []}
    for donem in range(donem_sayisi):
        bir_donem(model, iyilestirici, uretec=uretec)
        gecmis["egitim"].append(kayip_hesapla(model, X_egitim_o, y_egitim_o))
        gecmis["dogrulama"].append(kayip_hesapla(model, X_dogr_o, y_dogr_o))
    return gecmis

def mae_puan(model, X_o, y_o):
    """Ortalama mutlak hata, puan cinsinden."""
    model.eval()
    with torch.inference_mode():
        return ((model(X_o) - y_o).abs().mean() * y_std).item()

# %% 6.4 Aşırı öğrenmeyi görmek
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

torch.manual_seed(42)
buyuk = PuanAgi()
iyilestirici = torch.optim.AdamW(buyuk.parameters(), lr=1e-3, weight_decay=0.0)
gecmis_buyuk = egit(buyuk, iyilestirici)

en_iyi = min(range(len(gecmis_buyuk["dogrulama"])), key=gecmis_buyuk["dogrulama"].__getitem__)
print(f"Parametre sayısı: {sum(p.numel() for p in buyuk.parameters())}")
print(f"Doğrulama kaybı en düşük: dönem {en_iyi}, {gecmis_buyuk['dogrulama'][en_iyi]:.3f}")
print(f"Son dönem | eğitim kaybı: {gecmis_buyuk['egitim'][-1]:.4f} "
      f"| doğrulama kaybı: {gecmis_buyuk['dogrulama'][-1]:.3f}")
print(f"MAE (puan) | eğitim: {mae_puan(buyuk, X_egitim_o, y_egitim_o):.2f} "
      f"| doğrulama: {mae_puan(buyuk, X_dogr_o, y_dogr_o):.2f}")

plt.figure(figsize=(7, 4))
plt.plot(gecmis_buyuk["egitim"], label="Eğitim")
plt.plot(gecmis_buyuk["dogrulama"], label="Doğrulama")
plt.axvline(en_iyi, color="gray", linestyle="--",
            label=f"En düşük doğrulama kaybı (dönem {en_iyi})")
plt.ylim(0, 0.4); plt.xlabel("Dönem"); plt.ylabel("Kayıp (MSE, ölçekli)")
plt.legend(); plt.title("Şekil 6.1 Aşırı öğrenen modelin kayıp eğrileri")
plt.savefig("sekil_6_1_asiri_ogrenme.png", dpi=200, bbox_inches="tight"); plt.close()

# %% 6.5 Kapasite: doğrusal model ile karşılaştırma
torch.manual_seed(42)
dogrusal = nn.Linear(8, 1)
egit(dogrusal, torch.optim.AdamW(dogrusal.parameters(), lr=1e-2, weight_decay=0.0),
     donem_sayisi=300)

print("Model            | Eğitim MAE | Doğrulama MAE")
for ad, m in [("Doğrusal (9 p.)", dogrusal), ("Büyük ağ (17.793 p.)", buyuk)]:
    print(f"{ad:<20} | {mae_puan(m, X_egitim_o, y_egitim_o):10.2f} "
          f"| {mae_puan(m, X_dogr_o, y_dogr_o):13.2f}")

# %% 6.6 Ağırlık azaltma (weight decay)
sonuclar = {}
for lam in [0.0, 0.3, 1.0, 3.0, 10.0]:
    torch.manual_seed(42)
    m = PuanAgi()
    egit(m, torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=lam))
    sonuclar[lam] = (mae_puan(m, X_egitim_o, y_egitim_o), mae_puan(m, X_dogr_o, y_dogr_o))
    print(f"λ = {lam:4.1f} | eğitim MAE: {sonuclar[lam][0]:.2f} "
          f"| doğrulama MAE: {sonuclar[lam][1]:.2f}")

lamlar = list(sonuclar)
plt.figure(figsize=(7, 4))
plt.plot(range(len(lamlar)), [sonuclar[l][0] for l in lamlar], marker="o", label="Eğitim")
plt.plot(range(len(lamlar)), [sonuclar[l][1] for l in lamlar], marker="o", label="Doğrulama")
plt.xticks(range(len(lamlar)), [str(l) for l in lamlar])
plt.xlabel("Ağırlık azaltma katsayısı λ"); plt.ylabel("MAE (puan)"); plt.legend()
plt.title("Şekil 6.2 Ağırlık azaltmanın eğitim ve doğrulama hatasına etkisi")
plt.savefig("sekil_6_2_agirlik_azaltma.png", dpi=200, bbox_inches="tight"); plt.close()

# %% 6.7 Seyreltme (dropout)
katman = nn.Dropout(p=0.5)
torch.manual_seed(0)
ornek = torch.ones(1, 8)
katman.train(); print("Eğitim kipinde  :", katman(ornek))
katman.eval();  print("Değerlendirmede :", katman(ornek))

for p in [0.2, 0.3, 0.5]:
    torch.manual_seed(42)
    m = PuanAgi(seyreltme=p)
    egit(m, torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0))
    sonuclar[f"p={p}"] = (mae_puan(m, X_egitim_o, y_egitim_o), mae_puan(m, X_dogr_o, y_dogr_o))
    print(f"p = {p} | eğitim MAE: {sonuclar[f'p={p}'][0]:.2f} "
          f"| doğrulama MAE: {sonuclar[f'p={p}'][1]:.2f}")

# %% 6.8 Öğrenme oranı zamanlayıcı
torch.manual_seed(42)
son_model = PuanAgi()
iyilestirici = torch.optim.AdamW(son_model.parameters(), lr=1e-3, weight_decay=3.0)
zamanlayici = torch.optim.lr_scheduler.ReduceLROnPlateau(
    iyilestirici, factor=0.5, patience=20)

# %% 6.9 Erken durdurma
def egit_erken_durdur(model, iyilestirici, zamanlayici, sabir=100, en_cok=1000, tohum=1):
    uretec = torch.Generator().manual_seed(tohum)
    gecmis = {"egitim": [], "dogrulama": [], "lr": []}
    en_iyi_kayip, en_iyi_durum, bekleme = float("inf"), None, 0
    for donem in range(en_cok):
        bir_donem(model, iyilestirici, uretec=uretec)
        d_kayip = kayip_hesapla(model, X_dogr_o, y_dogr_o)
        gecmis["egitim"].append(kayip_hesapla(model, X_egitim_o, y_egitim_o))
        gecmis["dogrulama"].append(d_kayip)
        gecmis["lr"].append(iyilestirici.param_groups[0]["lr"])
        zamanlayici.step(d_kayip)                     # doğrulama kaybına bakar
        if d_kayip < en_iyi_kayip:
            en_iyi_kayip, bekleme = d_kayip, 0
            en_iyi_durum = copy.deepcopy(model.state_dict())
            gecmis["en_iyi_donem"] = donem
        else:
            bekleme += 1
            if bekleme >= sabir:
                break
    model.load_state_dict(en_iyi_durum)              # en iyi ağırlıklara dön
    return gecmis

gecmis_son = egit_erken_durdur(son_model, iyilestirici, zamanlayici)
print(f"Eğitim {len(gecmis_son['dogrulama'])} dönemde durdu; "
      f"en iyi dönem: {gecmis_son['en_iyi_donem']}")
print(f"Öğrenme oranı: {gecmis_son['lr'][0]:.0e} -> {gecmis_son['lr'][-1]:.1e}")
ad = "λ=3 + zamanlayıcı + erken durdurma"
sonuclar[ad] = (mae_puan(son_model, X_egitim_o, y_egitim_o),
                mae_puan(son_model, X_dogr_o, y_dogr_o))
print(f"MAE (puan) | eğitim: {sonuclar[ad][0]:.2f} | doğrulama: {sonuclar[ad][1]:.2f}")

fig, (ust, alt) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
ust.plot(gecmis_son["egitim"], label="Eğitim")
ust.plot(gecmis_son["dogrulama"], label="Doğrulama")
ust.axvline(gecmis_son["en_iyi_donem"], color="gray", linestyle="--", label="Saklanan model")
ust.set_ylim(0, 0.4); ust.set_ylabel("Kayıp (MSE, ölçekli)"); ust.legend()
alt.step(range(len(gecmis_son["lr"])), gecmis_son["lr"], where="post")
alt.set_yscale("log"); alt.set_ylabel("Öğrenme oranı"); alt.set_xlabel("Dönem")
fig.suptitle("Şekil 6.3 Zamanlayıcı ve erken durdurma ile eğitim")
fig.savefig("sekil_6_3_erken_durdurma.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# %% 6.10 Seçim doğrulamayla, son söz testle
sonuclar["Büyük ağ (düzenlileştirmesiz)"] = sonuclar.pop(0.0)
sonuclar["Doğrusal model"] = (mae_puan(dogrusal, X_egitim_o, y_egitim_o),
                              mae_puan(dogrusal, X_dogr_o, y_dogr_o))
for ad, (e, d) in sorted(sonuclar.items(), key=lambda s: s[1][1]):
    ad = f"λ={ad}" if isinstance(ad, float) else ad
    print(f"{ad:<36} | eğitim MAE: {e:5.2f} | doğrulama MAE: {d:5.2f}")

test_mae = mae_puan(son_model, X_test_o, y_test_o)
print(f"Seçilen model, test kümesi ({len(test_idx)} öğrenci): MAE {test_mae:.2f} puan")

def gercek_kural(x):
    """Veriyi ürettiğimiz kuralın gürültüsüz hâli; yalnızca sentetik veride bilinir."""
    saat, devam, odev, onceki = x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:4]
    return (10 + 40 * (1 - torch.exp(-saat / 4)) + 25 * torch.sigmoid(20 * (devam - 0.7))
            + 15 * odev + 0.3 * (onceki - 65)).clamp(0, 100)

alt_sinir = (gercek_kural(X[test_idx]) - y[test_idx]).abs().mean().item()
print(f"Gerçek kuralın test MAE değeri (ulaşılabilecek alt sınır): {alt_sinir:.2f} puan")

# %% 6.11 Seçilen modeli kaydetmek
from pathlib import Path
klasor = Path("modeller"); klasor.mkdir(exist_ok=True)
torch.save({
    "model": son_model.state_dict(),
    "ayarlar": {"girdi": 8, "gizli": 128, "seyreltme": 0.0},
    "x_ort": x_ort, "x_std": x_std, "y_ort": y_ort, "y_std": y_std,
}, klasor / "puan_agi_bolum6.pt")
print("Kaydedildi:", klasor / "puan_agi_bolum6.pt")
