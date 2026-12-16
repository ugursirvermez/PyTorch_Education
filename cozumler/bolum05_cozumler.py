# Bölüm 5 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Bölüm 5'teki altı alıştırmanın hepsinin kodu burada. Alıştırma 6'daki "İpucu" notu
# kodun ürettiği sayılarla yazdırılır. Şekiller cozumler/ciktilar/ altına yazılır.
# Çalıştırma: cd pytorch_education && python3 cozumler/bolum05_cozumler.py

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(42)
CIKTI_KLASORU = Path(__file__).resolve().parent / "ciktilar"
CIKTI_KLASORU.mkdir(exist_ok=True)

# Bölüm 5'ten kopyalanan işlev ve sınıflar
def ogrenci_verisi_uret(n=200, tohum=42):
    """Çalışma saati ve devam oranından final puanı üreten sentetik veri."""
    uretec = torch.Generator().manual_seed(tohum)
    calisma_saati = torch.rand(n, 1, generator=uretec) * 15        # haftada 0-15 saat
    devam_orani = 0.4 + torch.rand(n, 1, generator=uretec) * 0.6    # yüzde 40-100
    gurultu = torch.randn(n, 1, generator=uretec) * 6               # ölçülemeyen etkenler
    puan = 15 + 3 * calisma_saati + 35 * devam_orani + gurultu
    puan = puan.clamp(0, 100)
    X = torch.cat([calisma_saati, devam_orani], dim=1)
    return X, puan

class PuanTahminci(nn.Module):
    def __init__(self, girdi=2):        # girdi parametresi Alıştırma 5 için eklendi
        super().__init__()
        self.dogrusal = nn.Linear(in_features=girdi, out_features=1)

    def forward(self, x):
        return self.dogrusal(x)

class PuanTahminciDerin(nn.Module):
    def __init__(self, gizli=16, girdi=2):
        super().__init__()
        self.katmanlar = nn.Sequential(
            nn.Linear(girdi, gizli),
            nn.ReLU(),
            nn.Linear(gizli, 1),
        )

    def forward(self, x):
        return self.katmanlar(x)

def veri_hazirla(X, y, egitim_orani=0.8):
    """5.2'deki ayrım ve ölçekleme: istatistikler yalnızca eğitim kümesinden."""
    karistirma = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    sinir = int(egitim_orani * len(X))
    e_idx, t_idx = karistirma[:sinir], karistirma[sinir:]
    v = {"X_e": X[e_idx], "y_e": y[e_idx], "X_t": X[t_idx], "y_t": y[t_idx]}
    v["x_ort"], v["x_std"] = v["X_e"].mean(dim=0), v["X_e"].std(dim=0)
    v["y_ort"], v["y_std"] = v["y_e"].mean(), v["y_e"].std()
    v["X_e_o"] = (v["X_e"] - v["x_ort"]) / v["x_std"]
    v["X_t_o"] = (v["X_t"] - v["x_ort"]) / v["x_std"]
    v["y_e_o"] = (v["y_e"] - v["y_ort"]) / v["y_std"]
    v["y_t_o"] = (v["y_t"] - v["y_ort"]) / v["y_std"]
    return v

def egit(model, X_e, y_e, X_t, y_t, donem_sayisi=200, ogrenme_orani=0.1,
         iyilestirici_sinifi=torch.optim.SGD, sifirla=True, yazdir=False, izle=None):
    """5.5'teki eğitim döngüsü. Eklenenler: iyilestirici_sinifi (Alıştırma 6),
    sifirla=False ile zero_grad satırının silinmesi (Alıştırma 2), yazdir ve izle."""
    kayip_fn = nn.MSELoss()
    iyilestirici = iyilestirici_sinifi(model.parameters(), lr=ogrenme_orani)
    gecmis = {"egitim": [], "test": []}
    for donem in range(donem_sayisi):
        model.train()
        tahmin = model(X_e)                # 1. ileri geçiş
        kayip = kayip_fn(tahmin, y_e)      # 2. kaybı hesapla
        if sifirla:
            iyilestirici.zero_grad()       # 3. eski gradyanları sil
        kayip.backward()                   # 4. geri yayılım
        iyilestirici.step()                # 5. parametreleri güncelle

        model.eval()
        with torch.inference_mode():
            test_kayip = kayip_fn(model(X_t), y_t)
        gecmis["egitim"].append(kayip.item())
        gecmis["test"].append(test_kayip.item())
        if izle is not None:
            izle(donem, model)
        if yazdir and (donem % 40 == 0 or donem == donem_sayisi - 1):
            print(f"Dönem {donem:3d} | eğitim kaybı: {kayip.item():.4f} | test kaybı: {test_kayip.item():.4f}")
    return gecmis

def test_mae(model, v):
    model.eval()
    with torch.inference_mode():
        tahmin_puan = model(v["X_t_o"]) * v["y_std"] + v["y_ort"]
    return (tahmin_puan - v["y_t"]).abs().mean().item()

def katsayilari_geri_cevir(model, v):
    """5.7'deki dönüşüm: ölçekli ağırlıkları puan birimine çevirir."""
    w = model.dogrusal.weight.detach().squeeze()
    b = model.dogrusal.bias.detach().squeeze()
    w_orijinal = w * v["y_std"] / v["x_std"]
    b_orijinal = v["y_ort"] + v["y_std"] * b - (w_orijinal * v["x_ort"]).sum()
    return w_orijinal, b_orijinal

def dogrusal_model_kur(girdi=2):
    torch.manual_seed(42)          # bölümdeki başlangıç ağırlıklarının aynısı
    return PuanTahminci(girdi)

def derin_model_kur(girdi=2):
    torch.manual_seed(42)
    return PuanTahminciDerin(girdi=girdi)

X, y = ogrenci_verisi_uret()
veri = veri_hazirla(X, y)
v_args = (veri["X_e_o"], veri["y_e_o"], veri["X_t_o"], veri["y_t_o"])

# %% Alıştırma 1: öğrenme oranı
print("Alıştırma 1")
plt.figure(figsize=(7, 4))
for oran in [0.001, 0.1, 1.5]:
    model = dogrusal_model_kur()
    gecmis = egit(model, *v_args, ogrenme_orani=oran)
    e = gecmis["egitim"]
    print(f"öğrenme oranı {oran:<5} | dönem 0: {e[0]:.4f} | dönem 10: {e[10]:.4g} "
          f"| dönem 199: {e[-1]:.4g}")
    plt.plot(e, label=f"öğrenme oranı {oran}")
plt.yscale("log"); plt.xlabel("Dönem"); plt.ylabel("Eğitim kaybı (MSE, ölçekli)")
plt.legend(); plt.title("Alıştırma 5.1: öğrenme oranına göre kayıp")
plt.savefig(CIKTI_KLASORU / "bolum05_alistirma1_ogrenme_orani.png", dpi=150, bbox_inches="tight")
plt.close()
# Yorum: 0,001 ile kayıp 200 dönemde çok az iner; adımlar fazla küçük. 1,5 ile her adım
# çukurun karşı duvarını aşar, salınım büyür ve kayıp dağılır. 0,1 bölümdeki sonucu verir.

# %% Alıştırma 2: gradyanları sıfırlamayı unutmak
print("\nAlıştırma 2")
# Her dönemden sonra .grad'ı yazdırıyoruz. Yanına o dönemin kendi gradyanını (ayrıca
# hesaplanan) ve bu gradyanların bugüne kadarki toplamını koyuyoruz: .grad toplama eşitse
# gradyanlar birikiyor demektir.
kayip_fn = nn.MSELoss()
birikmis = torch.zeros(2)
def grad_yazdir(donem, model):
    global birikmis
    agirlik = model.dogrusal.weight
    # O dönemin kendi gradyanı: şimdiki .grad eksi bir önceki dönemin .grad değeri.
    bu_donem = agirlik.grad.squeeze() - birikmis
    birikmis = agirlik.grad.squeeze().clone()
    if donem < 6 or donem % 40 == 0 or donem == 199:
        g = agirlik.grad.squeeze().tolist()
        print(f"  dönem {donem:3d} sonrası weight.grad = [{g[0]:8.4f}, {g[1]:8.4f}] "
              f"| bu dönemin kendi gradyanı = [{bu_donem[0]:8.4f}, {bu_donem[1]:8.4f}]")

# Denetim: ilk iki dönemin gradyanlarını sıfırlamalı bir kopyada ayrıca hesaplıyoruz.
kontrol = dogrusal_model_kur()
kontrol_iyilestirici = torch.optim.SGD(kontrol.parameters(), lr=0.1)
ayri_gradyanlar = []
for _ in range(2):
    kontrol_iyilestirici.zero_grad()
    kayip_fn(kontrol(veri["X_e_o"]), veri["y_e_o"]).backward()
    ayri_gradyanlar.append(kontrol.dogrusal.weight.grad.squeeze().clone())
    kontrol_iyilestirici.step()
print("Sıfırlamalı kopyada 1. ve 2. dönemin gradyanı:",
      [round(v, 4) for v in ayri_gradyanlar[0].tolist()],
      [round(v, 4) for v in ayri_gradyanlar[1].tolist()],
      "| toplamları:", [round(v, 4) for v in (ayri_gradyanlar[0] + ayri_gradyanlar[1]).tolist()])

model = dogrusal_model_kur()
gecmis_sifirsiz = egit(model, *v_args, sifirla=False, izle=grad_yazdir)
model = dogrusal_model_kur()
gecmis_sifirli = egit(model, *v_args)
for donem in [0, 5, 10, 20, 40, 100, 199]:
    print(f"dönem {donem:3d} | eğitim kaybı zero_grad ile: {gecmis_sifirli['egitim'][donem]:.4f} "
          f"| zero_grad olmadan: {gecmis_sifirsiz['egitim'][donem]:.4f}")
plt.figure(figsize=(7, 4))
plt.plot(gecmis_sifirli["egitim"], label="zero_grad ile")
plt.plot(gecmis_sifirsiz["egitim"], label="zero_grad olmadan")
plt.yscale("log"); plt.xlabel("Dönem"); plt.ylabel("Eğitim kaybı (MSE, ölçekli)")
plt.legend(); plt.title("Alıştırma 5.2: gradyanları sıfırlamamak")
plt.savefig(CIKTI_KLASORU / "bolum05_alistirma2_zero_grad.png", dpi=150, bbox_inches="tight")
plt.close()
# Yorum: 2. dönemdeki .grad, sıfırlamalı kopyadaki iki gradyanın toplamına eşittir.
# Her adım geçmişteki bütün gradyanları da taşıdığı için model en iyi noktayı geçip geri
# döner; kayıp 0,1351'e yerleşmez, salınarak dolaşır.

# %% Alıştırma 3: örnek sayısı
print("\nAlıştırma 3 (gerçek değerler: saat 3, devam 35, sabit 15)")
print(f"{'n':>5} | {'eğitim':>6} | {'saat':>6} | {'devam':>6} | {'sabit':>6} | {'test MAE':>8}")
for n in [50, 200, 2000]:
    Xn, yn = ogrenci_verisi_uret(n=n)
    vn = veri_hazirla(Xn, yn)
    model = dogrusal_model_kur()
    egit(model, vn["X_e_o"], vn["y_e_o"], vn["X_t_o"], vn["y_t_o"])
    w_o, b_o = katsayilari_geri_cevir(model, vn)
    print(f"{n:5d} | {len(vn['X_e']):6d} | {w_o[0]:6.2f} | {w_o[1]:6.2f} | {b_o:6.2f} "
          f"| {test_mae(model, vn):8.2f}")
# Yorum: Veri arttıkça katsayılar gerçek değerlere yaklaşır; en çok oynayan devam
# katsayısıdır, çünkü devam oranı dar bir aralıkta (0,4-1,0) değişir.

# %% Alıştırma 4: doğrusal olmayan ilişki (azalan getiri)
print("\nAlıştırma 4")
def ogrenci_verisi_uret_azalan(n=200, tohum=42):
    """10 saatin üzerindeki her saat puana 3 yerine 1,5 puan katar."""
    uretec = torch.Generator().manual_seed(tohum)
    calisma_saati = torch.rand(n, 1, generator=uretec) * 15
    devam_orani = 0.4 + torch.rand(n, 1, generator=uretec) * 0.6
    gurultu = torch.randn(n, 1, generator=uretec) * 6
    beklenen = 15 + 3 * calisma_saati - 1.5 * (calisma_saati - 10).clamp(min=0) + 35 * devam_orani
    X = torch.cat([calisma_saati, devam_orani], dim=1)
    return X, (beklenen + gurultu).clamp(0, 100), beklenen

def karsilastir(n, tohum=42):
    Xa, ya, beklenen = ogrenci_verisi_uret_azalan(n=n, tohum=tohum)
    va = veri_hazirla(Xa, ya)
    va_beklenen = veri_hazirla(Xa, beklenen)["y_t"]       # aynı test öğrencileri, gürültüsüz
    satirlar = []
    for ad, kur, donem in [("Doğrusal", dogrusal_model_kur, 200),
                           ("Gizli katmanlı", derin_model_kur, 500)]:
        model = kur()
        egit(model, va["X_e_o"], va["y_e_o"], va["X_t_o"], va["y_t_o"], donem_sayisi=donem)
        with torch.inference_mode():
            tahmin = model(va["X_t_o"]) * va["y_std"] + va["y_ort"]
        satirlar.append((ad, test_mae(model, va), (tahmin - va_beklenen).abs().mean().item()))
    return satirlar

for n in [200, 2000]:
    print(f"n = {n} | {'model':<15} | {'test MAE':>8} | {'gürültüsüz kurala uzaklık':>25}")
    for ad, mae, uzaklik in karsilastir(n):
        print(f"{'':<8} | {ad:<15} | {mae:8.2f} | {uzaklik:25.2f}")
# Yorum: Kıvrım yalnızca 10-15 saat arasında ve en çok 7,5 puan; 6 puanlık gürültünün
# yanında küçük kalır. Gizli katmanlı model kırılmayı yakalayabildiği için iki örneklemde de
# gürültüsüz kurala daha yakındır. 200 öğrencide test MAE'de yine de biraz geride kalır;
# 40 test öğrencisinin gürültüsü farkı örter. 2000 öğrencide iki ölçütte de öne geçer.

# %% Alıştırma 5: üçüncü değişken (ödev teslim oranı)
print("\nAlıştırma 5")
def ogrenci_verisi_uret_odevli(n=200, tohum=42):
    """Seçtiğimiz kural: puan = 5 + 3*saat + 35*devam + 15*ödev + gürültü (ödev 0,3-1,0)."""
    uretec = torch.Generator().manual_seed(tohum)
    calisma_saati = torch.rand(n, 1, generator=uretec) * 15
    devam_orani = 0.4 + torch.rand(n, 1, generator=uretec) * 0.6
    odev_orani = 0.3 + torch.rand(n, 1, generator=uretec) * 0.7
    gurultu = torch.randn(n, 1, generator=uretec) * 6
    puan = 5 + 3 * calisma_saati + 35 * devam_orani + 15 * odev_orani + gurultu
    X = torch.cat([calisma_saati, devam_orani, odev_orani], dim=1)
    return X, puan.clamp(0, 100)

X3, y3 = ogrenci_verisi_uret_odevli()
v3 = veri_hazirla(X3, y3)           # ölçekleme üç sütuna kendiliğinden uyar
model3 = dogrusal_model_kur(girdi=3)   # tek değişiklik: in_features=3
egit(model3, v3["X_e_o"], v3["y_e_o"], v3["X_t_o"], v3["y_t_o"])
w3, b3 = katsayilari_geri_cevir(model3, v3)
print("Parametre şekilleri:", [tuple(p.shape) for p in model3.parameters()])
for ad, bulunan, gercek in zip(["saat", "devam", "ödev", "sabit"], [*w3.tolist(), b3.item()],
                               [3, 35, 15, 5]):
    print(f"{ad:<6} | bulunan {bulunan:6.2f} | gerçek {gercek:5.2f}")
print(f"Test MAE: {test_mae(model3, v3):.2f} puan")
# Eğitim yakınsadı mı, yoksa fark örneklemden mi? Aynı 160 öğrencide en küçük kareler:
A3 = torch.cat([v3["X_e"], torch.ones(len(v3["X_e"]), 1)], dim=1)
kk3 = torch.linalg.lstsq(A3, v3["y_e"]).solution.flatten()
print("En küçük kareler (aynı eğitim verisi):", [round(v, 2) for v in kk3.tolist()])
# Aynı kural, 2000 öğrenci:
X3b, y3b = ogrenci_verisi_uret_odevli(n=2000)
v3b = veri_hazirla(X3b, y3b)
model3b = dogrusal_model_kur(girdi=3)
egit(model3b, v3b["X_e_o"], v3b["y_e_o"], v3b["X_t_o"], v3b["y_t_o"])
w3b, b3b = katsayilari_geri_cevir(model3b, v3b)
print("2000 öğrenciyle bulunan (saat, devam, ödev, sabit):",
      [round(v, 2) for v in [*w3b.tolist(), b3b.item()]])
# Yorum: Model, en küçük kareler çözümünü buldu; yani eğitim yakınsadı. 160 öğrencide
# devam ve ödev katsayılarının sapması, bu iki değişkenin dar aralıkta değişmesinden ve
# gürültüden gelir. Öğrenci sayısı artınca katsayılar seçtiğimiz değerlere yaklaşır.
# Değişenler: veri üreten işlev (üçüncü sütun) ve nn.Linear(3, 1). Ayrım, ölçekleme,
# eğitim döngüsü ve katsayı dönüşümü sütun sayısından bağımsız yazıldığı için aynı kaldı.

# %% Alıştırma 6: SGD ile Adam
print("\nAlıştırma 6")
# Hedef: doğrusal modelin ulaşabileceği en küçük eğitim kaybının yüzde 1 üstü.
A = torch.cat([veri["X_e_o"], torch.ones(len(veri["X_e_o"]), 1)], dim=1)
cozum = torch.linalg.lstsq(A, veri["y_e_o"]).solution
en_kucuk = ((A @ cozum - veri["y_e_o"]) ** 2).mean().item()
hedef = 1.01 * en_kucuk
print(f"En küçük eğitim kaybı (en küçük kareler): {en_kucuk:.4f} | hedef: {hedef:.4f}")

def hedefe_kac_donem(gecmis, hedef):
    return next((i for i, k in enumerate(gecmis["egitim"]) if k <= hedef), None)

denemeler = [("SGD", torch.optim.SGD, 0.1), ("Adam", torch.optim.Adam, 0.1),
             ("Adam", torch.optim.Adam, 0.01), ("Adam", torch.optim.Adam, 0.001)]
sonuc6 = []
for model_adi, kur in [("Doğrusal", dogrusal_model_kur), ("Gizli katmanlı", derin_model_kur)]:
    for ad, sinif, oran in denemeler:
        model = kur()
        gecmis = egit(model, *v_args, donem_sayisi=1000, ogrenme_orani=oran,
                      iyilestirici_sinifi=sinif)
        donem = hedefe_kac_donem(gecmis, hedef)
        sonuc6.append((model_adi, ad, oran, donem, test_mae(model, veri)))
        print(f"{model_adi:<15} | {ad:<4} lr {oran:<5} | hedefe ulaştığı dönem: "
              f"{'1000 dönemde ulaşamadı' if donem is None else donem:>22} "
              f"| 1000 dönem sonra test MAE: {sonuc6[-1][4]:.2f}")

def bul(model_adi, ad, oran):
    return next(s[3] for s in sonuc6 if s[:3] == (model_adi, ad, oran))
print("\nİpucu kutusu taslağı:")
print(f"> **İpucu.** Ölçekli girdili doğrusal modelde SGD (öğrenme oranı 0,1) hedef kayba "
      f"{bul('Doğrusal', 'SGD', 0.1)}. dönemde, Adam (0,1) {bul('Doğrusal', 'Adam', 0.1)}. "
      f"dönemde ulaştı. Gizli katmanlı modelde sıra değişti: SGD {bul('Gizli katmanlı', 'SGD', 0.1)}., "
      f"Adam {bul('Gizli katmanlı', 'Adam', 0.1)}. dönemde. Adam'ın varsayılan oranı (0,001) "
      f"burada yavaş kaldı ({bul('Doğrusal', 'Adam', 0.001)} dönem). İyileştiriciyi "
      "değiştirdiğinizde öğrenme oranını da yeniden seçin.")
