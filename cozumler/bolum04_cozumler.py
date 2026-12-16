# Bölüm 4 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Bölüm 4'teki altı alıştırmanın hepsinin kodu burada. Şekiller cozumler/ciktilar/
# altına yazılır. Çalıştırma: cd pytorch_education && python3 cozumler/bolum04_cozumler.py

import math
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

torch.set_num_threads(1)
torch.manual_seed(0)
CIKTI_KLASORU = Path(__file__).resolve().parent / "ciktilar"
CIKTI_KLASORU.mkdir(exist_ok=True)

# Bölüm 4'ten kopyalanan işlevler
def tek_ogrenci_kaybi(w):
    """Haftada 5 saat çalışıp 60 alan bir öğrenci için tahmin: w * 5 + 30."""
    return (w * 5 + 30 - 60) ** 2

def puan_verisi_uret(n=50, tohum=4):
    """Haftalık çalışma saati (0-15) ve sınav puanı; gerçek kural 35 + 3,5 * saat."""
    g = torch.Generator().manual_seed(tohum)
    saat = torch.rand(n, generator=g) * 15
    puan = 35 + 3.5 * saat + torch.randn(n, generator=g) * 6
    return saat, puan.clamp(0, 100)

def gradyan_inisi(x, y, ogrenme_orani, adim_sayisi):
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    gecmis = []
    for adim in range(adim_sayisi):
        kayip = ((w * x + b - y) ** 2).mean()     # 1. ileri hesap
        gecmis.append((w.item(), b.item(), kayip.item()))
        kayip.backward()                          # 2. gradyanlar
        with torch.no_grad():                     # 3. güncelleme
            w -= ogrenme_orani * w.grad
            b -= ogrenme_orani * b.grad
        w.grad.zero_(); b.grad.zero_()            # 4. sıfırlama
    return w, b, gecmis

saat, puan = puan_verisi_uret()
A = torch.stack([saat, torch.ones_like(saat)], dim=1)
kesin = torch.linalg.lstsq(A, puan.unsqueeze(1)).solution.flatten()

# %% Alıştırma 1: autograd ile iki değişkenli gradyan
print("Alıştırma 1")
a = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(2.0, requires_grad=True)
f = a * b ** 2 + torch.sin(a)
f.backward()
print(f"f(1, 2) = {f.item():.4f}")
print(f"df/da | autograd: {a.grad.item():.4f} | kalemle b² + cos(a) = {2 ** 2 + math.cos(1):.4f}")
print(f"df/db | autograd: {b.grad.item():.4f} | kalemle 2ab = {2 * 1 * 2:.4f}")

# %% Alıştırma 2: float32'de sayısal türev ve h seçimi
print("\nAlıştırma 2 (analitik türev: -200)")
w0 = torch.tensor(2.0, dtype=torch.float32)
for h in [1e-1, 1e-4, 1e-8]:
    sayisal = (tek_ogrenci_kaybi(w0 + h) - tek_ogrenci_kaybi(w0 - h)) / (2 * h)
    print(f"h = {h:.0e} | sayısal türev: {sayisal.item():12.4f} | w0 + h == w0 ? {bool(w0 + h == w0)}")
print("float32 duyarlılığı (2,0 çevresinde iki komşu sayı arası):",
      f"{torch.finfo(torch.float32).eps * 2:.2e}")
# Yorum: Kayıp ikinci dereceden olduğu için merkezî fark h = 0,1'de bile kesindir.
# h = 1e-4'te pay 0,04 dolayındadır; 400'ün float32 yuvarlama hatası (~3e-5) bu payın
# binde biri kadar olduğundan sonuç birkaç ondalıkta bozulur. h = 1e-8 ise 2,0'ın float32
# aralığından (~2,4e-7) küçüktür: w0 + h = w0 olur, pay sıfır çıkar ve türev 0 görünür.

# %% Alıştırma 3: MSE yerine ortalama mutlak hata (MAE)
print("\nAlıştırma 3")
def gradyan_inisi_kayipli(x, y, ogrenme_orani, adim_sayisi, kayip_turu="mse"):
    """gradyan_inisi ile aynı; kayip_turu 'mse' ya da 'mae' olabilir."""
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    gecmis = []
    for adim in range(adim_sayisi):
        hata = w * x + b - y
        kayip = (hata ** 2).mean() if kayip_turu == "mse" else hata.abs().mean()
        gecmis.append((w.item(), b.item(), kayip.item()))
        kayip.backward()
        with torch.no_grad():
            w -= ogrenme_orani * w.grad
            b -= ogrenme_orani * b.grad
        w.grad.zero_(); b.grad.zero_()
    return w, b, gecmis

# MAE'nin gradyanı hatanın büyüklüğünü değil yalnızca işaretini taşır; |dL/db| <= 1 olduğu
# için b her adımda en çok "öğrenme oranı" kadar ilerler. Bu yüzden adım sayısını artırdık.
w_mae, b_mae, gecmis_mae = gradyan_inisi_kayipli(saat, puan, 0.01, 20000, "mae")
for adim in [2000, 5000, 10000, 19999]:
    print(f"adım {adim:5d} | w = {gecmis_mae[adim][0]:6.3f} | b = {gecmis_mae[adim][1]:7.3f} "
          f"| MAE = {gecmis_mae[adim][2]:.3f}")

# Denetim: MAE'yi en küçük yapan doğru, veri noktalarından en az ikisinden geçer;
# bütün nokta çiftlerini deneyerek kesin çözümü buluyoruz.
en_iyi = None
for i, j in combinations(range(len(saat)), 2):
    if abs(saat[i] - saat[j]) < 1e-6:
        continue
    egim = (puan[j] - puan[i]) / (saat[j] - saat[i])
    kesisim = puan[i] - egim * saat[i]
    mae = (egim * saat + kesisim - puan).abs().mean().item()
    if en_iyi is None or mae < en_iyi[0]:
        en_iyi = (mae, egim.item(), kesisim.item())
mae_kk = (kesin[0] * saat + kesin[1] - puan).abs().mean().item()
mse_mae_dogrusu = ((w_mae * saat + b_mae - puan) ** 2).mean().item()
mse_kk = ((kesin[0] * saat + kesin[1] - puan) ** 2).mean().item()
print(f"MAE ile gradyan inişi    : w = {w_mae.item():.3f}, b = {b_mae.item():.3f}")
print(f"MAE'nin kesin çözümü     : w = {en_iyi[1]:.3f}, b = {en_iyi[2]:.3f} (MAE {en_iyi[0]:.3f})")
print(f"En küçük kareler (MSE)   : w = {kesin[0]:.3f}, b = {kesin[1]:.3f}")
print(f"MAE | MAE doğrusu: {gecmis_mae[-1][2]:.3f} | en küçük kareler doğrusu: {mae_kk:.3f}")
print(f"MSE | MAE doğrusu: {mse_mae_dogrusu:.3f} | en küçük kareler doğrusu: {mse_kk:.3f}")
# Yorum: Her doğru kendi ölçütünde daha iyidir. MAE büyük hataları karesiyle cezalandırmadığı
# için uç noktalara daha az duyarlıdır; doğru, ortalamaya değil ortancaya yakın geçer.

# %% Alıştırma 4: 0,0105 sınırının çevresinde öğrenme oranları
print("\nAlıştırma 4")
H = 2 * torch.tensor([[(saat ** 2).mean().item(), saat.mean().item()],
                      [saat.mean().item(), 1.0]])           # MSE'nin Hessian matrisi
ozdegerler = torch.linalg.eigvalsh(H)
print(f"Hessian özdeğerleri: {ozdegerler[0]:.2f} ve {ozdegerler[1]:.2f} | "
      f"kararlılık sınırı 2 / en büyük = {2 / ozdegerler[1]:.5f}")
for oran in [0.009, 0.0104, 0.0106, 0.011]:
    w_s, b_s, g_s = gradyan_inisi(saat, puan, oran, 2000)
    kayiplar = [k for _, _, k in g_s]
    print(f"öğrenme oranı {oran:<6} | w = {w_s.item():10.4g} | b = {b_s.item():10.4g} "
          f"| 100. adım kayıp = {kayiplar[100]:10.3g} | son kayıp = {kayiplar[-1]:10.3g}")
# Yorum: 0,0104 sınırın altında kaldığı için yakınsar (ama dik yönde uzun süre salınır).
# 0,0106 ve 0,011 sınırın üstünde: dik yöndeki salınım her adımda büyür ve kayıp patlar.

# %% Alıştırma 5: ikinci girdi (devam oranı) ve üç parametreli model
print("\nAlıştırma 5")
def puan_verisi_uret_devamli(n=50, tohum=4):
    """Saat (0-15), devam oranı (0-1) ve puan; gerçek kural 35 + 3,5 * saat + 10 * devam."""
    g = torch.Generator().manual_seed(tohum)
    saat = torch.rand(n, generator=g) * 15
    devam = torch.rand(n, generator=g)
    puan = 35 + 3.5 * saat + 10 * devam + torch.randn(n, generator=g) * 6
    return torch.stack([saat, devam], dim=1), puan.clamp(0, 100)

X, y = puan_verisi_uret_devamli()
A3 = torch.cat([X, torch.ones(len(X), 1)], dim=1)
kesin3 = torch.linalg.lstsq(A3, y.unsqueeze(1)).solution.flatten()

def sgd_ile_egit(X, y, ogrenme_orani, adim_sayisi):
    w = torch.zeros(2, requires_grad=True)     # w1 (saat), w2 (devam)
    b = torch.tensor(0.0, requires_grad=True)
    iyilestirici = torch.optim.SGD([w, b], lr=ogrenme_orani)
    for adim in range(adim_sayisi):
        kayip = ((X @ w + b - y) ** 2).mean()
        iyilestirici.zero_grad()
        kayip.backward()
        iyilestirici.step()
    return w.detach(), b.detach(), kayip.item()

# Ölçeksiz: 0,0105 sınırı burada da geçerli olduğundan 0,01 seçtik.
w_ham, b_ham, kayip_ham = sgd_ile_egit(X, y, 0.01, 2000)
# Ölçekli: ortalama ve sapma yalnızca bu veriden; sonuç özgün birimlere geri çevriliyor.
x_ort, x_std = X.mean(dim=0), X.std(dim=0)
w_o, b_o, kayip_o = sgd_ile_egit((X - x_ort) / x_std, y, 0.1, 200)
w_geri = w_o / x_std
b_geri = b_o - (w_o * x_ort / x_std).sum()
print(f"{'':<26} | {'w1 (saat)':>9} | {'w2 (devam)':>10} | {'b':>7} | {'kayıp':>6}")
print(f"{'Gerçek kural':<26} | {3.5:9.3f} | {10.0:10.3f} | {35.0:7.3f} |")
print(f"{'En küçük kareler':<26} | {kesin3[0]:9.3f} | {kesin3[1]:10.3f} | {kesin3[2]:7.3f} |")
print(f"{'Ölçeksiz, lr 0,01, 2000':<26} | {w_ham[0]:9.3f} | {w_ham[1]:10.3f} | {b_ham:7.3f} | {kayip_ham:6.2f}")
print(f"{'Ölçekli, lr 0,1, 200':<26} | {w_geri[0]:9.3f} | {w_geri[1]:10.3f} | {b_geri:7.3f} | {kayip_o:6.2f}")
# Yorum: Ölçeksiz girdide devam (0-1) ile saat (0-15) çok farklı ölçekte. Kayıp kesin
# çözüme yaklaşsa da w2 ve b'nin gradyanı küçük kaldığı için 2000 adımda bu iki katsayı
# en küçük kareler değerine oturmaz. Ölçekli girdi 200 adımda kesin çözüme ulaşır.
# En küçük kareler katsayılarının 3,5 ve 10'dan sapması, 50 öğrencilik örneklemin gürültüsüdür.

# %% Alıştırma 6: mini yığın gradyan inişi (her adımda 10 öğrenci)
print("\nAlıştırma 6")
def mini_yigin_gradyan_inisi(x, y, ogrenme_orani, adim_sayisi, yigin=10, tohum=0):
    g = torch.Generator().manual_seed(tohum)
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    yigin_kaybi, tum_kayip, parametreler = [], [], []
    for adim in range(adim_sayisi):
        secim = torch.randperm(len(x), generator=g)[:yigin]
        kayip = ((w * x[secim] + b - y[secim]) ** 2).mean()
        with torch.no_grad():
            tum_kayip.append(((w * x + b - y) ** 2).mean().item())
        yigin_kaybi.append(kayip.item())
        kayip.backward()
        with torch.no_grad():
            w -= ogrenme_orani * w.grad
            b -= ogrenme_orani * b.grad
        w.grad.zero_(); b.grad.zero_()
        parametreler.append((w.item(), b.item()))
    return w, b, yigin_kaybi, tum_kayip, torch.tensor(parametreler)

# 0,01 tam yığında sınıra çok yakın; 10 öğrencilik bir yığının Hessian'ı daha dik
# olabildiği için mini yığında bu oran ıraksayabilir. İki oranı da deniyoruz.
sonuclar = {}
for oran in [0.01, 0.005]:
    w_m, b_m, yk, tk, yol = mini_yigin_gradyan_inisi(saat, puan, oran, 2000)
    _, _, g_tam = gradyan_inisi(saat, puan, oran, 2000)
    sonuclar[oran] = (yk, tk, [k for _, _, k in g_tam])
    son_500 = torch.tensor(tk[-500:])
    ort_w, ort_b = yol[-500:].mean(dim=0).tolist()
    print(f"öğrenme oranı {oran:<5} | mini yığın son adım: w = {w_m.item():6.3f}, "
          f"b = {b_m.item():6.3f} | tam yığın son kayıp = {g_tam[-1][2]:.2f}")
    print(f"    son 500 adımda tüm veride kayıp: ortanca {son_500.median():.2f}, "
          f"en büyük {son_500.max():.1f} | son 500 adımın ortalaması: w = {ort_w:.3f}, b = {ort_b:.3f}")
print(f"En küçük kareler: w = {kesin[0]:.3f}, b = {kesin[1]:.3f}")

fig, eksenler = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for eksen, oran in zip(eksenler, sonuclar):
    yk, tk, tam = sonuclar[oran]
    eksen.plot(yk, alpha=0.5, label="Mini yığın (10 öğrenci) kaybı")
    eksen.plot(tk, label="Mini yığın, tüm veride kayıp")
    eksen.plot(tam, label="Tam yığın (4.8)")
    eksen.set_yscale("log"); eksen.set_ylim(5, 1e5)
    eksen.set_xlabel("Adım"); eksen.set_title(f"Öğrenme oranı {oran}")
eksenler[0].set_ylabel("Kayıp (MSE)"); eksenler[1].legend()
fig.suptitle("Alıştırma 4.6: tam yığın ve mini yığın gradyan inişi")
fig.savefig(CIKTI_KLASORU / "bolum04_alistirma6_mini_yigin.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Şekil:", CIKTI_KLASORU / "bolum04_alistirma6_mini_yigin.png")
# Yorum: Her adım yalnızca 10 öğrencinin kaybını görür; bu kayıp yığından yığına değiştiği
# için eğri pürüzlüdür. Ortalamada gradyan doğru yönü gösterdiğinden yöntem yine en küçük
# kareler çözümünün çevresine gelir, ama sabit öğrenme oranıyla orada küçük salınımlar sürer.
