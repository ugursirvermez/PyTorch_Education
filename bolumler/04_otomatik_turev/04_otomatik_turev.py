# Bölüm 4 — Otomatik türev ve gradyan inişi: çalışma süresinden sınav puanına doğru çizgi
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 12 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.

# %% 4.1 Türev: kayıp ne yöne değişiyor?
import torch

def tek_ogrenci_kaybi(w):
    """Haftada 5 saat çalışıp 60 alan bir öğrenci için tahmin: w * 5 + 30."""
    return (w * 5 + 30 - 60) ** 2

w0, h = 2.0, 1e-4
sayisal = (tek_ogrenci_kaybi(w0 + h) - tek_ogrenci_kaybi(w0 - h)) / (2 * h)
analitik = 2 * (w0 * 5 + 30 - 60) * 5
print(f"kayıp(2) = {tek_ogrenci_kaybi(w0):.1f}")
print(f"Sayısal türev : {sayisal:.4f}")
print(f"Analitik türev: {analitik:.4f}")

# %% 4.2 autograd ile türev
w = torch.tensor(2.0, requires_grad=True)
k = (w * 5 + 30 - 60) ** 2
k.backward()
print("kayıp:", k.item(), "| dk/dw:", w.grad.item())

a = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(-1.0, requires_grad=True)
f = a ** 2 * b + torch.exp(b)
f.backward()
print(f"df/da = {a.grad.item():.4f} (beklenen 2ab = {2 * 3 * -1})")
beklenen_b = 3 ** 2 + torch.exp(torch.tensor(-1.0)).item()
print(f"df/db = {b.grad.item():.4f} (beklenen a² + e^b = {beklenen_b:.4f})")

# %% 4.3 Hesaplama grafiği
x, y = torch.tensor(5.0), torch.tensor(60.0)
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(30.0, requires_grad=True)
tahmin = w * x + b
hata = tahmin - y
k = hata ** 2
for ad, t in [("w", w), ("x", x), ("tahmin", tahmin), ("hata", hata), ("k", k)]:
    islem = type(t.grad_fn).__name__ if t.grad_fn else None
    print(f"{ad:<7} | requires_grad={t.requires_grad!s:<5} | is_leaf={t.is_leaf!s:<5} | grad_fn={islem}")

k.backward()
print("dk/dw =", w.grad.item(), "| dk/db =", b.grad.item())

import matplotlib.pyplot as plt

fig, eksen = plt.subplots(figsize=(10, 3.2))
dugumler = {"w": (0, 2), "x": (0, 0.6), "b": (2.2, 2.4), "y": (4.4, 2.4),
            "w · x": (1.5, 1.3), "+ b": (3.0, 1.3), "− y": (4.5, 1.3),
            "(·)²": (6.0, 1.3), "k": (7.5, 1.3)}
oklar = [("w", "w · x"), ("x", "w · x"), ("w · x", "+ b"), ("b", "+ b"), ("+ b", "− y"),
         ("y", "− y"), ("− y", "(·)²"), ("(·)²", "k")]
for bas, son in oklar:
    (x0, y0), (x1, y1) = dugumler[bas], dugumler[son]
    eksen.annotate("", xy=(x1 - 0.35, y1), xytext=(x0 + 0.35, y0),
                   arrowprops=dict(arrowstyle="->", color="black"))
for ad, (cx, cy) in dugumler.items():
    renk = "#9ecae1" if ad in ("w", "b") else ("#e5e5e5" if ad in ("x", "y") else "#fdd0a2")
    eksen.text(cx, cy, ad, ha="center", va="center", fontsize=12,
               bbox=dict(boxstyle="round,pad=0.4", facecolor=renk, edgecolor="black"))
eksen.annotate("", xy=(1.5, 1.0), xytext=(7.5, 1.0),
               arrowprops=dict(arrowstyle="->", color="#d62728", linestyle="--",
                               connectionstyle="arc3,rad=-0.25"))
eksen.text(4.5, -0.2, "backward(): gradyanlar zincir kuralıyla geriye akar", color="#d62728",
           ha="center")
eksen.set_xlim(-0.6, 8.2); eksen.set_ylim(-0.45, 2.9); eksen.axis("off")
eksen.set_title("Şekil 4.1 k = (w·x + b − y)² için hesaplama grafiği")
fig.savefig("sekil_4_1_hesaplama_grafigi.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# %% 4.4 Gradyanlar birikir
w = torch.tensor(2.0, requires_grad=True)
for adim in range(3):
    k = (w * 5 + 30 - 60) ** 2
    k.backward()
    print(f"{adim + 1}. backward sonrası w.grad = {w.grad.item()}")

w.grad.zero_()
print("zero_() sonrası w.grad =", w.grad.item())

# %% 4.5 Grafiği durdurmak: no_grad ve detach
w = torch.tensor(2.0, requires_grad=True)
with torch.no_grad():
    yeni_w = w - 0.01 * 10
print("no_grad içinde:", yeni_w.requires_grad)

tahmin = w * 5 + 30
print("detach öncesi :", tahmin.requires_grad, "| sonrası:", tahmin.detach().requires_grad)
try:
    tahmin.numpy()
except RuntimeError as hata:
    print("Hata:", str(hata).split(".")[0])
print("detach ile   :", tahmin.detach().numpy())

# %% 4.6 Proje verisi: çalışma süresi ve sınav puanı
def puan_verisi_uret(n=50, tohum=4):
    """Haftalık çalışma saati (0-15) ve sınav puanı; gerçek kural 35 + 3,5 * saat."""
    g = torch.Generator().manual_seed(tohum)
    saat = torch.rand(n, generator=g) * 15
    puan = 35 + 3.5 * saat + torch.randn(n, generator=g) * 6
    return saat, puan.clamp(0, 100)

saat, puan = puan_verisi_uret()
print("saat:", saat.shape, "| puan:", puan.shape)
print("İlk 5 saat:", saat[:5])
print("İlk 5 puan:", puan[:5])

# %% 4.7 Kaybın gradyanını elle ve autograd ile hesaplamak
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
tahmin = w * saat + b
kayip = ((tahmin - puan) ** 2).mean()
kayip.backward()

with torch.no_grad():
    elle_w = (2 * (tahmin - puan) * saat).mean()
    elle_b = (2 * (tahmin - puan)).mean()
print(f"kayıp (w=0, b=0): {kayip.item():.1f}")
print(f"dL/dw | autograd: {w.grad.item():9.3f} | elle: {elle_w.item():9.3f}")
print(f"dL/db | autograd: {b.grad.item():9.3f} | elle: {elle_b.item():9.3f}")

# %% 4.8 Elle gradyan inişi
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

w, b, gecmis = gradyan_inisi(saat, puan, ogrenme_orani=0.01, adim_sayisi=2000)
for adim in [0, 10, 100, 500, 1999]:
    print(f"adım {adim:4d} | w = {gecmis[adim][0]:6.3f} | b = {gecmis[adim][1]:7.3f} "
          f"| kayıp = {gecmis[adim][2]:8.2f}")

A = torch.stack([saat, torch.ones_like(saat)], dim=1)
kesin = torch.linalg.lstsq(A, puan.unsqueeze(1)).solution.flatten()
print(f"En küçük kareler çözümü: w = {kesin[0]:.3f}, b = {kesin[1]:.3f}")

# %% 4.9 Öğrenme oranının etkisi
egriler = {}
for oran in [0.001, 0.005, 0.01, 0.0125]:
    w_s, b_s, g_s = gradyan_inisi(saat, puan, oran, 2000)
    egriler[oran] = [k for _, _, k in g_s]
    print(f"öğrenme oranı {oran:<6} | w = {w_s.item():8.3f} | b = {b_s.item():8.3f} "
          f"| son kayıp = {g_s[-1][2]:.2f}")

plt.figure(figsize=(7, 4))
for oran, kayiplar in egriler.items():
    plt.plot(kayiplar[:300], label=f"öğrenme oranı {oran}")
plt.yscale("log"); plt.ylim(10, 1e5); plt.xlabel("Adım"); plt.ylabel("Kayıp (MSE)")
plt.legend(); plt.title("Şekil 4.2 Öğrenme oranına göre kayıp")
plt.savefig("sekil_4_2_ogrenme_orani.png", dpi=200, bbox_inches="tight"); plt.close()

ws = torch.linspace(-1, 8, 200); bs = torch.linspace(-5, 60, 200)
W, B = torch.meshgrid(ws, bs, indexing="ij")
yuzey = ((W.unsqueeze(-1) * saat + B.unsqueeze(-1) - puan) ** 2).mean(dim=-1)
yol = torch.tensor([(gw, gb) for gw, gb, _ in gecmis[::20]])
plt.figure(figsize=(7, 4.5))
plt.contour(W.numpy(), B.numpy(), yuzey.numpy(), levels=torch.logspace(1.5, 4, 15).numpy())
plt.plot(yol[:, 0].numpy(), yol[:, 1].numpy(), "o-", color="#d62728", markersize=3,
         label="Gradyan inişinin yolu (öğrenme oranı 0.01)")
plt.plot(kesin[0].item(), kesin[1].item(), "k*", markersize=14, label="En küçük kareler çözümü")
plt.xlabel("w (eğim)"); plt.ylabel("b (kesişim)"); plt.legend(loc="upper right")
plt.title("Şekil 4.3 Kayıp yüzeyi ve gradyan inişinin yolu")
plt.savefig("sekil_4_3_kayip_yuzeyi.png", dpi=200, bbox_inches="tight"); plt.close()

# %% 4.10 Ölçeklemek yolu kısaltır
saat_ort, saat_std = saat.mean(), saat.std()
saat_o = (saat - saat_ort) / saat_std
w_o, b_o, gecmis_o = gradyan_inisi(saat_o, puan, ogrenme_orani=0.1, adim_sayisi=200)
w_geri = w_o / saat_std
b_geri = b_o - w_o * saat_ort / saat_std
print(f"Ölçekli, 200 adım: w = {w_geri.item():.3f}, b = {b_geri.item():.3f}, "
      f"kayıp = {gecmis_o[-1][2]:.2f}")
for esik in [30.0, 28.5, 28.31]:
    ilk = next(i for i, (_, _, k) in enumerate(gecmis) if k < esik)
    ilk_o = next(i for i, (_, _, k) in enumerate(gecmis_o) if k < esik)
    print(f"kayıp < {esik:<5} | ölçeksiz: {ilk:4d}. adım | ölçekli: {ilk_o:3d}. adım")

# %% 4.11 Aynı işi torch.optim ile yapmak
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
iyilestirici = torch.optim.SGD([w, b], lr=0.01)
for adim in range(2000):
    kayip = ((w * saat + b - puan) ** 2).mean()
    iyilestirici.zero_grad()
    kayip.backward()
    iyilestirici.step()
print(f"torch.optim.SGD: w = {w.item():.3f}, b = {b.item():.3f}, kayıp = {kayip.item():.2f}")

with torch.no_grad():
    print(f"10 saat çalışan bir öğrenci için tahmin: {(w * 10 + b).item():.1f} puan")

plt.figure(figsize=(7, 4))
plt.scatter(saat.numpy(), puan.numpy(), label="Öğrenciler")
cizgi = torch.linspace(0, 15, 50)
with torch.no_grad():
    plt.plot(cizgi.numpy(), (w * cizgi + b).numpy(), color="#d62728",
             label=f"puan = {w.item():.2f} · saat + {b.item():.2f}")
plt.xlabel("Haftalık çalışma saati"); plt.ylabel("Sınav puanı"); plt.legend()
plt.title("Şekil 4.4 Gradyan inişiyle bulunan doğru")
plt.savefig("sekil_4_4_dogru.png", dpi=200, bbox_inches="tight"); plt.close()
