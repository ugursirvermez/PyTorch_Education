# Bölüm 5 — nn.Module ile ilk sinir ağı: sınav puanı tahmini
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 12 Aralık 2026'da üretildi.

# %% 5.1 Sentetik öğrenci verisi
import torch
from torch import nn

torch.manual_seed(42)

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

X, y = ogrenci_verisi_uret()
print("X boyutu:", X.shape, "| y boyutu:", y.shape)
print("İlk üç öğrenci (saat, devam):\n", X[:3])
print("İlk üç puan:\n", y[:3])

# %% 5.2 Eğitim-test ayrımı ve ölçekleme
karistirma = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
egitim_idx, test_idx = karistirma[:160], karistirma[160:]
X_egitim, y_egitim = X[egitim_idx], y[egitim_idx]
X_test, y_test = X[test_idx], y[test_idx]

x_ort, x_std = X_egitim.mean(dim=0), X_egitim.std(dim=0)
y_ort, y_std = y_egitim.mean(), y_egitim.std()

def olcekle_x(x):
    return (x - x_ort) / x_std

def olcekle_y(p):
    return (p - y_ort) / y_std

def geri_cevir_y(p_olcekli):
    return p_olcekli * y_std + y_ort

X_egitim_o, X_test_o = olcekle_x(X_egitim), olcekle_x(X_test)
y_egitim_o, y_test_o = olcekle_y(y_egitim), olcekle_y(y_test)
print(f"Eğitim: {len(X_egitim)} öğrenci | Test: {len(X_test)} öğrenci")
print("Ölçeklenmiş eğitim verisinin ortalaması:", X_egitim_o.mean(dim=0))

# %% 5.3 nn.Module ile model
class PuanTahminci(nn.Module):
    def __init__(self):
        super().__init__()
        self.dogrusal = nn.Linear(in_features=2, out_features=1)

    def forward(self, x):
        return self.dogrusal(x)

model = PuanTahminci()
print(model)
for ad, parametre in model.named_parameters():
    print(ad, parametre.shape)

# Şekil 5.1: tek doğrusal katmanlı modelin şeması
import matplotlib.pyplot as plt
fig, eksen = plt.subplots(figsize=(7, 3.6))
r = 0.15
girdiler = {"saat": (0.25, 0.78), "devam": (0.25, 0.22)}
cikti = (1.35, 0.5)
for (x, y), w in zip(girdiler.values(), ["w₁", "w₂"]):
    eksen.annotate("", xy=(cikti[0] - r, cikti[1]), xytext=(x + r, y),
                   arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.5))
    eksen.text((x + cikti[0]) / 2, (y + cikti[1]) / 2 + 0.08, w, fontsize=14, ha="center")
for metin, (x, y) in list(girdiler.items()) + [("tahmini\npuan", cikti)]:
    eksen.add_patch(plt.Circle((x, y), r, color="#d9e6f2", ec="0.2", lw=1.2))
    eksen.text(x, y, metin, ha="center", va="center", fontsize=11)
eksen.text(cikti[0], cikti[1] - r - 0.1, "+ b (sapma)", ha="center", fontsize=12)
eksen.set_xlim(0, 1.6); eksen.set_ylim(0, 1); eksen.set_aspect("equal"); eksen.axis("off")
eksen.set_title("Şekil 5.1 Tek doğrusal katmanlı model: ŷ = w₁·saat + w₂·devam + b")
fig.savefig("sekil_5_1_model.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# %% 5.4-5.5 Kayıp, iyileştirici ve eğitim döngüsü
def egit(model, X_e, y_e, X_t, y_t, donem_sayisi=200, ogrenme_orani=0.1):
    kayip_fn = nn.MSELoss()
    iyilestirici = torch.optim.SGD(model.parameters(), lr=ogrenme_orani)
    gecmis = {"egitim": [], "test": []}
    for donem in range(donem_sayisi):
        model.train()
        tahmin = model(X_e)                # 1. ileri geçiş
        kayip = kayip_fn(tahmin, y_e)      # 2. kaybı hesapla
        iyilestirici.zero_grad()           # 3. eski gradyanları sil
        kayip.backward()                   # 4. geri yayılım
        iyilestirici.step()                # 5. parametreleri güncelle

        model.eval()
        with torch.inference_mode():
            test_kayip = kayip_fn(model(X_t), y_t)
        gecmis["egitim"].append(kayip.item())
        gecmis["test"].append(test_kayip.item())
        if donem % 40 == 0 or donem == donem_sayisi - 1:
            print(f"Dönem {donem:3d} | eğitim kaybı: {kayip.item():.4f} | test kaybı: {test_kayip.item():.4f}")
    return gecmis

gecmis = egit(model, X_egitim_o, y_egitim_o, X_test_o, y_test_o)

import matplotlib.pyplot as plt
plt.plot(gecmis["egitim"], label="Eğitim")
plt.plot(gecmis["test"], label="Test")
plt.xlabel("Dönem"); plt.ylabel("Kayıp (MSE, ölçekli)"); plt.legend()
plt.title("Şekil 5.2 Kaybın dönemlere göre değişimi")
plt.savefig("sekil_5_2_kayip.png", dpi=200, bbox_inches="tight"); plt.close()

# %% 5.6 Test verisinde değerlendirme
def test_mae(model):
    model.eval()
    with torch.inference_mode():
        tahmin_puan = geri_cevir_y(model(X_test_o))
    return (tahmin_puan - y_test).abs().mean().item(), tahmin_puan

mae, tahmin_puan = test_mae(model)
print(f"Test ortalama mutlak hata: {mae:.2f} puan")

plt.scatter(y_test, tahmin_puan, alpha=0.7)
plt.plot([0, 100], [0, 100], linestyle="--")
plt.xlabel("Gerçek puan"); plt.ylabel("Tahmin edilen puan")
plt.title("Şekil 5.3 Test öğrencilerinde gerçek ve tahmin edilen puan")
plt.savefig("sekil_5_3_tahmin.png", dpi=200, bbox_inches="tight"); plt.close()

# %% 5.7 Öğrenilen ağırlıkları yorumlamak
w = model.dogrusal.weight.detach().squeeze()
b = model.dogrusal.bias.detach().squeeze()
w_orijinal = w * y_std / x_std
b_orijinal = y_ort + y_std * b - (w_orijinal * x_ort).sum()
print(f"Çalışma saati katsayısı: {w_orijinal[0]:.2f}  (veriyi üretirken: 3.00)")
print(f"Devam oranı katsayısı : {w_orijinal[1]:.2f}  (veriyi üretirken: 35.00)")
print(f"Sabit terim           : {b_orijinal:.2f}  (veriyi üretirken: 15.00)")

# %% 5.8 Gizli katmanlı model
class PuanTahminciDerin(nn.Module):
    def __init__(self, gizli=16):
        super().__init__()
        self.katmanlar = nn.Sequential(
            nn.Linear(2, gizli),
            nn.ReLU(),
            nn.Linear(gizli, 1),
        )

    def forward(self, x):
        return self.katmanlar(x)

torch.manual_seed(42)
model_derin = PuanTahminciDerin()
egit(model_derin, X_egitim_o, y_egitim_o, X_test_o, y_test_o, donem_sayisi=500)

mae_derin, _ = test_mae(model_derin)
param = lambda m: sum(p.numel() for p in m.parameters())
print(f"Doğrusal model: MAE {mae:.2f}, {param(model)} parametre")
print(f"Gizli katmanlı: MAE {mae_derin:.2f}, {param(model_derin)} parametre")

# %% 5.9 Kaydetmek ve yüklemek
from pathlib import Path

klasor = Path("modeller"); klasor.mkdir(exist_ok=True)
torch.save({
    "model": model.state_dict(),
    "x_ort": x_ort, "x_std": x_std,
    "y_ort": y_ort, "y_std": y_std,
}, klasor / "puan_tahminci.pt")

kayit = torch.load(klasor / "puan_tahminci.pt", weights_only=True)
yeni_model = PuanTahminci()
yeni_model.load_state_dict(kayit["model"])
yeni_model.eval()

yeni_ogrenci = torch.tensor([[8.0, 0.9]])   # haftada 8 saat, yüzde 90 devam
with torch.inference_mode():
    olcekli = (yeni_ogrenci - kayit["x_ort"]) / kayit["x_std"]
    tahmin = yeni_model(olcekli) * kayit["y_std"] + kayit["y_ort"]
print(f"Tahmini final puanı: {tahmin.item():.1f}")
