# Bölüm 7 — Sınıflandırma ve değerlendirme: okul terki riskini tahmin etmek
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 14 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.
# Not: Veri kodla üretilmiştir (sentetik); gerçek öğrencilere ait değildir.

# %% 7.1 Sentetik okul terki verisi
import torch
from torch import nn
import matplotlib.pyplot as plt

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

X, y3 = terk_verisi_uret()
print("X boyutu:", tuple(X.shape))
for k, ad in enumerate(SINIFLAR):
    print(f"{ad:>6}: {(y3 == k).sum().item():4d} öğrenci (%{100 * (y3 == k).float().mean():.0f})")

# %% 7.2 Tabakalı bölme ve ölçekleme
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

egitim_idx, dogr_idx, test_idx = tabakali_bol(y3)
x_ort, x_std = X[egitim_idx].mean(dim=0), X[egitim_idx].std(dim=0)
olcekle = lambda x: (x - x_ort) / x_std
X_egitim, X_dogr, X_test = olcekle(X[egitim_idx]), olcekle(X[dogr_idx]), olcekle(X[test_idx])

y_terk = (y3 == 0).float()                          # ikili hedef: 1 = terk
for ad, idx in [("Eğitim", egitim_idx), ("Doğrulama", dogr_idx), ("Test", test_idx)]:
    print(f"{ad:>9}: {len(idx):4d} öğrenci | terk oranı %{100 * y_terk[idx].mean():.1f}")

# %% 7.3 Logit, sigmoid ve ikili çapraz entropi
logit = torch.tensor([-3.0, 0.0, 2.0])
gercek = torch.tensor([0.0, 1.0, 1.0])
print("Olasılıklar:", torch.sigmoid(logit))

bce = nn.BCELoss()(torch.sigmoid(logit), gercek)
bce_logit = nn.BCEWithLogitsLoss()(logit, gercek)
print(f"BCELoss(sigmoid): {bce:.4f} | BCEWithLogitsLoss: {bce_logit:.4f}")

uc = torch.tensor([60.0]); hedef = torch.tensor([0.0])
print("Uç değerde BCELoss(sigmoid):", nn.BCELoss()(torch.sigmoid(uc), hedef).item())
print("Uç değerde BCEWithLogitsLoss:", nn.BCEWithLogitsLoss()(uc, hedef).item())

# %% 7.4 TerkRiskiAgi sınıfı ve eğitim işlevi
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

# %% 7.4 İkili modeli eğitmek ve olasılıkları okumak
torch.manual_seed(42)
ikili = egit(TerkRiskiAgi(), nn.BCEWithLogitsLoss(), X_egitim, y_terk[egitim_idx].unsqueeze(1))

def terk_olasiligi(model, X_o):
    with torch.inference_mode():
        return torch.sigmoid(model(X_o)).squeeze(1)

p_dogr = terk_olasiligi(ikili, X_dogr)
print("İlk beş öğrencinin terk olasılığı:", p_dogr[:5].round(decimals=3))
print("Gerçek sonuçları (1 = terk)   :", y_terk[dogr_idx][:5])

# %% 7.5 Doğruluk neden yetmez
def karisiklik_matrisi(gercek, tahmin, sinif_sayisi=2):
    """Satırlar gerçek sınıf, sütunlar tahmin edilen sınıf."""
    m = torch.zeros(sinif_sayisi, sinif_sayisi, dtype=torch.long)
    m.index_put_((gercek.long(), tahmin.long()), torch.ones(len(gercek), dtype=torch.long),
                 accumulate=True)
    return m

y_dogr = y_terk[dogr_idx]
tahmin = (p_dogr >= 0.5).float()
print("Model doğruluğu:", f"{(tahmin == y_dogr).float().mean():.3f}")
print("Herkese 'terk etmez' diyen kural:", f"{(y_dogr == 0).float().mean():.3f}")
print("Karışıklık matrisi (satır gerçek, sütun tahmin):")
print(karisiklik_matrisi(y_dogr, tahmin))

# %% 7.6 Kesinlik, duyarlılık ve F1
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

yazdir("Eşik 0.5", ikili_olcutler(y_dogr, tahmin))

# %% 7.7 Eşiği seçmek
esikler = torch.arange(0.05, 0.96, 0.05)
tarama = [ikili_olcutler(y_dogr, (p_dogr >= e).float()) for e in esikler]
for e, o in zip(esikler, tarama):
    if round(e.item(), 2) in (0.2, 0.3, 0.4, 0.5, 0.6):
        yazdir(f"Eşik {e:.2f}", o)

hedef_duyarlilik = 0.85
uygun = [e.item() for e, o in zip(esikler, tarama) if o["duyarlilik"] >= hedef_duyarlilik]
secilen_esik = round(max(uygun), 2)
print(f"Duyarlılığı en az {hedef_duyarlilik} tutan en yüksek eşik: {secilen_esik}")

fig, eks = plt.subplots(1, 2, figsize=(11, 4))
for anahtar, etiket in [("kesinlik", "Kesinlik"), ("duyarlilik", "Duyarlılık"), ("f1", "F1")]:
    eks[0].plot(esikler, [o[anahtar] for o in tarama], marker="o", markersize=3, label=etiket)
eks[0].axvline(secilen_esik, color="gray", linestyle="--", label=f"Seçilen eşik ({secilen_esik})")
eks[0].set_xlabel("Eşik"); eks[0].set_ylabel("Değer"); eks[0].set_ylim(0, 1.02)
eks[0].legend(); eks[0].set_title("(a) Ölçütlerin eşiğe göre değişimi")
eks[1].plot([o["duyarlilik"] for o in tarama], [o["kesinlik"] for o in tarama], marker="o", markersize=3)
for e, o in zip(esikler, tarama):
    if round(e.item(), 2) in (0.1, 0.3, 0.5, 0.7, 0.9):
        eks[1].annotate(f"{e:.1f}", (o["duyarlilik"], o["kesinlik"]),
                        textcoords="offset points", xytext=(6, 4))
eks[1].axhline(y_dogr.mean(), color="gray", linestyle=":", label="Rastgele tahmin (terk oranı)")
eks[1].set_xlabel("Duyarlılık"); eks[1].set_ylabel("Kesinlik"); eks[1].set_ylim(0, 1.02)
eks[1].legend(loc="lower left"); eks[1].set_title("(b) Kesinlik–duyarlılık eğrisi")
fig.suptitle("Şekil 7.1 Eşik seçimi (doğrulama kümesi)")
fig.tight_layout()
fig.savefig("sekil_7_1_esik_secimi.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# %% 7.8 Dengesiz veri: pozitif örneğe ağırlık
pozitif, negatif = y_terk[egitim_idx].sum(), (1 - y_terk[egitim_idx]).sum()
pos_weight = negatif / pozitif
print(f"Eğitimde terk: {pozitif:.0f}, terk değil: {negatif:.0f} | pos_weight = {pos_weight:.2f}")

torch.manual_seed(42)
agirlikli = egit(TerkRiskiAgi(), nn.BCEWithLogitsLoss(pos_weight=pos_weight),
                 X_egitim, y_terk[egitim_idx].unsqueeze(1))
p_agirlikli = terk_olasiligi(agirlikli, X_dogr)

yazdir("Ağırlıksız, eşik 0.5", ikili_olcutler(y_dogr, (p_dogr >= 0.5).float()))
yazdir("Ağırlıklı, eşik 0.5", ikili_olcutler(y_dogr, (p_agirlikli >= 0.5).float()))
yazdir(f"Ağırlıksız, eşik {secilen_esik}", ikili_olcutler(y_dogr, (p_dogr >= secilen_esik).float()))

# %% 7.9 Üç sınıf: softmax ve çapraz entropi
torch.manual_seed(42)
coklu = egit(TerkRiskiAgi(cikis=3), nn.CrossEntropyLoss(), X_egitim, y3[egitim_idx])

with torch.inference_mode():
    olasilik = torch.softmax(coklu(X_dogr), dim=1)
print("İlk öğrencinin sınıf olasılıkları:", olasilik[0].round(decimals=3),
      "| toplam:", round(olasilik[0].sum().item(), 3))

def sinif_olcutleri(m):
    """Karışıklık matrisinden sınıf başına duyarlılık, kesinlik ve makro F1."""
    duyarlilik = m.diag() / m.sum(dim=1).clamp(min=1)
    kesinlik = m.diag() / m.sum(dim=0).clamp(min=1)
    f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik).clamp(min=1e-12)
    return duyarlilik, kesinlik, f1.mean().item()

m3 = karisiklik_matrisi(y3[dogr_idx], olasilik.argmax(dim=1), sinif_sayisi=3)
print("Karışıklık matrisi (satır gerçek, sütun tahmin; terk, devam, mezun):")
print(m3)
duy, kes, makro_f1 = sinif_olcutleri(m3)
print("Sınıf başına duyarlılık:", duy.round(decimals=3), f"| makro F1: {makro_f1:.3f}")

# %% 7.9 Sınıf ağırlıklarıyla üç sınıflı model
sayilar = torch.bincount(y3[egitim_idx], minlength=3).float()
sinif_agirligi = sayilar.sum() / (3 * sayilar)
print("Sınıf ağırlıkları:", sinif_agirligi.round(decimals=2))

torch.manual_seed(42)
coklu_a = egit(TerkRiskiAgi(cikis=3), nn.CrossEntropyLoss(weight=sinif_agirligi),
               X_egitim, y3[egitim_idx])
with torch.inference_mode():
    m3a = karisiklik_matrisi(y3[dogr_idx], coklu_a(X_dogr).argmax(dim=1), sinif_sayisi=3)
print(m3a)
duy_a, kes_a, makro_f1_a = sinif_olcutleri(m3a)
print("Sınıf başına duyarlılık:", duy_a.round(decimals=3), f"| makro F1: {makro_f1_a:.3f}")

fig, eks = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, m, baslik in [(eks[0], m3, "(a) Ağırlıksız"), (eks[1], m3a, "(b) Sınıf ağırlıklı")]:
    oran = m / m.sum(dim=1, keepdim=True)
    ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{m[i, j].item()}\n(%{100 * oran[i, j]:.0f})", ha="center",
                    va="center", color="white" if oran[i, j] > 0.6 else "black")
    ax.set_xticks(range(3), SINIFLAR); ax.set_yticks(range(3), SINIFLAR)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(baslik)
fig.suptitle("Şekil 7.2 Üç sınıflı modelin karışıklık matrisleri (doğrulama kümesi)")
fig.tight_layout()
fig.savefig("sekil_7_2_karisiklik.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# %% 7.10 Gruplara göre hata: adalet
calisan_dogr = X[dogr_idx, SUTUNLAR.index("calisan")] == 1
tahmin_secilen = (p_dogr >= secilen_esik).float()

grup_sonuclari = {}
for ad, maske in [("Çalışmayan", ~calisan_dogr), ("Çalışan", calisan_dogr)]:
    o = ikili_olcutler(y_dogr[maske], tahmin_secilen[maske])
    o["isaret_orani"] = tahmin_secilen[maske].mean().item()
    o["terk_orani"] = y_dogr[maske].mean().item()
    grup_sonuclari[ad] = o
    print(f"{ad:<11} n={maske.sum().item():3d} | gerçek terk %{100 * o['terk_orani']:.0f} | "
          f"işaretlenen %{100 * o['isaret_orani']:.0f} | duyarlılık {o['duyarlilik']:.3f} | "
          f"yanlış pozitif oranı {o['yp_orani']:.3f} | kesinlik {o['kesinlik']:.3f}")

fig, ax = plt.subplots(figsize=(8, 4))
olcutler = [("duyarlilik", "Duyarlılık"), ("yp_orani", "Yanlış pozitif oranı"),
            ("kesinlik", "Kesinlik"), ("isaret_orani", "İşaretlenen oran")]
genislik = 0.38
for k, (grup, renk) in enumerate([("Çalışmayan", "tab:blue"), ("Çalışan", "tab:orange")]):
    degerler = [grup_sonuclari[grup][a] for a, _ in olcutler]
    cubuklar = ax.bar([i + (k - 0.5) * genislik for i in range(len(olcutler))], degerler,
                      genislik, label=grup, color=renk)
    ax.bar_label(cubuklar, fmt="%.2f", padding=2)
ax.set_xticks(range(len(olcutler)), [e for _, e in olcutler])
ax.set_ylim(0, 1.1); ax.set_ylabel("Değer"); ax.legend()
ax.set_title(f"Şekil 7.3 Çalışan ve çalışmayan öğrencilerde hatalar (eşik {secilen_esik})")
fig.tight_layout()
fig.savefig("sekil_7_3_gruplar.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# %% 7.11 Son söz testte
y_test_terk = y_terk[test_idx]
p_test = terk_olasiligi(ikili, X_test)
yazdir(f"Test, eşik {secilen_esik}", ikili_olcutler(y_test_terk, (p_test >= secilen_esik).float()))

with torch.inference_mode():
    m3_test = karisiklik_matrisi(y3[test_idx], coklu_a(X_test).argmax(dim=1), sinif_sayisi=3)
duy_t, _, makro_f1_t = sinif_olcutleri(m3_test)
print("Test, üç sınıf | sınıf başına duyarlılık:", duy_t.round(decimals=3),
      f"| makro F1: {makro_f1_t:.3f}")
