# Bölüm 13 — Kodu düzenlemek ve deney yönetimi: önceki projeleri pakete dönüştürmek
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 15 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.
# Not: Okul terki verisi kodla üretilmiştir (sentetik); Quick, Draw! verisi Google'ındır (CC BY 4.0).

# %% 13.1 Aynı işlevi kaç kez yazdık?
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

KOK = Path.cwd().resolve().parents[1]          # deponun kökü
tanimlar = defaultdict(list)
for dosya in sorted((KOK / "bolumler").glob("[01][0-9]_*/[01][0-9]_*.py")):
    if int(dosya.name[:2]) >= 13:
        continue
    for ad in re.findall(r"^(?:def|class) (\w+)", dosya.read_text(), flags=re.M):
        tanimlar[ad].append(int(dosya.name[:2]))
tekrar = {ad: b for ad, b in tanimlar.items() if len(b) > 1}
print(f"{len(tanimlar)} farklı ad; {len(tekrar)} tanesi birden çok bölümde yeniden yazılmış.")
for ad, bolumler in sorted(tekrar.items(), key=lambda t: (-len(t[1]), t[0])):
    if len(bolumler) >= 3:
        print(f"{ad:>16}: {len(bolumler)} kez, bölüm {bolumler}")

# %% 13.2 Paketi içe aktarmak
sys.path.insert(0, str(KOK))                   # pip install -e . ile kurduysanız gerekmez
import pytorch_egitim as pe
from pytorch_egitim import deney, egitim, metrikler, modeller, veri

print("Paket sürümü:", pe.__version__)
for modul in (veri, modeller, egitim, metrikler, deney):
    adlar = [ad for ad, nesne in vars(modul).items()
             if callable(nesne) and getattr(nesne, "__module__", "") == modul.__name__]
    print(f"{modul.__name__:>25}: {', '.join(adlar)}")

# %% 13.3 Bölüm 7'nin verisi ve yükleyiciler
X, y3 = veri.terk_verisi_uret()
e_i, d_i, t_i = veri.tabakali_bol(y3)
olcek = veri.Olcekleyici().fit(X[e_i])
y_terk = (y3 == 0).float().unsqueeze(1)
kume = lambda idx: TensorDataset(olcek(X[idx]), y_terk[idx])

def yukleyiciler(yigin, tohum):
    egitim_yuk = DataLoader(kume(e_i), batch_size=yigin, shuffle=True,
                            generator=torch.Generator().manual_seed(tohum))
    return egitim_yuk, DataLoader(kume(d_i), batch_size=512)

def calistir(yap, kayitci=None, kontrol=None):
    egitim.tohum_ayarla(yap.tohum)
    model = modeller.TerkRiskiAgi(genislik=yap.genislik)
    egitim_yuk, dogr_yuk = yukleyiciler(yap.yigin, yap.tohum)
    gecmis = egitim.egit(model, egitim_yuk, dogr_yuk, nn.BCEWithLogitsLoss(), yap,
                         kayitci=kayitci, kontrol=kontrol)
    return model, gecmis

print("Eğitim/doğrulama/test:", len(e_i), len(d_i), len(t_i))
print("Terk oranı (eğitim):", round(y_terk[e_i].mean().item(), 3))

# %% 13.3 Bölüm 7'nin modelini paketle eğitmek
yap = egitim.Yapilandirma(ad="temel")
model, gecmis = calistir(yap)
_, dogr_yuk = yukleyiciler(yap.yigin, yap.tohum)
logit, gercek = egitim.tahmin_et(model, dogr_yuk)
olcut = metrikler.ikili_olcutler(torch.sigmoid(logit), gercek)
print(f"Dönem {yap.donem}: eğitim kaybı {gecmis['egitim'][-1]:.4f}, "
      f"doğrulama kaybı {gecmis['dogrulama'][-1]:.4f}")
print({ad: round(d, 3) for ad, d in olcut.items()})

# %% 13.4 Yapılandırma nesnesi
print(yap)
CIKTI = Path("ciktilar")
shutil.rmtree(CIKTI, ignore_errors=True)       # defter her çalıştığında baştan başlar
CIKTI.mkdir()
yap.kaydet(CIKTI / "temel.json")
print((CIKTI / "temel.json").read_text())
geri = egitim.Yapilandirma.oku(CIKTI / "temel.json")
print("Dosyadan okunan aynı mı?", geri == yap)
hizli = replace(yap, ad="hizli", ogrenme_orani=1e-2)
print("Değişen alanlar:", {k: v for k, v in asdict(hizli).items() if asdict(yap)[k] != v})

# %% 13.6 Kesintisiz ve kesintili eğitim
yap40 = egitim.Yapilandirma(ad="kesinti", donem=40)
tam, g_tam = calistir(yap40)
kontrol = CIKTI / "kontrol.pt"
calistir(replace(yap40, donem=20), kontrol=kontrol)   # 20. dönemden sonra eğitim kesildi
devam, g_devam = calistir(yap40, kontrol=kontrol)     # yeni model, dosyadan sürdürülüyor
durum = torch.load(kontrol, weights_only=True)
print("Dosyadaki anahtarlar:", list(durum))
print("Sürdürülen eğitimin geçmişi:", len(g_devam["dogrulama"]), "dönem")
ayni = all(torch.equal(a, b) for a, b in zip(tam.state_dict().values(),
                                              devam.state_dict().values()))
print("Kesintisiz ve kesintili eğitim aynı ağırlıklara vardı mı?", ayni)

# %% 13.6 Yalnızca ağırlıkları saklamak yetmez
yarim, g_yarim = calistir(replace(yap40, donem=20))
torch.save(yarim.state_dict(), CIKTI / "yalniz_agirlik.pt")
saf = modeller.TerkRiskiAgi(genislik=yap40.genislik)
saf.load_state_dict(torch.load(CIKTI / "yalniz_agirlik.pt", weights_only=True))
egitim_yuk, dogr_yuk = yukleyiciler(yap40.yigin, yap40.tohum)
g_saf = egitim.egit(saf, egitim_yuk, dogr_yuk, nn.BCEWithLogitsLoss(), replace(yap40, donem=20))
fark = max((a - b).abs().max().item() for a, b in zip(tam.state_dict().values(),
                                                         saf.state_dict().values()))
print(f"En büyük ağırlık farkı: {fark:.4f}")
print("Doğrulama kaybı, 21. dönem:", round(g_tam["dogrulama"][20], 4), "vs",
      round(g_saf["dogrulama"][0], 4))
print("Doğrulama kaybı, 40. dönem:", round(g_tam["dogrulama"][-1], 4), "vs",
      round(g_saf["dogrulama"][-1], 4))

# %% 13.6 Üç eğitimin eğrileri
fig, ax = plt.subplots(figsize=(6.4, 3.6))
donemler = range(15, 41)                       # ilk dönemler eğrileri sıkıştırdığı için atlandı
ax.plot(donemler, g_tam["dogrulama"][14:], color="#3266ad", lw=2.5, label="Kesintisiz")
ax.plot(donemler, g_devam["dogrulama"][14:], color="#f2a33a", ls="--", lw=1.5,
        label="Kontrol noktasından sürdürülen")
ax.plot(range(21, 41), g_saf["dogrulama"], color="#c0392b", ls=":", lw=2,
        label="Yalnız ağırlıktan sürdürülen")
ax.axvline(20, color="gray", lw=0.8)
ax.text(20.3, max(g_tam["dogrulama"][14:]), "kesinti", color="gray", fontsize=8, va="top")
ax.set_xlabel("Dönem"); ax.set_ylabel("Doğrulama kaybı")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("sekil_13_1_kontrol_noktasi.png", dpi=150)
plt.close(fig)

# %% 13.7 Deney ızgarası
izgara = [egitim.Yapilandirma(ad=f"oo{oo:g}_g{g}", ogrenme_orani=oo, genislik=g)
          for oo in (3e-4, 1e-3, 3e-3) for g in (16, 64)]
DENEYLER = CIKTI / "deneyler"
for yap_i in izgara:
    kayitci = deney.Deney(DENEYLER, yap_i)
    model_i, _ = calistir(yap_i, kayitci=kayitci)
    model_i.load_state_dict(torch.load(kayitci.klasor / "en_iyi.pt", weights_only=True))
    logit, gercek = egitim.tahmin_et(model_i, dogr_yuk)
    f1 = metrikler.ikili_olcutler(torch.sigmoid(logit), gercek)["f1"]
    kayitci.kapat(dogrulama_f1=f1, parametre=modeller.parametre_sayisi(model_i))
print("Deney klasörleri:", sorted(p.name for p in DENEYLER.iterdir()))

# %% 13.7 Deneyleri karşılaştırmak
tablo = sorted(deney.deneyleri_oku(DENEYLER), key=lambda s: s["en_iyi_kayip"])
print(f"{'deney':>13} {'parametre':>9} {'en iyi dönem':>12} {'kayıp':>7} {'F1':>6}")
for s in tablo:
    print(f"{s['ad']:>13} {s['parametre']:>9} {s['en_iyi_donem']:>12} "
          f"{s['en_iyi_kayip']:>7.4f} {s['dogrulama_f1']:>6.3f}")

# %% 13.8 TensorBoard kayıtlarını okumak
ornek = DENEYLER / tablo[0]["ad"]
dosyalar = sorted(re.sub(r"tfevents\..*", "tfevents...", p.name) for p in ornek.iterdir())
print("Klasörde:", dosyalar)
adimlar, degerler = deney.tensorboard_oku(ornek, "kayip/dogrulama")
print("İlk üç kayıt:", list(zip(adimlar[:3], [round(d, 4) for d in degerler[:3]])))
print("Kayıt sayısı:", len(adimlar))

# %% 13.8 TensorBoard eğrileri
fig, ax = plt.subplots(figsize=(6.4, 4.2))
renk = {3e-4: "#9ab3d9", 1e-3: "#3266ad", 3e-3: "#1a2f55"}
for s in tablo:
    adimlar, degerler = deney.tensorboard_oku(DENEYLER / s["ad"], "kayip/dogrulama")
    ax.plot(adimlar, degerler, color=renk[s["ogrenme_orani"]],
            ls="-" if s["genislik"] == 64 else "--", lw=1.4, label=s["ad"])
ax.set_xlabel("Dönem"); ax.set_ylabel("Doğrulama kaybı")
ax.set_ylim(top=0.45)
ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout()
fig.savefig("sekil_13_2_deneyler.png", dpi=150)
plt.close(fig)

# %% 13.9 Düşük duyarlıklı sayılar
for tur in (torch.float32, torch.bfloat16, torch.float16):
    bilgi = torch.finfo(tur)
    print(f"{str(tur):>14}: {bilgi.bits} bit | en büyük {bilgi.max:.3g} | eps {bilgi.eps:.3g}")
bir = torch.tensor(1.0)
print("1 + 0,001 =", [round((bir.to(t) + 0.001).item(), 5)
                      for t in (torch.float32, torch.bfloat16, torch.float16)])
buyuk = torch.tensor(70000.0)
print("70 000 =", [buyuk.to(t).item() for t in (torch.float32, torch.bfloat16, torch.float16)])

# %% 13.9 autocast bölgesinde veri türleri
xb, yb = next(iter(dogr_yuk))
with torch.autocast("cpu", dtype=torch.bfloat16):
    cikti = model(xb)
    kayip = nn.BCEWithLogitsLoss()(cikti, yb)
print("Ağırlık:", model.katmanlar[0].weight.dtype, "| çıktı:", cikti.dtype,
      "| kayıp:", kayip.dtype)
kayip.backward()
print("Gradyan:", model.katmanlar[0].weight.grad.dtype)
model.zero_grad()

# %% 13.10 Quick, Draw! verisini paketle yüklemek
X_qd, Y_qd = veri.quickdraw_yukle("veri/quickdraw")
sira = torch.randperm(len(Y_qd), generator=torch.Generator().manual_seed(9))
qe, qd = sira[:20000], sira[20000:25000]        # test dilimine (25000:) dokunmuyoruz
ort, ss = X_qd[qe].mean(), X_qd[qe].std()
qd_kume = lambda idx: TensorDataset((X_qd[idx] - ort) / ss, Y_qd[idx])
print("Çizimler:", tuple(X_qd.shape), "| sınıf:", len(veri.QD_SINIFLAR))
print("Eğitim/doğrulama:", len(qe), len(qd))

# %% 13.10 Aynı eğitim, iki duyarlık
sonuclar = {}
for ad, amp in [("float32", False), ("bfloat16 (AMP)", True)]:
    yap_qd = egitim.Yapilandirma(ad=ad, donem=4, amp=amp, tohum=4)
    egitim.tohum_ayarla(yap_qd.tohum)
    cnn = modeller.CizimCNN(sinif_sayisi=len(veri.QD_SINIFLAR))
    e_yuk = DataLoader(qd_kume(qe), batch_size=64, shuffle=True,
                       generator=torch.Generator().manual_seed(2))
    d_yuk = DataLoader(qd_kume(qd), batch_size=256)
    bas = time.perf_counter()
    g = egitim.egit(cnn, e_yuk, d_yuk, nn.CrossEntropyLoss(), yap_qd)
    sure = time.perf_counter() - bas
    logit, gercek = egitim.tahmin_et(cnn, d_yuk)
    sonuclar[ad] = g
    print(f"{ad:>15}: doğrulama doğruluğu {metrikler.dogruluk(logit.argmax(1), gercek):.3f}"
          f" | son eğitim kaybı {g['egitim'][-1]:.4f} | süre {sure:.0f} sn")

# %% 13.10 İki duyarlığın kayıp eğrileri
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for (ad, g), renk_i in zip(sonuclar.items(), ("#3266ad", "#f2a33a")):
    ax.plot(range(1, 5), g["egitim"], color=renk_i, marker="o", label=f"{ad}, eğitim")
    ax.plot(range(1, 5), g["dogrulama"], color=renk_i, marker="s", ls="--",
            label=f"{ad}, doğrulama")
ax.set_xticks(range(1, 5))
ax.set_xlabel("Dönem"); ax.set_ylabel("Çapraz entropi kaybı")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("sekil_13_3_karma_duyarlik.png", dpi=150)
plt.close(fig)

# %% 13.11 Paketi sınamak
sonuc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--color=no"],
                       cwd=KOK, capture_output=True, text=True)
son_satir = sonuc.stdout.strip().splitlines()[-1]
print(re.sub(r" in [\d.]+s", "", son_satir))
print("Çıkış kodu:", sonuc.returncode)

# %% 13.12 Son söz testte
en_iyi = tablo[0]
secilen_yap = egitim.Yapilandirma.oku(DENEYLER / en_iyi["ad"] / "yapilandirma.json")
secilen = modeller.TerkRiskiAgi(genislik=secilen_yap.genislik)
secilen.load_state_dict(torch.load(DENEYLER / en_iyi["ad"] / "en_iyi.pt", weights_only=True))
test_yuk = DataLoader(kume(t_i), batch_size=512)
logit, gercek = egitim.tahmin_et(secilen, test_yuk)
test_olcut = metrikler.ikili_olcutler(torch.sigmoid(logit), gercek)
print("Seçilen deney:", en_iyi["ad"], "| doğrulama F1:", round(en_iyi["dogrulama_f1"], 3))
print("Test:", {ad: round(d, 3) for ad, d in test_olcut.items()})

# %% 13.12 Bölüm 14 için modeli paketlemek
paket = {"model": secilen.state_dict(), "olcekleyici": olcek.state_dict(),
         "yapilandirma": asdict(secilen_yap), "sutunlar": veri.SUTUNLAR}
torch.save(paket, CIKTI / "terk_modeli.pt")
okunan = torch.load(CIKTI / "terk_modeli.pt", weights_only=True)
yeni = modeller.TerkRiskiAgi(genislik=okunan["yapilandirma"]["genislik"])
yeni.load_state_dict(okunan["model"])
yeni_olcek = veri.Olcekleyici().load_state_dict(okunan["olcekleyici"])
with torch.inference_mode():
    p = torch.sigmoid(yeni(yeni_olcek(X[t_i[:3]]))).squeeze(1)
print("Paketteki anahtarlar:", list(okunan))
print("İlk üç test öğrencisinin terk olasılığı:", p.round(decimals=3))
