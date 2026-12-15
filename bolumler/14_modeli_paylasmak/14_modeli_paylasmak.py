# Bölüm 14 — Modeli paylaşmak ve sorumlu yapay zekâ: öğretmen paneli
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 15 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır; yalnızca şekiller dosyaya kaydedilir.
# Not: Okul terki verisi Bölüm 7'deki üreteçle kodla üretilmiştir (sentetik).

# %% 14.1 Bölüm 13'ün paketini açmak
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

KOK = Path.cwd().resolve().parents[1]          # deponun kökü
sys.path.insert(0, str(KOK))
from pytorch_egitim import deney, egitim, metrikler, modeller, veri

X, y3 = veri.terk_verisi_uret()                # Bölüm 7'nin sentetik verisi
e_i, d_i, t_i = veri.tabakali_bol(y3)
y_terk = (y3 == 0).float()
PAKET = KOK / "bolumler/13_kod_ve_deney_yonetimi/ciktilar/terk_modeli.pt"
print("Bölüm 13'ün paketi var mı?", PAKET.exists())

# %% 14.1 Paket yoksa Bölüm 13'teki seçilen modeli yeniden eğitmek
if not PAKET.exists():
    yap = egitim.Yapilandirma(ad="oo0.001_g16", ogrenme_orani=1e-3, genislik=16)
    olcek = veri.Olcekleyici().fit(X[e_i])
    kume = lambda i: torch.utils.data.TensorDataset(olcek(X[i]), y_terk[i].unsqueeze(1))
    egitim.tohum_ayarla(yap.tohum)
    ag = modeller.TerkRiskiAgi(genislik=yap.genislik)
    e_yuk = torch.utils.data.DataLoader(kume(e_i), batch_size=yap.yigin, shuffle=True,
                                        generator=torch.Generator().manual_seed(yap.tohum))
    d_yuk = torch.utils.data.DataLoader(kume(d_i), batch_size=512)
    kayitci = deney.Deney(tempfile.mkdtemp(), yap)
    egitim.egit(ag, e_yuk, d_yuk, nn.BCEWithLogitsLoss(), yap, kayitci=kayitci)
    kayitci.kapat()
    PAKET = Path("ciktilar/terk_modeli.pt"); PAKET.parent.mkdir(exist_ok=True)
    torch.save({"model": torch.load(kayitci.klasor / "en_iyi.pt", weights_only=True),
                "olcekleyici": olcek.state_dict(), "yapilandirma": {"genislik": 16},
                "sutunlar": veri.SUTUNLAR}, PAKET)

# %% 14.1 Paketi okumak
paket = torch.load(PAKET, weights_only=True)
ag = modeller.TerkRiskiAgi(genislik=paket["yapilandirma"]["genislik"])
ag.load_state_dict(paket["model"])
print("Sütunlar:", paket["sutunlar"])
print("Ölçekleyici ortalamaları:", paket["olcekleyici"]["ort"].round(decimals=2))

# %% 14.2 Ölçeklemeyi ve sigmoidi modelin içine almak
class PanelModeli(nn.Module):
    """Ham sütunları alır, terk olasılığını verir; ölçekleme modelin parçasıdır."""

    def __init__(self, ag, ort, std):
        super().__init__()
        self.ag = ag
        self.register_buffer("ort", ort)       # öğrenilmez ama modelle kaydedilir
        self.register_buffer("std", std)

    def forward(self, x):
        return torch.sigmoid(self.ag((x - self.ort) / self.std)).squeeze(1)

panel_modeli = PanelModeli(ag, **paket["olcekleyici"]).eval()
with torch.inference_mode():
    p_dogr = panel_modeli(X[d_i])
    eski = torch.sigmoid(ag(veri.Olcekleyici().load_state_dict(paket["olcekleyici"])(X[t_i[:3]])))
print("İlk üç test öğrencisi, eski yol:", eski.squeeze(1).round(decimals=3))
print("İlk üç test öğrencisi, tek parça:", panel_modeli(X[t_i[:3]]).detach().round(decimals=3))
print("Arabellekler:", [ad for ad, _ in panel_modeli.named_buffers()])

# %% 14.3 Eşiği doğrulama kümesinde seçmek
HEDEF_DUYARLILIK = 0.80                         # terk edecek her 10 öğrenciden 8'ine ulaşmak
for e in np.arange(0.05, 0.60, 0.01).round(2):
    o = metrikler.ikili_olcutler(p_dogr, y_terk[d_i], esik=float(e))
    if o["duyarlilik"] < HEDEF_DUYARLILIK:
        break
    esik, esik_olcut = float(e), o
print("Seçilen eşik:", esik)
print("Doğrulamada:", {ad: round(d, 3) for ad, d in esik_olcut.items()})
print("Görüşme önerilen öğrenci:", int((p_dogr >= esik).sum()), "/", len(d_i))

# %% 14.4 Olasılıklar ne kadar dürüst? Kalibrasyon
def kalibrasyon(p, y, kutu=10):
    """Olasılıkları eşit genişlikte kutulara ayırır; her kutuda ortalama tahmin ve gerçek oran."""
    no = torch.clamp((p * kutu).long(), max=kutu - 1)
    satirlar = [(k, int((no == k).sum()), p[no == k].mean().item(), y[no == k].mean().item())
                for k in range(kutu) if (no == k).any()]
    hata = sum(n * abs(t - g) for _, n, t, g in satirlar) / len(p)
    return satirlar, hata

kutular, ece = kalibrasyon(p_dogr, y_terk[d_i])
print(f"{'kutu':>9} {'öğrenci':>7} {'ort. tahmin':>11} {'gerçek oran':>11}")
for k, n, t, g in kutular:
    print(f"{k/10:.1f}–{(k+1)/10:.1f} {n:>7} {t:>11.3f} {g:>11.3f}")
print("Beklenen kalibrasyon hatası (ECE):", round(ece, 3))

# %% 14.4 Güvenilirlik grafiği
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1, label="Kusursuz kalibrasyon")
ax.plot([t for _, _, t, _ in kutular], [g for *_, g in kutular], color="#3266ad",
        marker="o", label="Model (doğrulama)")
for _, n, t, g in kutular:
    ax.annotate(str(n), (t, g), textcoords="offset points", xytext=(5, -11), fontsize=7)
ax.set_xlabel("Modelin verdiği terk olasılığı"); ax.set_ylabel("Gerçekte terk edenlerin oranı")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("sekil_14_1_kalibrasyon.png", dpi=150)
plt.close(fig)

# %% 14.5 ONNX biçimine aktarmak
logging.getLogger("torch.onnx").setLevel(logging.ERROR)   # torchvision uyarılarını gizler
PANEL = Path("panel"); PANEL.mkdir(exist_ok=True)
program = torch.onnx.export(
    panel_modeli, (X[t_i[:4]],), dynamo=True, verbose=False,
    input_names=["ogrenci"], output_names=["risk"],
    dynamic_shapes={"x": {0: torch.export.Dim("n")}})   # öğrenci sayısı serbest
tipik = X[e_i].median(dim=0).values             # açıklamada karşılaştırma noktası
program.model.metadata_props.update({
    "sutunlar": json.dumps(veri.SUTUNLAR), "esik": str(esik),
    "tipik": json.dumps([round(v, 3) for v in tipik.tolist()]),
    "veri": "Bölüm 7 üreteci (sentetik)"})
program.save(PANEL / "terk_paneli.onnx", external_data=False)
print("Dosya boyutu:", (PANEL / "terk_paneli.onnx").stat().st_size, "bayt")
print("İşlemler:", [d.op_type for d in program.model.graph])

# %% 14.5 ONNX Runtime ile aynı sonucu almak
import onnxruntime as ort

oturum = ort.InferenceSession(str(PANEL / "terk_paneli.onnx"), providers=["CPUExecutionProvider"])
print("Girdi:", [(g.name, g.shape) for g in oturum.get_inputs()])
r_onnx = oturum.run(None, {"ogrenci": X[t_i].numpy()})[0]
with torch.inference_mode():
    r_torch = panel_modeli(X[t_i]).numpy()
print("Test kümesi:", r_onnx.shape, "| en büyük fark:", f"{np.abs(r_onnx - r_torch).max():.1e}")
print("Ek bilgiler:", sorted(oturum.get_modelmeta().custom_metadata_map))

# %% 14.6 Panel modülü ve tek öğrenci için açıklama
sys.path.insert(0, str(PANEL))
import ogretmen_paneli as op

panel = op.TerkPaneli(PANEL / "terk_paneli.onnx")
ogrenci = X[t_i[2]].numpy()
p, katki = panel.acikla(ogrenci)
print("Öğrencinin değerleri:", dict(zip(panel.sutunlar, [round(v, 2) for v in ogrenci.tolist()])))
print("Tipik değerler:     ", dict(zip(panel.sutunlar, [round(v, 2) for v in panel.tipik.tolist()])))
print(f"Terk riski: {p:.2f} (eşik {panel.esik})")
for ad, d in sorted(katki.items(), key=lambda t: -abs(t[1])):
    print(f"{ad:>16}: {d:+.3f}")

# %% 14.6 Açıklama grafiği
sirali = sorted(katki.items(), key=lambda t: t[1])
fig, ax = plt.subplots(figsize=(6.0, 3.4))
ax.barh([a for a, _ in sirali], [d for _, d in sirali],
        color=["#c0392b" if d > 0 else "#3266ad" for _, d in sirali])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Bu sütun tipik değerde olsaydı risk ne kadar düşerdi (+) ya da artardı (−)")
fig.tight_layout()
fig.savefig("sekil_14_2_aciklama.png", dpi=150)
plt.close(fig)

# %% 14.7 Sınıf listesi
yuvarla = {"yas": 1, "ilk_donem_ort": 1, "ilk_donem_gecme": 2, "devam_orani": 2}
sinif = pd.DataFrame(X[t_i[:30]].numpy(), columns=veri.SUTUNLAR).round(yuvarla)
sinif[["burslu", "harc_borcu", "calisan", "lms_giris"]] = \
    sinif[["burslu", "harc_borcu", "calisan", "lms_giris"]].astype(int)
sinif.insert(0, "ogrenci_no", [f"OGR-{k:03d}" for k in range(1, 31)])   # uydurma numaralar
sinif.to_csv(PANEL / "ornek_sinif.csv", index=False)
tablo, atilan = op.sinifi_oku(PANEL / "ornek_sinif.csv", panel.sutunlar)
rapor = op.sinif_raporu(panel, tablo)
print("Görüşme önerilen:", (rapor["gorusme"] == "önerilir").sum(), "/", len(rapor))
print(rapor.head(8).to_string(index=False))

# %% 14.7 Sınıf listesi grafiği
fig, ax = plt.subplots(figsize=(6.4, 5.4))
ax.barh(rapor["ogrenci_no"][::-1], rapor["risk"][::-1],
        color=["#c0392b" if r >= panel.esik else "#9db4d6" for r in rapor["risk"][::-1]])
ax.axvline(panel.esik, color="black", ls="--", lw=1)
ax.text(panel.esik + 0.01, 1, f"eşik {panel.esik}", fontsize=8)
ax.set_xlabel("Terk riski"); ax.tick_params(axis="y", labelsize=7); ax.set_xlim(0, 1)
fig.tight_layout()
fig.savefig("sekil_14_3_sinif_listesi.png", dpi=150)
plt.close(fig)

# %% 14.8 Test kümesi: model kartının sayıları
with torch.inference_mode():
    p_test = panel_modeli(X[t_i])
test = metrikler.ikili_olcutler(p_test, y_terk[t_i], esik=esik)
print(f"Test (eşik {esik}):", {ad: round(d, 3) for ad, d in test.items()})
_, ece_test = kalibrasyon(p_test, y_terk[t_i])
print("Test ECE:", round(ece_test, 3), "| Brier:", round(((p_test - y_terk[t_i]) ** 2).mean().item(), 3))
gruplar = {}
for ad, g in (("çalışmayan", 0), ("çalışan", 1)):
    s = X[t_i, 3] == g
    o = metrikler.ikili_olcutler(p_test[s], y_terk[t_i][s], esik=esik)
    yanlis = ((p_test[s] >= esik) & (y_terk[t_i][s] == 0)).sum() / (y_terk[t_i][s] == 0).sum()
    gruplar[ad] = {"n": int(s.sum()), **{k: round(v, 3) for k, v in o.items()},
                   "yanlis_alarm": round(yanlis.item(), 3)}
print(pd.DataFrame(gruplar).T.astype({"n": int}).to_string())

# %% 14.8 Model kartını yazmak
sablon = Path("model_karti_sablonu.md").read_text(encoding="utf-8")
grup_satir = "\n".join(f"| {ad} | {g['n']} | {g['duyarlilik']:.2f} | {g['kesinlik']:.2f} "
                       f"| {g['yanlis_alarm']:.2f} |" for ad, g in gruplar.items())
kart = sablon.format(esik=esik, tarih="15 Aralık 2026", n_egitim=len(e_i), n_dogr=len(d_i),
                     n_test=len(t_i), **{k: f"{v:.2f}" for k, v in test.items()},
                     ece=f"{ece_test:.3f}", gruplar=grup_satir)
(PANEL / "MODEL_KARTI.md").write_text(kart, encoding="utf-8")
basliklar = [s for s in kart.splitlines() if s.startswith("## ")]
print(len(basliklar), "bölüm:", [b[3:] for b in basliklar])

# %% 14.9 Gradio ile web arayüzü
demo = op.arayuz(panel)
print("Kullanım istatistiği gönderimi:", os.environ["GRADIO_ANALYTICS_ENABLED"])
demo.launch(server_name="127.0.0.1", server_port=7861, prevent_thread_lock=True,
            quiet=True, inline=False)              # defterin içinde gösterme
from gradio_client import Client, handle_file

istemci = Client("http://127.0.0.1:7861/", verbose=False)
sonuc, katkilar = istemci.predict(*ogrenci.tolist(), api_name="/tek")
print(sonuc)
print("En büyük katkı:", max(katkilar, key=katkilar.get))
tablo_api, bilgi = istemci.predict(handle_file(str(PANEL / "ornek_sinif.csv")), api_name="/sinif")
print("Sınıf sekmesi:", len(tablo_api["data"]), "satır; ilk satır:", tablo_api["data"][0])
demo.close()

# %% 14.10 Mahremiyet: panele fazla sütun gelirse
fazla = sinif.copy()
fazla.insert(1, "ad_soyad", [f"Öğrenci {k:02d}" for k in range(1, 31)])   # uydurma adlar
fazla["danisman_notu"] = "aile ile görüşüldü"
yol = Path(tempfile.mkdtemp()) / "fazla_sutunlu.csv"
fazla.to_csv(yol, index=False)
tablo_f, atilan_f = op.sinifi_oku(yol, panel.sutunlar)
print("Okunan sütunlar:", list(tablo_f.columns))
print("Hiç okunmayanlar:", atilan_f)
try:
    op.sinifi_oku(yol, panel.sutunlar + ["anne_egitimi"])
except ValueError as hata:
    print("Hata:", hata)

# %% 14.10 Modelin içinde öğrenci kaydı var mı?
import onnx

dosyadaki = onnx.load(PANEL / "terk_paneli.onnx").graph.initializer
for agirlik in dosyadaki:
    print(f"{agirlik.name:>21}: {list(agirlik.dims)}")
toplam = sum(np.prod(a.dims) for a in dosyadaki)
print("Toplam sayı:", int(toplam), "| eğitim kümesindeki değer sayısı:", len(e_i) * len(veri.SUTUNLAR))
