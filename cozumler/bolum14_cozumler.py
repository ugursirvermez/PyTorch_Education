# Bölüm 14 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Okul terki verisi Bölüm 7'deki üreteçle kodla üretilmiştir (sentetik).
# Not: Bölüm 13'ün model paketi (bolumler/13_*/ciktilar/terk_modeli.pt) yalnızca okunur; yoksa
#      model Bölüm 14'teki gibi yeniden eğitilir. Panel kodu (ogretmen_paneli.py) buraya
#      kopyalandı; ONNX dosyası ve model kartı cozumler/ciktilar/bolum14 klasörüne yazılır.
# Not: Gradio arayüzü kurulur ama başlatılmaz (sunucu açılmaz).
# Not: Çalıştırmak için deponun kökünde: python3 cozumler/bolum14_cozumler.py

# %% Hazırlık: paket, PanelModeli, eşik ve kalibrasyon (14.1-14.4)
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # Gradio kullanım istatistiği göndermez
import numpy as np
import pandas as pd
import torch
from torch import nn

torch.set_num_threads(1)
KOK = Path(__file__).resolve().parents[1]           # deponun kökü
sys.path.insert(0, str(KOK))
from pytorch_egitim import deney, egitim, metrikler, modeller, veri

CIKTI = KOK / "cozumler" / "ciktilar" / "bolum14"
shutil.rmtree(CIKTI, ignore_errors=True)
CIKTI.mkdir(parents=True)
BOLUM = KOK / "bolumler" / "14_modeli_paylasmak"
BASLANGIC = time.perf_counter()

X, y3 = veri.terk_verisi_uret()
e_i, d_i, t_i = veri.tabakali_bol(y3)
y_terk = (y3 == 0).float()
PAKET = KOK / "bolumler/13_kod_ve_deney_yonetimi/ciktilar/terk_modeli.pt"
if PAKET.exists():
    paket = torch.load(PAKET, weights_only=True)
else:                                               # 14.1'deki yedek yol
    print("Bölüm 13'ün paketi bulunamadı; model yeniden eğitiliyor.")
    yap = egitim.Yapilandirma(ad="oo0.001_g16", ogrenme_orani=1e-3, genislik=16)
    olcek = veri.Olcekleyici().fit(X[e_i])
    kume = lambda i: torch.utils.data.TensorDataset(olcek(X[i]), y_terk[i].unsqueeze(1))
    egitim.tohum_ayarla(yap.tohum)
    ag0 = modeller.TerkRiskiAgi(genislik=yap.genislik)
    e_yuk = torch.utils.data.DataLoader(kume(e_i), batch_size=yap.yigin, shuffle=True,
                                        generator=torch.Generator().manual_seed(yap.tohum))
    d_yuk = torch.utils.data.DataLoader(kume(d_i), batch_size=512)
    kayitci = deney.Deney(tempfile.mkdtemp(), yap)
    egitim.egit(ag0, e_yuk, d_yuk, nn.BCEWithLogitsLoss(), yap, kayitci=kayitci)
    kayitci.kapat()
    paket = {"model": torch.load(kayitci.klasor / "en_iyi.pt", weights_only=True),
             "olcekleyici": olcek.state_dict(), "yapilandirma": {"genislik": 16},
             "sutunlar": veri.SUTUNLAR}
ag = modeller.TerkRiskiAgi(genislik=paket["yapilandirma"]["genislik"])
ag.load_state_dict(paket["model"])


class PanelModeli(nn.Module):
    """14.2'deki model; Alıştırma 3 için logitleri bölen bir sıcaklık arabelleği eklendi.
    sicaklik=1 iken bölümdeki modelin aynısıdır."""

    def __init__(self, ag, ort, std, sicaklik=1.0):
        super().__init__()
        self.ag = ag
        self.register_buffer("ort", ort)
        self.register_buffer("std", std)
        self.register_buffer("sicaklik", torch.tensor(float(sicaklik)))

    def forward(self, x):
        return torch.sigmoid(self.ag((x - self.ort) / self.std) / self.sicaklik).squeeze(1)


panel_modeli = PanelModeli(ag, **paket["olcekleyici"]).eval()
with torch.inference_mode():
    p_dogr = panel_modeli(X[d_i])
    p_test = panel_modeli(X[t_i])


def esik_sec(p, y, hedef):
    """14.3'teki döngü; aralık 0.95'e kadar genişletildi (yüksek eşikleri de deneyebilmek için)."""
    for e in np.arange(0.05, 0.96, 0.01).round(2):
        o = metrikler.ikili_olcutler(p, y, esik=float(e))
        if o["duyarlilik"] < hedef:
            break
        esik, olcut = float(e), o
    return esik, olcut


def kalibrasyon(p, y, kutu=10):
    """14.4'teki işlev."""
    no = torch.clamp((p * kutu).long(), max=kutu - 1)
    satirlar = [(k, int((no == k).sum()), p[no == k].mean().item(), y[no == k].mean().item())
                for k in range(kutu) if (no == k).any()]
    hata = sum(n * abs(t - g) for _, n, t, g in satirlar) / len(p)
    return satirlar, hata


ESIK, _ = esik_sec(p_dogr, y_terk[d_i], 0.80)
KUTULAR, ECE = kalibrasyon(p_dogr, y_terk[d_i])
print(f"Bölümdeki ayar yeniden üretildi: eşik {ESIK}, doğrulama ECE {ECE:.3f}")

# %% Panel kodu: ONNX'e aktarmak ve TerkPaneli (14.5-14.7, değiştirilmeden kopyalandı)
logging.getLogger("torch.onnx").setLevel(logging.ERROR)
import onnxruntime as ort


def onnx_aktar(model, yol, esik, dinamik=True):
    program = torch.onnx.export(
        model, (X[t_i[:4]],), dynamo=True, verbose=False,
        input_names=["ogrenci"], output_names=["risk"],
        dynamic_shapes={"x": {0: torch.export.Dim("n")}} if dinamik else None)
    tipik = X[e_i].median(dim=0).values
    program.model.metadata_props.update({
        "sutunlar": json.dumps(veri.SUTUNLAR), "esik": str(esik),
        "tipik": json.dumps([round(v, 3) for v in tipik.tolist()]),
        "veri": "Bölüm 7 üreteci (sentetik)"})
    program.save(yol, external_data=False)


class TerkPaneli:
    """ONNX modelini yükler; risk hesaplar ve tek öğrenci için açıklama üretir."""

    def __init__(self, yol):
        self.oturum = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])
        ek = self.oturum.get_modelmeta().custom_metadata_map
        self.sutunlar = json.loads(ek["sutunlar"])
        self.esik = float(ek["esik"])
        self.tipik = np.array(json.loads(ek["tipik"]), dtype=np.float32)

    def risk(self, X):
        X = np.asarray(X, dtype=np.float32).reshape(-1, len(self.sutunlar))
        return self.oturum.run(None, {"ogrenci": X})[0]

    def acikla(self, x):
        x = np.asarray(x, dtype=np.float32)
        kopyalar = np.repeat(x[None], len(x), axis=0)
        np.fill_diagonal(kopyalar, self.tipik)
        p = float(self.risk(x)[0])
        katki = p - self.risk(kopyalar)
        return p, dict(zip(self.sutunlar, katki.round(3).tolist()))


def sinifi_oku(dosya, sutunlar):
    basliklar = list(pd.read_csv(dosya, nrows=0).columns)
    eksik = [s for s in ["ogrenci_no"] + sutunlar if s not in basliklar]
    if eksik:
        raise ValueError(f"Dosyada eksik sütunlar var: {eksik}")
    atilan = [s for s in basliklar if s not in ["ogrenci_no"] + sutunlar]
    tablo = pd.read_csv(dosya, usecols=["ogrenci_no"] + sutunlar)
    return tablo[["ogrenci_no"] + sutunlar], atilan


def sinif_raporu(panel, tablo):
    satirlar = []
    for no, x in zip(tablo["ogrenci_no"], tablo[panel.sutunlar].to_numpy()):
        p, katki = panel.acikla(x)
        etken = max(katki, key=katki.get) if p >= panel.esik else ""
        satirlar.append({"ogrenci_no": no, "risk": round(p, 2),
                         "gorusme": "önerilir" if p >= panel.esik else "", "etken": etken})
    return pd.DataFrame(satirlar).sort_values("risk", ascending=False, ignore_index=True)


ONNX_YOLU = CIKTI / "terk_paneli.onnx"
onnx_aktar(panel_modeli, ONNX_YOLU, ESIK)
panel = TerkPaneli(ONNX_YOLU)
yuvarla = {"yas": 1, "ilk_donem_ort": 1, "ilk_donem_gecme": 2, "devam_orani": 2}
sinif = pd.DataFrame(X[t_i[:30]].numpy(), columns=veri.SUTUNLAR).round(yuvarla)
tamsayi = ["burslu", "harc_borcu", "calisan", "lms_giris"]
sinif[tamsayi] = sinif[tamsayi].astype(int)
sinif.insert(0, "ogrenci_no", [f"OGR-{k:03d}" for k in range(1, 31)])   # uydurma numaralar
SINIF_CSV = CIKTI / "ornek_sinif.csv"
sinif.to_csv(SINIF_CSV, index=False)
print("Panel hazır; ONNX dosyası:", ONNX_YOLU.relative_to(KOK))

# %% Alıştırma 1: Duyarlılık hedefi 0,70 ve 0,90
print("=" * 70)
print("Alıştırma 1: Duyarlılık hedefi")
print(f"{'hedef':>6} {'eşik':>6} {'önerilen':>9} {'kesinlik':>9} {'duyarlılık':>11} {'30 kişide (oran)':>17} "
      f"{'örnek sınıf':>12}")
X_sinif = torch.tensor(sinif[veri.SUTUNLAR].to_numpy(), dtype=torch.float32)
with torch.inference_mode():
    p_sinif = panel_modeli(X_sinif)
for hedef in (0.70, 0.80, 0.90):
    esik, o = esik_sec(p_dogr, y_terk[d_i], hedef)
    n = int((p_dogr >= esik).sum())
    print(f"{hedef:>6.2f} {esik:>6.2f} {n:>5} / {len(d_i)} {o['kesinlik']:>9.3f} {o['duyarlilik']:>11.3f} "
          f"{30 * n / len(d_i):>17.1f} {int((p_sinif >= esik).sum()):>12}")
print("Yorum: Hedef yükseldikçe eşik düşüyor ve liste uzuyor; kesinlik ise düşüyor. 30 kişilik bir")
print("sınıfta liste, doğrulamadaki orana göre hesaplanan sayı kadar olur. Örnek sınıf listesindeki")
print("gerçek sayı bu orandan biraz sapabilir; çünkü otuz öğrenci küçük bir örnek. 0,90 hedefi")
print("listeyi belirgin biçimde büyütüyor; öğretmenin görüşme zamanı da hesaba katılmalı.")

# %% Alıştırma 2: Tek öğrenci sekmesine kalibrasyon cümlesi
print("=" * 70)
print("Alıştırma 2: 'Bu öğrenciye benzeyenlerde' cümlesi")


def kutu_cumlesi(p, kutular=KUTULAR):
    """Öğrencinin olasılık kutusunu bulur; doğrulamadaki gerçek terk oranını cümleyle verir."""
    k = min(int(p * 10), 9)
    for no, n, tahmin, gercek in kutular:
        if no == k:
            return (f"Doğrulama kümesinde modelin %{10 * k}-%{10 * (k + 1)} risk verdiği {n} öğrencinin "
                    f"gerçek terk oranı %{100 * gercek:.0f} oldu.")
    return "Doğrulama kümesinde bu risk aralığında öğrenci yoktu; bu sonuca daha temkinli bakın."


def tek_ogrenci(*degerler):
    p, katki = panel.acikla(degerler)
    karar = "görüşme önerilir" if p >= panel.esik else "eşiğin altında"
    return f"Terk riski: %{100 * p:.0f} ({karar}). {kutu_cumlesi(p)}", katki


UYARI = ("Bu panel bir karar destek aracıdır; bir öğrenci hakkında karar vermez. "
         "Model kodla üretilmiş (sentetik) veriyle eğitilmiştir. Ayrıntılar Model kartı sekmesinde.")


def arayuz(panel, kart_yolu):
    """ogretmen_paneli.arayuz'un kopyası; tek öğrenci sekmesi yukarıdaki tek_ogrenci'yi kullanır."""
    import gradio as gr

    def sinif_sekmesi(dosya):
        tablo, atilan = sinifi_oku(dosya, panel.sutunlar)
        bilgi = f"Okunmayan sütunlar: {', '.join(atilan)}" if atilan else ""
        return sinif_raporu(panel, tablo), bilgi

    with gr.Blocks(title="Okul terki paneli", analytics_enabled=False,
                   delete_cache=(600, 600)) as demo:
        gr.Markdown(UYARI)
        with gr.Tab("Tek öğrenci"):
            girdiler = [gr.Number(label=s, value=float(v)) for s, v in zip(panel.sutunlar, panel.tipik)]
            sonuc, katki = gr.Textbox(label="Sonuç"), gr.JSON(label="Sütunların katkısı")
            gr.Button("Hesapla").click(tek_ogrenci, girdiler, [sonuc, katki], api_name="tek")
        with gr.Tab("Sınıf listesi"):
            dosya = gr.File(label="Sınıf listesi (CSV)", file_types=[".csv"])
            tablo, bilgi = gr.Dataframe(label="Risk sırası"), gr.Markdown()
            dosya.upload(sinif_sekmesi, dosya, [tablo, bilgi], api_name="sinif")
        with gr.Tab("Model kartı"):
            gr.Markdown(Path(kart_yolu).read_text(encoding="utf-8") if Path(kart_yolu).exists() else "")
    return demo


OGR003 = X[t_i[2]].numpy()                          # 14.6'daki öğrenci (yuvarlanmamış)
print("OGR-003:", tek_ogrenci(*OGR003.tolist())[0])
print("OGR-027:", tek_ogrenci(*sinif.loc[26, veri.SUTUNLAR].to_numpy(dtype=float).tolist())[0])
try:
    demo = arayuz(panel, CIKTI / "MODEL_KARTI.md")
    print("Gradio arayüzü kuruldu (başlatılmadı):", type(demo).__name__)
except ImportError:
    print("Gradio kurulu değil; arayüz kurulmadı, cümle yukarıdaki işlevle sınandı.")
print("Yorum: Cümle, olasılığı öğretmenin sınayabileceği bir sıklığa çeviriyor. Kutu küçükse")
print("(az öğrenci) gerçek oran oynak olur; cümlede öğrenci sayısını da vermemiz bu yüzden.")

# %% Alıştırma 3: Sıcaklık ölçekleme
print("=" * 70)
print("Alıştırma 3: Sıcaklık ölçekleme (Guo vd., 2017)")
with torch.inference_mode():
    logit_dogr = panel_modeli.ag((X[d_i] - panel_modeli.ort) / panel_modeli.std).squeeze(1)
taranan = np.arange(0.5, 3.001, 0.05).round(2)
eceler = [kalibrasyon(torch.sigmoid(logit_dogr / T), y_terk[d_i])[1] for T in taranan]
T_en = float(taranan[int(np.argmin(eceler))])
print("Seçilen sıcaklıklarda doğrulama ECE:",
      {float(T): round(e, 3) for T, e in zip(taranan, eceler) if T in (0.5, 1.0, 1.5, 2.0, 3.0)})
print(f"ECE'yi en küçük yapan sıcaklık: {T_en} (ECE {min(eceler):.3f}; T=1'de {ECE:.3f})")
olcekli = PanelModeli(ag, **paket["olcekleyici"], sicaklik=T_en).eval()
with torch.inference_mode():
    p_dogr_T, p_test_T = olcekli(X[d_i]), olcekli(X[t_i])
esik_T, o_T = esik_sec(p_dogr_T, y_terk[d_i], 0.80)
print(f"Yeni eşik: {esik_T} (önceki {ESIK}) | önerilen öğrenci: {int((p_dogr_T >= esik_T).sum())} "
      f"(önceki {int((p_dogr >= ESIK).sum())})")
print("Sıralama aynı mı?", torch.equal(p_dogr.argsort(stable=True), p_dogr_T.argsort(stable=True)))
print(f"Test ECE: T=1 {kalibrasyon(p_test, y_terk[t_i])[1]:.3f}, T={T_en} "
      f"{kalibrasyon(p_test_T, y_terk[t_i])[1]:.3f}")
print("Yorum: Doğrulamada ECE 0.023'ten 0.010'a indi, ama testte 0.039'dan 0.052'ye çıktı. Model")
print("zaten iyi kalibre olduğu için seçilen sıcaklık 1'e çok yakın; doğrulamadaki küçük kazanç,")
print("sıcaklığı aynı veride hem seçip hem ölçmemizden gelen iyimserlik. Sıcaklık bütün logitleri")
print("aynı sayıya böler; sigmoid tekdüze arttığı için öğrencilerin sırası değişmez. Eşik yeni")
print("ölçekte 0.41'e kayıyor ama aynı 218 öğrenciyi ayırıyor; görüşme listesi değişmiyor.")

# %% Alıştırma 4: İki sütunu birlikte tipik değere çekmek
print("=" * 70)
print("Alıştırma 4: İki sütunlu açıklama (OGR-003)")


def birlikte_acikla(panel, x, sutunlar):
    """Verilen sütunların hepsini aynı anda tipik değere çekince riskin ne kadar düştüğünü verir."""
    x = np.asarray(x, dtype=np.float32)
    kopya = x.copy()
    for s in sutunlar:
        k = panel.sutunlar.index(s)
        kopya[k] = panel.tipik[k]
    return float(panel.risk(x)[0]) - float(panel.risk(kopya)[0])


p, katki = panel.acikla(OGR003)
iki = birlikte_acikla(panel, OGR003, ["lms_giris", "devam_orani"])
print(f"Risk {p:.3f}; tek tek: lms_giris {katki['lms_giris']:+.3f}, devam_orani {katki['devam_orani']:+.3f}"
      f" (toplam {katki['lms_giris'] + katki['devam_orani']:+.3f})")
print(f"İkisi birlikte tipik değerde: {iki:+.3f} (yeni risk {p - iki:.3f})")
print("Yorum: Birlikte çekmenin etkisi (+0.383) iki ayrı katkının toplamından (+0.354) büyük.")
print("Model doğrusal olmadığı için (ReLU katmanları ve sigmoid) bir sütunun etkisi öteki sütunun")
print("değerine bağlı: lms_giris tipik değerdeyken devam oranını düzeltmek, tek başına")
print("düzeltmekten daha çok fark yaratıyor. Tek sütunluk açıklama bu etkileşimi göstermez;")
print("katkıları toplanabilir yapan yöntemler (örneğin Shapley değerleri) bunu bütün sıralamalar")
print("üzerinden ortalayarak ele alır.")

# %% Alıştırma 5: Burslu ve burssuz öğrenciler için gruplara göre tablo
print("=" * 70)
print("Alıştırma 5: Burs durumuna göre sonuçlar")
test = metrikler.ikili_olcutler(p_test, y_terk[t_i], esik=ESIK)
_, ece_test = kalibrasyon(p_test, y_terk[t_i])


def grup_sonuclari(sutun, adlar):
    """14.8'deki grup döngüsü; sütun ve grup adları girdi oldu."""
    gruplar = {}
    for ad, g in adlar:
        s = X[t_i, veri.SUTUNLAR.index(sutun)] == g
        o = metrikler.ikili_olcutler(p_test[s], y_terk[t_i][s], esik=ESIK)
        yanlis = ((p_test[s] >= ESIK) & (y_terk[t_i][s] == 0)).sum() / (y_terk[t_i][s] == 0).sum()
        gruplar[ad] = {"n": int(s.sum()), **{k: round(v, 3) for k, v in o.items()},
                       "yanlis_alarm": round(yanlis.item(), 3)}
    return gruplar


def tablo_satirlari(gruplar):
    return "\n".join(f"| {ad} | {g['n']} | {g['duyarlilik']:.2f} | {g['kesinlik']:.2f} "
                     f"| {g['yanlis_alarm']:.2f} |" for ad, g in gruplar.items())


calisma = grup_sonuclari("calisan", (("çalışmayan", 0), ("çalışan", 1)))
burs = grup_sonuclari("burslu", (("burssuz", 0), ("burslu", 1)))
print(pd.DataFrame(calisma).T.astype({"n": int}).to_string())
print(pd.DataFrame(burs).T.astype({"n": int}).to_string())
sablon = (BOLUM / "model_karti_sablonu.md").read_text(encoding="utf-8")
eklenecek = ("{gruplar}\n\nBurs durumuna göre:\n\n"
             "| Grup | Öğrenci | Duyarlılık | Kesinlik | Yanlış alarm |\n|---|---|---|---|---|\n"
             "{burs_gruplari}")
yeni_sablon = sablon.replace("{gruplar}", eklenecek).replace(
    "- Değerlendirmede çalışan ve çalışmayan öğrenciler ayrı ayrı incelendi",
    "- Değerlendirmede çalışan ve çalışmayan öğrenciler ile burslu ve burssuz öğrenciler ayrı ayrı incelendi")
(CIKTI / "model_karti_sablonu.md").write_text(yeni_sablon, encoding="utf-8")
kart = yeni_sablon.format(esik=ESIK, tarih=time.strftime("%d.%m.%Y"), n_egitim=len(e_i),
                          n_dogr=len(d_i), n_test=len(t_i), **{k: f"{v:.2f}" for k, v in test.items()},
                          ece=f"{ece_test:.3f}", gruplar=tablo_satirlari(calisma),
                          burs_gruplari=tablo_satirlari(burs))
(CIKTI / "MODEL_KARTI.md").write_text(kart, encoding="utf-8")
print("Model kartı yazıldı:", (CIKTI / "MODEL_KARTI.md").relative_to(KOK))
yuksek = max(burs, key=lambda a: burs[a]["yanlis_alarm"])
print(f"Yorum: Yanlış alarm oranı {yuksek} öğrencilerde biraz daha yüksek, ama fark çok küçük")
print(f"({burs['burslu']['yanlis_alarm']:.3f} ve {burs['burssuz']['yanlis_alarm']:.3f}); çalışan ve çalışmayan öğrenciler")
print("arasındaki farkla (0.297 ve 0.121) kıyaslanamaz. Burslu grupta asıl")
print("düşük olan kesinlik: Görüşme önerilen burslu öğrencilerin daha azı gerçekten bırakıyor.")
print("178 öğrencilik bir grupta bu oranlar oynak; kartta öğrenci sayısını vermemiz bu yüzden.")

# %% Alıştırma 6: Gerçek UCI verisi
print("=" * 70)
print("Alıştırma 6: Atlandı. UCI veri setini indirmek internet bağlantısı gerektiriyor; bu ortamda")
print("bağlantı yok. Veri indirildiğinde yukarıdaki işlevler (esik_sec, kalibrasyon, grup_sonuclari)")
print("yeni sütunlarla aynı biçimde kullanılabilir.")

# %% Ek denetim: dinamik boyut olmadan aktarılan model (Kendini sına 5)
sabit = CIKTI / "sabit_boyutlu.onnx"
onnx_aktar(panel_modeli, sabit, ESIK, dinamik=False)
try:
    TerkPaneli(sabit).risk(X[t_i[:30]].numpy())
    print("Sabit boyutlu model 30 öğrenciyi kabul etti.")
except Exception as hata:
    print("Sabit boyutlu model 30 öğrenciyle hata verdi:", type(hata).__name__)
print(f"Toplam süre: {time.perf_counter() - BASLANGIC:.0f} sn")
