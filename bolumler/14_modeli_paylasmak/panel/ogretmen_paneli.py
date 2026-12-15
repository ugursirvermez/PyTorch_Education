"""Okul terki modeli için öğretmen paneli (Bölüm 14). PyTorch gerektirmez.

Çalıştırmak için bu klasörde: python ogretmen_paneli.py
Kod MIT lisanslıdır. Model kodla üretilmiş (sentetik) veriyle eğitilmiştir.
"""
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

KLASOR = Path(__file__).parent
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # Gradio kullanım istatistiği göndermez


class TerkPaneli:
    """ONNX modelini yükler; risk hesaplar ve tek öğrenci için açıklama üretir."""

    def __init__(self, yol=KLASOR / "terk_paneli.onnx"):
        self.oturum = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])
        ek = self.oturum.get_modelmeta().custom_metadata_map
        self.sutunlar = json.loads(ek["sutunlar"])
        self.esik = float(ek["esik"])
        self.tipik = np.array(json.loads(ek["tipik"]), dtype=np.float32)

    def risk(self, X):
        X = np.asarray(X, dtype=np.float32).reshape(-1, len(self.sutunlar))
        return self.oturum.run(None, {"ogrenci": X})[0]

    def acikla(self, x):
        """Her sütunu tek tek tipik değere çekince riskin ne kadar değiştiğini verir."""
        x = np.asarray(x, dtype=np.float32)
        kopyalar = np.repeat(x[None], len(x), axis=0)
        np.fill_diagonal(kopyalar, self.tipik)      # i. kopyada yalnızca i. sütun tipik
        p = float(self.risk(x)[0])
        katki = p - self.risk(kopyalar)
        return p, dict(zip(self.sutunlar, katki.round(3).tolist()))


def sinifi_oku(dosya, sutunlar):
    """Modelin istediği sütunlar dışındakileri hiç okumadan sınıf listesini yükler."""
    basliklar = list(pd.read_csv(dosya, nrows=0).columns)
    eksik = [s for s in ["ogrenci_no"] + sutunlar if s not in basliklar]
    if eksik:
        raise ValueError(f"Dosyada eksik sütunlar var: {eksik}")
    atilan = [s for s in basliklar if s not in ["ogrenci_no"] + sutunlar]
    tablo = pd.read_csv(dosya, usecols=["ogrenci_no"] + sutunlar)
    return tablo[["ogrenci_no"] + sutunlar], atilan


def sinif_raporu(panel, tablo):
    """Öğrencileri riske göre sıralar; eşiği geçenler için en büyük etkeni yazar."""
    satirlar = []
    for no, x in zip(tablo["ogrenci_no"], tablo[panel.sutunlar].to_numpy()):
        p, katki = panel.acikla(x)
        etken = max(katki, key=katki.get) if p >= panel.esik else ""
        satirlar.append({"ogrenci_no": no, "risk": round(p, 2),
                         "gorusme": "önerilir" if p >= panel.esik else "", "etken": etken})
    return pd.DataFrame(satirlar).sort_values("risk", ascending=False, ignore_index=True)


UYARI = ("Bu panel bir karar destek aracıdır; bir öğrenci hakkında karar vermez. "
         "Model kodla üretilmiş (sentetik) veriyle eğitilmiştir. Ayrıntılar Model kartı sekmesinde.")


def arayuz(panel):
    import gradio as gr                          # arayüz kütüphanesi yalnızca burada gerekir

    def tek_ogrenci(*degerler):
        p, katki = panel.acikla(degerler)
        karar = "görüşme önerilir" if p >= panel.esik else "eşiğin altında"
        return f"Terk riski: %{100 * p:.0f} ({karar})", katki

    def sinif(dosya):
        tablo, atilan = sinifi_oku(dosya, panel.sutunlar)
        bilgi = f"Okunmayan sütunlar: {', '.join(atilan)}" if atilan else ""
        return sinif_raporu(panel, tablo), bilgi

    with gr.Blocks(title="Okul terki paneli", analytics_enabled=False,
                   delete_cache=(600, 600)) as demo:  # yüklenen dosyalar 10 dakikada silinir
        gr.Markdown(UYARI)
        with gr.Tab("Tek öğrenci"):
            girdiler = [gr.Number(label=s, value=float(v)) for s, v in zip(panel.sutunlar, panel.tipik)]
            sonuc, katki = gr.Textbox(label="Sonuç"), gr.JSON(label="Sütunların katkısı")
            gr.Button("Hesapla").click(tek_ogrenci, girdiler, [sonuc, katki], api_name="tek")
        with gr.Tab("Sınıf listesi"):
            dosya = gr.File(label="Sınıf listesi (CSV)", file_types=[".csv"])
            tablo, bilgi = gr.Dataframe(label="Risk sırası"), gr.Markdown()
            dosya.upload(sinif, dosya, [tablo, bilgi], api_name="sinif")
        with gr.Tab("Model kartı"):
            gr.Markdown((KLASOR / "MODEL_KARTI.md").read_text(encoding="utf-8"))
    return demo


if __name__ == "__main__":
    arayuz(TerkPaneli()).launch(server_name="127.0.0.1")   # yalnızca bu bilgisayardan açılır
