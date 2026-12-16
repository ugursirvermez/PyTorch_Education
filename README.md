# PyTorch ile Derin Öğrenme — kitabın kodu (2. sürüm)

Bu dal, *PyTorch ile Derin Öğrenme* kitabına eşlik eden kodu barındırır. Kitap, eğitim
teknolojileri lisansüstü öğrencileri ile bilgisayar bölümlerinin 3. ve 4. sınıf
öğrencileri için yazıldı. Her bölüm eğitim alanından özgün bir projeyle ilerler.

Kitabın 15 bölümünün ve Ek A ile Ek B'nin kodu tamamdır. Kitap metni yayına
hazırlanmaktadır.

## İçindekiler

Her bölümün `bolumler/` altında bir klasörü vardır. Klasörde bölüm defteri (`.ipynb`),
defterle aynı kodu taşıyan Python dosyası (`.py`) ve bölümün şekilleri bulunur. Defterdeki
hücre başlıkları kitaptaki alt başlık numaralarını taşır.

| Kısım | Bölüm | Klasör | Proje |
| --- | --- | --- | --- |
| I. Temeller | 1. Yapay zekâ, makine öğrenmesi ve derin öğrenme | `01_yapay_zekaya_giris` | Kavramlar ve tarihçe |
| | 2. Çalışma ortamı | `02_calisma_ortami` | Kurulum, aygıt seçimi, tekrarlanabilirlik |
| | 3. Tensörler | `03_tensorler` | Bir sınıfın not çizelgesi |
| | 4. Otomatik türev ve gradyan inişi | `04_otomatik_turev` | Çalışma süresinden sınav puanına |
| II. İlk modeller | 5. `nn.Module` ile ilk sinir ağı | `05_ilk_sinir_agi` | Sınav puanı tahmini |
| | 6. Eğitim döngüsü ve genelleme | `06_egitim_ve_genelleme` | Aşırı öğrenen modeli iyileştirmek |
| | 7. Sınıflandırma ve değerlendirme | `07_siniflandirma` | Okul terki riski |
| III. Veri ve görü | 8. Kendi veri setini kurmak | `08_veri_seti` | Öğrenci çizimlerinden şekiller |
| | 9. Evrişimli sinir ağları | `09_evrisimli_aglar` | El çizimi şekil ve semboller |
| | 10. Transfer öğrenme | `10_transfer_ogrenme` | Hazır modeli yeni işe uyarlamak |
| IV. Dil ve diziler | 11. Metin ve diziler | `11_metin_ve_diziler` | Geri bildirim duygusu, ders bırakma riski |
| | 12. Dikkat ve dönüştürücüler | `12_dikkat_ve_donusturuculer` | Geri bildirimler ve çizimler için dönüştürücü |
| V. Mühendislik | 13. Kodu düzenlemek ve deney yönetimi | `13_kod_ve_deney_yonetimi` | Projeleri pakete dönüştürmek |
| | 14. Modeli paylaşmak ve sorumlu yapay zekâ | `14_modeli_paylasmak` | Öğretmen paneli |
| VI. İleri konu | 15. Pekiştirmeli öğrenme | `15_pekistirmeli_ogrenme` | Uyarlanabilir alıştırma seçen etmen |
| Ekler | Ek A. Matematik özeti | `ekler/ek_a_matematik` | Türev, zincir kuralı, softmax |
| | Ek B. Python ve NumPy hızlı tekrar | `ekler/ek_b_python_numpy` | Diziler, yayınlama, tohum |

Ek C (ileri konulara bakış) ve Ek D (terimler sözlüğü) yalnızca metinden oluşur.

## Diğer klasörler

| Klasör | İçerik |
| --- | --- |
| `pytorch_egitim/` | Bölüm 13'te kurulan ortak Python paketi |
| `tests/` | Paketin sınamaları (`pytest`) |
| `cozumler/` | Bölüm sonu alıştırmalarının çözüm betikleri (bkz. `cozumler/README.md`) |
| `bolumler/14_modeli_paylasmak/panel/` | Bölüm 14'teki öğretmen paneli (Gradio) |
| `veri/`, `sekiller/` | İleride ortak betikler için ayrıldı; şu an boş |

## Kurulum

Kod Python 3.13 ve PyTorch 2.15.0 ile yazıldı ve CPU üzerinde çalıştırıldı. GPU gerekmez.

```bash
git clone https://github.com/ugursirvermez/pytorch_education.git
cd pytorch_education
git checkout v2
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                 # pytorch_egitim paketini kurar
```

GPU kullanmak isterseniz `torch` paketini pytorch.org'daki kurulum sayfasının verdiği
komutla kurun. Ayrıntılar ve CUDA ile MPS notları kitabın 2. bölümündedir.

## Çalıştırma

```bash
jupyter lab                      # defterleri açmak için
pytest                           # pytorch_egitim paketinin sınamaları
```

Her defteri kendi klasöründen çalıştırın; defterler veri ve çıktı yollarını bölüm
klasörüne göre kurar. Rastgelelik içeren her hücre sabit bir tohum kullanır. Aynı
sürümlerle çalıştırdığınızda kitaptaki sayıları görmeniz beklenir. Farklı sürümlerde ya
da GPU'da küçük sayısal farklar çıkabilir.

## Veri

Kitapta gerçek öğrencilere ait hiçbir veri kullanılmadı. Öğrenci notları, okul terki
kayıtları, ders geri bildirimleri ve etkinlik dizileri defterlerdeki kodla, sabit
tohumla üretilir. Tek gerçek veri seti Google'ın Quick, Draw! çizimleridir (CC BY 4.0).
Bölüm 9, 10, 12 ve 13'ün defterleri gereken dosyaları indirir; veri depoya konmaz. Bölümlerin `veri/`
klasörleri `.gitignore` ile dışarıda tutulur. Ayrıntılar için
[VERI_LISANSLARI.md](VERI_LISANSLARI.md) dosyasına bakın.

## Önceki sürüm

Deponun önceki içeriği `v1-arsiv` etiketiyle ve `main` dalında korunur. Varsayılan dal
16 Aralık 2026'dan beri kitabın yeni kodunu taşıyan `v2` dalıdır. Önceki sürümün Zenodo
kaydı: https://doi.org/10.5281/zenodo.19015554

## Lisans

- Kod (Python dosyaları ve defterlerdeki kod hücreleri): MIT, bkz. [LICENSE](LICENSE)
- Defterlerdeki ve Markdown dosyalarındaki açıklama metinleri: CC BY-NC-SA 4.0, bkz.
  [LICENSE-METIN.md](LICENSE-METIN.md)
- Veri setleri: kendi lisansları, bkz. [VERI_LISANSLARI.md](VERI_LISANSLARI.md)

Kitabın basılı metninin hakları yayın sözleşmesiyle belirlenir.

## Atıf

Atıf bilgisi [CITATION.cff](CITATION.cff) dosyasındadır. GitHub'daki "Cite this
repository" düğmesi APA ve BibTeX biçimlerini bu dosyadan üretir.

---

## English summary

This branch holds the rewritten companion code for the Turkish textbook *PyTorch ile
Derin Öğrenme* (Deep Learning with PyTorch), written for graduate students in
educational technology and third- and fourth-year computer science students. Each of
the 15 chapters builds one education-themed project; all student data in the book is
synthetic and generated by the notebooks with fixed seeds. The only real dataset is
Google's Quick, Draw! (CC BY 4.0), downloaded by the notebooks that use it and not stored
here. Code was run with Python 3.13 and PyTorch 2.15.0 on CPU.

Install with `pip install -r requirements.txt` and `pip install -e .`, then open the
notebooks in Jupyter and run `pytest` for the package tests. Code is MIT-licensed;
explanatory text is CC BY-NC-SA 4.0. The earlier version of this repository is kept
under the `v1-arsiv` tag and on the `main` branch; `v2` is the default branch.
