# Veri setleri ve lisansları / Datasets and licences

Bu depoya hiçbir veri dosyası konmaz. Defterler, ihtiyaç duydukları veriyi ya kendileri
üretir ya da kaynağından indirir. Bölüm klasörlerindeki `veri/` ve `ciktilar/`
klasörleri `.gitignore` ile dışarıda tutulur.

## Kitapta kullanılan veriler

| Veri | Kullanıldığı bölümler | Kaynak | Lisans |
| --- | --- | --- | --- |
| Sentetik öğrenci notları, okul terki kayıtları, ders geri bildirimleri, haftalık etkinlik dizileri, öğrenci çizimleri, alıştırma ortamı | 3–15 | Defterlerdeki kodla, sabit tohumla üretilir | Kodla birlikte MIT |
| The Quick, Draw! Dataset | 9, 10, 12, 13 | Google Creative Lab, `github.com/googlecreativelab/quickdraw-dataset` | CC BY 4.0 |

Sentetik verilerin içindeki örüntüler gerçek araştırmalardaki bulgulara benzetildi ama
hiçbir gerçek veri setinden ölçülmedi. Bu verilerden çıkan sonuçlar gerçek öğrenciler
hakkında bilgi değildir.

Quick, Draw! verisi Google'a aittir ve Creative Commons Attribution 4.0 International
lisansıyla paylaşılır. Defterler her sınıfın yalnızca ilk birkaç bin çizimini indirir.
Bu veriyle ürettiğiniz çalışmalarda Google Creative Lab'e atıf yapın.

## Yalnızca İleri okumada ve alıştırmalarda anılan veriler

Aşağıdaki gerçek eğitim veri setleri kitapta yalnızca İleri okuma bölümlerinde ve
alıştırmalarda tanıtılır. Defterler bunları indirmez. Kullanmadan önce lisanslarını ve
kullanım koşullarını kaynağından okuyun.

| Veri | Anıldığı bölümler | Kaynak |
| --- | --- | --- |
| Predict Students' Dropout and Academic Success | 7, 14 | UCI Machine Learning Repository, doi:10.24432/C5MC89 |
| Open University Learning Analytics Dataset (OULAD) | 11 | Kuzilek ve arkadaşları (2017), *Scientific Data*, doi:10.1038/sdata.2017.171 |

---

No data files are stored in this repository. Notebooks either generate synthetic data
with fixed seeds (MIT, with the code) or download Google's Quick, Draw! Dataset
(CC BY 4.0). Real educational datasets (UCI dropout data, OULAD) are only mentioned in
further-reading sections and exercises; check their own licences before use.
