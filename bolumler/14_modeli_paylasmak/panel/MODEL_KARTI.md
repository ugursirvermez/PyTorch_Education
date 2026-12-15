# Model kartı: Okul terki riski paneli

Bu kart Mitchell vd. (2019) önerisindeki başlıkları izler. Sayılar kitabın 14. bölümündeki defter çalıştırılarak 15 Aralık 2026 tarihinde üretilmiştir.

## Model ayrıntıları

- Üç katmanlı tam bağlantılı ağ (8 → 16 → 8 → 1, 289 parametre), PyTorch ile eğitildi, ONNX biçiminde paylaşıldı.
- Girdi: sekiz sütun (yaş, burs, harç borcu, çalışma durumu, ilk dönem ortalaması, ilk dönem geçme oranı, devam oranı, haftalık öğrenme yönetim sistemi girişi). Çıktı: 0 ile 1 arasında terk olasılığı.
- Görüşme eşiği: 0.42. Eşik, doğrulama kümesinde terk eden öğrencilerin en az %80'ine ulaşacak biçimde seçildi.
- Kod MIT lisanslıdır. Sorular için kitabın deposundaki konu (issue) sayfası kullanılır.

## Kullanım amacı

- Amaç: Danışman öğretmenin dönem başında hangi öğrencilerle önce görüşeceğine karar vermesine yardım etmek.
- Kullanıcı: Öğrencinin danışmanı. Panel öğrencinin kendisine ya da başka birimlere gösterilmek için yapılmamıştır.
- Kapsam dışı kullanımlar: Burs, kayıt, disiplin ya da not kararı; öğrenciyi etiketlemek; panel sonucunu öğrenci dosyasına yazmak; başka bir kurumun verisine denemeden uygulamak.

## Etkenler

- Değerlendirmede çalışan ve çalışmayan öğrenciler ayrı ayrı incelendi, çünkü Bölüm 7'de model en çok bu iki grup arasında farklı davrandı.
- Cinsiyet, uyruk gibi sütunlar veride yoktur. Bu, modelin bu gruplara adil olduğu anlamına gelmez; yalnızca ölçülemediğini gösterir.

## Ölçütler

- Kesinlik: görüşme önerilen öğrencilerin kaçı gerçekten terk etti.
- Duyarlılık: terk eden öğrencilerin kaçına görüşme önerildi.
- Yanlış alarm oranı: terk etmeyen öğrencilerin kaçına yine de görüşme önerildi.
- Beklenen kalibrasyon hatası (ECE): modelin verdiği olasılıkla gerçek oran arasındaki ortalama fark.

## Değerlendirme verisi

- Test kümesi: 600 öğrenci, model ve eşik seçilirken hiç kullanılmadı.

## Eğitim verisi

- Kitabın 7. bölümündeki üreteçle kodla üretilmiş (sentetik) 1800 öğrenci; doğrulama için 600 öğrenci.
- Gerçek bir kurumun öğrenci kaydı kullanılmadı. Bu nedenle aşağıdaki sayılar gerçek bir okulda beklenecek başarıyı göstermez.

## Nicel sonuçlar

Test kümesi, eşik 0.42:

- Kesinlik 0.66, duyarlılık 0.71, F1 0.69.
- Beklenen kalibrasyon hatası: 0.039.

Gruplara göre:

| Grup | Öğrenci | Duyarlılık | Kesinlik | Yanlış alarm |
|---|---|---|---|---|
| çalışmayan | 420 | 0.70 | 0.70 | 0.12 |
| çalışan | 180 | 0.72 | 0.60 | 0.30 |

## Etik değerlendirmeler

- Çalışan öğrenciler, terk etmedikleri hâlde daha sık görüşmeye çağrılıyor (yukarıdaki tabloda yanlış alarm sütunu). Danışman bu öğrencilere görüşmeyi bir uyarı gibi değil, destek önerisi olarak sunmalıdır.
- Panel yalnızca model için gereken sekiz sütunu okur. Ad, e-posta ya da not gibi sütunlar dosyada olsa bile okunmaz. Veriler danışmanın kendi bilgisayarında işlenir; panel internete açılmaz.
- Gerçek öğrenci verisiyle kullanmadan önce kurumun veri sorumlusuna danışılmalı ve 6698 sayılı Kişisel Verilerin Korunması Kanunu'na göre aydınlatma yapılmalıdır.

## Uyarılar ve öneriler

- Model sentetik veriyle eğitildiği için öğretim amaçlıdır. Bir kurumda kullanılacaksa o kurumun geçmiş verisiyle yeniden eğitilmeli, eşik ve gruplara göre sonuçlar yeniden ölçülmelidir.
- Risk puanı bir öğrencinin geleceği hakkında hüküm değildir; görüşmenin sırasını belirlemeye yardım eden bir ipucudur.
