# Alıştırma çözümleri

Bu klasörde her bölümün "Alıştırmalar" kısmı için bir çözüm betiği bulunur
(`bolum01_cozumler.py` … `bolum15_cozumler.py`). "Kendini sına" sorularının kısa
yanıtlarını ise kitabın sonundaki "Kendini sına yanıtları" bölümünde bulabilirsiniz.

Betikleri deponun kök klasöründen çalıştırın:

```bash
python cozumler/bolum05_cozumler.py
```

Betikler çizdikleri şekilleri ve yazdıkları dosyaları `cozumler/ciktilar/` altına
koyar, bu klasör de `.gitignore` ile depo dışında tutulur. Bölüm 9, 10 ve 12
betikleri, ilgili bölüm defterlerinin `veri/` klasörüne indirdiği Quick, Draw!
dosyalarını ve Bölüm 9 defterinin kaydettiği `cizimcnn_quickdraw.pt` modelini
kullanır. Bu dosyalar yoksa betik ilgili alıştırmaları atladığını yazar, o yüzden
önce o bölümlerin defterlerini çalıştırın. Bütün betikleri PyTorch 2.15 ile CPU
üzerinde denedik. En uzun süren Bölüm 15'in betiğidir ve birkaç dakika sürer.

## Kapsam

"Kod" alıştırmanın çözümü betikte, "yazı" çözümün bir tartışma ya da yazılı
yanıt olduğu, "yok" çözümün bu klasörde bulunmadığı anlamına gelir.

| Bölüm | 1 | 2 | 3 | 4 | 5 | 6 | Not |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | yazı | yazı | kod | yazı | yazı | yazı | |
| 2 | yok | yok | yok | kod | kod | yazı | 1–3 Colab, GPU ya da kurulum ister; kurulum `kurulum_dogrula.py` ile denetlenir |
| 3 | kod | kod | kod | kod | kod | kod | |
| 4 | kod | kod | kod | kod | kod | kod | |
| 5 | kod | kod | kod | kod | kod | kod | |
| 6 | kod | kod | kod | kod | kod | kod | 6'da süre için katlarda 200 dönem |
| 7 | kod | kod | kod | kod | kod | yok | 6 gerçek UCI verisini indirmeyi ister |
| 8 | kod | kod | kod | kod | kod | yazı | |
| 9 | kod | kod | kod | kod | kod | kod | |
| 10 | kod | kod | kod | kod | kod | yok | 6 torchvision ve ImageNet ağırlıklarını ister |
| 11 | kod | kod | kod | kod | kod | yok | 6 gerçek OULAD verisini indirmeyi ister |
| 12 | kod | kod | kod | kod | kod | kod | 4 ve 5 süre için küçültülmüş veri ve dönemle |
| 13 | kod | kod | kod | kod | kod | yok | 6 CUDA ister; işlev yazıldı, sınanmadı |
| 14 | kod | kod | kod | kod | kod | yok | 6 gerçek UCI verisini indirmeyi ister |
| 15 | kod | kod | kod | kod | kod | kod | |

Kod MIT lisansıyla dağıtılır (bkz. kök klasördeki `LICENSE`).
