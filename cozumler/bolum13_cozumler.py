# Bölüm 13 — Alıştırma çözümleri
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Paket (pytorch_egitim) olduğu gibi kullanılır, hiçbir dosyası değiştirilmez. Pakette bir
#      değişiklik isteyen alıştırmalarda değişikliği bu dosyada alt sınıf ya da kopya işlevle
#      yapıyoruz; aynı satırları paketin kendisine eklemek yeterlidir.
# Not: Okul terki ve geri bildirim verileri kodla üretilmiştir (sentetik).
# Not: Çalıştırmak için deponun kökünde: python3 cozumler/bolum13_cozumler.py

# %% Hazırlık: paket, veri ve yükleyiciler (13.3'teki gibi)
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
KOK = Path(__file__).resolve().parents[1]           # deponun kökü
sys.path.insert(0, str(KOK))                        # pip install -e . ile kurduysanız gerekmez
from pytorch_egitim import deney, egitim, metrikler, modeller, veri

CIKTI = KOK / "cozumler" / "ciktilar" / "bolum13"
shutil.rmtree(CIKTI, ignore_errors=True)            # yalnızca bu dosyanın kendi çıktı klasörü
CIKTI.mkdir(parents=True)
BASLANGIC = time.perf_counter()

X, y3 = veri.terk_verisi_uret()
e_i, d_i, t_i = veri.tabakali_bol(y3)
olcek = veri.Olcekleyici().fit(X[e_i])
y_terk = (y3 == 0).float().unsqueeze(1)
kume = lambda idx: TensorDataset(olcek(X[idx]), y_terk[idx])


def yukleyiciler(yigin, tohum):
    egitim_yuk = DataLoader(kume(e_i), batch_size=yigin, shuffle=True,
                            generator=torch.Generator().manual_seed(tohum))
    return egitim_yuk, DataLoader(kume(d_i), batch_size=512)


def calistir(yap, kayitci=None, kontrol=None, egit_fn=egitim.egit, **ek):
    egitim.tohum_ayarla(yap.tohum)
    model = modeller.TerkRiskiAgi(genislik=yap.genislik)
    egitim_yuk, dogr_yuk = yukleyiciler(yap.yigin, yap.tohum)
    gecmis = egit_fn(model, egitim_yuk, dogr_yuk, nn.BCEWithLogitsLoss(), yap,
                     kayitci=kayitci, kontrol=kontrol, **ek)
    return model, gecmis


_, DOGR_YUK = yukleyiciler(64, 0)

# %% Alıştırma 1: Yapılandırmaya eşik alanı
print("=" * 70)
print("Alıştırma 1: esik alanı")


@dataclass
class Yapilandirma(egitim.Yapilandirma):
    """Paketteki sınıfın aynısı, bir alan fazlası. Pakette alanı doğrudan sınıfa ekleriz."""
    esik: float = 0.5


def dogrulama_f1(model, yap, yuk=DOGR_YUK):
    logit, gercek = egitim.tahmin_et(model, yuk)
    return metrikler.ikili_olcutler(torch.sigmoid(logit), gercek, esik=yap.esik)["f1"]


yap = Yapilandirma(ad="oo0.001_g16", genislik=16)
model, _ = calistir(yap)
print("Yeni alanla:", yap)
for esik in (0.3, 0.5, 0.7):
    print(f"  esik={esik}: doğrulama F1 {dogrulama_f1(model, replace(yap, esik=esik)):.3f}")
yap.kaydet(CIKTI / "esikli.json")
print("Dosyaya yazılıp okunan aynı mı?", Yapilandirma.oku(CIKTI / "esikli.json") == yap)
eski = json.loads((KOK / "bolumler/13_kod_ve_deney_yonetimi/ciktilar/temel.json").read_text())
print("Eşik alanı olmayan eski temel.json okunabiliyor mu?", Yapilandirma(**eski).esik == 0.5)
ortam = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
sonuc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                       cwd=KOK, env=ortam, capture_output=True, text=True)
print("Paketin sınamaları:", sonuc.stdout.strip().splitlines()[-1])
print("Yorum: Alanın varsayılan değeri olduğu için eski kod ve eski yapılandırma dosyaları")
print("bozulmuyor; egit işlevi esik alanını hiç kullanmadığı için onu da değiştirmek gerekmiyor.")
print("Paketin kendisinde bu değişikliği yaparsak sınamaları aynı komutla yeniden çalıştırırız.")

# %% Alıştırma 2: Doğrulama F1'ini TensorBoard'a yazmak
# egit, donem_sonu'na modeli zaten veriyor. Eksik olan doğrulama yükleyicisi; onu kayıtçıya
# kurulurken veriyoruz. Böylece egit'in imzası hiç değişmiyor.
print("=" * 70)
print("Alıştırma 2: F1'i TensorBoard'a yazmak")


class F1liDeney(deney.Deney):
    def __init__(self, kok, yap, dogr_yuk):
        super().__init__(kok, yap)
        self.dogr_yuk, self.esik = dogr_yuk, getattr(yap, "esik", 0.5)

    def donem_sonu(self, donem, olcumler, model):
        logit, gercek = egitim.tahmin_et(model, self.dogr_yuk)
        f1 = metrikler.ikili_olcutler(torch.sigmoid(logit), gercek, self.esik)["f1"]
        super().donem_sonu(donem, {**olcumler, "f1/dogrulama": f1}, model)


yap2 = Yapilandirma(ad="f1li", genislik=16)
kayitci = F1liDeney(CIKTI / "deneyler", yap2, DOGR_YUK)
model2, _ = calistir(yap2, kayitci=kayitci)
kayitci.kapat()
adim, f1ler = deney.tensorboard_oku(kayitci.klasor, "f1/dogrulama")
print("Kayıt sayısı:", len(adim), "| ilk üç F1:", [round(f, 3) for f in f1ler[:3]],
      "| son:", round(f1ler[-1], 3))
print(f"En iyi kayıp {kayitci.en_iyi_kayip:.4f} (dönem {kayitci.en_iyi_donem}); o dönemdeki F1 "
      f"{f1ler[kayitci.en_iyi_donem - 1]:.3f}; en yüksek F1 {max(f1ler):.3f} (dönem {int(np.argmax(f1ler)) + 1})")
print("Yorum: F1 için kayıtçının modele ve doğrulama verisine erişmesi gerekir. egit modeli zaten")
print("iletiyor; doğrulama yükleyicisini kurucuya vermek imzayı korumanın en kolay yolu. Başka bir")
print("yol, olcumler sözlüğünü egit içinde dolduran isteğe bağlı bir 'olcut_fn' girdisi eklemek.")

# %% Alıştırma 3: Ara kontrol noktaları ve yarıda kesilen eğitim
print("=" * 70)
print("Alıştırma 3: kontrol_araligi")


def egit_aralikli(model, egitim_yuk, dogr_yuk, kayip_fn, yap, kayitci=None, kontrol=None,
                  kontrol_araligi=None):
    """Paketteki egit ile aynı; ek olarak her kontrol_araligi dönemde kontrol noktası yazar."""
    iyilestirici = torch.optim.AdamW(model.parameters(), lr=yap.ogrenme_orani,
                                     weight_decay=yap.agirlik_azaltma)
    baslangic, gecmis = 0, {"egitim": [], "dogrulama": []}
    if kontrol is not None and Path(kontrol).exists():
        baslangic, gecmis = egitim.kontrol_yukle(kontrol, model, iyilestirici, egitim_yuk)
    for donem in range(baslangic + 1, yap.donem + 1):
        e = egitim.bir_donem(model, egitim_yuk, kayip_fn, iyilestirici, amp=yap.amp)
        d = egitim.bir_donem(model, dogr_yuk, kayip_fn, amp=yap.amp)
        gecmis["egitim"].append(e); gecmis["dogrulama"].append(d)
        if kontrol is not None and kontrol_araligi and donem % kontrol_araligi == 0:
            egitim.kontrol_kaydet(kontrol, model, iyilestirici, donem, gecmis, yap, egitim_yuk)
        if kayitci is not None:
            kayitci.donem_sonu(donem, {"kayip/egitim": e, "kayip/dogrulama": d}, model)
    if kontrol is not None:
        egitim.kontrol_kaydet(kontrol, model, iyilestirici, yap.donem, gecmis, yap, egitim_yuk)
    return gecmis


class Kesici:
    """Belirli bir dönemin sonunda klavyeden Ctrl+C'ye basılmış gibi eğitimi keser."""
    def __init__(self, donem):
        self.donem = donem

    def donem_sonu(self, donem, olcumler, model):
        if donem == self.donem:
            raise KeyboardInterrupt


def test_ara_kontrol_noktasindan_surdurmek_ayni_sonucu_verir(tmp_path):
    from dataclasses import replace
    import pytest
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from pytorch_egitim import egitim, modeller, veri

    class Kesici:
        def __init__(self, donem):
            self.donem = donem

        def donem_sonu(self, donem, olcumler, model):
            if donem == self.donem:
                raise KeyboardInterrupt

    def calistir(yap, **ek):
        X, y3 = veri.terk_verisi_uret(n=300)
        olcek = veri.Olcekleyici().fit(X)
        kume = TensorDataset(olcek(X), (y3 == 0).float().unsqueeze(1))
        e = DataLoader(kume, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0))
        egitim.tohum_ayarla(yap.tohum)
        model = modeller.TerkRiskiAgi(genislik=yap.genislik)
        return model, egit_aralikli(model, e, DataLoader(kume, batch_size=300),
                                    nn.BCEWithLogitsLoss(), yap, **ek)

    yap = egitim.Yapilandirma(donem=8)
    tam, _ = calistir(yap)
    with pytest.raises(KeyboardInterrupt):
        calistir(yap, kontrol=tmp_path / "k.pt", kontrol_araligi=3, kayitci=Kesici(7))
    assert torch.load(tmp_path / "k.pt", weights_only=True)["donem"] == 6
    devam, gecmis = calistir(yap, kontrol=tmp_path / "k.pt", kontrol_araligi=3)
    assert len(gecmis["dogrulama"]) == 8
    for a, b in zip(tam.state_dict().values(), devam.state_dict().values()):
        assert torch.equal(a, b)


yap40 = Yapilandirma(ad="kesinti", donem=40)
tam, g_tam = calistir(yap40)
kontrol = CIKTI / "kontrol.pt"
try:
    calistir(yap40, kontrol=kontrol, egit_fn=egit_aralikli, kontrol_araligi=5, kayitci=Kesici(17))
except KeyboardInterrupt:
    print("Eğitim 17. dönemin sonunda kesildi.")
print("Dosyadaki son tamamlanan dönem:", torch.load(kontrol, weights_only=True)["donem"])
devam, g_devam = calistir(yap40, kontrol=kontrol, egit_fn=egit_aralikli, kontrol_araligi=5)
ayni = all(torch.equal(a, b) for a, b in zip(tam.state_dict().values(), devam.state_dict().values()))
print("Sürdürülen geçmiş:", len(g_devam["dogrulama"]), "dönem | kesintisizle aynı ağırlıklar mı?", ayni)
# Sınama dosyası: depo klasörlerine dokunmamak için tests/ yerine çıktı klasörüne yazıyoruz.
# Kitaptaki gibi tests/test_kontrol_araligi.py adıyla kaydedilirse aynı biçimde çalışır.
sinama = CIKTI / "test_kontrol_araligi.py"
sinama.write_text("# Alıştırma 13.3'ün sınaması (bolum13_cozumler.py yazdı)\nimport torch\n"
                  "from pathlib import Path\nfrom pytorch_egitim import egitim\n\n\n"
                  + inspect.getsource(egit_aralikli) + "\n\n"
                  + inspect.getsource(test_ara_kontrol_noktasindan_surdurmek_ayni_sonucu_verir))
sonuc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "--rootdir", str(KOK), str(sinama)], cwd=KOK, env=ortam,
                       capture_output=True, text=True)
print("Yeni sınama:", sonuc.stdout.strip().splitlines()[-1])
print("Yorum: 15. dönemde yazılan dosya, 16. ve 17. dönemlerin işini kaybettiriyor ama sonucu")
print("değiştirmiyor: Rastgele sayı üreteçlerinin durumu da dosyada olduğu için 16. dönem ikinci")
print("kez aynı karıştırma sırasıyla çalışıyor ve eşitlik yine tam.")

# %% Alıştırma 4: Izgarayı beş tohumla tekrarlamak
print("=" * 70)
print("Alıştırma 4: Beş tohumlu ızgara (6 ayar × 5 tohum = 30 eğitim)")
satirlar = []
for oo in (3e-4, 1e-3, 3e-3):
    for g in (16, 64):
        kayiplar = []
        for tohum in range(5):
            _, gecmis = calistir(Yapilandirma(ad=f"oo{oo:g}_g{g}", ogrenme_orani=oo, genislik=g,
                                              tohum=tohum))
            kayiplar.append(min(gecmis["dogrulama"]))     # Deney'in sakladığı en iyi kayıp
        satirlar.append((f"oo{oo:g}_g{g}", kayiplar))
satirlar.sort(key=lambda s: np.mean(s[1]))
print(f"{'ayar':>13} {'tohum 0':>8} {'ortalama':>9} {'std':>7} {'en az':>7} {'en çok':>7}")
for ad, k in satirlar:
    print(f"{ad:>13} {k[0]:8.4f} {np.mean(k):9.4f} {np.std(k, ddof=1):7.4f} {min(k):7.4f} {max(k):7.4f}")
ortalamalar = [np.mean(k) for _, k in satirlar]
print(f"Ayar ortalamaları arasındaki en büyük fark: {max(ortalamalar) - min(ortalamalar):.4f}; "
      f"tohumlar arası std ortalaması: {np.mean([np.std(k, ddof=1) for _, k in satirlar]):.4f}")
print("Yorum: Tohum 0 sütunu kitaptaki tabloyu yeniden üretiyor. İlk beş ayarın ortalamaları")
print("0.0015 içinde; bu, bir ayarın tohumlar arasındaki standart sapmasından (yaklaşık 0.003)")
print("küçük. Kitapta birinci çıkan oo0.001_g16 ortalamada beşinci. Yalnızca oo0.0003_g16 açıkça")
print("geride. Tek tohumla yapılan sıralama bu yüzden güvenilir değil. Kitabın özetindeki 'farklar")
print("tohumun etkisinden büyük değildi' cümlesi ancak bu deneyle desteklenebiliyor.")

# %% Alıştırma 5: DuyguLSTM'i paketteki egit ile eğitmek
# Bölüm 11'in üreteci ve modeli buraya kopyalandı (pakete eklendiğinde veri.py ve modeller.py'ye
# girecek kod bu kadarıdır).
print("=" * 70)
print("Alıştırma 5: DuyguLSTM ve paketteki egit")
import re
from collections import Counter
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

KONULAR = ["ders", "anlatım", "ödevler", "sınav", "içerik", "laboratuvar", "örnekler",
           "proje", "sunumlar", "kaynaklar", "ısınma etkinlikleri", "hocanın açıklamaları"]
OLUMLU = [("anlaşılır", "anlaşılırdı"), ("faydalı", "faydalıydı"), ("eğlenceli", "eğlenceliydi"),
          ("düzenli", "düzenliydi"), ("öğretici", "öğreticiydi"), ("açık", "açıktı"),
          ("ilgi çekici", "ilgi çekiciydi"), ("güzel", "güzeldi")]
OLUMSUZ = [("sıkıcı", "sıkıcıydı"), ("karışık", "karışıktı"), ("zor", "zordu"),
           ("yorucu", "yorucuydu"), ("dağınık", "dağınıktı"), ("gereksiz", "gereksizdi"),
           ("yetersiz", "yetersizdi"), ("ağır", "ağırdı")]
ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def _sec(liste, g):
    return liste[torch.randint(len(liste), (1,), generator=g).item()]


def _yan_cumle(kutup, g, olumsuzlama_olasiligi):
    konu = _sec(KONULAR, g)
    if torch.rand(1, generator=g).item() < olumsuzlama_olasiligi:
        sifat = _sec(OLUMSUZ if kutup == 1 else OLUMLU, g)[0]
        zarf = _sec(["hiç ", ""] if kutup == 1 else ["pek ", ""], g)
        return f"{konu} {zarf}{sifat} değildi"
    sifat = _sec(OLUMLU if kutup == 1 else OLUMSUZ, g)[1]
    return f"{konu} {_sec(['çok ', 'oldukça ', 'biraz ', '', ''], g)}{sifat}"


def geri_bildirim_uret(n=1500, tohum=5, gurultu=0.03, ascii_orani=0.1):
    g = torch.Generator().manual_seed(tohum)
    sonuc = []
    for _ in range(n):
        u = torch.rand(1, generator=g).item()
        kutup = int(torch.rand(1, generator=g).item() < 0.5)
        if u < 0.40:
            c, tur = _yan_cumle(kutup, g, 0.0), "basit"
        elif u < 0.65:
            c, tur = _yan_cumle(kutup, g, 1.0), "olumsuzlama"
        elif u < 0.75:
            c, tur = f"{_yan_cumle(kutup, g, 0.2)} ve {_yan_cumle(kutup, g, 0.2)}", "ve"
        else:
            c, tur = f"{_yan_cumle(1 - kutup, g, 0.2)} ama {_yan_cumle(kutup, g, 0.2)}", "ama"
        c = _sec(["", "", "bence ", "bu dönem ", "genel olarak "], g) + c
        c = {"i": "İ", "ı": "I"}.get(c[0], c[0].upper()) + c[1:] + "."
        if torch.rand(1, generator=g).item() < ascii_orani:
            c = c.translate(ASCII)
        if torch.rand(1, generator=g).item() < gurultu:
            kutup = 1 - kutup
        sonuc.append((c, kutup, tur))
    return sonuc


def parcala(metin):
    return re.findall(r"\w+", metin.replace("I", "ı").replace("İ", "i").lower())


class DuyguLSTM(nn.Module):
    def __init__(self, sozluk_boyu, gomme_boyu=32, gizli_boyu=64):
        super().__init__()
        self.gomme = nn.Embedding(sozluk_boyu, gomme_boyu, padding_idx=0)
        self.lstm = nn.LSTM(gomme_boyu, gizli_boyu, batch_first=True)
        self.cikis = nn.Linear(gizli_boyu, 1)

    def forward(self, x, uzunluk):
        paket = pack_padded_sequence(self.gomme(x), uzunluk, batch_first=True, enforce_sorted=False)
        _, (h_son, _) = self.lstm(paket)
        return self.cikis(h_son[-1]).squeeze(1)


class TekGirdili(nn.Module):
    """egit modeli model(X) diye çağırıyor. Uzunluğu X'in son sütununa koyup burada ayırıyoruz."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, X):
        return self.model(X[:, :-1], X[:, -1].cpu())


gb = geri_bildirim_uret()
sira = torch.randperm(len(gb), generator=torch.Generator().manual_seed(0)).tolist()
ge_i, gd_i = sira[:1000], sira[1000:1250]
sayac = Counter(p for i in ge_i for p in parcala(gb[i][0]))
sozluk = ["<dolgu>", "<bilinmeyen>"] + sorted(s for s, n in sayac.items() if n >= 2)
sira_no = {s: i for i, s in enumerate(sozluk)}


def gb_kume(indeksler):
    diziler = [torch.tensor([sira_no.get(p, 1) for p in parcala(gb[i][0])]) for i in indeksler]
    uzunluk = torch.tensor([len(d) for d in diziler])
    X = torch.cat([pad_sequence(diziler, batch_first=True), uzunluk[:, None]], dim=1)
    return TensorDataset(X, torch.tensor([float(gb[i][1]) for i in indeksler]))


yap5 = Yapilandirma(ad="duygu_lstm", donem=30, yigin=32, ogrenme_orani=3e-3)
egitim.tohum_ayarla(2)
lstm = TekGirdili(DuyguLSTM(len(sozluk)))
egitim.tohum_ayarla(yap5.tohum)
e_yuk = DataLoader(gb_kume(ge_i), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(1))
d_yuk = DataLoader(gb_kume(gd_i), batch_size=250)
g5 = egitim.egit(lstm, e_yuk, d_yuk, nn.BCEWithLogitsLoss(), yap5)
logit, gercek = egitim.tahmin_et(lstm, d_yuk)
print(f"Sözlük {len(sozluk)} | son doğrulama kaybı {g5['dogrulama'][-1]:.4f} | "
      f"doğrulama doğruluğu {((logit > 0).float() == gercek).float().mean():.3f}")
print("Yorum: egit'i değiştirmek gerekmedi, ama iki varsayımına uymak gerekti. Birincisi, egit")
print("modeli tek girdiyle (model(X)) çağırıyor; DuyguLSTM ise uzunluğu ayrı istiyor. Uzunluğu X'e")
print("sütun olarak ekleyip küçük bir sarmalayıcıyla ayırdık. İkincisi, bir_donem ortalamayı len(X)")
print("ile tartıyor; X tek tensör kaldığı için bu doğru çalışıyor. İyileştirici AdamW (ağırlık")
print("azaltma 0, yani Adam ile aynı); öğrenme oranını ve dönemi Bölüm 11'deki gibi verdik.")
print("Doğruluk, Bölüm 11'in çözümlerinde taze yükleyiciyle eğitilen LSTM'inkiyle aynı (0.932);")
print("kitaptaki 0.928, torba modeliyle paylaşılan yükleyiciden geliyordu. Doğrulama kaybının")
print("yüksek olması (0.57), 30 dönemde modelin aşırı emin hâle geldiğini gösteriyor.")

# %% Alıştırma 6: float16 ve GradScaler (GPU gerekir)
print("=" * 70)
print("Alıştırma 6: float16 ve GradScaler")


def bir_donem_f16(model, yukleyici, kayip_fn, iyilestirici=None, olcekleyici=None):
    """bir_donem'in float16 hâli; olcekleyici=None verilirse GradScaler kapalı çalışır."""
    egitiyor = iyilestirici is not None
    model.train(egitiyor)
    toplam, adet = 0.0, 0
    with torch.set_grad_enabled(egitiyor):
        for X, Y in yukleyici:
            X, Y = X.cuda(), Y.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                kayip = kayip_fn(model(X), Y)
            if egitiyor:
                iyilestirici.zero_grad()
                if olcekleyici is None:
                    kayip.backward(); iyilestirici.step()
                else:
                    olcekleyici.scale(kayip).backward()
                    olcekleyici.step(iyilestirici)
                    olcekleyici.update()
            toplam += kayip.item() * len(X); adet += len(X)
    return toplam / adet


if torch.cuda.is_available():
    print("CUDA bulundu; karşılaştırma için bir_donem_f16'yı CizimCNN ile kullanın "
          "(olcekleyici=torch.amp.GradScaler('cuda') ve olcekleyici=None).")
else:
    print("Atlandı: Bu makinede CUDA yok. bir_donem_f16 işlevi yazıldı ama GPU'da sınanmadı.")
print(f"Toplam süre: {time.perf_counter() - BASLANGIC:.0f} sn")
