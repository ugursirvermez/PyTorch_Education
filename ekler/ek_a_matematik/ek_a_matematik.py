# Ek A — Matematik özeti: türev, zincir kuralı, matris
# PyTorch ile Derin Öğrenme (Uğur Sırvermez) — kod MIT lisanslıdır.
# Not: Çıktılar PyTorch 2.15.0 (CPU) ile 15 Aralık 2026'da üretildi.
# Not: Kod kitaptaki kod bloklarıyla aynıdır.

# %% A.1 Türev: bir fonksiyonun eğimi
import torch

def f(x):
    return (x - 3) ** 2            # en küçük değeri x = 3'te

x0, h = 5.0, 1e-4
sayisal = (f(x0 + h) - f(x0 - h)) / (2 * h)     # merkezi fark
analitik = 2 * (x0 - 3)                          # f'(x) = 2(x - 3)

x = torch.tensor(x0, requires_grad=True)
f(x).backward()
print(f"Sayısal türev : {sayisal:.4f}")
print(f"Elle türev    : {analitik:.4f}")
print(f"autograd      : {x.grad.item():.4f}")

# %% A.2 Kısmi türev ve gradyan
saat = torch.tensor([1.0, 2.0, 4.0, 5.0])        # haftalık çalışma saati
puan = torch.tensor([52.0, 60.0, 71.0, 80.0])    # sınav puanı

w = torch.tensor(5.0, requires_grad=True)
b = torch.tensor(45.0, requires_grad=True)
kayip = ((w * saat + b - puan) ** 2).mean()      # ortalama kare hata
kayip.backward()

hata = w.detach() * saat + b.detach() - puan
print(f"Kayıp            : {kayip.item():.3f}")
print(f"∂L/∂w elle       : {(2 * hata * saat).mean().item():.3f}")
print(f"∂L/∂w autograd   : {w.grad.item():.3f}")
print(f"∂L/∂b elle       : {(2 * hata).mean().item():.3f}")
print(f"∂L/∂b autograd   : {b.grad.item():.3f}")

# %% A.3 Zincir kuralı
w = torch.tensor(0.8, requires_grad=True)
x, b = torch.tensor(2.0), torch.tensor(-1.0)

z = w * x + b                  # iç fonksiyon
p = torch.sigmoid(z)           # dış fonksiyon
p.backward()

elle = (p * (1 - p) * x).item()  # dp/dw = σ(z)(1 − σ(z)) · x
print(f"z = {z.item():.2f}, p = {p.item():.4f}")
print(f"dp/dw elle     : {elle:.4f}")
print(f"dp/dw autograd : {w.grad.item():.4f}")

# %% A.4 Vektörler ve matrisler
notlar = torch.tensor([[70.0, 80.0, 65.0],      # 2 öğrenci x 3 değerlendirme
                       [55.0, 90.0, 75.0]])
agirlik = torch.tensor([0.3, 0.3, 0.4])          # vize, ödev, final

print("İç çarpım (1. öğrenci):", torch.dot(notlar[0], agirlik).item())
print("Matris-vektör çarpımı  :", (notlar @ agirlik).tolist())
print("Devrik şekli           :", tuple(notlar.T.shape))
print("notlar @ notlar.T      :\n", notlar @ notlar.T)
print("Ağırlık vektörünün L2 normu:", round(torch.linalg.vector_norm(agirlik).item(), 4))

# %% A.5 Üstel, logaritma, sigmoid ve softmax
logit = torch.tensor([2.0, 0.5, -1.0])           # üç sınıfın ham puanları
olasilik = torch.softmax(logit, dim=0)
print("softmax       :", [round(v, 4) for v in olasilik.tolist()], "toplam:", olasilik.sum().item())
print("elle softmax  :", [round(v, 4) for v in (logit.exp() / logit.exp().sum()).tolist()])

buyuk = torch.tensor([1000.0, 999.0])
print("Saf formül    :", (buyuk.exp() / buyuk.exp().sum()).tolist())
print("torch.softmax :", [round(v, 4) for v in torch.softmax(buyuk, dim=0).tolist()])
print("logsumexp     :", round(torch.logsumexp(buyuk, dim=0).item(), 4))

# %% A.6 Ortalama, varyans ve z puanı
sinav = torch.tensor([45.0, 60.0, 62.0, 70.0, 88.0])
ort = sinav.mean()
print(f"Ortalama                  : {ort.item():.2f}")
print(f"Varyans (n − 1'e bölerek) : {sinav.var().item():.2f}")
print(f"Varyans (n'ye bölerek)    : {sinav.var(correction=0).item():.2f}")
z = (sinav - ort) / sinav.std()
print("z puanları:", [round(v, 2) for v in z.tolist()])
