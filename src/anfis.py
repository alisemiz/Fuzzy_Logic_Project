# ======================================================================
# ANFIS — Adaptif Ağ Tabanlı Bulanık Çıkarım Sistemi (Sugeno, 1. derece)
# ======================================================================
# Bu modül, PyTorch ile tek sayısal çıktı üreten bir ANFIS modeli kurar.
# Bulanık mantık, her girdinin Gauss üyelik derecesi ve kuralların
# normalize edilmiş ateşleme gücü üzerinden uygulanır. Her kuralın
# sonucu ise girdilerin doğrusal (sabit terimli) bir fonksiyonudur.
#
# MATEMATİKSEL AKIŞ (r: kural, j: özellik, i: örnek):
#   1. Bulanıklaştırma : mu_rj(x_j) = exp(-(x_j-c_rj)^2/(2*sigma_rj^2))
#   2. Kural gücü      : w_r = prod_j mu_rj(x_j)
#   3. Normalizasyon   : wbar_r = w_r / sum_s(w_s)
#   4. Sugeno sonucu   : f_r(x) = sum_j(P_rj*x_j) + P_r,d
#   5. Model çıktısı   : y_hat = sum_r(wbar_r*f_r(x))
#
# Kural örneği: EĞER x1 A1 kümesine VE x2 A2 kümesine ait ise,
# SONUÇ f_r = p1*x1 + p2*x2 + b. Üyelik dereceleri 0 ile 1 arasındadır;
# olasılık değil, ilgili bulanık kümeye ait olma derecesini gösterir.
# VE işlemi burada çarpım t-normu ile modellenir. Kod, ayrı ayrı
# üyelikleri ve ham kural güçlerini oluşturmadan log uzayında hesaplar.
#
# BOYUT GÖSTERİMLERİ:
#   N : veri örneği sayısı       d : giriş özelliği sayısı
#   R : bulanık kural sayısı    K : işlenen kromozom sayısı (bir parça)
#   X : (N, d)                  c, sigma, logsig : (R, d)
#   P : (R, d+1)                y / y_hat : (N,)
#
# GA bağlantısı: Tüm model parametreleri tek bir kromozoma dönüştürülür.
# GA adaylarının hatası rmse_batch ile değerlendirilir. Bu dosya,
# GA'nın seçilim, çaprazlama, mutasyon ve nesil döngüsünü içermez;
# modeli, kromozom kodlamasını ve hata değerlendirmesini sağlar.
# ======================================================================
"""Numerically stable first-order Sugeno ANFIS implemented in PyTorch."""

# Tip anotasyonlarının ertelenmiş biçimde değerlendirilmesini sağlar.
# Bu özellik ileriye dönük tip referanslarının kullanımını kolaylaştırır.
from __future__ import annotations

# torch: tensör işlemleri, otomatik türev ve CPU/GPU hesaplamaları.
# nn: PyTorch model sınıfları ve öğrenilebilir parametre altyapısı.
import torch
from torch import nn


# ----------------------------------------------------------------------
# 1. MODELDEKİ TOPLAM PARAMETRE SAYISI
# ----------------------------------------------------------------------
# Her kural ve her özellik için bir merkez (c) ve bir genişlik (sigma)
# bulunur. Her kural ayrıca d doğrusal katsayı ve bir sabit terim içerir.
# Bu fonksiyon hem model boyutunu hem de GA kromozom uzunluğunu belirler.
def parameter_count(n_features: int, n_rules: int) -> int:
    # Özellik veya kural sayısı sıfır/negatif olamaz; erken hata üret.
    if n_features < 1 or n_rules < 1:
        raise ValueError("n_features and n_rules must be positive")
    # Öncül parametreleri: R*d merkez + R*d log-sigma.
    # Sonuç parametreleri: R*(d+1). Toplam R*(3*d+1).
    # Örnek: d=2, R=3 ise 6+6+9 = 21 öğrenilebilir parametre.
    return n_rules * n_features * 2 + n_rules * (n_features + 1)


# ----------------------------------------------------------------------
# 2. ANFIS MODEL SINIFI
# ----------------------------------------------------------------------
# nn.Module sayesinde parametreler PyTorch tarafından otomatik izlenir;
# model.parameters(), state_dict() ve cihaz taşıma gibi işlevler kullanılabilir.
# Her satır bir kuralı temsil eder. Kuralların tüm üyelik kombinasyonları
# burada otomatik üretilmez; kural sayısı verilen c matrisinden gelir.
class ANFIS(nn.Module):
    # c: Gauss üyelik fonksiyonlarının başlangıç merkezleri (R,d).
    # sigma: Gauss üyelik fonksiyonlarının pozitif başlangıç genişlikleri.
    # Bu değerlerin hangi yöntemle belirlendiği (ör. kümeleme) bu dosyada yoktur.
    def __init__(self, c, sigma):
        # Üst sınıfı başlat; nn.Parameter kayıtlarının doğru çalışması için gerekli.
        super().__init__()
        # Girdi liste, NumPy dizisi veya tensör olabilir; float32 tensöre dönüştür.
        # Bu iki tensör başlangıçtaki öncül (premise/antecedent) parametreleridir.
        centers = torch.as_tensor(c, dtype=torch.float32)
        scales = torch.as_tensor(sigma, dtype=torch.float32)
        # Merkez matrisi iki boyutlu olmalı ve genişlik matrisiyle aynı şekle
        # sahip olmalıdır. Her (kural, özellik) çifti için bir merkez ve sigma gerekir.
        if centers.ndim != 2 or scales.shape != centers.shape:
            raise ValueError("c and sigma must have matching (n_rules, n_features) shapes")
        # NaN/sonsuz değerleri ve sıfır ya da negatif sigma değerlerini reddet.
        # Sigma Gauss formülünün paydasında olduğundan pozitif olması gerekir.
        if not torch.isfinite(centers).all() or not torch.isfinite(scales).all() or torch.any(scales <= 0):
            raise ValueError("centers must be finite and sigma must be finite and positive")
        # Matrisin satır sayısı kural, sütun sayısı özellik sayısıdır.
        n_rules, n_features = centers.shape
        # Merkez c: üyelik derecesinin en yüksek olduğu giriş değeri.
        # clone() başlangıç tensöründen ayrı bir kopya oluşturur.
        # nn.Parameter bu değeri modelin öğrenilebilir parametresi olarak kaydeder.
        self.c = nn.Parameter(centers.clone())
        # Sigma doğrudan değil log(sigma) olarak saklanır. Böylece bir optimizasyon
        # algoritması logsig değerini serbestçe değiştirebilir; exp(logsig) ile
        # matematiksel olarak pozitif genişlik elde edilir. Çok küçük değerler
        # hesaplama sırasında alt sınırla korunur.
        self.logsig = nn.Parameter(torch.log(scales.clone()))
        # P: Sugeno sonuç (consequent) parametreleri; başlangıçta hepsi sıfır.
        # P[r] = [p_r1, ..., p_rd, b_r]. Son sütun sabit terimdir.
        # Başlangıçta kural sonuçları, dolayısıyla normal koşullarda tahminler sıfırdır.
        # Parametrelerin eğitimi/optimizasyonu bu kurucuda yapılmaz.
        self.P = nn.Parameter(torch.zeros(n_rules, n_features + 1, dtype=torch.float32))

    # @property ile metot çağrısı yapmadan model.n_rules şeklinde okunabilir.
    @property
    def n_rules(self) -> int:
        # c matrisinin ilk ekseni: R, toplam bulanık kural sayısı.
        return int(self.c.shape[0])

    # Giriş özelliklerinin sayısını model parametrelerinden çıkaran özellik.
    @property
    def n_features(self) -> int:
        # c matrisinin ikinci ekseni: d, her örnekteki girdi sayısı.
        return int(self.c.shape[1])

    # Toplam öğrenilebilir parametre sayısı; kromozom uzunluğuyla aynıdır.
    @property
    def n_params(self) -> int:
        return parameter_count(self.n_features, self.n_rules)

    # ----------------------------------------------------------------------
    # 3. BULANIK MANTIK: ÜYELİK, KURAL GÜCÜ VE NORMALİZASYON (KATMAN 1–3)
    # ----------------------------------------------------------------------
    # Girdi X: (N,d). Çıktı: (N,R), her örneğin normalize kural ağırlıkları.
    # Bu fonksiyon ANFIS'in doğrusal olmayan bulanık çıkarım bölümüdür.
    def wbar(self, X: torch.Tensor) -> torch.Tensor:
        # Girdiyi modelin merkezleriyle aynı veri türüne ve cihaza getir.
        # Böylece örneğin GPU'daki model ile CPU'daki X doğrudan karıştırılmaz.
        X = torch.as_tensor(X, dtype=self.c.dtype, device=self.c.device)
        # Gerçek genişliği sigma=exp(logsig) ile geri elde et.
        # clamp_min(1e-6), sigma'nın çok küçük olmasını ve sıfıra bölme riskini azaltır.
        # Küçük sigma dar, büyük sigma geniş bir Gauss üyelik eğrisi oluşturur.
        sigma = torch.exp(self.logsig).clamp_min(1e-6)
        # KATMAN 1 — Gauss üyeliği (log biçiminde):
        # log(mu_rj) = -(x_j-c_rj)^2 / (2*sigma_rj^2).
        # X[:,None,:] -> (N,1,d), c[None,:,:] -> (1,R,d).
        # Broadcasting ile tüm örnek-kural-özellik kombinasyonları (N,R,d)
        # biçiminde hesaplanır; ayrı Python döngüleri kullanılmaz.
        # KATMAN 2 — VE bağlacı / ateşleme gücü:
        # w_r = çarpım_j(mu_rj); log(w_r) = toplam_j(log(mu_rj)).
        # sum(-1), özellik eksenini toplar ve (N,R) log-kural gücü oluşturur.
        # Doğrudan küçük üyelikleri çarpmak yerine log uzayı kullanılarak
        # sayısal alt taşma (underflow) riski azaltılır.
        logw = -(((X[:, None, :] - self.c[None, :, :]) ** 2) / (2.0 * sigma[None, :, :] ** 2)).sum(-1)
        # KATMAN 3 — Normalize ateşleme güçleri:
        # softmax(logw)_r = exp(logw_r) / sum_s(exp(logw_s)).
        # Bu ifade w_r / sum_s(w_s) ile matematiksel olarak eşdeğerdir.
        # dim=1 kural eksenidir; her örnek için ağırlıklar yaklaşık 1'e toplamlanır.
        # Softmax, sonlu logw değerleri için kararlı bir normalizasyon sağlar.
        # Örn. ham güçler [0.2, 0.3, 0.5] ise normalize güçler de [0.2,0.3,0.5].
        return torch.softmax(logw, dim=1)

    # ----------------------------------------------------------------------
    # 4. SUGENO SONUÇ KATMANI İÇİN TASARIM MATRİSİ (KATMAN 4)
    # ----------------------------------------------------------------------
    # Bu matris, her kuralın normalize ağırlığıyla doğrusal sonuç girdilerini
    # çarpar. Öncül parametreleri sabitken model P'ye göre doğrusaldır;
    # bu özellik en küçük kareler gibi yöntemlerin kullanılmasına olanak verir.
    # Ancak bu metot kendi başına herhangi bir katsayı çözümü yapmaz.
    def design(self, X: torch.Tensor) -> torch.Tensor:
        # X'i modelin veri tipi ve cihazına uyumlu hale getir.
        X = torch.as_tensor(X, dtype=self.c.dtype, device=self.c.device)
        # Önceki üç bulanık katmandan (N,R) normalize kural ağırlıklarını al.
        weights = self.wbar(X)
        # Her örneğin sonuna 1 ekle: [x1,...,xd,1]. Yeni boyut (N,d+1).
        # Bu 1, P'nin son elemanı b_r ile çarpılarak sabit terimi üretir.
        # torch.cat(..., dim=1) özellik ekseni boyunca birleştirir.
        augmented = torch.cat([X, torch.ones((len(X), 1), dtype=X.dtype, device=X.device)], dim=1)
        # weights[:,:,None] -> (N,R,1); augmented[:,None,:] -> (N,1,d+1).
        # Çarpım -> (N,R,d+1): her kuralın ağırlıklı giriş vektörü.
        # reshape -> (N,R*(d+1)): her örnek için tüm kural bloklarını birleştir.
        # Örnek (d=2,R=2): [w1*x1,w1*x2,w1,w2*x1,w2*x2,w2].
        return (weights[:, :, None] * augmented[:, None, :]).reshape(len(X), -1)

    # ----------------------------------------------------------------------
    # 5. MODELİN SON ÇIKTISI (KATMAN 4–5)
    # ----------------------------------------------------------------------
    # PyTorch model(X) çağrısı bu forward metodunu çalıştırır.
    # Her örnek için tek bir regresyon tahmini döndürür.
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # P.reshape(-1) -> (R*(d+1),) vektörü, @ matris-vektör çarpımıdır.
        # KATMAN 4: f_r(x) = p_r1*x1 + ... + p_rd*xd + b_r.
        # KATMAN 5: y_hat = sum_r(wbar_r * f_r(x)). Çıktı şekli (N,).
        # İki işlem burada tek matris çarpımı içinde birleştirilmiştir.
        # Örn. wbar=[0.25,0.75], kural sonuçları [10,20] -> tahmin 17.5.
        # Sugeno sisteminde ayrıca bir Mamdani ağırlık merkezi hesabı gerekmez.
        return self.design(X) @ self.P.reshape(-1)

    # ----------------------------------------------------------------------
    # 6. ÇİFT HASSASİYETLİ İLERİ BESLEME (FLOAT64)
    # ----------------------------------------------------------------------
    # Aynı ANFIS denklemlerini 64 bit kayan nokta ile uygular. Bu, yuvarlama
    # hatalarını azaltabilir; float32 olarak saklanan parametrelerin başlangıç
    # hassasiyetini geri kazandırmaz. Model parametrelerini yerinde değiştirmez.
    def forward_double(self, X: torch.Tensor) -> torch.Tensor:
        """Evaluate the same model in float64 without changing stored parameters."""
        # Girdiyi model cihazında float64 olarak hazırla.
        X = torch.as_tensor(X, dtype=torch.float64, device=self.c.device)
        # Merkezlerin geçici float64 görünümünü/kopyasını kullan.
        centers = self.c.to(dtype=torch.float64)
        # Log-sigma'yı önce float64'e çevir, sonra exp ile genişliği hesapla.
        sigma = self.logsig.to(dtype=torch.float64).exp().clamp_min(1e-6)
        # Gauss log-üyeliklerini hesapla ve özellik ekseninde topla: (N,R).
        logw = -(((X[:, None, :] - centers[None, :, :]) ** 2)
                 / (2.0 * sigma[None, :, :] ** 2)).sum(-1)
        # Kural güçlerini normalize et (kural ekseni=1).
        weights = torch.softmax(logw, dim=1)
        # Sabit terim için X'in sonuna float64 türünde birler sütunu ekle.
        augmented = torch.cat([
            X,
            torch.ones((len(X), 1), dtype=torch.float64, device=X.device),
        ], dim=1)
        # Ağırlıklı tasarım matrisini (N,R*(d+1)) biçiminde oluştur.
        design = (weights[:, :, None] * augmented[:, None, :]).reshape(len(X), -1)
        # Sonuç katsayılarını da float64'e çevirerek son tahminleri hesapla.
        # Burada no_grad kullanılmadığı için uygun girdilerde türev takibi mümkündür.
        return design @ self.P.to(dtype=torch.float64).reshape(-1)


# ----------------------------------------------------------------------
# 7. GA KROMOZOMUNU OLUŞTURMA (MODEL -> VEKTÖR)
# ----------------------------------------------------------------------
# Bir genetik algoritma adayı, modelin bütün parametrelerini aynı sırada
# saklayan tek boyutlu bir vektördür. GA bu vektördeki değerleri arar.
# Kromozom sırası: [c düzleştirilmiş | logsig düzleştirilmiş | P düzleştirilmiş].
# Sigma yerine logsig saklandığına özellikle dikkat edilmelidir.
def flatten(model: ANFIS) -> torch.Tensor:
    """Return the GA chromosome [c.ravel, logsig.ravel, P.ravel]."""
    # detach(): parametreyi otomatik türev grafiğinden ayırır.
    # reshape(-1): her matrisi satır sırasına göre tek boyuta indirger.
    # torch.cat: üç parametre vektörünü birleştirir; toplam R*(3*d+1) gen.
    # Dönen vektör model parametrelerini yerinde değiştirmez.
    return torch.cat([model.c.detach().reshape(-1), model.logsig.detach().reshape(-1), model.P.detach().reshape(-1)])


# ----------------------------------------------------------------------
# 8. GA KROMOZOMUNU ÇÖZME (VEKTÖR -> MODEL PARAMETRELERİ)
# ----------------------------------------------------------------------
# flatten işleminin tersidir; kromozomdan öncül ve sonuç matrisleri çıkarılır.
# Kromozomun blok sırası korunmalıdır; aksi halde genler yanlış yorumlanır.
def unflatten(theta, n_rules: int, n_features: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode a chromosome into center, log-sigma, and consequent tensors."""
    # Adayı float32 tensöre ve tek boyutlu bir vektöre dönüştür.
    vector = torch.as_tensor(theta, dtype=torch.float32).reshape(-1)
    # Modelin beklediği toplam gen sayısını hesapla.
    expected = parameter_count(n_features, n_rules)
    # Eksik/fazla gen varsa anlamlı bir hata ver; yanlış şekillendirmeyi önle.
    if vector.numel() != expected:
        raise ValueError(f"Expected {expected} parameters, got {vector.numel()}")
    # Her öncül bloğunun uzunluğu R*d (merkezler ve log-genişlikler).
    center_size = n_rules * n_features
    # Sonuç parametrelerinin blok uzunluğu R*(d+1).
    consequent_size = n_rules * (n_features + 1)
    # İlk R*d gen: merkezler; (R,d) matrisine dönüştür.
    c = vector[:center_size].reshape(n_rules, n_features)
    # Sonraki R*d gen: log-sigma; (R,d) matrisine dönüştür.
    logsig = vector[center_size : 2 * center_size].reshape(n_rules, n_features)
    # Son R*(d+1) gen: sonuç katsayıları ve sabitler; (R,d+1).
    P = vector[2 * center_size : 2 * center_size + consequent_size].reshape(n_rules, n_features + 1)
    # Üç matrisi ayrı ayrı döndür; bu aşamada model değiştirilmez.
    return c, logsig, P


# ----------------------------------------------------------------------
# 9. KROMOZOMU MEVCUT ANFIS MODELİNE YÜKLEME
# ----------------------------------------------------------------------
# Örneğin GA'nın seçtiği en iyi adayın genleri modele aktarılabilir.
# Bu metot yeni bir model oluşturmaz; mevcut parametrelerin değerini değiştirir.
def load_flattened(model: ANFIS, theta) -> None:
    # Kromozomu modelin R ve d değerlerini kullanarak çöz.
    c, logsig, P = unflatten(theta, model.n_rules, model.n_features)
    # GA ile doğrudan parametre ataması yapılırken gradyan gerekmez.
    # no_grad, bu kopyalama işlemlerinin otomatik türev grafiğine eklenmesini önler.
    # copy_ mevcut nn.Parameter nesnelerini değiştirmeden içeriklerini günceller.
    with torch.no_grad():
        # Merkezleri modelin cihazına taşı ve mevcut merkezleri güncelle.
        model.c.copy_(c.to(model.c.device))
        # Log-genişlikleri güncelle (doğrudan sigma yüklenmediğine dikkat et).
        model.logsig.copy_(logsig.to(model.logsig.device))
        # Sugeno sonuç katsayılarını ve sabit terimleri güncelle.
        model.P.copy_(P.to(model.P.device))


# ----------------------------------------------------------------------
# 10. GA ADAYLARININ TOPLU HATA (RMSE) DEĞERLENDİRMESİ
# ----------------------------------------------------------------------
# Her aday için ayrı ANFIS nesnesi oluşturmadan tüm parametreleri tensör
# olarak çözer, bulanık çıkarımı gerçekleştirir ve RMSE değerini hesaplar.
# GA'nın amaç fonksiyonu olarak kullanılabilir: daha küçük RMSE daha iyi uyum.
# @torch.no_grad(): gradyan takibini kapatır; GA türev gerektirmez.
# Bellek kullanımını sınırlamak için adaylar chunk_size büyüklüğünde işlenir.
@torch.no_grad()
def rmse_batch(
    thetas: torch.Tensor,
    X: torch.Tensor,
    y: torch.Tensor,
    n_rules: int,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Evaluate chromosome RMSEs in float64 chunks on the input device.

    Double precision reduces shape-dependent rounding when ANFIS chromosomes
    are evaluated in different population batch positions or chunk sizes.
    """
    # thetas: (popülasyon boyutu, gen sayısı) veya tek bir kromozom.
    thetas = torch.as_tensor(thetas)
    # Hesaplamaların yapılacağı cihaz aday tensörünün cihazıdır (CPU/GPU).
    device = thetas.device
    # Yuvarlama farklarını azaltmak için adayları float64'e dönüştür.
    thetas = thetas.to(dtype=torch.float64)
    # Girdi verisini aynı cihaz ve çift hassasiyete getir (N,d).
    X = torch.as_tensor(X, dtype=torch.float64, device=device)
    # Hedefleri (N,) biçiminde tek boyuta indir (örn. (N,1) -> (N,)).
    y = torch.as_tensor(y, dtype=torch.float64, device=device).reshape(-1)
    # Tek bir aday geldiyse başına popülasyon ekseni ekle: (L,) -> (1,L).
    if thetas.ndim == 1:
        thetas = thetas[None, :]
    # X iki boyutlu olmalı, örnek sayısı hedef sayısıyla eşleşmeli ve
    # chunk_size en az 1 olmalıdır.
    if X.ndim != 2 or X.shape[0] != y.numel() or chunk_size < 1:
        raise ValueError("Invalid X/y dimensions or chunk_size")
    # Veri setinden özellik sayısını al; her kromozomun beklenen boyutunu bul.
    n_features = X.shape[1]
    expected = parameter_count(n_features, n_rules)
    # Kromozomların gen sayısı model yapısıyla eşleşmiyorsa durdur.
    if thetas.shape[1] != expected:
        raise ValueError(f"Expected chromosomes of length {expected}")
    # Öncül bloklarının ve sonuç bloğunun uzunluklarını belirle.
    c_len = n_rules * n_features
    p_len = n_rules * (n_features + 1)
    # Her parçanın RMSE vektörleri burada biriktirilecek.
    outputs = []
    # Popülasyonu ardışık parçalara ayır. Örneğin 20 aday, chunk_size=8
    # olursa sırasıyla 8, 8, 4 aday değerlendirilir.
    # Böylece büyük (K,N,R,d) ara tensörlerinin bellek maliyeti kontrol edilir.
    # Bu parçalama veri örneklerini değil, kromozomları böler.
    for start in range(0, len(thetas), chunk_size):
        # Mevcut kromozom parçasını seç: (K,L), L toplam gen sayısı.
        batch = thetas[start : start + chunk_size]
        # İlk gen bloğunu çöz: K aday için merkez matrisi (K,R,d).
        c = batch[:, :c_len].reshape(-1, n_rules, n_features)
        # İkinci gen bloğunu çöz: K aday için log-sigma matrisi (K,R,d).
        logsig = batch[:, c_len : 2 * c_len].reshape(-1, n_rules, n_features)
        # Son gen bloğunu çöz: K adayın sonuç parametreleri (K,R,d+1).
        P = batch[:, 2 * c_len : 2 * c_len + p_len].reshape(-1, n_rules, n_features + 1)
        # Pozitif sigma değerlerini elde et ve küçük genişlikleri sınırla.
        sigma = logsig.exp().clamp_min(1e-6)
        # KATMAN 1–2 (toplu): tüm adayların Gauss log-üyeliklerini hesapla.
        # X[None,:,None,:] -> (1,N,1,d); c[:,None,:,:] -> (K,1,R,d).
        # Broadcasting sonucu (K,N,R,d); özellikler toplanınca (K,N,R).
        # Her aday ve her veri örneği için R adet log-kural gücü elde edilir.
        logw = -(((X[None, :, None, :] - c[:, None, :, :]) ** 2) / (2 * sigma[:, None, :, :] ** 2)).sum(-1)
        # KATMAN 3: son eksende (R) softmax uygula; her aday ve her örnek için
        # normalize kural ağırlıkları hesaplanır. weights şekli (K,N,R).
        weights = torch.softmax(logw, dim=-1)
        # KATMAN 4: her veri örneğine 1 ekle; sonuç girdisi (N,d+1).
        consequent = torch.cat([X, torch.ones((len(X), 1), dtype=X.dtype, device=X.device)], dim=1)
        # einsum ile her adayın her kuralının doğrusal sonucunu hesapla.
        # "nd,krd->knr" indisleri: n=örnek, k=aday, r=kural; d burada d+1
        # uzunluğundaki genişletilmiş özellik eksenini temsil eder.
        # Bu eksende çarpım-toplam yapılır; rule_outputs şekli (K,N,R).
        # Matematiksel olarak f_kr(x_n)=sum_j(P_krj*x_aug_nj).
        rule_outputs = torch.einsum("nd,krd->knr", consequent, P)
        # KATMAN 5: kural sonuçlarını normalize ağırlıklarıyla çarp ve topla.
        # Son eksen R üzerinde toplam alınır; predictions şekli (K,N).
        # Her adayın tüm veri örnekleri için birer tahmini vardır.
        predictions = (weights * rule_outputs).sum(-1)
        # RMSE (kök ortalama kare hata) = sqrt(sum_i((y_hat_i-y_i)^2)/N).
        # y[None,:] -> (1,N); broadcasting ile aynı hedefler tüm adaylara uygulanır.
        # mean(dim=1) örnek ekseninde ortalama alır; sqrt ile (K,) RMSE oluşur.
        # RMSE sıfıra yaklaştıkça verilen veri üzerindeki tahmin hatası azalır.
        # Düşük eğitim RMSE'si tek başına genelleme garantisi vermez; ayrı test gerekir.
        outputs.append(torch.sqrt(torch.mean((predictions - y[None, :]) ** 2, dim=1)))
    # Parça sonuçlarını özgün kromozom sırasıyla birleştir.
    # Dönen tensörün her elemanı popülasyondaki bir adayın RMSE değeridir.
    # Bu fonksiyon en iyi adayı seçmez veya model parametrelerini güncellemez.
    return torch.cat(outputs)

