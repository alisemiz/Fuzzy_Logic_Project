# =============================================================================
# FCM (Fuzzy C-Means / Bulanık C-Ortalamalar) ile ANFIS başlangıç parametreleri
# =============================================================================
# Bu modül, eğitim verilerinden bulanık kümeler öğrenerek ANFIS modelinin
# Gauss üyelik fonksiyonları için başlangıç merkezlerini (c) ve genişliklerini
# (sigma) üretir. ANFIS'in eğitimini veya genetik algoritma optimizasyonunu
# burada gerçekleştirmez; yalnızca başlangıç parametrelerini hazırlar.
#
# K-Means'te bir örnek tek bir kümeye atanırken FCM'de her örnek birden fazla
# kümeye [0, 1] aralığında farklı üyelik dereceleriyle ait olabilir.
# Her örneğin tüm kümelere ait üyelik derecelerinin toplamı 1'dir.
#
# Kullanılan semboller:
#   N: Eğitim örneği sayısı, D: Girdi özelliklerinin sayısı,
#   R: Bulanık küme / ANFIS kuralı sayısı, m: Bulanıklık katsayısı.
#   u_ri: i. örneğin r. kümeye üyelik derecesi.
#   c_rj: r. kuralın j. özellik için Gauss merkezi.
#   sigma_rj: r. kuralın j. özellik için Gauss genişliği.
#
# Akış: Eğitim verisi kontrolü -> [X, y] birleştirme -> FCM kümeleme
#       -> girdi merkezlerini seçme -> ağırlıklı varyans -> sigma.
"""Fuzzy c-means initialization for ANFIS membership functions."""

# Tip açıklamalarının değerlendirilmesini erteler; fonksiyon imzalarında
# kullanılan tiplerin çalışma anındaki değerlendirme gereksinimini azaltır.
from __future__ import annotations

# NumPy: Dizileri, matris işlemlerini, broadcasting işlemlerini ve
# sayısal hesaplamaları gerçekleştirmek için kullanılır.
import numpy as np

# Aynı Python paketinin data modülünden veri sızıntısı kontrolünü alır.
# Yardımcı fonksiyonun görevi, eğitim ve test indekslerinin çakışmadığını
# denetlemektir. Fonksiyonun iç uygulaması bu dosyada yer almamaktadır.
# Göreli import nedeniyle bu modül paket bağlamında kullanılmalıdır.
from .data import assert_no_test_indices


# -----------------------------------------------------------------------------
# FCM ile başlangıç merkezlerini ve Gauss genişliklerini hesaplayan fonksiyon
# -----------------------------------------------------------------------------
# Çıktı: (centers, sigma), her ikisi de (R, D) boyutunda float32 diziler.
# Her satır bir bulanık kuralı, her sütun bir girdi özelliğini temsil eder.
def initialize_fcm(
    # X_train: Eğitim girdileri; beklenen boyut (N, D).
    X_train: np.ndarray,
    # y_train: Eğitim hedefleri; (N,) veya (N, 1) biçimindeki değerler.
    y_train: np.ndarray,
    # n_rules: FCM küme sayısı; ANFIS için oluşturulacak kural sayısı.
    n_rules: int,
    # seed: Rastgele başlangıcı kontrol ederek deneylerin tekrarlanabilirliğini
    # destekler (aynı veri ve yazılım koşulları altında).
    seed: int = 0,
    # m: Fuzzifier (bulanıklık katsayısı). FCM için m > 1 olmalıdır.
    # m büyüdükçe üyelikler genellikle daha yayvan hale gelir; m -> 1+ iken
    # küme atamaları daha keskin hale yaklaşır. Varsayılan değer 2.0'dır.
    m: float = 2.0,
    # error: Üyelik matrisinin ardışık iterasyonlardaki değişimi için
    # yakınsama toleransı. 1e-5 = 0.00001; RMSE eşiği değildir.
    error: float = 1e-5,
    # maxiter: FCM için izin verilen azami iterasyon sayısı.
    # Bu sınır, kümelemenin mutlaka yakınsayacağı anlamına gelmez.
    maxiter: int = 100,
    # min_sigma: Gauss genişliklerinin alt sınırı. Sıfır genişlik veya
    # çok küçük genişliklerin yol açabileceği sayısal sorunları azaltır.
    min_sigma: float = 1e-3,
    # train_indices: İsteğe bağlı, eğitim örneklerinin orijinal indeksleri.
    train_indices=None,
    # test_indices: İsteğe bağlı, test örneklerinin orijinal indeksleri.
    # İndeks denetimi istenirse iki indeks dizisi birlikte verilmelidir.
    test_indices=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit FCM to [X_train, y_train], returning feature centers and sigmas."""
    # 1. GİRDİLERİ SAYISAL DİZİLERE DÖNÜŞTÜRME
    # np.asarray, liste gibi girdileri NumPy dizisine dönüştürür.
    # float64 (çift duyarlık) kümeleme ve varyans işlemlerinde yuvarlama
    # hatalarını azaltmaya yardımcı olur. Çıktılar sonda float32'ye döner.
    # X boyutu: (N, D).
    X = np.asarray(X_train, dtype=np.float64)
    # Hedefi tek sütunlu (N, 1) matris haline getirir.
    # reshape(-1, 1): Satır sayısı otomatik hesaplanır, sütun sayısı 1 olur.
    # Böylece daha sonra X ile sütun bazında birleştirme yapılabilir.
    y = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)
    # Üç temel koşul kontrol edilir:
    #   1) X iki boyutlu bir matris olmalıdır.
    #   2) Eğitim girdisi sayısı, hedef değer sayısına eşit olmalıdır.
    #   3) Örnek sayısı, istenen küme/kural sayısından az olmamalıdır.
    # Bu kontrol tüm olası hatalı hiperparametreleri kapsamaz.
    if X.ndim != 2 or len(X) != len(y) or len(X) < n_rules:
        # Boyutlar uygun değilse sessizce yanlış sonuç üretmek yerine hata ver.
        raise ValueError("X_train/y_train dimensions are invalid for the requested rules")
    # 2. VERİ SIZINTISINI (DATA LEAKAGE) ÖNLEMEYE YÖNELİK DENETİM
    # FCM yalnızca eğitim verileriyle kurulmalıdır. Test verisinin merkezleri
    # etkilemesi, bağımsız test değerlendirmesinin güvenilirliğini bozabilir.
    # İndeks kontrolü isteğe bağlıdır; ikisi de None ise bu blok çalışmaz.
    if train_indices is not None or test_indices is not None:
        # Yalnızca bir indeks dizisi verilirse kesişim kontrolü yapılamaz.
        if train_indices is None or test_indices is None:
            raise ValueError("Pass both train_indices and test_indices for leakage assertions")
        # Eğitim ve test indekslerinin birbirine karışmadığını denetler.
        # Bu kontrol, sağlanan indekslerin doğru olması koşuluyla yararlıdır;
        # verinin içeriğini veya ön işlemedeki tüm sızıntıları doğrulamaz.
        assert_no_test_indices(train_indices, test_indices)
        # Her eğitim satırına karşılık bir eğitim indeksi bulunmalıdır.
        # Burada uzunluk eşitliği denetlenir; satırların gerçek eşleşmesi
        # çağıran kodun sorumluluğundadır.
        if len(train_indices) != len(X):
            raise ValueError("train_indices must map one-to-one to X_train rows")
    # 3. FCM ALGORİTMASINI İÇEREN KÜTÜPHANEYİ YÜKLEME
    # İçe aktarma fonksiyon içinde yapılır; böylece bağımlılık eksikliği
    # bu fonksiyon çağrıldığında anlaşılır.
    try:
        # scikit-fuzzy paketinin cmeans fonksiyonu, bulanık kümeleri ve
        # üyelik derecelerini iteratif olarak hesaplar. Kurulum adı:
        # pip install scikit-fuzzy (Python import adı: skfuzzy).
        from skfuzzy.cluster import cmeans
    except ImportError as exc:
        # Paket bulunamazsa daha açıklayıcı bir hata oluşturur.
        # "from exc" orijinal istisna ile bağlantıyı korur.
        raise RuntimeError("Install scikit-fuzzy to initialize FCM") from exc

    # 4. GİRDİLERİ VE HEDEFLERİ BİRLİKTE KÜMELEMEYE HAZIRLAMA
    # X: (N, D), y: (N, 1) -> joined: (N, D + 1).
    # axis=1: Dizileri sütunlar boyunca yan yana birleştirir.
    # Örnek: X = [[2, 3], [4, 5]], y = [[10], [20]] ise
    # joined = [[2, 3, 10], [4, 5, 20]].
    # Hedefin eklenmesi, FCM'in hem girdi hem eğitim hedefi benzerliğini
    # dikkate almasını sağlar. FCM'in kendisi hala bir kümeleme yöntemidir.
    # Ölçekler çok farklıysa büyük ölçekli sütunlar uzaklığa baskın olabilir.
    # Bu fonksiyon kendi içinde ölçeklendirme yapmaz; ön işleme dışarıdadır.
    joined = np.concatenate([X, y], axis=1)
    # 5. BULANIK C-ORTALAMALAR (FCM) -- BULANIK MANTIĞIN TEMEL BÖLÜMÜ
    # FCM, birleşik veri noktaları z_i için şu amaç fonksiyonunu azaltır:
    #   J_m = sum_r sum_i (u_ri ** m) * ||z_i - v_r||^2
    # v_r birleşik uzaydaki r. küme merkezidir; u_ri üyelik derecesidir.
    # Merkezler ve üyelikler sırayla güncellenir. Merkez güncellemesi:
    #   v_r = sum_i(u_ri ** m * z_i) / sum_i(u_ri ** m)
    # Uzaklık temelli üyelik güncellemeleri cmeans içinde gerçekleşir.
    # FCM global optimumu garanti etmez; sonuç başlangıca bağlı olabilir.
    # centers_all: (R, D + 1), memberships: (R, N).
    # *_ ifadesi, cmeans'in diğer dönüş değerlerini alır ancak kullanmaz
    # (başlangıç üyelikleri, uzaklıklar, amaç geçmişi, iterasyon, FPC).
    centers_all, memberships, *_ = cmeans(
        # scikit-fuzzy, veriyi (özellik sayısı, örnek sayısı) düzeninde ister.
        # .T ile (N, D+1) -> (D+1, N) dönüşümü yapılır.
        joined.T,
        # FCM'deki c parametresi küme sayısıdır; ANFIS merkez dizisi değildir.
        c=n_rules,
        # Üyeliklerin ağırlıklandırılmasında kullanılan bulanıklık üssü.
        m=m,
        # Ardışık üyelik matrisleri arasındaki yakınsama toleransı.
        error=error,
        # Maksimum iterasyon parametresi.
        maxiter=maxiter,
        # Rastgele başlangıç için tohum değeri.
        seed=seed,
    )
    # 6. ANFIS İÇİN GİRDİ ÖZELLİKLERİNİN MERKEZLERİNİ SEÇME
    # FCM merkezlerinde D girdi sütunu ve 1 hedef sütunu vardır.
    # [:, :X.shape[1]] tüm kümeleri ve yalnızca ilk D sütunu seçer.
    # Böylece hedef sütunu çıkarılır: (R, D+1) -> (R, D).
    # ANFIS tahmin sırasında yalnızca X'e ihtiyaç duyar; y bilinmez.
    # Her küme, bir ANFIS kuralının Gauss üyelik merkezlerini sağlar.
    centers = centers_all[:, : X.shape[1]]
    # 7. BULANIK ÜYELİKLERDEN AĞIRLIKLAR ELDE ETME
    # weights[r, i] = u_ri ** m. Boyut: (R, N).
    # Örneğin m=2 iken 0.8 üyeliği 0.64, 0.2 üyeliği 0.04 ağırlık olur.
    # Böylece güçlü üyeliği olan örnekler varyans hesabında daha etkili olur.
    # Bunlar FCM üyeliklerinden türeyen ağırlıklardır; ANFIS'in ileri
    # geçişte hesaplayacağı normalize edilmiş kural ateşleme güçleri değildir.
    weights = memberships**m
    # 8. HER KÜME VE ÖZELLİK İÇİN AĞIRLIKLI VARYANSIN PAYINI HESAPLAMA
    # Formül: pay[r,j] = sum_i (u_ri ** m) * (X_ij - c_rj)^2
    # NumPy broadcasting sayesinde döngü yazmadan bütün kümeler hesaplanır:
    #   weights[:, :, None] -> (R, N, 1)
    #   X[None, :, :]       -> (1, N, D)
    #   centers[:, None, :] -> (R, 1, D)
    # Farkların karesi      -> (R, N, D)
    # Ağırlıklı kare farklar -> (R, N, D)
    # .sum(axis=1) örnek boyutu N üzerinden toplar -> (R, D).
    # Dikkat: Bu satır tek başına varyansın tamamını değil, payını verir.
    variance = (weights[:, :, None] * (X[None, :, :] - centers[:, None, :]) ** 2).sum(axis=1)
    # 9. AĞIRLIKLI VARYANSI NORMALİZE ETME
    # variance[r,j] = pay[r,j] / sum_i(u_ri ** m)
    # weights.sum(axis=1, keepdims=True) -> (R, 1).
    # keepdims=True, her kümenin toplam ağırlığının D özelliğine doğru
    # yayınlanmasını sağlar. np.finfo(np.float64).tiny, float64'ün en küçük
    # pozitif normal sayısıdır; np.maximum ile paydanın sıfıra düşmesi önlenir.
    # Bu, ağırlıklı popülasyon varyansıdır; örneklem düzeltmesi uygulanmaz.
    # /= işlemi mevcut variance dizisini yerinde günceller.
    variance /= np.maximum(weights.sum(axis=1, keepdims=True), np.finfo(np.float64).tiny)
    # 10. GAUSS ÜYELİK FONKSİYONLARININ GENİŞLİĞİNİ HESAPLAMA
    # sigma_rj = max(sqrt(variance_rj), min_sigma).
    # Varyansın karekökü ağırlıklı standart sapmayı verir.
    # Örneğin varyans 0.04 ise sigma 0.2; varyans sıfırsa varsayılan
    # min_sigma sayesinde sigma 0.001 olur.
    # ANFIS'in Gauss üyelik fonksiyonu:
    #   mu_rj(x) = exp(-(x - c_rj)^2 / (2 * sigma_rj^2))
    # x = c_rj olduğunda üyelik 1'dir. Küçük sigma daha dar, büyük sigma
    # daha geniş bir üyelik fonksiyonu oluşturur. Burada mu hesaplanmaz;
    # yalnızca daha sonra ANFIS'te kullanılacak parametreler hazırlanır.
    # sigma boyutu: (R, D).
    sigma = np.maximum(np.sqrt(variance), min_sigma)
    # 11. PARAMETRELERİ ANFIS'E UYGUN BİÇİMDE DÖNDÜRME
    # Hesaplamalar float64 ile yapıldıktan sonra merkez ve genişlikler
    # float32'ye çevrilir. Bu, ANFIS'in float32 parametreleriyle uyumludur
    # ve float64'e kıyasla bellek kullanımını azaltır.
    # Örnek: 4 kural ve 3 girdi için iki çıktı da (4, 3) boyutundadır.
    # Bu merkezler ve genişlikler başlangıç değerleridir; ANFIS eğitiminde
    # veya genetik algoritma optimizasyonunda daha sonra güncellenebilir.
    # Sugeno sonuç katsayıları (P) bu fonksiyonda oluşturulmaz.
    return centers.astype(np.float32), sigma.astype(np.float32)

