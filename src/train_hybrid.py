# ========================================================================
# ANFIS HİBRİT EĞİTİM MODÜLÜ — AYRINTILI TÜRKÇE AÇIKLAMALAR
# ========================================================================
# Bu modül, birinci dereceden Sugeno tipi ANFIS modelini iki farklı
# parametre güncelleme yöntemiyle eğitir:
#   1. LSE (Least Squares Estimation / En Küçük Kareler): sonuç parametreleri P.
#   2. Adam (gradyan tabanlı optimizasyon): öncül parametreler c ve logsig.
#
# Gösterimler (aşağıdaki tüm açıklamalarda aynı semboller kullanılır):
#   N : eğitim örneği sayısı
#   D : giriş özelliği sayısı
#   R : bulanık kural sayısı
#   Q : R*(D+1), toplam doğrusal sonuç katsayısı sayısı.
#
# Her kuralın birinci dereceden Sugeno sonuç fonksiyonu:
#   f_r(x) = p_r1*x_1 + ... + p_rD*x_D + p_r0
# Model tahmini, normalize edilmiş kural ağırlıklarıyla elde edilir:
#   y_hat(x) = sum_r(wbar_r(x) * f_r(x)).
# P matrisi (R, D+1) boyutundadır; son sütun sabit terimdir.
# c ve logsig, Gauss üyelik fonksiyonlarının merkezlerini ve logaritmik
# genişliklerini temsil eder. Gerçek genişlik sigma = exp(logsig) ile
# elde edilir (ANFIS sınıfındaki alt sınır da uygulanır).
#
# c ve logsig sabitken model çıktısı P'ye göre doğrusaldır; LSE uygulanabilir.
# P sabitken çıktı, üyelik fonksiyonlarının parametrelerine göre doğrusal
# değildir; bu nedenle otomatik türev ve Adam kullanılır.
# Bu dosyada GA (genetik algoritma) veya FCM (bulanık kümeleme) çalıştırılmaz;
# başka bir modülde hazırlanmış ANFIS örneği eğitime girdi olarak verilebilir.
# ========================================================================
"""Hybrid least-squares and gradient descent training for ANFIS."""

# Tip açıklamalarının (type hints) ertelenmiş biçimde değerlendirilmesini
# sağlar. Çalışma zamanındaki sayısal hesaplamalara doğrudan etkisi yoktur.
from __future__ import annotations

# NumPy, dizilerle çalışmaya yönelik kütüphanedir.
# Bu dosyada np adına doğrudan başvuru yoktur; orijinal import korunmuştur.
import numpy as np
# PyTorch: tensör işlemleri, doğrusal cebir, otomatik türev ve Adam
# optimizasyonu için kullanılır; CPU/GPU üzerinde çalışabilir.
import torch

# Aynı Python paketindeki anfis.py modülünden ANFIS sınıfını alır.
# Noktalı göreli import nedeniyle dosya normalde paket bağlamında kullanılır.
from .anfis import ANFIS


# ========================================================================
# 1. AŞAMA: LSE — SUGENO SONUÇ PARAMETRELERİNİ HESAPLAMA
# ========================================================================
# Girdiler:
#   model : eğitilecek ANFIS nesnesi.
#   X     : (N,D) biçimindeki giriş matrisi.
#   y     : N adet gerçek hedef değer.
#   ridge : L2 düzenlileştirme katsayısı (varsayılan 0.000001).
# Çıktı: güncelleme sonrası eğitim MSE'si (Python float).
# Bu fonksiyon c ve logsig değerlerini değiştirmez; P'yi yeniden hesaplar.
# Amaç: mevcut bulanık kural ağırlıklarıyla en uygun doğrusal katsayıları
# bulmak. Ridge pozitifse katsayıların büyüklüğünü de cezalandırır.
def lse_step(model: ANFIS, X: torch.Tensor, y: torch.Tensor, ridge: float = 1e-6) -> float:
    """Fit consequent parameters with ridge LSE, preserving non-increasing MSE."""
    # Girişleri model parametreleri ile aynı veri tipine ve c parametresinin
    # bulunduğu cihaza taşır. Örneğin model GPU'daysa X de aynı GPU'ya gider.
    # Böylece farklı cihaz veya dtype kaynaklı matris işlemi hataları önlenir.
    X = torch.as_tensor(X, dtype=model.c.dtype, device=model.c.device)
    # Hedefleri aynı cihaz ve tipe getirir. reshape(-1), (N,1) gibi sütun
    # vektörlerini (N,) biçimine dönüştürür; tek hedefli regresyon varsayılır.
    y = torch.as_tensor(y, dtype=model.c.dtype, device=model.c.device).reshape(-1)
    # ANFIS tasarım matrisini üretir: A = model.design(X), boyutu (N,Q).
    # Her satırda R kural için [wbar_r*x_1, ..., wbar_r*x_D, wbar_r] yer alır.
    # wbar_r, bulanıklaştırma ve kural ateşleme sonucunda elde edilen normalize
    # ağırlıktır; ANFIS sınıfında hesaplanır. Burada doğrudan kullanılır.
    # Örnek: D=2, R=3 ise Q=9 ve A'nın her satırı 9 katsayı içerir.
    # P tek boyutlu hale getirildiğinde tahmin vektörü A @ p ile bulunur.
    design = model.design(X)
    # Mevcut P ile elde edilen MSE'yi güncelleme öncesinde referans olarak tutar:
    #   MSE_before = (1/N) * sum_i((y_hat_i - y_i)^2).
    # @ operatörü matris-vektör çarpımıdır; P.reshape(-1) boyutu (Q,) olur.
    # Hata karelerinin ortalaması negatif olamaz; küçük olması tercih edilir.
    before = torch.mean((design @ model.P.reshape(-1) - y) ** 2)
    # Forming normal equations in float32 can erase a small ridge term when
    # the Gram diagonal is large. Redundant high-dimensional features then
    # make the system numerically singular. Solve this small consequent LSE
    # system in float64 while keeping the model and forward pass in float32.
    # Çözüm hassasiyetini belirler. float16, bfloat16 veya float32 kullanılıyorsa
    # doğrusal sistemi float64 (çift hassasiyet) ile çözer.
    # Normal denklemlerde çok benzer özellikler A.T @ A matrisini kötü koşullu
    # yapabilir; küçük ridge terimi düşük hassasiyette yuvarlanarak kaybolabilir.
    # float64 bu riski azaltır fakat tüm tekillik sorunlarını garantiyle çözmez.
    # Modelin saklanan parametreleri bu satırda float64'e çevrilmez.
    solve_dtype = torch.float64 if design.dtype in (torch.float16, torch.bfloat16, torch.float32) else design.dtype
    # Tasarım matrisinin yalnızca çözümde kullanılacak kopyasını/temsilini
    # uygun hassasiyete dönüştürür. Boyut yine (N,Q) olarak kalır.
    solve_design = design.to(dtype=solve_dtype)
    # Hedef vektörünü de aynı hassasiyete çevirir; boyutu (N,).
    solve_y = y.to(dtype=solve_dtype)
    # Q x Q birim matris I oluşturur. Köşegen elemanlar 1, diğerleri 0'dır.
    # Ridge terimi lambda*I üzerinden Gram matrisinin köşegenine eklenir.
    eye = torch.eye(design.shape[1], dtype=solve_dtype, device=design.device)
    # Ridge LSE'nin normal denklem matrisini oluşturur:
    #   p* = argmin_p (||A p - y||_2^2 + lambda*||p||_2^2)
    #   (A^T A + lambda I) p = A^T y
    # Burada gram = A^T A + lambda I, boyutu (Q,Q).
    # lambda = ridge; pozitif değer, sistemi düzenlileştirir ve büyük
    # katsayıları cezalandırır. Sabit terimler de bu uygulamada cezaya dahildir.
    # Bu amaç fonksiyonunda hata toplamı kullanılır; MSE ile aynı ölçek değildir.
    gram = solve_design.T @ solve_design + float(ridge) * eye
    # Normal denklemin sağ tarafı b = A^T y, boyutu (Q,).
    # A.T: matrisin transpozu; (Q,N) @ (N,) sonucu (Q,) olur.
    rhs = solve_design.T @ solve_y
    # Önce normal denklemi doğrudan çözmeyi dener. Çözümün başarısız olması
    # durumunda aşağıdaki alternatif en küçük kareler yöntemine geçilir.
    try:
        # Gram*p = rhs doğrusal sistemini çözer; açık matris tersi hesaplanmaz.
        # Çıktı Q adet Sugeno sonuç katsayısı içeren vektördür.
        solution = torch.linalg.solve(gram, rhs)
    # Doğrusal çözücü RuntimeError üretirse (örneğin tekillik nedeniyle)
    # yedek çözüm yolu çalışır. Bu kontrol tüm sayısal hataları yakalamaz.
    except RuntimeError:
        # The augmented system expresses the same ridge least-squares
        # objective and is more robust when the Gram matrix is rank deficient.
        # Pozitif ridge varsa aynı düzenlileştirilmiş problemi genişletilmiş
        # bir en küçük kareler sistemi olarak çözmek mümkündür.
        if ridge > 0:
            # A_aug = [A; sqrt(lambda)*I] matrisi hazırlanır.
            # dim=0 boyunca satırlar birleştirilir; yeni boyut (N+Q,Q).
            # A^T A'yı yeniden oluşturmak yerine bu sistem üzerinden lstsq çözmek,
            # normal denklemlerin koşul sayısını karesine çıkarma etkisinden kaçınır.
            augmented_design = torch.cat(
                [solve_design, (float(ridge) ** 0.5) * eye], dim=0
            )
            # y_aug = [y; 0_Q] vektörü hazırlanır; boyut (N+Q,).
            # Eklenen Q sıfır hedefi, katsayılara ridge cezası uygulanmasını sağlar:
            #   ||A_aug*p-y_aug||^2 = ||A*p-y||^2 + lambda*||p||^2.
            augmented_y = torch.cat(
                [solve_y, torch.zeros(design.shape[1], dtype=solve_dtype, device=design.device)]
            )
            # Genişletilmiş sistemi least-squares yöntemiyle çözer.
            # [:, None] hedefi (N+Q,1) yapar; solution[:,0] sonucu (Q,) vektörüne indirir.
            solution = torch.linalg.lstsq(augmented_design, augmented_y[:, None]).solution[:, 0]
        # Ridge pozitif değilse, yedek yol düzenlileştirmesiz LSE uygular.
        # Bu kod ridge için ayrıca negatif değer kontrolü yapmamaktadır.
        else:
            # min_p ||A*p-y||^2 problemini doğrudan çözer.
            # Hedef (N,1), sonuç (Q,1), son alınan sütun (Q,) biçimindedir.
            solution = torch.linalg.lstsq(solve_design, solve_y[:, None]).solution[:, 0]
    # Bulunan katsayıları modelin tasarım matrisinin orijinal veri tipine
    # geri dönüştürür (çoğunlukla float32). Böylece modelin tipi korunur.
    solution = solution.to(dtype=design.dtype)
    # Yeni katsayıların, modelin kendi hesaplama hassasiyetindeki MSE'sini
    # ölçer. Ridge cezası bu karşılaştırmadaki MSE'ye eklenmez.
    after = torch.mean((design @ solution - y) ** 2)
    # Yeni MSE eski MSE'den belirli bir sayısal toleransın üzerinde büyükse
    # düzenlileştirmesiz LSE ile tekrar dene.
    # torch.finfo(dtype).eps: 1 civarında temsil edilebilir sayı aralığına
    # ilişkin makine hassasiyeti; burada 8*eps mutlak tolerans olarak kullanılır.
    # Ridge'li optimum, cezasız MSE'yi mutlaka azaltmayabilir; bu kontrolün
    # amacı eğitim MSE'sindeki istenmeyen artışı azaltmaktır.
    if after > before + torch.finfo(after.dtype).eps * 8:
        # Yedek çözümde ridge kaldırılır; doğrudan eğitim kalıntı kareleri
        # minimize edilir. Bu işlem bir gradyan adımı değildir.
        solution = torch.linalg.lstsq(solve_design, solve_y[:, None]).solution[:, 0].to(dtype=design.dtype)
        # Alternatif katsayılarla MSE yeniden hesaplanır.
        # Önemli: Kod bu aşamadan sonra eski P'ye geri dönüş kontrolü yapmaz.
        # Dolayısıyla son MSE'nin her koşulda azalacağı matematiksel bir garanti
        # değil, kullanılan sayısal iyileştirme stratejisinin amacıdır.
        after = torch.mean((design @ solution - y) ** 2)
    # Parametre atamasını otomatik türev grafiğine dahil etmez.
    # LSE kapalı biçimli/doğrusal cebir çözümüdür; P'ye gradyan adımı uygulanmaz.
    with torch.no_grad():
        # Q uzunluğundaki vektörü P'nin (R,D+1) şekline geri getirip mevcut
        # parametrenin içine kopyalar. copy_ mevcut nn.Parameter nesnesini korur.
        model.P.copy_(solution.reshape_as(model.P))
    # MSE tensörünü hesaplama grafiğinden ayırır, CPU'ya alır ve Python
    # float olarak döndürür. Bu değer RMSE değil MSE'dir.
    return float(after.detach().cpu())


# ========================================================================
# 2. AŞAMA: HİBRİT EĞİTİMİN TAM DÖNGÜSÜ (LSE + ADAM)
# ========================================================================
# Her epoch'ta önce P için LSE, ardından c ve logsig için Adam çalışır.
# Bu ayrım, doğrusal ve doğrusal olmayan parametreleri kendi yapılarına
# uygun yöntemlerle optimize etmeyi amaçlar.
# Model nesnesi yerinde güncellenir ve eğitim geçmişi ile birlikte döndürülür.
def fit_hybrid(
    # model: önceden oluşturulmuş ANFIS örneği.
    model: ANFIS,
    # X_train: eğitim girdileri, beklenen şekil (N,D).
    X_train,
    # y_train: eğitim hedefleri, N adet sayısal değer.
    y_train,
    # X_test ve y_test: isteğe bağlı test verileri; yalnızca son epoch'ta
    # modelin tahmin performansını ölçmek için birlikte sağlanabilir.
    X_test=None,
    y_test=None,
    # epochs: toplam eğitim turu; varsayılan 1000. Erken durdurma yoktur.
    epochs: int = 1000,
    # lr: Adam öğrenme oranı; 1e-2 = 0.01. Parametre adımlarının ölçeğini
    # belirler; çok yüksek değer kararsızlık, düşük değer yavaş öğrenme yaratabilir.
    lr: float = 1e-2,
    # ridge: her epoch'taki LSE çözümüne aktarılan düzenlileştirme katsayısı.
    ridge: float = 1e-6,
# Dönüş tipi: (eğitilmiş ANFIS, epoch başına metrik sözlükleri listesi).
# Type hint float dese de epoch alanına gerçekte bir int yazılır.
) -> tuple[ANFIS, list[dict[str, float]]]:
    """Train for a fixed epoch count; evaluate test data only after final epoch.

    Earlier rows use NaN for ``test_rmse``. The test values are never used for
    optimization, selection, or stopping.
    """
    # En az bir epoch yapılmasını zorunlu kılar; aksi halde eğitim başlamaz.
    if epochs < 1:
        raise ValueError("epochs must be positive")
    # Eğitim girdilerini modelin bulunduğu cihaz ve hassasiyette tensöre çevirir.
    # Değişken Xtr, fonksiyon boyunca aynı eğitim girdilerini temsil eder.
    Xtr = torch.as_tensor(X_train, dtype=model.c.dtype, device=model.c.device)
    # Eğitim hedeflerini (N,) şeklinde tek boyuta indirger.
    ytr = torch.as_tensor(y_train, dtype=model.c.dtype, device=model.c.device).reshape(-1)
    # Girdi iki boyutlu mu, özellik sayısı modelle eşleşiyor mu ve
    # girdi/ hedef örnek sayıları aynı mı kontrol edilir.
    # Bu kontroller sonrasında Xtr'nin beklenen şekli (N,D)'dir.
    if Xtr.ndim != 2 or Xtr.shape[1] != model.n_features or len(Xtr) != len(ytr):
        raise ValueError("Training arrays do not match ANFIS dimensions")
    # Test girdisi ile hedefinin yalnızca birinin verilmesini engeller.
    # İkisi de None ise sadece eğitim yapılır; ikisi de verilirse son turda
    # test metriği hesaplanır. Bu kontrol veri kümelerinin ayrık olduğunu
    # tek başına kanıtlamaz; doğru veri bölme çağıran kodun sorumluluğundadır.
    if (X_test is None) != (y_test is None):
        raise ValueError("Pass both X_test and y_test, or neither")
    # Adam optimizasyonuna YALNIZCA bulanık öncül parametreleri verilir:
    #   model.c      : Gauss üyelik fonksiyonlarının merkezleri.
    #   model.logsig : Gauss genişliklerinin logaritmaları.
    # Gauss üyelik fonksiyonu örneği: mu(x)=exp(-(x-c)^2/(2*sigma^2)).
    # Merkez, üyeliğin en yüksek olduğu noktayı; sigma, fonksiyonun yayılımını
    # belirler. Log parametrizasyonu pozitif genişlik elde etmeyi sağlar.
    # P optimizere verilmez, çünkü P ayrı olarak LSE ile güncellenir.
    # Adam gradyanların hareketli birinci ve ikinci momentlerini kullanır;
    # bu nedenle klasik sabit adımlı gradyan inişinden farklıdır.
    optimizer = torch.optim.Adam([model.c, model.logsig], lr=lr)
    # Her epoch'taki eğitim ve test metriklerinin saklanacağı boş liste.
    # Sonradan öğrenme eğrisi çizmek veya sonuçları raporlamak için kullanılabilir.
    curve: list[dict[str, float]] = []

    # Epoch numaraları 1'den başlar ve epochs dahil devam eder.
    # Her tur eğitim kümesinin tamamını kullanır; mini-batch döngüsü yoktur.
    # Bu fonksiyonda en iyi epoch seçimi veya erken durdurma yapılmaz.
    for epoch in range(1, epochs + 1):
        # HİBRİT EĞİTİM / ADIM 1: Mevcut c ve logsig ile bulanık ağırlıkları
        # hesaplatıp P'yi LSE ile güncelle. Fonksiyonun döndürdüğü MSE burada
        # saklanmaz; eğitim metriği Adam adımından sonra tekrar hesaplanacaktır.
        lse_step(model, Xtr, ytr, ridge=ridge)
        # HİBRİT EĞİTİM / ADIM 2: Adam'ın yönettiği parametrelerin önceki
        # gradyanlarını temizle. PyTorch backward çağrıları gradyan biriktirir.
        # set_to_none=True gradyan tensörünü sıfırla doldurmak yerine None yapar.
        # P Adam'a dahil olmadığı için bu çağrı P.grad'ı temizlemez.
        optimizer.zero_grad(set_to_none=True)
        # İleri yayılım (forward): model(Xtr) ANFIS tahminlerini üretir.
        # Bulanıklaştırma -> kural ateşleme -> normalizasyon -> Sugeno sonucu ->
        # ağırlıklı toplam adımları ANFIS sınıfında gerçekleşir.
        # Kayıp L = mean((y_hat-y)^2) yani MSE'dir.
        # LSE ile bulunan P bu aşamada sayısal olarak sabit tutulur; LSE çözümünün
        # kendi içinden geriye doğru türev alınarak hibrit eğitim yapılmaz.
        loss = torch.mean((model(Xtr) - ytr) ** 2)
        # Geri yayılım: PyTorch otomatik türev ile kaybın model parametrelerine
        # göre gradyanlarını hesaplar, özellikle dL/dc ve dL/dlogsig.
        # P de nn.Parameter olduğundan P.grad hesaplanabilir/birikebilir;
        # ancak Adam P'yi güncellemez. Bu davranış orijinal kodda korunmuştur.
        loss.backward()
        # Adam, c ve logsig değerlerini gradyan ve moment tahminlerine göre
        # günceller. Böylece üyelik fonksiyonları ve bulanık kural ağırlıkları
        # öğrenilen veri yapısına göre değişebilir.
        # P bu adımda yeniden hesaplanmaz. Bir sonraki epoch LSE'yi yeni ağırlıklarla
        # tekrar çözer. Adam adımı her tur MSE düşüşünü garanti etmez.
        optimizer.step()
        # HİBRİT EĞİTİM / ADIM 3: Güncelleme sonrası performans ölçümü.
        # Metrik için türev gerekmediğinden no_grad ile grafik kaydı kapatılır;
        # bellek ve hesaplama maliyetini azaltır.
        with torch.no_grad():
            # Eğitim RMSE'si = sqrt(mean((y_hat-y)^2)).
            # RMSE hedef değişkenle aynı birimdedir; MSE ise hedef biriminin karesidir.
            # Burada metrik hem yeni P hem de Adam ile güncellenmiş c/logsig kullanır.
            # Sonuç CPU'ya alınır ve Python float'a çevrilir.
            # Not: Adam adımından sonra ek bir LSE yapılmadığı için son P, o turdaki
            # Adam öncesi öncül parametreler kullanılarak hesaplanmış P'dir.
            train_rmse = float(torch.sqrt(torch.mean((model(Xtr) - ytr) ** 2)).cpu())
        # Epoch kaydı: epoch numarası, eğitim RMSE ve varsayılan test RMSE = NaN.
        # NaN (Not a Number) burada 'test henüz ölçülmedi' anlamındadır;
        # test hatasının sıfır olduğu veya hesaplama hatası yaşandığı anlamına gelmez.
        record = {"epoch": epoch, "train_rmse": train_rmse, "test_rmse": float("nan")}
        # HİBRİT EĞİTİM / ADIM 4: Test kümesini sadece son epoch'ta değerlendir.
        # Test verisi LSE, Adam, model seçimi veya durdurma kararına girdi olmaz.
        # Bu tasarım test sonuçlarına bakarak eğitim kararları verme riskini azaltır.
        if epoch == epochs and X_test is not None:
            # Test girdilerini model cihazına ve veri tipine taşır.
            # Eğitimden ayrı bir tensör oluşturulur; P veya öncül parametreler değişmez.
            Xte = torch.as_tensor(X_test, dtype=model.c.dtype, device=model.c.device)
            # Test hedeflerini tek boyutlu hale getirir.
            # Test şekilleri için burada ayrıca eğitimdeki gibi açık bir kontrol yoktur.
            yte = torch.as_tensor(y_test, dtype=model.c.dtype, device=model.c.device).reshape(-1)
            # Test değerlendirmesi sırasında gradyan hesaplanmaz, optimizer çalışmaz.
            with torch.no_grad():
                # Son modelle test tahminlerini üretir, RMSE'yi hesaplar ve son kayda
                # yazar. Önceki epoch kayıtları NaN olarak kalır.
                # Bu metriğin güvenilirliği, test verilerinin bağımsız tutulmasına bağlıdır.
                record["test_rmse"] = float(torch.sqrt(torch.mean((model(Xte) - yte) ** 2)).cpu())
        # Bu tura ait metrik sözlüğünü eğitim geçmişine ekler.
        # Her epoch'ta yeni sözlük oluşturulduğu için kayıtlar ayrı saklanır.
        curve.append(record)
    # Eğitilmiş model ile tüm epoch kayıtlarını döndürür.
    # Örneğin 1000 epoch için curve listesi 1000 kayıt içerir.
    # Çağıran kod, model ile tahmin yapabilir veya curve üzerinden eğitim RMSE
    # eğrisini oluşturabilir. Son epoch'ta test verilmişse test RMSE de bulunur.
    return model, curve

