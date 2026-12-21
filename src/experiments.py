# DOSYANIN AMACI — DENEY YÖNETİMİ (EXPERIMENT ORCHESTRATION)
# Bu modül tek başına yeni bir öğrenme algoritması tanımlamaz; projenin diğer
# modüllerini doğru sırada çağırarak ANFIS ve ANFIS-GA deneylerini yürütür.
# Genel akış: veri bölme -> eğitimden normalizasyon -> WOA özellik seçimi ->
# FCM ile üyelik fonksiyonlarının başlatılması -> hibrit ANFIS eğitimi ->
# GA ile parametre optimizasyonu -> performans ölçümü -> rapor ve grafikler.
# X: N örnek ve D özellik içeren (N, D) boyutlu matris; y: N sınıf kodu.
# R bulanık kural, d seçilmiş özellik sayısı olmak üzere ANFIS parametreleri:
# c ve sigma/logsig: (R, d); P: (R, d+1). Toplam R*(3*d+1) parametre.
# Bulanık mantığın doğrudan hesapları ANFIS/FCM modüllerinde yapılır; burada
# bu işlemlerin hangi veriyle ve hangi sırada gerçekleştirileceği yönetilir.
# Eğitim ve optimizasyon için test örnekleri kullanılmaması amaçlanır.
# Test etiketleri sınıf aralığı, veri özeti ve değerlendirme için de okunur;
# bu nedenle kodun bütün işlemlerinin yalnız eğitim verisini okuduğu söylenemez.
"""Train-only experiment orchestration for ANFIS and ANFIS-GA."""

# Tür ipuçlarının ertelenmiş değerlendirilmesini sağlar; hesaplama mantığını değiştirmez.
from __future__ import annotations

# CSV: önceki deneylerin metrik tablolarını yeniden okumak için kullanılır.
import csv
# hashlib: veri ve ayarlardan önbellek kimliği üretmek için SHA-256 sağlar.
import hashlib
# JSON: ayarları, veri özetlerini ve deney bilgilerini metin olarak saklamak için kullanılır.
import json
# dataclass: yapılandırma sınıfını sadeleştirir; field, değişken varsayılanlar için fabrika sağlar.
from dataclasses import dataclass, field
# Path: işletim sistemine uygun dosya ve klasör yolları oluşturur.
from pathlib import Path

# NumPy veri dizileri ve istatistikler; PyTorch model, tensör ve cihaz işlemleri için kullanılır.
import numpy as np
import torch

# ANFIS modelinin kendisi ve GA ile ortak kullanılan yardımcı fonksiyonlar.
# flatten: parametreleri [c, logsig, P] sırasıyla tek kromozomda toplar.
# load_flattened: kromozomu tekrar model parametrelerine aktarır.
# rmse_batch: bir veya birden fazla kromozomun RMSE değerini hesaplar.
from .anfis import ANFIS, flatten, load_flattened, rmse_batch
# Veriyi eğitim/test olarak ayırma ve normalizasyon istatistiklerini eğitimden öğrenme.
from .data import normalize_from_train, split_indices
# Tek deney, birleştirilmiş tablolar ve metadata çıktılarının dışa aktarılması.
from .export import export_aggregates, export_metadata, export_run
# Fuzzy C-Means (FCM): Gauss üyelik fonksiyonlarının merkez ve genişlik başlangıçlarını üretir.
from .fcm_init import initialize_fcm
# Ham tahminlerden regresyon ve sınıflandırma metriklerini hesaplayan yardımcı modül.
from .metrics import all_metrics
# Deney sonuçları ve varsa örnek görüntüler için grafik fonksiyonları.
from .plots import plot_all, plot_sample_images
# Rastgelelik kaynaklarını belirli bir seed ile başlatan yardımcı fonksiyon.
from .seed import set_seed
# Hibrit öğrenme (LSE + Adam) ve tek başına sonuç parametresi için LSE adımı.
from .train_hybrid import fit_hybrid, lse_step
# Binary WOA (Whale Optimization Algorithm): ikili maske ile özellik seçimi yapar.
from .woa import WOAResult, binary_woa
# GA: ANFIS parametre optimizasyonu, sonuç veri yapısı ve operatör sürüm bilgisi.
from .ga import GAResult, GA_OPERATOR_REVISION, run_ga


# 1. DENEY YAPILANDIRMASI
# Tüm hiperparametreleri tek bir nesnede tutmak, deneyleri aynı ayarlarla
# tekrarlamayı ve yöntemler arasında kontrollü karşılaştırma yapmayı kolaylaştırır.
# @dataclass otomatik olarak uygun bir __init__ oluşturur.
@dataclass
class ExperimentConfig:
    # Test oranı %30; kalan yaklaşık %70 eğitim verisi olarak kullanılır.
    test_size: float = 0.30
    # Hibrit ANFIS eğitimindeki epoch sayısı (varsayılan 1000).
    anfis_epochs: int = 1000
    # Adam öğrenme oranı: 1e-2 = 0.01; öncül parametre güncellemelerinin adım ölçeği.
    anfis_lr: float = 1e-2
    # Ridge katsayısı: LSE çözümünde L2 düzenlileştirme (1e-6) ile kararlılığa yardımcı olur.
    ridge: float = 1e-6
    # FCM bulanıklık katsayısı m: kümelere üyeliklerin ağırlıklandırılmasını belirler.
    fcm_m: float = 2.0
    # FCM yakınsama toleransı; algoritmanın durma ölçütüne iletilir.
    fcm_error: float = 1e-5
    # FCM için azami iterasyon sayısı.
    fcm_maxiter: int = 100
    # WOA popülasyonundaki aday özellik maskelerinin sayısı.
    woa_population_size: int = 20
    # WOA aramasının azami iterasyon sayısı.
    woa_max_iter: int = 100
    # WOA değerlendirmesine iletilen KNN komşu sayısı (k=5).
    woa_knn_k: int = 5
    # İsteğe bağlı veri seti -> seçilecek özellik sayısı eşlemesi; None ise sayı burada zorlanmaz.
    woa_selected_features: dict[str, int] | None = None
    # GA ayarları (popülasyon, iterasyon, mutasyon vb.). default_factory her nesneye ayrı sözlük verir.
    ga_options: dict = field(default_factory=dict)
    # GA başlangıç modelinin kaynağı: hybrid veya fcm_lse; GA içindeki init seçeneğinden farklıdır.
    ga_initialization: str = "hybrid"
    # GA operatör modu: varsayılan karışım çaprazlaması ve Gauss mutasyonu (legacy).
    ga_operator_mode: str = "legacy_blend_gaussian"
    # İş akışı sürümü: değişen deney mantığı için önbellek kimliğine katılan etiket.
    pipeline_version: str = "baseline-v1"
    # Hesaplama cihazı: None ise CUDA mevcut olduğunda GPU, aksi halde CPU seçilir.
    device: str | None = None
    # True ise uygun önbellekler okunur; False ise aşamalar yeniden hesaplanır ve yine kaydedilebilir.
    resume: bool = True
    # True olduğunda deney grafikleri üretilir.
    make_plots: bool = True


# 2. WOA ÖNBELLEĞİNİ OKUMA
# Pahalı özellik seçimi işlemini aynı deney ayarlarıyla tekrar yapmak yerine
# önceden kaydedilmiş .npz sonucunu WOAResult nesnesine dönüştürür.
def _load_woa_cache(path: Path) -> WOAResult | None:
    # Dosya yoksa sonuç bulunamadığını None ile bildirir.
    if not path.exists():
        return None
    # NumPy arşivini pickle nesnelerine izin vermeden açar; beklenen alanlar sayısal dizilerdir.
    data = np.load(path, allow_pickle=False)
    # Sonuç nesnesi: mask seçilen sütunları gösteren boolean dizi; convergence
    # iterasyon geçmişi; n_selected seçilen özellik sayısı; best_fitness WOA
    # amaç fonksiyonu değeri; knn_val_acc KNN doğrulama doğruluğudur.
    # Saklanan tek elemanlı sayısal alanlar Python int/float türlerine çevrilir.
    return WOAResult(
        mask=data["mask"].astype(bool), convergence=data["convergence"],
        n_selected=int(data["n_selected"]), best_fitness=float(data["best_fitness"]),
        knn_val_acc=float(data["knn_val_acc"]),
    )


# WOA sonuçlarını daha sonraki çalıştırmalarda kullanmak üzere sıkıştırılmış NumPy arşivine yazar.
def _save_woa_cache(path: Path, result: WOAResult) -> None:
    # Üst klasörler yoksa oluştur; mevcut klasör nedeniyle hata verme.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Maskeyi, yakınsama eğrisini, özellik sayısını ve değerlendirme metriklerini aynı .npz dosyasında sakla.
    np.savez_compressed(path, mask=result.mask, convergence=result.convergence,
                        n_selected=result.n_selected, best_fitness=result.best_fitness,
                        knn_val_acc=result.knn_val_acc)


# 3. PERFORMANS SONUÇLARINI PAKETLEME
# ANFIS sürekli değer üretebilir. Sınıflandırma için kullanılan sınıf tahmini
# ile ham sayısal tahmin ayrı tutulur. Sınıfa dönüştürmenin ayrıntıları
# all_metrics fonksiyonuna aittir; bu modül dönüşümü doğrudan yapmaz.
def _metric_output(y_true: np.ndarray, prediction: np.ndarray, class_range: tuple[int, int]) -> dict:
    # Gerçek etiketler, ham tahminler ve sınıf kodu aralığından metrikleri elde et.
    metrics = all_metrics(y_true, prediction, class_range)
    # Dışa aktarma ve çizim fonksiyonlarının kullanacağı standart sonuç sözlüğü.
    return {
        # Gerçek etiketler (ground truth).
        "y_true": np.asarray(y_true),
        # Yuvarlanmamış/modelin doğrudan ürettiği sayısal tahminler.
        "y_pred_raw": np.asarray(prediction),
        # Metrik modülünün ürettiği sınıf kodu tahminleri.
        "y_pred_cls": metrics["y_pred_cls"],
        # Hesaplanan bütün performans ölçütlerini birlikte sakla.
        "metrics": metrics,
    }


# 4. ÖNBELLEK KİMLİĞİ (CACHE KEY)
# Eski bir deneyin sonucu farklı veri, seed veya hiperparametrelerle yanlışlıkla
# kullanılmasın diye ayarları ve veri içeriğini bir hash değerine bağlar.
# Bu kimlik tam bir çalışma ortamı parmak izi değildir: örneğin bağımlılık
# sürümleri ve kodun tamamı otomatik olarak hash içine katılmaz.
def _cache_key(
    dataset: str, seed: int, X: np.ndarray, y: np.ndarray, n_rules: int,
    config: ExperimentConfig, device: str, cache_tag: str = "main",
    feature_idx_override=None, ga_init_override: str | None = None,
) -> str:
    """Bind resumable checkpoints to data, split, and effective settings."""
    # Hesaplamayı etkileyen ayarları JSON ile serileştirilebilen tek bir sözlükte topla.
    settings = {
        # Veri seti adı, seed, girdi şekli ve bulanık kural sayısı.
        "dataset": dataset, "seed": int(seed), "shape": list(X.shape), "n_rules": int(n_rules),
        # Veri bölme oranı ve hibrit eğitim süresi.
        "test_size": config.test_size, "anfis_epochs": config.anfis_epochs,
        # Öğrenme oranı ve ridge katsayısı.
        "anfis_lr": config.anfis_lr, "ridge": config.ridge,
        # FCM ayarları: bulanıklık, tolerans, iterasyon.
        "fcm": [config.fcm_m, config.fcm_error, config.fcm_maxiter],
        # WOA ayarları: popülasyon, iterasyon, KNN komşu sayısı.
        "woa": [config.woa_population_size, config.woa_max_iter, config.woa_knn_k],
        # Veri setine özgü seçilecek özellik sayısı.
        "woa_selected_features": config.woa_selected_features,
        # GA seçenekleri ve hesaplama cihazı da kimliği etkiler.
        "ga_options": config.ga_options, "device": device,
        # GA için başlangıç modelinin hangi yöntemle elde edileceği.
        "ga_initialization": config.ga_initialization,
        # GA operatör modu.
        "ga_operator_mode": config.ga_operator_mode,
        # İş akışı sürüm etiketi.
        "pipeline_version": config.pipeline_version,
        # Farklı deney senaryolarının önbelleklerini ayırmak için ek etiket.
        "cache_tag": cache_tag,
        # Elle verilen özellik indekslerini listeye çevirerek kimliğe dahil et.
        "feature_idx_override": (None if feature_idx_override is None else np.asarray(feature_idx_override).tolist()),
        # GA popülasyon başlatma seçeneğinin varsa geçersiz kılınan değerini kaydet.
        "ga_init_override": ga_init_override,
    }
    # JSON anahtarlarını sıralamak, sözlük eklenme sırasına bağlı farklı hash
    # üretimini önler. UTF-8 baytları SHA-256 algoritmasına verilir.
    # default=str, doğrudan JSON uyumlu olmayan nesneler için metinsel dönüşüm sağlar.
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode("utf-8"))
    # X matrisini ardışık bellekte baytlar olarak hash içine ekle; yalnız şekil değil içerik de önemlidir.
    digest.update(np.ascontiguousarray(X).view(np.uint8))
    # Etiketler değiştiğinde de kimliğin değişmesini sağlamak için y içeriğini ekle.
    digest.update(np.ascontiguousarray(y).view(np.uint8))
    # 64 karakterlik SHA-256 hex özetinin ilk 12 karakterini kullan; kısa kimlik çakışma ihtimalini sıfırlamaz.
    return digest.hexdigest()[:12]


# 5. EĞİTİLMİŞ MODELİ DEĞERLENDİRME
# Parametre güncellemesi yapmadan verilen örneklerde tahmin üretir.
# forward_double, saklanan parametreleri kalıcı olarak değiştirmeden float64
# hesaplama yaparak sayısal yuvarlama etkisini azaltmaya yardımcı olur.
def _evaluate(model: ANFIS, X: torch.Tensor, y: np.ndarray, class_range: tuple[int, int]) -> dict:
    # Gradyan kaydını kapat: değerlendirmede geri yayılım gerekmiyor.
    with torch.no_grad():
        # Tahmini tensörden ayır, CPU belleğine taşı ve NumPy dizisine dönüştür.
        prediction = model.forward_double(X).detach().cpu().numpy()
    # Tahmin ve gerçek etiketleri ortak metrik formatına aktar.
    return _metric_output(y, prediction, class_range)


# 6. TEK VERİ SETİ / TEK SEED İÇİN TÜM DENEY AKIŞI
# Bu fonksiyon bir veri setindeki temel ANFIS ve ANFIS-GA modellerini
# aynı veri bölmesi ve aynı seçilmiş özellikler üzerinden karşılaştırır.
# dataset: veri seti adı (ör. DB1); X: özellik matrisi; y: sayısal sınıf kodları.
# results_dir: çıktı klasörü; seed: rastgelelik başlangıcı; n_rules: kural sayısı.
# config: eğitim ve optimizasyon ayarları; feature_idx_override: hazır özellikler.
# ga_init_override: GA içindeki popülasyon başlatma yöntemi (anfis/random).
# cache_tag: ana deney ve alternatif deneyleri ayıran önbellek etiketi.
# Çıktı: metrikleri, bölme indekslerini, yakınsama eğrilerini ve üyelik
# parametrelerini içeren bir sözlük.
def run_dataset(
    dataset: str,
    X: np.ndarray,
    y: np.ndarray,
    results_dir: str | Path,
    seed: int = 0,
    n_rules: int | None = None,
    config: ExperimentConfig | None = None,
    feature_idx_override: np.ndarray | None = None,
    ga_init_override: str | None = None,
    cache_tag: str = "main",
) -> dict:
    """Run one dataset/seed; X is a feature matrix, y its class-code vector."""
    # Yapılandırma verilmemişse varsayılan ayarları oluştur.
    config = config or ExperimentConfig()
    # Sonuç yolunu Path nesnesine dönüştür; klasörü oluştur.
    root = Path(results_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Girdi özelliklerini float32 sayısal diziye çevir (modelin varsayılan türüyle uyumlu).
    X = np.asarray(X, dtype=np.float32)
    # Etiketleri (N,) boyutunda tek vektöre indir.
    y = np.asarray(y).reshape(-1)
    # X iki boyutlu, y boş olmayan ve örnek sayısı X ile aynı olmalıdır.
    if X.ndim != 2 or len(X) != len(y) or not len(y):
        raise ValueError("X and y must be nonempty and row-aligned")
    # Kural sayısı belirtilmemişse DB1 için 3, diğer veri setleri için 2 kullan; bu kodun sabit tercihidir.
    if n_rules is None:
        n_rules = 3 if dataset == "DB1" else 2
    # GA başlangıç modelinin kaynağı yalnızca hibrit ANFIS veya FCM + LSE olabilir.
    if config.ga_initialization not in {"hybrid", "fcm_lse"}:
        raise ValueError("ga_initialization must be 'hybrid' or 'fcm_lse'")
    # Desteklenmeyen varsayılan çaprazlama/mutasyon modu varsa erken hata ver.
    if config.ga_operator_mode not in {"legacy_blend_gaussian", "paper_single_point"}:
        raise ValueError("Unsupported GA operator mode")
    # Seed ayarlayarak rastgele işlemlerin tekrar edilebilir olmasını destekle; tam deterministikliği tek başına garanti etmez.
    set_seed(seed)
    # Kullanıcı cihaz seçmişse onu kullan; aksi halde CUDA erişilebilirliğine göre GPU/CPU seç.
    device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    # 6.1. Eğitim/test ayrımı ve veri sızıntısının önlenmesi
    # Önce indeksleri ayır, sonra normalizasyon parametrelerini eğitim verisinden
    # elde et. Örneğin z-skor standardizasyonunda x_scaled=(x-mean_train)/scale_train.
    # Test verisinin kendi ortalama/ölçeği kullanılarak modele bilgi taşınmamalıdır.
    # Bölme ve ölçekleme işlemlerinin ayrıntıları data modülündedir.
    train_idx, test_idx = split_indices(y, seed=seed, test_size=config.test_size)
    X_scaled, mean, scale, _ = normalize_from_train(X, train_idx, test_idx)
    # Normalizasyon ortalama ve ölçek değerlerini .cache altında sakla. Bu dosya adı yalnız veri seti ve seed içerir.
    (root / ".cache").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / ".cache" / f"normalization_{dataset}_seed{seed}.npz", mean=mean, scale=scale)
    # İleri aşamalarda seçilecek bütün sütunları içeren eğitim özellikleri ve etiketleri.
    Xtr_all = X_scaled[train_idx]
    ytr = y[train_idx]
    # Ayrı test matrisi ve test etiketleri; optimizasyon için kullanılmamalıdır.
    Xte_all = X_scaled[test_idx]
    yte = y[test_idx]

    # Deney aşamalarının kayıtları için ortak gizli önbellek klasörü.
    cache_dir = root / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Veri içeriği, seed ve ayarlara bağlı önbellek anahtarını hesapla.
    cache_id = _cache_key(
        dataset, seed, X, y, n_rules, config, str(device), cache_tag,
        feature_idx_override, ga_init_override,
    )
    # 6.2. WOA İLE ÖZELLİK SEÇİMİ
    # İkili WOA, her aday çözümü D uzunluklu bir özellik maskesi olarak temsil eder.
    # True/1 sütunun kullanıldığını, False/0 dışarıda bırakıldığını ifade eder.
    # Bu aşamanın amacı uygun özellik alt kümesini aramaktır; ANFIS parametre
    # optimizasyonu olan GA ile aynı görev değildir. Fitness ayrıntıları woa modülündedir.
    if feature_idx_override is None:
        # WOA dosyasını veri seti, seed ve önbellek kimliğiyle adlandır.
        woa_cache = cache_dir / f"woa_{dataset}_seed{seed}_{cache_id}.npz"
        # resume açıksa eski sonucu yüklemeyi dene; değilse yeni sonuç hesaplanacak.
        woa_result = _load_woa_cache(woa_cache) if config.resume else None
        # Önceki sonuç bulunamazsa WOA çalıştır.
        if woa_result is None:
            # WOA fonksiyonuna yalnız Xtr_all ve ytr verilir. Eğitim/test indeksleri
            # ayrıca veri sızıntısı kontrolleri amacıyla iletilir.
            # KNN doğrulama skoru, WOA içindeki özellik değerlendirmesiyle ilişkilidir;
            # bu skor dışarıda tutulan test kümesinin ANFIS doğruluğu değildir.
            woa_result = binary_woa(
                Xtr_all, ytr, seed=seed,
                population_size=config.woa_population_size,
                max_iter=config.woa_max_iter,
                knn_k=config.woa_knn_k,
                # Veri setine özel hedef özellik sayısı varsa ilet; yoksa None gönder.
                n_selected=(config.woa_selected_features or {}).get(dataset),
                train_indices=train_idx, test_indices=test_idx,
            )
            # Bulunan maskeyi ve WOA sonuçlarını daha sonra yeniden kullanmak üzere sakla.
            _save_woa_cache(woa_cache, woa_result)
    # Özellik indeksleri dışarıdan sağlanmışsa WOA aramasını atla (örn. karşılaştırma/ablation deneyi).
    else:
        # İndeksleri int64 türünde düz vektöre çevir.
        feature_idx_override = np.asarray(feature_idx_override, dtype=np.int64).reshape(-1)
        # Boş liste, negatif indeks ve D sınırını aşan indeksleri reddet.
        if not len(feature_idx_override) or np.any(feature_idx_override < 0) or np.any(feature_idx_override >= X.shape[1]):
            raise ValueError("feature_idx_override must contain valid feature indices")
        # Aynı özelliğin iki kez verilmesine izin verme.
        if len(np.unique(feature_idx_override)) != len(feature_idx_override):
            raise ValueError("feature_idx_override cannot contain duplicates")
        # D adet False değer içeren maske oluştur ve seçilmiş indeksleri True yap.
        override_mask = np.zeros(X.shape[1], dtype=bool)
        override_mask[feature_idx_override] = True
        # WOA çalışmadığından yakınsama boş, fitness ve KNN skoru NaN olarak kaydedilir.
        woa_result = WOAResult(override_mask, np.empty(0), len(feature_idx_override), float("nan"), float("nan"))
    # Önbellek veya dış maske veri matrisinin sütun sayısına uymalıdır.
    if woa_result.mask.shape != (X.shape[1],):
        raise ValueError("Cached WOA mask does not match feature dimensionality")
    # True olan konumları artan indeks sırasıyla çıkar. Dışarıdan verilen sıra burada korunmaz.
    feature_idx = np.flatnonzero(woa_result.mask)
    # Sıfır özellikli bir ANFIS modeli kurulmasını engelle.
    if not len(feature_idx):
        raise RuntimeError("WOA returned an empty feature mask; refusing to run ANFIS")
    # Eğitim ve test matrislerine aynı sütun seçimini uygula; boyutları (N_train,d), (N_test,d) olur.
    Xtr = Xtr_all[:, feature_idx]
    Xte = Xte_all[:, feature_idx]

    # 6.3. FCM İLE BULANIK ÜYELİK FONKSİYONLARININ BAŞLATILMASI
    # FCM, örneklerin farklı kümelere farklı üyelik dereceleriyle ait olmasına
    # izin veren bulanık kümeleme yöntemidir. initialize_fcm, eğitim girdileri
    # ve hedeflerinden başlangıç merkezlerini (c) ve genişliklerini (sigma) üretir.
    # Gauss üyelik fonksiyonu: mu(x)=exp(-(x-c)^2/(2*sigma^2)).
    # c fonksiyonun merkezini, sigma ise genişliğini belirler.
    # Her iki çıktı R kural ve d özellik için (R,d) boyutundadır.
    # Test verisi FCM'ye girdi olarak verilmez; indeksler kontrol amacıyla iletilir.
    c_before, sigma_before = initialize_fcm(
        Xtr, ytr, n_rules=n_rules, seed=seed, m=config.fcm_m,
        error=config.fcm_error, maxiter=config.fcm_maxiter,
        train_indices=train_idx, test_indices=test_idx,
    )
    # FCM başlangıç değerlerinden ANFIS nesnesini kur ve hesaplama cihazına taşı.
    model = ANFIS(c_before, sigma_before).to(device)
    # Hibrit eğitim sonucunun kaydedileceği dosya yolunu belirle.
    hybrid_cache = cache_dir / f"hybrid_{dataset}_seed{seed}_{cache_id}.npz"
    # 6.4. HİBRİT ANFIS EĞİTİMİ VEYA ÖNBELLEKTEN DEVAM
    # Burada resume, tamamlanmış aşamanın sonucunu yeniden kullanır; epoch
    # ortasında optimizer durumundan eğitim sürdürme mekanizması değildir.
    if config.resume and hybrid_cache.exists():
        # Daha önce kaydedilmiş model parametreleri ve eğitim eğrisini oku.
        cached = np.load(hybrid_cache, allow_pickle=False)
        # Parametre kopyalama bir öğrenme işlemi olmadığı için gradyan kaydını kapat.
        with torch.no_grad():
            # Gauss merkezlerini yükle.
            model.c.copy_(torch.as_tensor(cached["c"], device=device))
            # Pozitif genişliği temsil etmek için saklanan log(sigma) parametrelerini yükle.
            model.logsig.copy_(torch.as_tensor(cached["logsig"], device=device))
            # Sugeno sonuç fonksiyonlarının P katsayılarını yükle.
            model.P.copy_(torch.as_tensor(cached["P"], device=device))
        # Ayrı epoch/train_rmse/test_rmse dizilerinden her epoch için sözlükleri yeniden oluştur.
        curve = [{"epoch": int(e), "train_rmse": float(tr), "test_rmse": float(te)}
                 for e, tr, te in zip(cached["epoch"], cached["train_rmse"], cached["test_rmse"])]
    # Geçerli bir kayıt yoksa hibrit öğrenmeyi baştan çalıştır.
    else:
        # fit_hybrid iki aşamalı eğitim uygular: öncül parametreler sabitken
        # LSE ile sonuç katsayıları P çözülür; sonra Adam ile c ve logsig güncellenir.
        # Birinci dereceden Sugeno kuralı: f_r(x)=p_r0*x0+...+p_r(d-1)*x(d-1)+bias.
        # Model çıktısı, normalize edilmiş kural ağırlıklarıyla sonuçların toplamıdır.
        # Xte/yte, fit_hybrid fonksiyonuna son epoch değerlendirmesi için iletilir;
        # bu çağrının eğitim/test ayrımını koruması ilgili fonksiyonun davranışına bağlıdır.
        model, curve = fit_hybrid(
            model, torch.as_tensor(Xtr, device=device), torch.as_tensor(ytr, dtype=torch.float32, device=device),
            torch.as_tensor(Xte, device=device), torch.as_tensor(yte, dtype=torch.float32, device=device),
            epochs=config.anfis_epochs, lr=config.anfis_lr, ridge=config.ridge,
        )
        # Eğitilmiş parametreleri ve epoch geçmişini sıkıştırılmış dosyada sakla.
        np.savez_compressed(
            # detach gradyan bağlantısını ayırır; cpu().numpy() NumPy arşivine uygun dizi üretir.
            hybrid_cache, c=model.c.detach().cpu().numpy(), logsig=model.logsig.detach().cpu().numpy(),
            P=model.P.detach().cpu().numpy(), epoch=[r["epoch"] for r in curve],
            train_rmse=[r["train_rmse"] for r in curve], test_rmse=[r["test_rmse"] for r in curve],
        )
    # Seçilen eğitim ve test özelliklerini değerlendirme/GA için float32 tensörlere çevir.
    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    Xte_t = torch.as_tensor(Xte, dtype=torch.float32, device=device)
    # Sınıf kodlarının alt/üst sınırını bütün y dizisinden al.
    # Bu değer metrik/sınıfa dönüştürme işlemlerine iletilir, GA fitness hesabına
    # verilmez. Sınıf sınırlarının eğitimden değil tüm etiketlerden alındığı not edilmelidir.
    class_range = (int(np.min(y)), int(np.max(y)))
    # Temel hibrit ANFIS modelini hem eğitim hem test kümesinde ayrı değerlendir.
    anfis_outputs = {
        "train": _evaluate(model, Xtr_t, ytr, class_range),
        "test": _evaluate(model, Xte_t, yte, class_range),
    }

    # 6.5. GA BAŞLANGIÇ MODELİNİN HAZIRLANMASI
    # GA, ANFIS'in c, logsig ve P parametrelerini gerçek sayılı kromozom olarak
    # optimize eder. Temel ANFIS sonucunu korumak için ayrı bir ga_model kurulur.
    # flatten ile mevcut parametrelerin bağımsız NumPy kopyasını al.
    anfis_state = flatten(model).detach().cpu().numpy().copy()
    # hybrid modu: GA başlangıcı tamamen eğitilmiş ANFIS parametrelerinden oluşturulur.
    if config.ga_initialization == "hybrid":
        # ANFIS yapıcısı sigma beklediği için logsig değerini exp ile pozitif genişliğe dönüştür.
        ga_model = ANFIS(model.c.detach().cpu(), torch.exp(model.logsig.detach().cpu())).to(device)
        # c, logsig ve P değerlerinin tümünü kromozomdan kopyala; yalnız merkez/genişlik yeterli değildir.
        load_flattened(ga_model, anfis_state)
    # fcm_lse modu: GA, hibrit eğitimin sonunda elde edilen öncül parametreleri
    # kullanmaz. FCM merkez/genişliklerini alır, sonuç katsayılarını bir LSE adımı
    # ile belirler. Bu modun makaleyle birebir uygunluğu burada ayrıca doğrulanmaz.
    else:
        # Paper-aligned mode starts from training-only FCM premise parameters.
        # One consequent LSE solve supplies a finite, data-informed chromosome;
        # it does not run the hybrid premise-parameter training used by ANFIS.
        # FCM başlangıç değerleriyle yeni, bağımsız ANFIS modeli oluştur.
        ga_model = ANFIS(c_before, sigma_before).to(device)
        # Yalnız eğitim tensörleri üzerinden P katsayıları için bir LSE çözümü yap.
        lse_step(ga_model, Xtr_t, torch.as_tensor(ytr, dtype=torch.float32, device=device), ridge=config.ridge)
    # GA araması başlamadan önce tek başlangıç kromozomunun eğitim RMSE'sini ölç.
    # RMSE = sqrt(mean((tahmin - gerçek)^2)); daha düşük değer daha iyi uyumu gösterir.
    # Bu skor, GA'nın oluşturduğu ilk popülasyonun en iyi skoruyla aynı olmak zorunda değildir.
    ga_start_train_rmse = float(rmse_batch(
        flatten(ga_model), Xtr_t,
        torch.as_tensor(ytr, dtype=torch.float32, device=device),
        n_rules=ga_model.n_rules,
        # Toplu fitness değerlendirmesi için parça büyüklüğünü ayarlardan al; varsayılan 8.
        chunk_size=int(config.ga_options.get("chunk_size", 8)),
    )[0].detach().cpu())
    # GA seçeneklerini kopyala; config nesnesindeki sözlüğü doğrudan değiştirme.
    ga_options = dict(config.ga_options)
    # Varsa GA popülasyon başlatma seçeneğini özel deney değerine ayarla (anfis/random).
    if ga_init_override is not None:
        ga_options["init"] = ga_init_override
    # ga_options içinde operatör belirtilmemişse config varsayılanını kullan; varsa mevcut değer önceliklidir.
    ga_options.setdefault("operator_mode", config.ga_operator_mode)
    effective_operator_mode = ga_options["operator_mode"]
    # Etkin operatör moduna göre sürüm etiketi seç. Değişen GA operatörleri eski sonuçlarla karışmasın.
    ga_revision = (
        GA_OPERATOR_REVISION if effective_operator_mode == "paper_single_point" else "legacy"
    )
    # Keep WOA and hybrid caches reusable, but never resume a GA checkpoint
    # produced by a different mutation flow.
    # GA önbelleği diğer aşamalardan ayrı dosyadır; adı operatör revizyonunu da içerir.
    ga_cache = cache_dir / f"ga_{dataset}_seed{seed}_{cache_id}_{ga_revision}.npz"
    # resume açık ve uyumlu GA dosyası varsa yeni optimizasyon yapmadan yükle.
    if config.resume and ga_cache.exists():
        cached = np.load(ga_cache, allow_pickle=False)
        # Eski arşivlerde initial_train_rmse yoksa başlangıç modelinin skorunu geriye uyumluluk için kullan.
        initial_train_rmse = (float(cached["initial_train_rmse"])
                              if "initial_train_rmse" in cached.files else ga_start_train_rmse)
        # Kayıtlı en iyi kromozom, yakınsama, nihai ve ilk popülasyon RMSE değerlerinden GAResult oluştur.
        ga_result = GAResult(
            cached["theta"], cached["convergence"], float(cached["best_train_rmse"]),
            initial_train_rmse,
        )
        # En iyi kromozomu GA modeline geri yükle; aksi halde değerlendirme başlangıç modelinde yapılırdı.
        load_flattened(ga_model, ga_result.theta)
    # Önbellek yoksa gerçek genetik algoritma aramasını çalıştır.
    else:
        # GA'ya yalnız eğitim özellikleri ve etiketleri iletilir. run_ga içinde
        # seçim, çaprazlama, mutasyon ve elitizm ile eğitim RMSE'si düşürülmeye çalışılır.
        # Test kümesi GA adaylarını seçmek için kullanılmaz. Bu işlem test başarısının
        # mutlaka artacağını veya küresel optimum bulunacağını garanti etmez.
        ga_result = run_ga(ga_model, Xtr_t, torch.as_tensor(ytr, dtype=torch.float32, device=device),
                           seed=seed, **ga_options)
        # GA sonucunun en iyi kromozomunu, yakınsama eğrisini ve RMSE özetlerini kaydet.
        np.savez_compressed(ga_cache, theta=ga_result.theta, convergence=ga_result.convergence,
                            best_train_rmse=ga_result.best_train_rmse,
                            initial_train_rmse=ga_result.initial_train_rmse)
    # Optimize edilmiş ANFIS-GA modelinin eğitim/test performansını ayrı ayrı ölç.
    ga_outputs = {
        "train": _evaluate(ga_model, Xtr_t, ytr, class_range),
        "test": _evaluate(ga_model, Xte_t, yte, class_range),
    }

    # 6.6. DENEY SONUCUNU TEK SÖZLÜKTE TOPLAMA
    # Bu sözlük raporlama, grafik üretimi ve veri setleri/seed'ler arası
    # karşılaştırma için standart bir sonuç paketi görevi görür.
    run = {
        # Deney kimliği ve tüm etiketlerin bağımsız kopyası.
        "dataset": dataset, "seed": seed, "all_y": y.copy(),
        # Sınıf kodları ile yeniden inceleme için kullanılan eğitim/test indeksleri.
        "class_labels": np.unique(y).tolist(), "train_idx": train_idx, "test_idx": test_idx,
        # Seçilen özellik ve bulanık kural sayısı.
        "n_features": int(len(feature_idx)), "n_rules": int(n_rules),
        # ANFIS parametre sayısı ve seçilen özelliklerin orijinal sütun indeksleri.
        "n_params": int(model.n_params), "feature_idx": feature_idx,
        # Ayrıntılı WOA sonucu.
        "woa": woa_result,
        # WOA özet metrikleri: özellik sayısı, amaç fonksiyonu ve KNN doğrulama doğruluğu.
        "woa_summary": {"n_selected": woa_result.n_selected, "best_fitness": woa_result.best_fitness,
                        "knn_val_acc": woa_result.knn_val_acc},
        # Temel model ve GA modelinin eğitim/test sonuçları; hibrit eğitim eğrisi.
        "anfis": anfis_outputs, "ga": ga_outputs, "anfis_curve": curve,
        # GA boyunca en iyi eğitim hatasının geçmişi.
        "ga_curve": ga_result.convergence,
        # GA öncesi tek modelin eğitim RMSE değeri.
        "ga_start_train_rmse": ga_start_train_rmse,
        # İlk GA popülasyonundaki en iyi eğitim RMSE değeri (önbellek fallback durumu hariç).
        "ga_initial_train_rmse": ga_result.initial_train_rmse,
        # GA sonunda bulunan en iyi eğitim RMSE değeri.
        "ga_final_train_rmse": ga_result.best_train_rmse,
        # Kullanılan genetik operatör revizyonu.
        "ga_operator_revision": ga_revision,
        # FCM başlangıç merkezleri ve genişlikleri.
        "c_before": c_before, "sigma_before": sigma_before,
        # GA sonrası merkez parametreleri; grafik ve karşılaştırmalar için NumPy dizisi.
        "c_after": ga_model.c.detach().cpu().numpy(),
        # GA sonrası sigma: exp(logsig); burada ileri hesaplamadaki clamp işlemi uygulanmaz.
        "sigma_after": torch.exp(ga_model.logsig).detach().cpu().numpy(),
    }
    # Tamamlanan tek deneyin sonuç paketini çağırana döndür.
    return run


# 7. ÖNCEDEN KAYDEDİLMİŞ METRİKLERİ OKUMA
# CSV okuyucusu her değeri metin olarak döndürür. Sayısal alanları uygun
# Python türlerine dönüştürmek daha sonraki istatistiksel hesaplar için gereklidir.
def _read_metric_rows(path: Path) -> list[dict]:
    # Tablo bulunmuyorsa boş liste döndür.
    if not path.exists():
        return []
    # UTF-8 CSV dosyasını aç, başlıkları sözlük anahtarları olarak kullan.
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    # Başlık dışında kayıt yoksa boş liste döndür.
    if not rows:
        return []
    # Türü dönüştürülen kayıtları toplamak için liste.
    typed = []
    for row in rows:
        # Orijinal CSV satırından bağımsız sözlük oluştur.
        item = dict(row)
        # Seed, özellik/kural/parametre sayıları tam sayı olmalıdır.
        for key in ("seed", "n_features", "n_rules", "n_params"):
            item[key] = int(item[key])
        # Sayısal metrikleri float türüne çevir: MSE (ortalama kare hata), RMSE
        # (karekök ortalama kare hata), STD (standart sapma alanı), R2 (belirleme katsayısı),
        # accuracy (doğruluk), precision/recall/f1_macro (sınıf bazlı ölçütlerin makro ortalamaları).
        # STD'nin hangi değerlerden hesaplandığı metrics modülüne bağlıdır.
        for key in ("MSE", "RMSE", "STD", "R2", "accuracy", "precision_macro", "recall_macro", "f1_macro"):
            item[key] = float(item[key])
        # Dönüştürülen kaydı ekle.
        typed.append(item)
    return typed


# 8. ÇOKLU VERİ SETİ VE ÇOKLU SEED DENEYLERİNİ YÖNETME
# run_dataset tek bir deney yaparken run_experiments tüm veri seti/seed
# kombinasyonlarını dolaşır. Varsayılan 5 seed, tek bölmeye bağlı sonucu
# azaltıp performansın farklı bölmelerde nasıl değiştiğini incelemeyi sağlar.
# datasets: ad -> (X,y); rules: ad -> kural sayısı; config: ortak hiperparametreler.
# metadata_config: raporlanacak ek ayarlar; expected_counts: beklenen sınıf sayıları;
# sample_images: isteğe bağlı örnek görüntüler veya (görüntüler, etiketler) çifti.
# Çıktı: bu çağrıda tamamlanan deneylerin sonuç sözlükleri listesi.
def run_experiments(
    datasets: dict[str, tuple[np.ndarray, np.ndarray]],
    results_dir: str | Path,
    seeds=(0, 1, 2, 3, 4),
    rules: dict[str, int] | None = None,
    config: ExperimentConfig | None = None,
    metadata_config: dict | None = None,
    expected_counts: dict[str, dict[int, int]] | None = None,
    sample_images: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    """Run requested dataset/seed pairs, export contract tables, and plots."""
    # Yapılandırma verilmediyse varsayılanı kullan.
    config = config or ExperimentConfig()
    # Seed dizisini tam sayılardan oluşan tuple olarak sabitle.
    seeds = tuple(int(seed) for seed in seeds)
    # Hiç seed verilmemişse çalıştırılacak deney bulunmadığından hata ver.
    if not seeds:
        raise ValueError("At least one seed is required")
    # Çıktı kökü ve sonuçları tutacak iki liste: ayrıntılı deneyler ve tablo satırları.
    root = Path(results_dir)
    runs, metric_rows = [], []
    # Veri seti bilgilerini tutan data_summary.json dosyasının yolu.
    summary_path = root / "data_summary.json"
    # Var olan veri özetini yeniden kullanarak veri yükleyicinin kaydettiği ek bilgileri koru.
    if summary_path.exists():
        # Bozuk JSON ya da dosya okuma hatası varsa boş özetle başla.
        try:
            data_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            data_summary = {}
    # Önceden kayıt yoksa yeni özet oluştur.
    else:
        data_summary = {}
    # datasets anahtarı yoksa oluştur; varsa mevcut içeriğini koru.
    data_summary.setdefault("datasets", {})
    # İstenen tüm veri setlerini sırayla işle.
    for dataset in datasets:
        # X ve y çiftini al ve NumPy dizilerine dönüştür.
        X, y = datasets[dataset]
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1)
        # 8.1. VERİ SETİ BÜTÜNLÜĞÜNÜ KONTROL ETME
        # np.unique(..., return_counts=True), benzersiz sınıf kodlarını ve frekanslarını
        # verir. zip ile eşleştirip {sınıf: örnek sayısı} sözlüğüne dönüştür.
        observed = {int(label): int(count) for label, count in zip(*np.unique(y, return_counts=True))}
        # Bu veri seti için beklenen sınıf frekansları tanımlıysa al.
        expected = (expected_counts or {}).get(dataset)
        # Her beklenen sınıfta fark = gözlenen - beklenen; eksik sınıf için gözlenen 0 kabul edilir.
        deviations = ({int(label): observed.get(int(label), 0) - int(count)
                       for label, count in expected.items()} if expected is not None else None)
        # Beklenen listeye dahil olmayan fakat veride görülen sınıfları da sapma olarak kaydet.
        if expected is not None:
            for label, count in observed.items():
                if label not in expected:
                    deviations[label] = count
            # Tüm farklar sıfır ve her beklenen sınıf gözlenmişse eşleşme başarılıdır.
            counts_match = not any(value != 0 for value in deviations.values()) and not any(
                int(label) not in observed for label in expected
            )
        # Beklenen sayılar verilmemişse doğrulama yapılmadığını None ile göster.
        else:
            counts_match = None
        # Yalnız doğrulama yapılmış ve uyuşmazlık bulunmuşsa mismatch True olur.
        mismatch = (not counts_match) if counts_match is not None else False
        # Persist exact split sizes and class counts per seed, while preserving
        # dataset discovery details written by the data loaders.
        # 8.2. HER SEED İÇİN EĞİTİM/TEST BÖLMESİNİ BELGELEME
        # Aynı split_indices fonksiyonu ve ayarlar, deneyde kullanılacak bölmeleri
        # önceden özetlemeye yarar. Bu bölüm model eğitmez; yalnız dağılım bilgisi toplar.
        split_details = {}
        # Her seed için ayrı bölme indeksleri üret.
        for split_seed in seeds:
            split_train, split_test = split_indices(y, seed=split_seed, test_size=config.test_size)
            # Eğitim alt kümesinde sınıf frekanslarını hesapla.
            train_counts = {int(label): int(count) for label, count in zip(
                *np.unique(y[split_train], return_counts=True)
            )}
            # Test alt kümesinde sınıf frekanslarını hesapla.
            test_counts = {int(label): int(count) for label, count in zip(
                *np.unique(y[split_test], return_counts=True)
            )}
            # Seed bazında toplam örnek sayıları ve sınıf dağılımlarını kaydet; JSON anahtarları metindir.
            split_details[str(split_seed)] = {
                "train_size": int(len(split_train)), "test_size": int(len(split_test)),
                "train_class_counts": {str(k): v for k, v in train_counts.items()},
                "test_class_counts": {str(k): v for k, v in test_counts.items()},
            }
        # İlk seed bölmesi genel özetin üst düzey eğitim/test sayıları için referans alınır.
        first_split = split_details[str(seeds[0])]
        # Mevcut veri seti özetini kopyala; daha önce yazılmış ek alanları koru.
        dataset_summary = dict(data_summary["datasets"].get(dataset, {}))
        # Yeni sayım ve bölme bilgileriyle veri seti özetini güncelle.
        dataset_summary.update({
            # Toplam örnek sayısı ve özellik seçimi öncesi sütun sayısı.
            "n_samples": int(len(y)), "n_features": int(X.shape[1]),
            # Gözlenen sınıf frekansları.
            "class_counts_observed": {str(k): v for k, v in observed.items()},
            # Beklenen frekanslar (tanımlanmamışsa None).
            "class_counts_expected": ({str(k): int(v) for k, v in expected.items()} if expected is not None else None),
            # Beklenen ve gözlenen frekanslar arasındaki sapmalar.
            "class_count_deviation": ({str(k): int(v) for k, v in deviations.items()} if deviations is not None else None),
            # Sınıf sayısı doğrulama durumu.
            "class_counts_match": counts_match,
            # Üst düzey bölme özetinin hangi seed değerine ait olduğu.
            "split_seed": int(seeds[0]),
            # İlk seed için eğitim/test örnek sayıları.
            "train_size": first_split["train_size"], "test_size": first_split["test_size"],
            # Bütün seed bölmelerinin ayrıntıları.
            "splits_by_seed": split_details,
        })
        # Güncellenen veri seti özetini ana sözlüğe ekle.
        data_summary["datasets"][dataset] = dataset_summary
        # Çıktı klasörünü oluştur ve özet dosyasını okunabilir JSON biçiminde yaz.
        root.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(data_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        # Uyuşmazlık varsa özet dosyasını saklayarak deneyleri durdur; hatalı veriyle eğitim yapma.
        if mismatch:
            root.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(data_summary, indent=2), encoding="utf-8")
            raise ValueError(f"Observed class counts for {dataset} differ from expected counts; see data_summary.json")
        # 8.3. DENEYLERİ ÇALIŞTIR VE ARA SONUÇLARI KAYDET
        # Her seed için aynı iş akışı uygulanır. Bir deney tamamlandığında hemen
        # çıktı üretildiği için uzun deneyler kesilse bile tamamlanmış aşamalar
        # ve sonuç tabloları daha sonra kullanılabilir.
        for seed in seeds:
            # Veri setine özel kural sayısı varsa kullan; yoksa run_dataset varsayılanına bırak.
            run = run_dataset(dataset, X, y, root, seed=seed,
                              n_rules=(rules or {}).get(dataset), config=config)
            # Tamamlanan deneyin ayrıntılı sonucunu bellekteki listeye ekle.
            runs.append(run)
            # Tek deneye ait çıktıları dışa aktar; dönen metrik satırlarını genel listeye ekle.
            new_rows = export_run(run, root)
            metric_rows.extend(new_rows)
            # Bu çağrıda tamamlanan deneylerin WOA özetlerini oluştur.
            woa_rows = []
            for completed in runs:
                woa_rows.append({"dataset": completed["dataset"], "seed": completed["seed"], **completed["woa_summary"]})
            # Merge existing seeds so a resumed multi-seed run does not erase completed results.
            # Önceki metrik tablosunu oku ve yeni sonuçlarla birleştir.
            # Benzersiz anahtar (dataset, model, split, seed) olduğundan aynı kombinasyon
            # tekrar çalışırsa güncel kayıt eski kaydı değiştirir. Farklı config veya
            # pipeline sürümleri bu anahtarın parçası değildir; aynı sonuç klasöründe
            # ayrı ayarlarla yapılan deneyler birbirinin tablo satırlarını değiştirebilir.
            previous = _read_metric_rows(root / "metrics" / "metrics_all.csv")
            # Eski kayıtları bileşik anahtara göre indeksle.
            merged = {(r["dataset"], r["model"], r["split"], r["seed"]): r for r in previous}
            # Yeni kayıtları aynı anahtarla ekle veya güncelle.
            for row in metric_rows:
                merged[(row["dataset"], row["model"], row["split"], row["seed"])] = row
            # Birleştirilmiş sözlüğün kayıtlarını tekrar liste biçimine dönüştür.
            metric_rows = list(merged.values())
            # WOA özet CSV dosyası için de benzer birleştirme işlemi uygula.
            old_woa_path = root / "woa" / "woa_summary.csv"
            # WOA kayıtları için anahtar -> satır sözlüğü oluştur.
            woa_map = {}
            # Mevcut WOA tablosu varsa önceki sonuçları oku.
            if old_woa_path.exists():
                with old_woa_path.open(newline="", encoding="utf-8") as file:
                    # CSV metin alanlarını doğru sayısal türlere dönüştür.
                    for old in csv.DictReader(file):
                        old_row = {"dataset": old["dataset"], "seed": int(old["seed"]),
                                   "n_selected": int(old["n_selected"]),
                                   "best_fitness": float(old["best_fitness"]),
                                   "knn_val_acc": float(old["knn_val_acc"])}
                        # WOA satırının benzersiz anahtarı (dataset, seed); model/split alanı gerekmez.
                        woa_map[(old_row["dataset"], old_row["seed"])] = old_row
            # Current results must override older rows for the same dataset/seed.
            # Yeni WOA sonuçları aynı veri seti ve seed için eski kayıtların üzerine yazılır.
            for current in woa_rows:
                woa_map[(current["dataset"], int(current["seed"]))] = current
            # Birleştirilmiş metrikleri ve WOA kayıtlarını dışa aktarma modülüne gönder.
            export_aggregates(metric_rows, root, list(woa_map.values()))
            # 8.4. GRAFİKLERİN OLUŞTURULMASI
            # make_plots kapalıysa grafik üretme. plot_all'a bu çağrıda tamamlanan
            # runs listesi verilir; eski CSV kayıtlarından tüm eski model grafikleri
            # burada yeniden oluşturulmaz.
            if config.make_plots:
                plot_all(runs, root)
                # Mevcut veri seti için örnek görüntüler sağlandıysa onları da çiz.
                if sample_images and dataset in sample_images:
                    sample_item = sample_images[dataset]
                    # İki elemanlı tuple verilmişse görüntüler ve onlara özel etiketleri kullan.
                    if isinstance(sample_item, tuple) and len(sample_item) == 2:
                        sample_x, sample_y = sample_item
                    # Yalnız görüntü dizisi verilmişse veri setinin y etiketlerini kullan.
                    else:
                        sample_x, sample_y = sample_item, y
                    # Seed ile örnek görüntü çizimini oluştur.
                    plot_sample_images(sample_x, sample_y, root, seed=seed)
    # 8.5. DENEY METADATA BİLGİLERİNİ DIŞA AKTARMA
    # Metadata, çalıştırmanın nasıl yapılandırıldığını belgeleyerek deneyin
    # tekrar incelenmesini kolaylaştırır. Yalnız metadata_config verilirse yazılır.
    if metadata_config is not None:
        # Kullanıcının asıl metadata sözlüğünü değiştirmemek için kopyasını al.
        metadata_config = dict(metadata_config)
        # GA alt sözlüğünü de ayrı kopyala.
        ga_metadata = dict(metadata_config.get("ga", {}))
        # GA seçeneklerindeki operatör ayarı varsa config varsayılanına üstün gelir.
        effective_operator_mode = config.ga_options.get("operator_mode", config.ga_operator_mode)
        # Operatör revizyonu yoksa etkin moda göre ekle; setdefault mevcut değeri değiştirmez.
        ga_metadata.setdefault(
            "operator_revision",
            GA_OPERATOR_REVISION if effective_operator_mode == "paper_single_point" else "legacy",
        )
        # GA metadata alanını güncelle ve veri özetiyle birlikte dışa aktar.
        metadata_config["ga"] = ga_metadata
        export_metadata(root, metadata_config, data_summary, "")
    # Bu çağrıda yürütülen bütün deneylerin ayrıntılı sonuç listesini döndür.
    return runs

