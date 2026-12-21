# =============================================================================
# ANFIS PARAMETRELERİNİN GENETİK ALGORİTMA (GA) İLE OPTİMİZASYONU
# =============================================================================
# Bu modül, ANFIS modelinin parametrelerini gerçek sayılı kromozomlarla temsil
# eder ve eğitim verisi üzerindeki RMSE değerini en aza indirmeye çalışır.
#
# Gösterim: R = bulanık kural sayısı, D = girdi özelliği sayısı,
# N = eğitim örneği sayısı, K = değerlendirilen kromozom sayısı.
# Kromozom: theta = [c.ravel(), logsig.ravel(), P.ravel()]
# c (R,D): Gauss üyelik fonksiyonlarının merkezleri.
# logsig (R,D): genişliklerin doğal logaritması; sigma = exp(logsig).
# P (R,D+1): birinci dereceden Sugeno sonuç katsayıları ve sabit terim.
# Toplam gen sayısı L = 2*R*D + R*(D+1) = R*(3*D+1).
# Örneğin R=5, D=4 ise L=65 gerçek sayılı gen vardır.
#
# GA, gradyan hesaplamadan aday modelleri karşılaştırır; bulanık üyelik
# derecelerinin ve kural çıktılarının hesaplanması anfis.py dosyasındadır.
# Burada hem öncül hem de sonuç parametreleri birlikte optimize edilir.
# Amaç: RMSE = sqrt(sum((y_tahmin - y_gerçek)^2)/N).
# Küçük RMSE daha iyi aday demektir. Test verisi bu fonksiyona verilmez.
#
# Genel akış: başlangıç popülasyonu -> RMSE -> rulet seçimi -> çaprazlama
# -> mutasyon -> aday havuzu -> elitist seçim -> yeni nesil -> en iyi model.
# İki operatör modu vardır; varsayılan eski proje yöntemidir. Makaledeki
# operatörleri hedefleyen mod ayrıca açıkça seçilmelidir.
# =============================================================================
"""Real-valued genetic algorithm for ANFIS chromosome optimization."""

# Tip açıklamalarının ileri referanslar dahil ertelenerek yorumlanmasını sağlar.
from __future__ import annotations

# Sonuçları isimlendirilmiş alanlarla taşıyan veri sınıfını oluşturmak için.
from dataclasses import dataclass

# NumPy: popülasyon, rastgele sayı üretimi, seçim ve istatistik işlemleri.
import numpy as np
# PyTorch: ANFIS tensörleri ve CPU/GPU üzerinde toplu hata hesaplaması.
import torch

# ANFIS modeli, parametreleri vektörleştirme/geri yükleme ve toplu RMSE araçları.
from .anfis import ANFIS, flatten, load_flattened, rmse_batch


# Operatör revizyonunu tanımlayan sürüm etiketi; tek başına modu seçmez.
GA_OPERATOR_REVISION = "paper-single-point-offspring-mutation-v1"


# frozen=True: sonuç nesnesinin alanlarına yeniden atama yapılamaz.
# Ancak içindeki NumPy dizileri ve liste derin anlamda değişmez değildir.
@dataclass(frozen=True)
class GAResult:
    # Bulunan en iyi kromozom; boyut (L,).
    theta: np.ndarray
    # Her neslin en düşük eğitim RMSE değeri; boyut (maxit,).
    convergence: np.ndarray
    # Son popülasyondaki en düşük eğitim RMSE değeri.
    best_train_rmse: float
    # Başlangıç popülasyonunun en düşük RMSE değeri (yalnızca temel modelinki değil).
    initial_train_rmse: float
    # İsteğe bağlı nesil tanılama kayıtları; kapalıysa None.
    diagnostic_rows: list[dict] | None = None


# Her parametre bloğu için arama uzayının alt ve üst sınırlarını oluşturur.
# Sınırlar başlangıç modelinden türetilir; her blok kendi değer aralığını kullanır.
def _parameter_bounds(theta: np.ndarray, n_rules: int, n_features: int) -> tuple[np.ndarray, np.ndarray]:
    # Merkez bloğunda her kural-özellik çifti için bir gen bulunur: R*D.
    center_size = n_rules * n_features
    # Her kuralın D eğim katsayısı ve bir sabit terimi bulunur: R*(D+1).
    consequent_size = n_rules * (n_features + 1)
    # Kromozomu merkez, log-sigma ve Sugeno sonuç katsayıları olarak üçe ayır.
    # İlk iki blok aynı uzunluktadır; üçüncü blok sabit terimleri de içerir.
    blocks = [theta[:center_size], theta[center_size : 2 * center_size], theta[2 * center_size : 2 * center_size + consequent_size]]
    # Her bloğa ait alt ve üst sınır vektörlerinin tutulacağı listeler.
    lows, highs = [], []
    # Blok bazında ortak sınır hesaplanır; her gen için bağımsız min/max alınmaz.
    for block in blocks:
        # Bloktaki en küçük başlangıç değerinin 1 altı, tüm blok genlerinin alt sınırıdır.
        lows.append(np.full(block.shape, float(block.min() - 1.0)))
        # Bloktaki en büyük başlangıç değerinin 1 üstü, tüm blok genlerinin üst sınırıdır.
        # Örnek: blok [-0.5, 2.0] ise tüm genler için [-1.5, 3.0] kullanılır.
        highs.append(np.full(block.shape, float(block.max() + 1.0)))
    # Blok sınırlarını kromozom sırasıyla birleştir; iki (L,) vektörü döndür.
    return np.concatenate(lows), np.concatenate(highs)


# Her kromozomu ayrı bir ANFIS adayı olarak eğitim verisinde değerlendirir.
# Girdi popülasyon boyutu (K,L), sonuç maliyet vektörü (K,).
def _evaluate(population: np.ndarray, X: torch.Tensor, y: torch.Tensor, n_rules: int, chunk_size: int) -> np.ndarray:
    # Adayları eğitim tensörüyle aynı veri tipine ve cihaza taşı.
    # Buradaki ilk dönüşüm X.dtype hassasiyetindedir; rmse_batch iç hesabı ayrı yapar.
    chromosomes = torch.as_tensor(population, dtype=X.dtype, device=X.device)
    # ANFIS tahminlerini toplu hesaplayan yardımcı fonksiyonu çağır.
    # chunk_size bellek kullanımını sınırlamak için adayları parçalara ayırır.
    # rmse_batch içindeki float64 hesaplamaları yuvarlama etkisini azaltır.
    costs = rmse_batch(chromosomes, X, y, n_rules=n_rules, chunk_size=chunk_size)
    # Gradyan grafiğinden ayır, CPU'ya taşı ve GA'nın NumPy maliyet vektörüne dönüştür.
    return costs.detach().cpu().numpy().astype(np.float64)


# TEK NOKTALI ÇAPRAZLAMA: iki gerçek sayılı kromozomun kuyruklarını değiştir.
# Örnek: [1,2,3,4] ve [5,6,7,8], cut=2 -> [1,2,7,8], [5,6,3,4].
def _single_point_crossover(
    parent1: np.ndarray, parent2: np.ndarray, cut: int
) -> tuple[np.ndarray, np.ndarray]:
    """Swap chromosome tails at one cut point, as described in the paper text."""
    # Ebeveynler aynı uzunlukta bir boyutlu diziler olmalıdır.
    if parent1.ndim != 1 or parent2.ndim != 1 or parent1.shape != parent2.shape:
        raise ValueError("Parents must be same-length one-dimensional chromosomes")
    # Kesim noktası kromozomun içinde olmalıdır; başta/sonda kesim yapılmaz.
    if not 1 <= cut < len(parent1):
        raise ValueError("cut must lie inside the chromosome")
    # İlk çocuk: birinci ebeveynin ön kısmı + ikinci ebeveynin arka kısmı.
    child1 = np.concatenate([parent1[:cut], parent2[cut:]])
    # İkinci çocuk: ikinci ebeveynin ön kısmı + birinci ebeveynin arka kısmı.
    child2 = np.concatenate([parent2[:cut], parent1[cut:]])
    # İki yeni kromozomu döndür; ebeveyn dizileri değiştirilmez.
    return child1, child2


# ANA GA FONKSİYONU: mevcut ANFIS modelini eğitim RMSE'sine göre optimize eder.
# Fonksiyon sonunda model yerinde güncellenir; ayrıca GAResult döndürülür.
def run_ga(
    # Başlangıç parametrelerini sağlayan ve sonunda güncellenecek ANFIS modeli.
    model: ANFIS,
    # Eğitim girdileri; (N,D) boyutunda.
    X_train,
    # Eğitim hedefleri; N adet gerçek değer.
    y_train,
    # NumPy rastgele sayı üretecinin tohumu; aynı koşullarda tekrarlanabilirliği destekler.
    seed: int = 0,
    # anfis: mevcut model çevresinde başlat; random: sınırlar içinde düzgün dağılımla başlat.
    init: str = "anfis",
    # Her nesilde saklanacak popülasyon büyüklüğü (en az 2).
    nPop: int = 25,
    # Nesil sayısı; erken durdurma yoktur, belirlenen sayıda iterasyon çalışır.
    maxit: int = 1000,
    # Çaprazlama oranı; üretilen çocuk sayısı çift olacak şekilde yuvarlanır.
    pc: float = 0.4,
    # Mutasyona seçilen birey oranı; referans havuzu operatör moduna bağlıdır.
    pm: float = 0.7,
    # Seçilmiş bireyde her bir genin bağımsız mutasyon olasılığı.
    mu: float = 0.1,
    # Rulet seçim baskısı; büyük beta düşük RMSE'li adaylara daha fazla ağırlık verir.
    beta: float = 8.0,
    # Karışım çaprazlamasının aralık genişletme katsayısı; paper modunda kullanılmaz.
    gamma: float = 0.7,
    # legacy_blend_gaussian: karışım + Gauss gürültüsü; paper_single_point: tek nokta + düzgün yenileme.
    operator_mode: str = "legacy_blend_gaussian",
    # Toplu RMSE hesabında bir seferde işlenen kromozom sayısı.
    chunk_size: int = 8,
    # True ise aramayı yönlendirmeyen, yalnızca eğitim verisine dayalı tanılama kayıtları tutulur.
    collect_diagnostics: bool = False,
) -> GAResult:
    """Optimize training RMSE using the specified real-valued GA operators.

    Defaults retain the project's original real-valued operators. Set
    ``operator_mode="paper_single_point"`` for single-point crossover and
    uniform replacement mutation applied to a fraction of those crossover
    offspring. In that mode, ``gamma`` remains in the recorded configuration
    because Table 3 reports it, but it is not used by single-point crossover.
    Set ``collect_diagnostics=True`` to record generation-level training-only
    candidate costs and population snapshots without changing the search RNG.
    """
    # 1. GİRDİ KONTROLLERİ: desteklenen başlangıç ve operatör modlarını doğrula.
    if init not in {"anfis", "random"}:
        raise ValueError("init must be 'anfis' or 'random'")
    if operator_mode not in {"legacy_blend_gaussian", "paper_single_point"}:
        raise ValueError("operator_mode must be 'legacy_blend_gaussian' or 'paper_single_point'")
    # Popülasyon, nesil ve parça boyutları için alt sınır kontrolü.
    if nPop < 2 or maxit < 1 or chunk_size < 1:
        raise ValueError("nPop >= 2, maxit >= 1, and chunk_size >= 1 are required")
    # Olasılıkların [0,1] aralığında, beta'nın pozitif, gamma'nın negatif olmamasını kontrol et.
    if not 0 <= pc <= 1 or not 0 <= pm <= 1 or not 0 <= mu <= 1 or beta <= 0 or gamma < 0:
        raise ValueError("Invalid GA operator parameters")
    # Eğitim verisini modelin veri tipine ve cihazına taşı; GPU kullanımı modele bağlıdır.
    X = torch.as_tensor(X_train, dtype=model.c.dtype, device=model.c.device)
    # Hedefleri tek boyutlu hale getir; (N,1) verilse de (N,) olarak işlenir.
    y = torch.as_tensor(y_train, dtype=model.c.dtype, device=model.c.device).reshape(-1)
    # Özellik sayısı ve örnek-hedef eşleşmesi ANFIS ile uyumlu olmalıdır.
    if X.ndim != 2 or X.shape[1] != model.n_features or len(X) != len(y):
        raise ValueError("Training arrays do not match ANFIS dimensions")

    # 2. BAŞLANGIÇ POPÜLASYONU
    # Yerel NumPy RNG kullanılır; tanılama blokları bu üreteçten örnek çekmez.
    rng = np.random.default_rng(seed)
    # Modelin tüm eğitilebilir parametrelerini tek vektörde birleştir.
    # GA işlemleri NumPy float64 ile yapılır; temel kromozom boyutu (L,).
    base_theta = flatten(model).detach().cpu().numpy().astype(np.float64)
    # Başlangıç parametrelerinden türetilen sabit arama sınırlarını belirle.
    var_min, var_max = _parameter_bounds(base_theta, model.n_rules, model.n_features)
    # Her genin izin verilen aralık genişliği; gürültü ve normalizasyonda kullanılır.
    span = var_max - var_min
    # ANFIS tabanlı başlangıç mevcut model çevresinde yerel çeşitlilik oluşturur.
    if init == "anfis":
        # Her gen için N(0,1) gürültüsü çek ve aralık genişliğinin %5'iyle ölçekle.
        # Broadcasting ile (nPop,L) popülasyon oluşturulur.
        population = base_theta[None, :] + rng.normal(size=(nPop, len(base_theta))) * (0.05 * span)
        # İlk aday temel modelin birebir kopyasıdır; elitizm bu başlangıç adayını koruyabilir.
        population[0] = base_theta
    else:
        # Rastgele modda her gen kendi alt-üst sınırı arasında düzgün dağılımdan çekilir.
        # Bu modda temel kromozomun popülasyonda yer alması garanti edilmez.
        population = rng.uniform(var_min, var_max, size=(nPop, len(base_theta)))
    # Sınırı aşan genleri en yakın sınır değerine kırp.
    population = np.clip(population, var_min, var_max)
    # Her adayın eğitim RMSE'sini hesapla; küçük maliyet daha iyi uygunluktur.
    costs = _evaluate(population, X, y, model.n_rules, chunk_size)
    # Başlangıç popülasyonunun en iyi maliyeti; son elitizm kontrolünde referanstır.
    initial_best = float(costs.min())
    # 3. İSTEĞE BAĞLI TANILAMA: başlangıç (nesil 0) kaydı.
    # Bu bilgiler optimizasyonun seçim kuralını değiştirmez.
    diagnostic_rows = None
    if collect_diagnostics:
        # Temel modelin RMSE'sini ayrıca hesapla; initial_best ile aynı olmak zorunda değildir.
        base_cost = float(_evaluate(base_theta, X, y, model.n_rules, chunk_size)[0])
        # Her geni aralığına göre [0,1] ölçeğine getir; çeşitlilik kıyaslamasını kolaylaştırır.
        initial_norm = (population - var_min) / span
        diagnostic_rows = [{
            # Nesil numarası; 0 başlangıç popülasyonunu ifade eder. Henüz genetik operatörler uygulanmamıştır.
            "generation": 0,
            # Optimizasyon öncesi temel ANFIS modelinin eğitim RMSE'si.
            "base_train_rmse": base_cost,
            # İlk popülasyonun en düşük RMSE değeri; tüm nesiller için sabit referans.
            "initial_population_best_rmse": initial_best,
            # Bir önceki popülasyonun en iyi RMSE değeri.
            "previous_best_rmse": initial_best,
            # Çocuklar arasındaki en iyi RMSE; paper modunda mutasyonlu çocuklar dahil. Henüz ölçülemediği için NaN.
            "best_offspring_rmse": float("nan"),
            # Mutasyona seçilmiş bireyler arasındaki en iyi RMSE. Henüz ölçülemediği için NaN.
            "best_mutated_candidate_rmse": float("nan"),
            # Henüz yeni aday yok; başlangıç referansı olarak initial_best kaydedilir.
            "best_new_candidate_rmse": initial_best,
            # Elitist seçimden sonra popülasyonun en iyi eğitim RMSE değeri.
            "best_train_rmse": initial_best,
            # Önceki neslin en iyi RMSE değerini geçen çocuk sayısı. Henüz bu işlem gerçekleşmediği için 0.
            "offspring_better_count": 0,
            # En az bir çocuğu, kendi çiftinin en iyi ebeveyninden daha iyi olan çift sayısı. Henüz bu işlem gerçekleşmediği için 0.
            "offspring_better_than_pair_best_parent_count": 0,
            # Önceki neslin en iyisini geçen mutant sayısı. Henüz bu işlem gerçekleşmediği için 0.
            "mutated_candidate_better_count": 0,
            # Kendi mutasyon öncesi kaynağından daha iyi mutant sayısı. Henüz bu işlem gerçekleşmediği için 0.
            "mutated_candidate_better_than_source_count": 0,
            # Mutasyonun uygulandığı kaynak türü: offspring veya selected_parent.
            "mutation_target": "offspring" if operator_mode == "paper_single_point" else "selected_parent",
            # Mutasyon için örneklenebilecek kaynak havuzunun büyüklüğü. Henüz bu işlem gerçekleşmediği için 0.
            "mutation_source_population_size": 0,
            # Mutasyon için seçilen birey sayısı; her bireyin değişmesi garanti değildir. Henüz bu işlem gerçekleşmediği için 0.
            "mutated_individual_count": 0,
            # Başlangıçta aday havuzu yalnızca nPop bireyden oluşur.
            "candidate_pool_size": nPop,
            # Mutanta düşen ortalama maskelenmiş gen sayısı. Henüz bu işlem gerçekleşmediği için 0.
            "mean_mutated_genes_attempted": 0.0,
            # Mutanta düşen ortalama gerçekten değişmiş gen sayısı. Henüz bu işlem gerçekleşmediği için 0.
            "mean_mutated_genes_changed": 0.0,
            # Rulet olasılıklarının Shannon entropisi (doğal logaritma). Henüz ölçülemediği için NaN.
            "roulette_probability_entropy": float("nan"),
            # exp(H): seçim dağılımının etkin ebeveyn sayısı; gerçek seçilen adet değildir. Henüz ölçülemediği için NaN.
            "roulette_effective_parent_count": float("nan"),
            # Tek bir popülasyon bireyine verilen en yüksek seçim olasılığı. Henüz ölçülemediği için NaN.
            "roulette_max_probability": float("nan"),
            # Rulet örneklemesinde seçilen farklı popülasyon indekslerinin sayısı. Henüz bu işlem gerçekleşmediği için 0.
            "selected_parent_unique_count": 0,
            # En sık örneklenen ebeveynin tüm seçimlerdeki payı. Henüz ölçülemediği için NaN.
            "selected_parent_max_share": float("nan"),
            # Seçilmiş ebeveynlerin ortalama RMSE'si (tekrarlar dahil). Henüz ölçülemediği için NaN.
            "selected_parent_mean_rmse": float("nan"),
            # Merkez bloğu içindeki tek noktalı kesim sayısı. Henüz bu işlem gerçekleşmediği için 0.
            "crossover_cut_in_center_count": 0,
            # Log-sigma bölgesindeki kesim sayısı (ilk sınır dahil). Henüz bu işlem gerçekleşmediği için 0.
            "crossover_cut_in_logsigma_count": 0,
            # Sugeno sonuç bölgesindeki kesim sayısı (ikinci sınır dahil). Henüz bu işlem gerçekleşmediği için 0.
            "crossover_cut_in_consequent_count": 0,
            # İki parametre bloğu sınırındaki kesim sayısı; diğer sayaçlarla örtüşebilir. Henüz bu işlem gerçekleşmediği için 0.
            "crossover_cut_at_block_boundary_count": 0,
            # Henüz yeni aday yok; ilk popülasyonun RMSE standart sapması referans olarak kullanılır.
            "new_candidate_cost_std": float(np.std(costs)),
            # Hayatta kalan popülasyonun RMSE standart sapması.
            "population_cost_std": float(np.std(costs)),
            # 7 ondalığa yuvarlandıktan sonraki farklı kromozom sayısı.
            "population_unique_genomes": int(np.unique(np.round(population, decimals=7), axis=0).shape[0]),
            # Normalleştirilmiş genlerin standart sapmalarının ortalaması.
            "normalized_gene_spread": float(np.std(initial_norm, axis=0).mean()),
        }]

    # 4. NESİL DÖNGÜSÜ HAZIRLIĞI
    # nc çift sayıda çocuk üretir: 2*round(pc*nPop/2).
    # Varsayılan nPop=25, pc=0.4 için nc=10, yani 5 çaprazlama çifti.
    # Çok küçük pc değerlerinde nc=0 olabilir; round Python yuvarlamasıdır.
    nc = 2 * round(pc * nPop / 2)
    # Her neslin en iyi eğitim RMSE değerini saklayan dizi.
    convergence = np.empty(maxit, dtype=np.float64)

    # 5. HER NESİLDE SEÇİM -> ÇAPRAZLAMA -> MUTASYON -> ELİTİZM.
    # iteration 0 tabanlıdır; kayıtlarda nesil numarası iteration+1 kullanılır.
    for iteration in range(maxit):
        # Yeni adayların iyileşmesini karşılaştırmak için önceki en iyi maliyet.
        previous_best = float(costs.min())
        # Maliyet ortalamasıyla seçim baskısını ölçekle; tiny sıfıra bölünmeyi önler.
        mean_cost = max(float(np.mean(costs)), np.finfo(np.float64).tiny)
        # Rulet ağırlıkları: w_i = exp(-beta * RMSE_i / ortalama_RMSE).
        # Negatif işaret düşük maliyetli bireylerin daha yüksek ağırlık almasını sağlar.
        log_weights = -beta * costs / mean_cost
        # Üstel almadan maksimum log-ağırlığı çıkararak sayısal kararlılığı artır.
        # Bu ortak kaydırma normalizasyon sonrasında seçim olasılıklarını değiştirmez.
        weights = np.exp(log_weights - log_weights.max())
        # Ağırlıkları toplamlarına böl: p_i = w_i / sum(w). Olasılıkların toplamı 1 olur.
        probabilities = weights / weights.sum()
        # Rulet seçimi: olasılıklara göre nPop ebeveyn örnekle, yerine koymalı seçim yap.
        # Bir birey birden fazla seçilebilir; en iyi bireyin seçilmesi kesin değildir.
        parent_indices = rng.choice(nPop, size=nPop, replace=True, p=probabilities)
        # Seçilen kromozomları ve karşılık gelen maliyetleri ebeveyn havuzuna al.
        parents = population[parent_indices]
        selected_parent_costs = costs[parent_indices]

        # 6. ÇAPRAZLAMA: ebeveynlerin genlerinden yeni adaylar üret.
        children = []
        # Tek noktalı kesim konumları ve ebeveyn çiftlerinin en iyi RMSE'leri tanılama içindir.
        crossover_cuts = []
        crossover_pair_best_costs = []
        # Her turda iki çocuk üret; j ikişer artar.
        for j in range(0, nc, 2):
            # Ebeveyn havuzundan ardışık iki bireyi seç; mod işlemi indeks taşmasını önler.
            x1, x2 = parents[j % nPop], parents[(j + 1) % nPop]
            # Çocukların kendi ebeveyn çiftlerini geçip geçmediğini ölçmek için referans kaydet.
            crossover_pair_best_costs.append(min(
                float(selected_parent_costs[j % nPop]),
                float(selected_parent_costs[(j + 1) % nPop]),
            ))
            # Makaledeki tek noktalı operatörü hedefleyen mod: gen değerleri karıştırılmaz, bloklar takas edilir.
            if operator_mode == "paper_single_point":
                # 1 ile L-1 arasında rastgele tam sayı kesim noktası seçilir (üst sınır hariç).
                cut = int(rng.integers(1, len(base_theta)))
                # Kesim konumunu daha sonra parametre bloklarına göre saymak için sakla.
                crossover_cuts.append(cut)
                # İki yeni çocuğu listeye ayrı ayrı ekle.
                children.extend(_single_point_crossover(x1, x2, cut))
            else:
                # Eski modda kesim noktası bulunmadığından -1 işaretçisi kullanılır.
                crossover_cuts.append(-1)
                # Her gen için alpha ~ U(-gamma,1+gamma); gamma=0.7 ise [-0.7,1.7].
                # Alpha [0,1] dışında da olabildiğinden ebeveyn aralığının dışına keşif yapılabilir.
                alpha = rng.uniform(-gamma, 1.0 + gamma, size=len(base_theta))
                # Karışım çaprazlaması: çocuk1=alpha*x1+(1-alpha)*x2, çocuk2 tersi.
                # Her gen kendi alpha değeriyle hesaplanır; ikili kromozom kullanılmaz.
                children.extend([
                    alpha * x1 + (1.0 - alpha) * x2,
                    alpha * x2 + (1.0 - alpha) * x1,
                ])
        # Çocuk listesini (nc,L) matrise çevir; çocuk yoksa (0,L) boyutu elde edilir.
        offspring = np.asarray(children, dtype=np.float64).reshape(-1, len(base_theta))
        # Karışım sonucu veya diğer nedenlerle sınır dışına çıkan genleri kırp.
        offspring = np.clip(offspring, var_min, var_max)

        # 7. MUTASYON KAYNAĞININ SEÇİMİ
        # paper modunda mutasyon yalnızca çaprazlamadan doğan çocuklara uygulanır.
        if operator_mode == "paper_single_point":
            # Table 3's mutation percentage is applied to crossover offspring;
            # pm=0.7 therefore mutates 7 of the 10 children in the full setup.
            # Varsayılan ayarlarda 10 çocuğun %70'i = 7 çocuk seçilir.
            nm = round(pm * len(offspring))
            # Çocuk indekslerini tekrarsız örnekle; nm=0 ise boş indeks dizisi kullan.
            mutation_indices = (
                rng.choice(len(offspring), size=nm, replace=False)
                if nm else np.empty(0, dtype=np.int64)
            )
            # Mutasyon öncesi değerleri kopyala; tanılamada değişim ve RMSE kıyasına yarar.
            mutation_sources = offspring[mutation_indices].copy()
            # Mutasyon kaynağının türünü kayıtlar için etiketle.
            mutation_target = "offspring"
        else:
            # Preserve the legacy project's operator path unchanged.
            # Eski mod: seçilmiş ebeveyn havuzunun pm oranı kadar mutant üret.
            # Varsayılan 25*0.7=17.5, Python round ile 18 mutant.
            nm = round(pm * nPop)
            # Ebeveyn indekslerini yerine koymalı seç; aynı ebeveyn birden fazla kaynak olabilir.
            mutation_indices = rng.integers(0, nPop, size=nm) if nm else np.empty(0, dtype=np.int64)
            # Seçilmiş ebeveynleri kaynak al; kaynak yoksa (0,L) boş matris oluştur.
            mutation_sources = parents[mutation_indices] if nm else np.empty((0, len(base_theta)))
            mutation_target = "selected_parent"
        # Kaynakları değiştirmeden mutant kopyaları üzerinde çalış.
        mutants = mutation_sources.copy()
        # Her mutant için mutasyon denenmiş gen sayısını saklayan sayaç.
        mutated_gene_counts = np.zeros(nm, dtype=np.int64)
        # 8. GEN DÜZEYİNDE MUTASYON: yalnızca seçili adaylar varsa uygula.
        if nm:
            # Her gen için bağımsız U(0,1) sayı çek; mu'dan küçükse True.
            # mu=0.1, genlerin ortalama %10'unun seçilmesi demektir; kesin adet değildir.
            # Boyut (nm,L); bir bireyin hiçbir geni de seçilmeyebilir.
            mutate = rng.random(mutants.shape) < mu
            # Her satırdaki True sayısı, o bireyde mutasyon denenmiş gen sayısıdır.
            mutated_gene_counts = mutate.sum(axis=1)
            # paper modunda seçilen gen, izin verilen aralıktan yeni bir değerle değiştirilir.
            if operator_mode == "paper_single_point":
                # Her gen için kendi sınırları içinde düzgün rastgele değer üret.
                replacement = rng.uniform(var_min, var_max, size=mutants.shape)
                # np.where: maske True ise yeni değer, değilse eski değer korunur.
                mutants = np.where(mutate, replacement, mutants)
            else:
                # Eski modda sıfır ortalamalı Gauss gürültüsü üret; std = 0.1*span.
                noise = rng.normal(size=mutants.shape) * (0.1 * span)
                # Yalnızca True olan genlere gürültü ekle, kalan genleri aynı bırak.
                mutants += mutate * noise
            # Mutasyon sonrası genlerin arama uzayından çıkmasını engelle.
            # Sınırda kırpma nedeniyle denenen her mutasyon gerçek değişim yaratmayabilir.
            mutants = np.clip(mutants, var_min, var_max)

        # 9. ADAY HAVUZUNUN OLUŞTURULMASI
        # paper modunda mutant çocuk, mutasyon öncesi çocuğun yerini alır.
        if operator_mode == "paper_single_point" and nm:
            # Mutation follows crossover: the changed child replaces its
            # crossover-only version in the next-generation candidate pool.
            # Seçilmiş çocukları mutasyona uğramış sürümleriyle yerinde değiştir.
            offspring[mutation_indices] = mutants
        if operator_mode == "paper_single_point":
            # paper modu: mevcut popülasyon + son durumdaki çocuklar.
            # Varsayılan ayarlarda 25+10=35 aday; 7 mutant ayrıca eklenmez.
            candidates = np.concatenate([population, offspring], axis=0)
        else:
            # Eski mod: mevcut popülasyon + çocuklar + bağımsız mutantlar.
            # Varsayılan ayarlarda 25+10+18=53 aday.
            candidates = np.concatenate([population, offspring, mutants], axis=0)
        # Tüm adayları yeniden eğitim RMSE'si ile değerlendir; test verisi kullanılmaz.
        candidate_costs = _evaluate(candidates, X, y, model.n_rules, chunk_size)
        # 10. TANILAMA: seçimden önce yeni adayların performansını incele.
        # Bu aşama ek RMSE hesaplayabilir fakat rastgele sayı üretecini kullanmaz.
        if collect_diagnostics:
            # Aday dizisindeki ilk nPop satır eski popülasyondur; çocukların başlangıç indeksini bul.
            offspring_start = nPop
            # Çocuk bloğunun bitiş indeksini hesapla (hariç).
            offspring_end = offspring_start + len(offspring)
            # Çocukların maliyetlerini dilimle; paper modunda bunlar mutasyon sonrası değerleri de içerir.
            # Bu nedenle çocuk metrikleri yalnızca çaprazlamanın etkisini izole etmez.
            offspring_costs = candidate_costs[offspring_start:offspring_end]
            if operator_mode == "paper_single_point":
                # paper modunda mutant maliyetleri, çocuk bloğunun içindeki seçilmiş satırlardır.
                mutant_costs = offspring_costs[mutation_indices]
                # Mutasyon öncesi çocukları ayrıca değerlendirerek adil kaynak-mutant kıyası yap.
                mutation_source_costs = (
                    _evaluate(mutation_sources, X, y, model.n_rules, chunk_size)
                    if nm else np.empty(0, dtype=np.float64)
                )
            else:
                # Eski modda mutantlar çocuklardan sonra ayrı bir blok olarak bulunur.
                mutant_costs = candidate_costs[offspring_end:]
                # Eski modda kaynak ebeveynlerin daha önce hesaplanmış maliyetleri yeterlidir.
                mutation_source_costs = (
                    selected_parent_costs[mutation_indices]
                    if nm else np.empty(0, dtype=np.float64)
                )
            # Eski bireyleri hariç tutarak tüm yeni adayların maliyetlerini al.
            new_candidate_costs = candidate_costs[nPop:]
            # Çocuk varsa en küçük RMSE'yi bul; yoksa tanımsız ölçüm için NaN kullan.
            best_offspring = float(offspring_costs.min()) if len(offspring_costs) else float("nan")
            # Mutant varsa en küçük RMSE'yi bul; yoksa NaN kullan.
            best_mutated_candidate = float(mutant_costs.min()) if len(mutant_costs) else float("nan")
            # Görece pahalı çeşitlilik hesaplarını yaklaşık 100 aralıkla yap.
            # Örneğin maxit=1000 ise her 10 nesilde; diğer tanılamalar her nesilde kaydedilir.
            diagnostics_stride = max(1, maxit // 100)
            # Çocuk çifti başına en az bir çocuğun en iyi ebeveynden daha iyi olup olmadığını ölç.
            if len(offspring_costs):
                # Her satırda iki kardeşin maliyeti olacak şekilde düzenle: (nc/2,2).
                offspring_pairs = offspring_costs.reshape(-1, 2)
                # Her çiftin daha iyi ebeveyn maliyetini vektöre dönüştür.
                pair_best = np.asarray(crossover_pair_best_costs, dtype=np.float64)
                # 1e-12 toleransla, en az bir çocuğu daha iyi olan çiftleri say.
                # Bu değer tek tek çocuk sayısı değil, başarılı çift sayısıdır.
                # paper modunda mutasyon sonrası çocuklar da hesaba katılır.
                offspring_better_than_pair = int(np.count_nonzero(
                    np.any(offspring_pairs < pair_best[:, None] - 1e-12, axis=1)
                ))
            else:
                offspring_better_than_pair = 0
            if len(mutant_costs):
                # Mutantın kendi mutasyon öncesi kaynağını geçmesini 1e-12 toleransla ölç.
                mutated_candidate_better_than_source = int(np.count_nonzero(
                    mutant_costs < mutation_source_costs - 1e-12
                ))
                # Mutasyon maskesinden farklı olarak fiilen değişen genleri say.
                # Kırpma veya sayısal eşitlik nedeniyle bu sayı denenen sayıdan az olabilir.
                changed_gene_counts = np.count_nonzero(mutants != mutation_sources, axis=1)
            else:
                mutated_candidate_better_than_source = 0
                changed_gene_counts = np.empty(0, dtype=np.int64)
            # Shannon entropisi H=-sum(p_i*ln(p_i)); yüksek değer daha yaygın seçim dağılımı.
            # 1e-300 alt sınırı log(0) hesaplanmasını engeller.
            parent_prob_entropy = float(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-300))))
            # Her orijinal popülasyon indeksinin kaç kez ebeveyn seçildiğini say.
            selected_counts = np.bincount(parent_indices, minlength=nPop)
            # Kesim konumlarını vektöre çevir; eski modun -1 işaretleri blok sayımlarına girmez.
            cut_array = np.asarray(crossover_cuts, dtype=np.int64)
            # Merkez bloğunun bitişi R*D; log-sigma bloğunun bitişi 2*R*D.
            center_end = model.n_rules * model.n_features
            logsig_end = 2 * center_end
            # Merkez bloğunun içindeki kesimleri say (0 ve merkez bitişi hariç).
            cut_in_center = int(np.count_nonzero((cut_array > 0) & (cut_array < center_end)))
            # Log-sigma bölgesindeki kesimleri say; merkez-log-sigma sınırı da bu sayıya dahil.
            cut_in_logsig = int(np.count_nonzero((cut_array >= center_end) & (cut_array < logsig_end)))
            # Sonuç katsayıları bölgesindeki kesimleri say; log-sigma bitişi de dahil.
            cut_in_consequent = int(np.count_nonzero(cut_array >= logsig_end))
            # Tam blok sınırlarında yapılan kesimleri ayrıca say.
            # Bu sayaç önceki blok sayaçlarıyla örtüşebilir; bağımsız kategori değildir.
            cut_at_boundary = int(np.count_nonzero(np.isin(cut_array, [center_end, logsig_end])))
        # 11. ELİTİST HAYATTA KALMA
        # Tüm adayları artan RMSE sırasına diz ve en iyi nPop tanesini seç.
        # Stable sıralama, eşit maliyetlerde adayların önceki sırasını korur.
        # Eski popülasyon aday havuzunda kaldığından aynı maliyet hesabı altında
        # önceki en iyi çözüm kaybolmaz; bu küresel optimum garantisi değildir.
        survivor_idx = np.argsort(candidate_costs, kind="stable")[:nPop]
        # Yeni neslin kromozom matrisini seçilen satırlardan oluştur.
        population = candidates[survivor_idx]
        # Yeni popülasyon maliyetleri aynı sırada tutulur; birinci eleman en iyidir.
        costs = candidate_costs[survivor_idx]
        # Yakınsama eğrisine o neslin en düşük eğitim RMSE değerini kaydet.
        convergence[iteration] = float(costs[0])
        # 12. NESİL TANILAMA KAYDI: arama davranışını daha sonra incelemek için.
        if collect_diagnostics:
            # Çeşitlilik ölçümlerini belirlenen aralıklarla ve mutlaka son nesilde yap.
            if (iteration + 1) % diagnostics_stride == 0 or iteration + 1 == maxit:
                # Parametre blokları farklı ölçeklere sahip olabileceğinden genleri [0,1] aralığına getir.
                normalized_population = (population - var_min) / span
                # 7 ondalığa yuvarlanmış farklı kromozomları say; kesin eşitlik testi değildir.
                unique_genomes = int(np.unique(np.round(population, decimals=7), axis=0).shape[0])
                # Her genin popülasyon içindeki std değerini hesapla, sonra genler üzerinde ortala.
                # Sıfıra yakın değer popülasyonun birbirine benzemesine işaret eder.
                gene_spread = float(np.std(normalized_population, axis=0).mean())
            else:
                # Ölçüm yapılmayan nesilde -1 ve NaN kullanılır; bunlar gerçek çeşitlilik değerleri değildir.
                unique_genomes = -1
                gene_spread = float("nan")
            # Nesil özetini listeye ekle. Bütün RMSE değerleri eğitim verisine aittir.
            diagnostic_rows.append({
                # Nesil numarası; 0 başlangıç popülasyonunu ifade eder.
                "generation": iteration + 1,
                # Optimizasyon öncesi temel ANFIS modelinin eğitim RMSE'si.
                "base_train_rmse": base_cost,
                # İlk popülasyonun en düşük RMSE değeri; tüm nesiller için sabit referans.
                "initial_population_best_rmse": initial_best,
                # Bir önceki popülasyonun en iyi RMSE değeri.
                "previous_best_rmse": previous_best,
                # Çocuklar arasındaki en iyi RMSE; paper modunda mutasyonlu çocuklar dahil.
                "best_offspring_rmse": best_offspring,
                # Mutasyona seçilmiş bireyler arasındaki en iyi RMSE.
                "best_mutated_candidate_rmse": best_mutated_candidate,
                # Eski popülasyon dışında kalan yeni adayların en düşük RMSE değeri.
                "best_new_candidate_rmse": float(new_candidate_costs.min()) if len(new_candidate_costs) else float("nan"),
                # Elitist seçimden sonra popülasyonun en iyi eğitim RMSE değeri.
                "best_train_rmse": float(costs[0]),
                # Önceki neslin en iyi RMSE değerini geçen çocuk sayısı.
                "offspring_better_count": int(np.count_nonzero(offspring_costs < previous_best - 1e-12)),
                # En az bir çocuğu, kendi çiftinin en iyi ebeveyninden daha iyi olan çift sayısı.
                "offspring_better_than_pair_best_parent_count": offspring_better_than_pair,
                # Önceki neslin en iyisini geçen mutant sayısı.
                "mutated_candidate_better_count": int(np.count_nonzero(mutant_costs < previous_best - 1e-12)),
                # Kendi mutasyon öncesi kaynağından daha iyi mutant sayısı.
                "mutated_candidate_better_than_source_count": mutated_candidate_better_than_source,
                # Mutasyonun uygulandığı kaynak türü: offspring veya selected_parent.
                "mutation_target": mutation_target,
                # Mutasyon için örneklenebilecek kaynak havuzunun büyüklüğü.
                "mutation_source_population_size": len(offspring) if mutation_target == "offspring" else nPop,
                # Mutasyon için seçilen birey sayısı; her bireyin değişmesi garanti değildir.
                "mutated_individual_count": nm,
                # Elitist seçim öncesi toplam aday sayısı.
                "candidate_pool_size": len(candidates),
                # Mutanta düşen ortalama maskelenmiş gen sayısı.
                "mean_mutated_genes_attempted": float(mutated_gene_counts.mean()) if len(mutated_gene_counts) else 0.0,
                # Mutanta düşen ortalama gerçekten değişmiş gen sayısı.
                "mean_mutated_genes_changed": float(changed_gene_counts.mean()) if len(changed_gene_counts) else 0.0,
                # Rulet olasılıklarının Shannon entropisi (doğal logaritma).
                "roulette_probability_entropy": parent_prob_entropy,
                # exp(H): seçim dağılımının etkin ebeveyn sayısı; gerçek seçilen adet değildir.
                "roulette_effective_parent_count": float(np.exp(parent_prob_entropy)),
                # Tek bir popülasyon bireyine verilen en yüksek seçim olasılığı.
                "roulette_max_probability": float(probabilities.max()),
                # Rulet örneklemesinde seçilen farklı popülasyon indekslerinin sayısı.
                "selected_parent_unique_count": int(np.count_nonzero(selected_counts)),
                # En sık örneklenen ebeveynin tüm seçimlerdeki payı.
                "selected_parent_max_share": float(selected_counts.max() / nPop),
                # Seçilmiş ebeveynlerin ortalama RMSE'si (tekrarlar dahil).
                "selected_parent_mean_rmse": float(selected_parent_costs.mean()),
                # Merkez bloğu içindeki tek noktalı kesim sayısı.
                "crossover_cut_in_center_count": cut_in_center,
                # Log-sigma bölgesindeki kesim sayısı (ilk sınır dahil).
                "crossover_cut_in_logsigma_count": cut_in_logsig,
                # Sugeno sonuç bölgesindeki kesim sayısı (ikinci sınır dahil).
                "crossover_cut_in_consequent_count": cut_in_consequent,
                # İki parametre bloğu sınırındaki kesim sayısı; diğer sayaçlarla örtüşebilir.
                "crossover_cut_at_block_boundary_count": cut_at_boundary,
                # Yeni adayların RMSE standart sapması (popülasyon std, ddof=0).
                "new_candidate_cost_std": float(np.std(new_candidate_costs)) if len(new_candidate_costs) else 0.0,
                # Hayatta kalan popülasyonun RMSE standart sapması.
                "population_cost_std": float(np.std(costs)),
                # 7 ondalığa yuvarlandıktan sonraki farklı kromozom sayısı.
                "population_unique_genomes": unique_genomes,
                # Normalleştirilmiş genlerin standart sapmalarının ortalaması.
                "normalized_gene_spread": gene_spread,
            })

    # 13. EN İYİ ÇÖZÜMÜ MODELE AKTARMA
    # Son popülasyonda en küçük eğitim RMSE'ye sahip bireyin indeksini bul.
    best_idx = int(np.argmin(costs))
    # En iyi kromozomu kopyala; popülasyondan bağımsız bir sonuç vektörü elde et.
    theta_best = population[best_idx].copy()
    # En iyi maliyeti Python float olarak kaydet.
    best_cost = float(costs[best_idx])
    # Elitizm kontrolü: başlangıç popülasyonunun en iyi maliyeti ile kıyasla.
    # 1e-7 toleransı küçük sayısal farklara izin verir. Test başarısı veya küresel
    # optimum garantisi değildir; NaN gibi sonlu olmayan değerleri ayrıca kontrol etmez.
    if best_cost > initial_best + 1e-7:
        raise RuntimeError("GA elitism invariant violated: best training RMSE increased")
    # En iyi kromozomu c, logsig ve P bloklarına çözüp mevcut ANFIS modeline yükle.
    # GA böylece öncül ve sonuç parametrelerinin tamamını değiştirebilir.
    # rmse_batch değerlendirme hassasiyeti ile modelin normal forward hassasiyeti farklı olabilir.
    load_flattened(model, theta_best)
    # En iyi kromozom, yakınsama eğrisi, başlangıç/son RMSE ve tanılamaları döndür.
    return GAResult(
        theta=theta_best,
        convergence=convergence,
        best_train_rmse=best_cost,
        initial_train_rmse=initial_best,
        diagnostic_rows=diagnostic_rows,
    )

