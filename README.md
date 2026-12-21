# FuzzyLab: DenseNet-201, WOA ve bulanık ANFIS ile tıbbi görüntü sınıflandırma

Bu depo, Rashed ve Popescu'nun 2024 tarihli [ANFIS-GA çalışmasını](https://doi.org/10.3390/math12050633) kodla yeniden üretme deneyini ve eğitilmiş modelleri gösteren **Streamlit ders uygulamasını** içerir. Araştırma hattı iki Kaggle veri kümesiyle çalıştırılmıştır. Uygulama, kaydedilmiş seed 0 modelleriyle tek görüntü üzerinde ANFIS ve ANFIS-GA tahminlerini yan yana gösterir.

> Eğitim ve araştırma demosudur. Klinik tanı veya tedavi için doğrulanmamıştır. Ekrandaki ham model skoru olasılık ya da güven yüzdesi değildir.

## Son durum ve önemli bulgu

Son gerçek veri deneyi `assets/Fuzzy_Pro_results_paper_aligned_offspring_mutation.zip` içindedir. DB1 göğüs röntgeni için 5228, DB2 beyin görüntüsü için 3762 görüntü doğrulanmış; her veri kümesinde 5 seed ile sınıflara göre dengeli %70 eğitim / %30 test ayrımı yapılmıştır. Aşağıdaki değerler arşivdeki `results/metrics/summary.csv` dosyasının **test** satırlarından alınmıştır; makaledeki sayılar değildir.

| Veri kümesi | Model | Ortalama test doğruluğu | Ortalama test RMSE |
|---|---|---:|---:|
| DB1 | ANFIS | %93,83 | 0,3244 |
| DB1 | ANFIS-GA | %90,36 | 0,3106 |
| DB2 | ANFIS | %89,11 | 0,3061 |
| DB2 | ANFIS-GA | %88,79 | 0,3125 |

GA'nın en iyi **eğitim** RMSE eğrisi 10 koşunun tamamında 1000 nesil boyunca sabit kalmıştır. Ayrı tanılama, çaprazlama ve mutasyonun çalıştığını, fakat FCM + en küçük kareler başlangıcından daha iyi bir aday kabul edilmediğini göstermiştir. Bu deneylerde GA ortalama test doğruluğunu artırmamıştır; makalenin üstünlük iddiası birebir doğrulanmış sayılmaz. ANFIS-GA, hibrit ANFIS modelinden değil, ayrı FCM + en küçük kareler başlangıcından arama yapar. Yorum ve varsayımlar için `ASSUMPTIONS.md`, süreç kaydı için `RUN_LOG.md` dosyalarına bakın.

## Yöntem

```text
PNG/JPEG → RGB → 224×224 → piksel /255
→ ImageNet ağırlıklı DenseNet-201'den 1000 softmax öncesi logit
→ yalnızca eğitim verisiyle z-score ve WOA öznitelik seçimi
→ yalnızca eğitim verisiyle FCM üyelik fonksiyonu başlangıcı
→ Sugeno ANFIS: hibrit eğitim  |  ANFIS-GA: FCM+LSE başlangıcında GA
→ ham sayısal çıktı → yuvarlama/kırpma → sınıf kodu
```

DB1'de Normal=1, Pnömoni=2, COVID-19=3; DB2'de Tümör yok=0, Tümör var=1. WOA son koşuda DB1 için 143, DB2 için 96 öznitelik seçer. ANFIS kural sayıları sırasıyla 3 ve 2'dir; her kuralın belirli bir sınıfa bire bir karşılık geldiği varsayılmamalıdır. Bulanık üyelik ve kural ağırlıkları `src/anfis.py` içindeki `wbar()` ve `forward()` fonksiyonlarındadır. Makalenin eksik ve çelişkili ayrıntıları için `ASSUMPTIONS.md` dosyasına bakın.

## Uygulamayı Windows'ta çalıştırma

Önerilen ortam Python **3.12, 64 bit**. Proje klasöründe PowerShell açın:

```powershell
py -3.12 -m venv .venv-app
.\.venv-app\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv-app\Scripts\python.exe -m streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılır. Uygulamadaki **Canlı tahmin**, **Deney sonuçları** ve **Yöntem** bölümlerini kullanın. Canlı tahmin için veri kümesini seçip tek bir PNG/JPEG görüntüsü yükleyin. İlk çalıştırmada DenseNet-201 ImageNet ağırlıkları internetten indirilebilir; Windows'ta CPU kullanılır. Eğitim, Colab veya Kaggle erişimi uygulamayı açmak için gerekli değildir.

Uygulama için iki dosya depoda bulunmalıdır: `models/FuzzyLab_models_seed0.zip` ve `assets/Fuzzy_Pro_results_paper_aligned_offspring_mutation.zip`. Sonuç arşivi ile model paketinin sağlama toplamı uygulama tarafından karşılaştırılır. Daha ayrıntılı kurulum ve doğrulama için `APP_README.md` ve `APP_VALIDATION.md` dosyalarına bakın.

### Gösterim görüntüleri

Özgün Kaggle görüntülerini GitHub'da yeniden dağıtmamak için ham görseller sürüm kontrolüne eklenmez. `demo_samples/sunum_10_ornek/ornek_listesi.csv` dosyasında 10 görselin kaynak yolu, gerçek etiketi, beklenen sınıf çıktıları ve SHA-256 değerleri vardır. Kendi bilgisayarınıza indirmek için:

```powershell
py -3.12 scripts\fetch_demo_samples.py
```

Komut özgün veri kümesi sürümlerinden dosyaları indirir ve SHA-256 ile doğrular. Ardından `demo_samples/sunum_10_ornek/DB1` ve `DB2` altındaki görselleri uygulamaya yükleyebilirsiniz. Sunum sırası ve bilinen bir yanlış sınıflandırma `demo_samples/sunum_10_ornek/README.md` içindedir. Bu 10 görüntü üzerindeki 20 yerel sınıf çıktısı Colab kayıtlarıyla eşleşmiştir; bu küçük kontrol genel doğruluk ölçümü değildir.

## Deneyi yeniden çalıştırma

Ana deneyin son sürümü `notebooks/run_colab_offspring_mutation.ipynb` dosyasıdır. Önceki `run_colab*.ipynb` dosyaları ve tanılama notebook'ları geliştirme geçmişi içindir; yeni tam koşu için ana notebook'u kullanın.

1. Depoyu Google Drive'da `MyDrive/Fuzzy_Pro/` konumuna koyun. Notebook bu yolu bekler. `src/`, `ASSUMPTIONS.md` ve `requirements-colab.txt` orada bulunmalıdır.
2. Google Colab'da `notebooks/run_colab_offspring_mutation.ipynb` dosyasını açın ve hücreleri sırayla çalıştırın. Notebook Drive'ı bağlar ve Colab bağımlılıklarını kurar.
3. Kaggle hesabınızdan indirdiğiniz `kaggle.json` dosyasını notebook'un istediği hücreye yükleyin. **Bu dosyayı depoya veya GitHub'a koymayın.** Veri kümeleri: [DB1 göğüs röntgeni](https://www.kaggle.com/datasets/sachinkumar413/covid-pneumonia-normal-chest-xray-images) ve [DB2 beyin görüntüsü](https://www.kaggle.com/datasets/jakeshbohaju/brain-tumor).
4. Notebook veri/etiket sayılarını kontrol eder; DenseNet özniteliklerini `features/` altında, ağır aşamaların ara kayıtlarını sonuç klasöründe tutar. Kesinti sonrası uygun kayıtları kullanarak devam eder. Tam koşu zaman alabilir; Colab GPU önerilir.
5. DB2 seed 0, DB1 seed 0 ve ardından seed 0–4 ana deney hücrelerini çalıştırın. A1–A6 ablasyonları ayrı hücrelerdir. Son doğrulama ve ZIP dışa aktarma hücrelerini tamamlayın.

Tam koşuda GA ayarları `nPop=25`, `maxit=1000`, `pc=0.4`, `pm=0.7`, `mu=0.1`, `beta=8` olarak sabittir. Tek noktalı çaprazlama kullanılır; tabloda geçen `gamma=0.7` kaydedilir fakat bu operatörde kullanılmaz. Son gerçek koşu, seed 0–4 ana deney ve 54 ablasyon satırı içerir. `results/` ve ağır önbellekler GitHub'a eklenmez; paylaşılan son sonuç arşivi `assets/` altındadır.

## Yerel testler

Araştırma modüllerinin birim testleri sentetik veri kullanır; TensorFlow veya ImageNet ağırlıkları gerekmez:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q --basetemp .codex_tmp\pytest
```

Uygulama ve paket doğrulama testleri için ayrıca `requirements-app.txt` ortamı kullanılabilir. Testler gerçek veri deneyinin yerini tutmaz.

## Dosya rehberi

| Konum | Görev |
|---|---|
| `app.py`, `src/live_inference.py`, `src/app_results.py` | Streamlit arayüzü, tek görüntü tahmini ve ölçülmüş sonuçların gösterimi |
| `src/inference_bundle.py`, `models/`, `assets/` | Eğitilmiş seed 0 modelleri ve gerçek sonuç arşivinin doğrulanması |
| `src/data.py`, `src/features.py` | Etiket eşleme, bölme, görüntü işleme ve DenseNet-201 öznitelikleri |
| `src/woa.py`, `src/fcm_init.py`, `src/anfis.py` | Özellik seçimi, bulanık kümeleme ve Sugeno çıkarımı |
| `src/train_hybrid.py`, `src/ga.py` | ANFIS hibrit eğitimi ve genetik optimizasyon |
| `src/experiments.py`, `src/ablations.py` | Seed bazlı ana deney ve A1–A6 ablasyonları |
| `src/export.py`, `src/plots.py`, `src/metrics.py` | CSV sözleşmesi, grafikler ve metrikler |
| `notebooks/run_colab_offspring_mutation.ipynb` | Son tam Colab koşusu |
| `tests/` | Sentetik birim testleri ve model paketi kontrolleri |

## Tekrarlanabilirlik ve sınırlar

- Normalizasyon, WOA, FCM ve model eğitimi yalnızca dış eğitim bölümünü kullanır. Test bölümüne göre hiperparametre seçilmez.
- Kodun bazı ayrıntıları makalede açık değildir. WOA yansıtması, GA operatörleri ve diğer kararlar `ASSUMPTIONS.md` içinde belgelenmiştir; bu çalışma birebir özdeş uygulama iddiasında değildir.
- `configs/default.yaml` okunabilir bir referans özetidir. Gerçekte çalıştırılan ayarların kaydı son arşivdeki `results/config.json` dosyasıdır; Colab notebook'u `ExperimentConfig` nesnesini açıkça kurar.
- Sonuçlar kullanılan veri kümeleri, beş bölme tohumu, ImageNet ağırlıkları ve kaydedilmiş yapılandırma için geçerlidir. Tek görselin tahmini veya 10 örneklik demo, klinik güvenilirlik göstermez.
- Kaynak görüntülerin kullanım koşulları ilgili Kaggle sayfalarından kontrol edilmelidir. DB2 veri kümesinin Kaggle lisans kaydı CC BY-NC-SA 4.0'tır. Bu depo ham veri kümesini ve ImageNet ağırlık dosyasını içermez.

## GitHub'a eklenecek dosyalar

`.gitignore`; sanal ortamları, Colab önbelleklerini, ham Kaggle görüntülerini, kişisel `kaggle.json` dosyasını, sentetik yedekleri ve eski teslim ZIP'lerini dışarıda tutar. Uygulamanın ihtiyaç duyduğu **iki son paket** (`models/` ve `assets/`) depoya dahildir. Terminal veya GitHub Desktop ile `git add .` kullanırken eklenen dosyaların listesini gözden geçirin. GitHub web arayüzünden elle dosya sürükleme, `.gitignore` kurallarını uygulamayabilir.

Kod için ayrıca bir açık kaynak lisansı seçilmemiştir. Projeyi başkalarının yeniden kullanmasına izin vermek isterseniz ayrı bir `LICENSE` dosyası ekleyin; veri kümesi lisanslarını kod lisansıyla aynı kabul etmeyin.
