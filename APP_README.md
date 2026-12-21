# FuzzyLab uygulamasını çalıştırma (Windows)

Uygulama, seed 0 için dışa aktarılan ANFIS ve ANFIS-GA paketini kullanır. Eğitim veya Kaggle erişimi gerekmez. İlk tahminde DenseNet-201 ImageNet ağırlıkları internetten indirilebilir. Windows'ta yerel kullanım CPU ile yapılır.

## Hazırlık

1. Proje klasöründe aşağıdaki model paketi bulunmalı:

   ```text
   models/FuzzyLab_models_seed0.zip
   ```

   Gerçek deney sonuçlarını gösteren bölüm için ayrıca şu arşiv gerekir:

   ```text
   assets/Fuzzy_Pro_results_paper_aligned_offspring_mutation.zip
   ```

   Uygulama, sonuç arşivinin model paketindeki kaynak sağlama toplamıyla eşleştiğini kontrol eder.

2. Araştırma test ortamını değiştirmemek için uygulama ortamını ayrı bir sanal ortamda kurun. Python 3.12 (64-bit) kullanın. PowerShell'de proje kök klasöründe:

   ```powershell
   py -3.12 -m venv .venv-app
   .\.venv-app\Scripts\python.exe -m pip install --upgrade pip
   .\.venv-app\Scripts\python.exe -m pip install -r requirements-app.txt
   ```

3. Uygulamayı başlatın:

   ```powershell
   .\.venv-app\Scripts\python.exe -m streamlit run app.py
   ```

Streamlit yerel uygulama sayfasını tarayıcıda açar. Bir veri kümesi seçin, tek bir PNG/JPEG görüntüsü yükleyin ve **Görüntüyü analiz et** düğmesine basın. İlk çalıştırmada TensorFlow DenseNet-201 ağırlıklarını indireceği için bekleme olabilir.

Üstteki **Deney sonuçları** bölümünde son gerçek Kaggle koşusunun beş seed test metrikleri, **Yöntem** bölümünde uygulanan akış ve doğrulama kapsamı gösterilir. Bu metrikler tek bir görüntü tahmininin güven değeri olarak yorumlanmaz.

Ders gösterimi için 10 özgün test görüntüsünü `py -3.12 scripts\fetch_demo_samples.py` komutuyla kaynak veri kümelerinden indirebilirsiniz. Beklenen sınıflar `demo_samples/sunum_10_ornek/ornek_listesi.csv` içinde, önerilen sıra `DEMO_RUNBOOK.md` dosyasındadır. Ham görseller lisans koşulları nedeniyle GitHub deposuna eklenmez.

Önceki yerel doğrulamada kullanılan iki kontrol ZIP'i GitHub deposuna eklenmez. Bu dosyaları `notebooks/export_db1_app_check.ipynb` ve `notebooks/export_db2_app_check.ipynb` ile yeniden üretip `demo_samples/` klasörüne koyarsanız şu komutlarla karşılaştırabilirsiniz. Komutlar eğitim yapmaz; DenseNet-201'i CPU'da başlatırlar:

```powershell
.\.venv-app\Scripts\python.exe -m src.app_check_compare demo_samples\FuzzyLab_DB1_app_check_samples.zip
.\.venv-app\Scripts\python.exe -m src.app_check_compare demo_samples\FuzzyLab_DB2_app_check_samples.zip
```

## Uygulama ne gösterir?

- DB1 için Normal, Pnömoni ve COVID-19; DB2 için Tümör yok ve Tümör var sınıf etiketleri.
- Aynı DenseNet-201 öznitelikleri üzerinden ANFIS ve ANFIS-GA'nın ayrı ham skor ve sınıf çıktıları.
- Yüklenen özgün görüntü ile modelin kullandığı 224×224 RGB girdisi.

Görüntü hattı proje deney kodundaki `RGB → 224×224 doğrudan yeniden boyutlandırma → /255 → DenseNet-201 1000 logit` sırasını kullanır. Sınıf kodu, modelin sayısal ham çıktısının en yakın tam sayıya yuvarlanması ve veri kümesinin sınıf aralığına kırpılmasıyla elde edilir. Ham skor bir olasılık ya da güven yüzdesi değildir.

Bu arayüz ders sunumu ve araştırma demosu içindir. Klinik tanı veya tedavi amacıyla kullanılamaz.
