# FuzzyLab · Ders sunumu için kısa gösterim akışı

Bu akış uygulamanın gerçek deneyle bağlantısını ve sınırlarını açıkça gösterir. Gösterim görselleri son deneyin **seed 0 test bölümündendir**; eğitim veya ayar için kullanılmadı. GitHub klonunda önce `py -3.12 scripts\fetch_demo_samples.py` komutunu çalıştırarak 10 özgün görüntüyü indirin. Her görselin etiketi ve kayıtlı tahmini `demo_samples/sunum_10_ornek/ornek_listesi.csv` içindedir.

## 1. Uygulamayı başlat

Proje kökündeki PowerShell penceresinde:

```powershell
.\.venv-app\Scripts\python.exe -m streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılır. Gerekirse sayfayı yenile.

## 2. Yöntemi anlat

Üstteki **Yöntem** bölümünü aç. Sıra: RGB ve 224×224 `/255` ön işleme → DenseNet-201'den 1000 logit → eğitim verisiyle kurulmuş WOA/FCM → dondurulmuş ANFIS ve ANFIS-GA. Canlı arayüz seed 0 modellerini kullanır.

## 3. Ölçülmüş sonuçları göster

**Deney sonuçları** bölümünde DB1 ve DB2'yi sırayla seç. Tablolar son gerçek Kaggle koşusunun beş seed test değerlerini gösterir. Ortalama test doğruluğu DB1'de ANFIS `%93,83`, ANFIS-GA `%90,36`; DB2'de `%89,11` ve `%88,79` idi. GA bu koşularda ortalama sınıflandırma doğruluğunu artırmadı. Seed farkı grafiğinde sıfırın altındaki çubuklar GA'nın daha düşük doğruluğunu gösterir.

## 4. Canlı tahmini göster

**Canlı tahmin** bölümünde **Beyin MR görüntüsü · 2 sınıf** seç ve şu dosyayı yükle:

```text
demo_samples/sunum_10_ornek/DB2/08_DB2_TumorVar_test0003.jpg
```

İki model de **Tümör var** (sınıf 1) gösterir. Ham skorlar yaklaşık ANFIS `0,756429` ve ANFIS-GA `0,946108` olur. Bunlar olasılık veya güven yüzdesi değildir.

DB1 için **Göğüs röntgeni · 3 sınıf** seçilip şu örnek yüklenebilir:

```text
demo_samples/sunum_10_ornek/DB1/03_DB1_Pnomoni_test1029.png
```

Bu görüntünün veri etiketi Pnömoni'dir; iki model de sınıf 2 öngörür. Uygulama, bu görüntülerde aynı sınıfları Colab deney kaydıyla üretmiştir.

## 5. Sınırı açıkça belirt

Şu Normal etiketli özgün test görüntüsünde iki model de COVID-19 (sınıf 3) tahmin etmiştir:

```text
demo_samples/sunum_10_ornek/DB1/01_DB1_Normal_test0488.png
```

Bu hata hem Colab deney kaydında hem yerel uygulamada görülür. 10 seçilmiş görüntüdeki 20 yerel sınıf çıktısı deney kayıtlarıyla eşleşti; bu, uygulama hattının tutarlılık kontrolüdür ve genel başarı oranı değildir. Model klinik kullanım için doğrulanmamıştır. İlk beş örneğe ait ayrıntılı ham skor karşılaştırması `APP_VALIDATION.md` içindedir.
