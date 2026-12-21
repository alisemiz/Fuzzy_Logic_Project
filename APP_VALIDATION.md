# FuzzyLab uygulama doğrulama kaydı

## 10 görsellik sınıf gösterimi · 15 Aralık 2026

`demo_samples/sunum_10_ornek/ornek_listesi.csv` dosyasındaki 10 farklı seed 0 test görüntüsü yerel uygulamanın `predict_uploaded_image` akışıyla yeniden çalıştırıldı. DB1'den 5, DB2'den 5 görüntü kullanıldı. İki modelin ürettiği **20 sınıf kodunun tamamı**, son sonuç arşivindeki aynı test satırlarının sınıf kodlarıyla eşleşti. Görsellerin SHA-256 değerleri CSV'de kayıtlıdır. Yeniden çıkarılan ham skorlarla Colab kayıtları arasındaki en büyük mutlak fark bu kontrolde yaklaşık `3.71×10⁻⁶` idi; ham skorların birebir eşitliği iddia edilmez.

İlk Normal görüntü her iki ortamda da COVID-19 olarak yanlış sınıflandırılmıştır. Bu küçük örnek grubu genel doğruluk veya klinik geçerlilik ölçümü değildir. Ham görüntüler GitHub'a eklenmez; kaynaklarından `scripts/fetch_demo_samples.py` ile indirilebilir.

## DB1 · 26 Kasım 2026

`FuzzyLab_DB1_app_check_samples.zip`, son deneyin seed 0 test bölümünden her sınıfın ilk görüntüsünü içerir. Seçim, modelin doğru ya da yanlış tahminine bakılarak yapılmadı. Paket, son sonuç ZIP'iyle eşleşen model paketine bağlıdır.

Yerel Windows uygulaması, üç görüntüyü proje kodundaki gibi RGB biçimine çevirip doğrudan 224×224 boyutuna getirdi, `/255` ölçeklemesiyle DenseNet-201 logitlerini çıkardı ve paketlenmiş ANFIS ile ANFIS-GA modellerini çalıştırdı. Kayıtlı Colab logitleri aynı modellere verildiğinde paket içindeki test tahminleri doğrulandı.

| Gerçek sınıf | Test satırı | Kayıtlı ANFIS / GA sınıfı | Yerel ANFIS / GA sınıfı | En büyük logit farkı | En büyük ham skor farkı |
|---|---:|---|---|---:|---:|
| Normal (1) | 488 | 3 / 3 | 3 / 3 | 1.4663×10⁻⁵ | 1.4199×10⁻⁶ |
| Pnömoni (2) | 1029 | 2 / 2 | 2 / 2 | 1.9789×10⁻⁵ | 3.0576×10⁻⁶ |
| COVID-19 (3) | 0 | 3 / 3 | 3 / 3 | 1.6928×10⁻⁵ | 1.9061×10⁻⁶ |

**Sonuç:** Altı yerel sınıf tahmininin tamamı kayıtlı Colab tahminiyle eşleşti. Yeniden çıkarılan DenseNet logitleri ve ham skorlar birebir aynı değil; ham skor farkları en fazla yaklaşık `3.06×10⁻⁶`. Paket içi doğrulama için kullanılan `atol=rtol=1e-7` koşulu bu yeniden çıkarılmış skorların beşinde sağlanmadı. Bu koşul aynı kayıtlı logitlerin tekrar işlenmesini denetliyordu; farklı çalışma ortamında görüntüden yeniden logit çıkarımı için aynı kesinlik varsayılmamalı. Farkın kesin nedeni henüz belirlenmedi.

İlk Normal test görüntüsü, özgün deney kaydında da iki model tarafından COVID-19 olarak sınıflandırılmıştı. Bu örnek model hatasıdır; arayüzün tek başına oluşturduğu bir sınıf değişimi değildir. Üç seçilmiş görüntü, genel doğruluk veya dış veri başarımı tahmini olarak kullanılmaz.

## DB2 · 26 Kasım 2026

`FuzzyLab_DB2_app_check_samples.zip`, son deneyin seed 0 test bölümünden Tümör yok ve Tümör var sınıflarının ilk görüntüsünü içerir. Model paketi sağlama toplamı DB1 kontrolüyle aynıdır. Kayıtlı Colab logitleri paketlenmiş modellere verildiğinde ZIP içindeki test tahminleri doğrulandı.

| Gerçek sınıf | Test satırı | Kayıtlı ANFIS / GA sınıfı | Yerel ANFIS / GA sınıfı | En büyük logit farkı | En büyük ham skor farkı |
|---|---:|---|---|---:|---:|
| Tümör yok (0) | 0 | 0 / 0 | 0 / 0 | 1.3828×10⁻⁵ | 8.8674×10⁻⁷ |
| Tümör var (1) | 3 | 1 / 1 | 1 / 1 | 3.3379×10⁻⁵ | 1.1518×10⁻⁶ |

DB2'de dört yerel sınıf tahmininin tamamı kayıtlı Colab tahminiyle eşleşti. Ham skor farkları en fazla yaklaşık `1.15×10⁻⁶`; yeniden çıkarılmış skorların üçü paket içi `atol=rtol=1e-7` koşulunu karşılamadı. Bu farkın kesin nedeni belirlenmedi. İki seçilmiş görüntü DB2'nin genel doğruluğunu ölçmez.

## Kapsam

DB1 ve DB2 birlikte, **beş özgün görüntü üzerindeki on yerel sınıf tahmininin tamamı** kayıtlı Colab sınıflarıyla eşleşti. Kontrol, görüntü yükleme ve yeniden boyutlandırmadan DenseNet-201 öznitelik çıkarımı, train-only normalizasyon, WOA seçimi ve ANFIS/ANFIS-GA çıktısına kadar canlı yolu kapsar. Ham değerler yeniden çıkarımda birebir aynı değildir. Bu seçilmiş örnekler klinik geçerlilik ya da veri kümesi dışına genelleme kanıtı olarak kullanılamaz.
