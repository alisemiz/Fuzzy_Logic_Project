# FuzzyLab · Model paketini hazırlama

`notebooks/export_inference_bundle.ipynb`, son gerçek veri koşusundaki DB1 ve DB2 **seed 0** ANFIS ve ANFIS–GA modellerini dışa aktarır. Yeni bir Colab CPU oturumunda çalışır. Eğitim ve Kaggle erişimi gerektirmez.

## 1. Dosyaları Drive'a yerleştir

| Dosya | Drive'daki hedef |
|---|---|
| `src/inference_bundle.py` | `Drive'ım/Fuzzy_Pro/src/` |
| `src/inference_export.py` | `Drive'ım/Fuzzy_Pro/src/` |
| `Fuzzy_Pro_results_paper_aligned_offspring_mutation.zip` | `Drive'ım/Fuzzy_Pro/` |

Sonuç arşivini ZIP halinde yükle. Daha önceki `features/` ve `results_paper_aligned_offspring_mutation/` klasörlerini koru. Dışa aktarma, ikinci klasörün içindeki gizli `.cache/` dizininden yararlanır. İndirilen sonuç arşivi test tahminlerini ve bölme indekslerini, Drive önbelleği ise eğitilmiş model durumlarını sağlar.

## 2. Notebook'u Colab'da çalıştır

1. Google Colab'da **Dosya → Not defteri yükle** seçeneğinden `notebooks/export_inference_bundle.ipynb` dosyasını aç.
2. İlk hücreyi çalıştır ve Google Drive bağlantısını onayla. Proje klasörünün adı değiştiyse ilk hücredeki `PROJECT_DIR` satırını ayarla.
3. Sonraki iki hücreyi sırayla çalıştır. İlki ana koşunun checkpoint'lerini bulup iki modelin de DB1'de 1.569, DB2'de 1.129 test satırındaki tahminlerini yeniden hesaplar. Sınıfların birebir eşleşmesini ve ham skorların `atol=1e-7`, `rtol=1e-7` toleransında kalmasını arar. İkincisi paketi yeniden açıp içine eklenen test örneklerini orijinal CSV satırlarına karşı çalıştırır.
4. Son hücreyle `FuzzyLab_models_seed0.zip` dosyasını indir. Bir kopyası Drive proje klasöründe de durur. Devam edebilmemiz için bu ZIP'i paylaş.

Bir hücre `FileNotFoundError` ya da tahmin uyuşmazlığı bildirirse o hücrenin çıktısını paylaş. Özellikle önceki deney sürümlerinden alınan checkpoint'ler son koşunun yerine geçemez. Son koşunun önbelleği eksikse dışa aktarma için hangi girdinin eksik olduğunu hata metninden belirleyebiliriz.

## Windows'ta paket kontrolü

Proje klasöründeki mevcut sanal ortamla şu komutu çalıştırabilirsin. Gerekirse ZIP yolunu indirdiğin konuma göre değiştir.

```powershell
.\.venv\Scripts\python.exe -m src.inference_bundle 'C:\Users\ALİ\Downloads\FuzzyLab_models_seed0.zip'
```

Paket iki veri kümesinin model ve ön işleme parametrelerini, kaynak bilgisini ve kayıtlı özniteliklerle yapılabilen doğrulama örneklerini içerir. İsteğe bağlı `--reference <sonuç-zip-yolu>` parametresi, paket örneklerini orijinal deney arşiviyle tekrar karşılaştırır. Bu kontrol saklanmış DenseNet özniteliklerinden sonraki model hesabını kapsar. Yeni bir görüntüden DenseNet özniteliği çıkarma ve tam görüntü akışını doğrulama, canlı ekranı bağlarken tamamlanır.
