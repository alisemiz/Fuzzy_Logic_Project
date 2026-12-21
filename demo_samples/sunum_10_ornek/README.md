# FuzzyLab: sınıf gösterimi için 10 görüntü

Bu klasörde uygulamaya tek tek yüklenebilen **10 farklı, özgün görüntü** bulunur: DB1 göğüs röntgeninden 5 PNG ve DB2 beyin görüntüsünden 5 JPEG. Görüntüler son deneyin **seed 0 test bölümündendir**. `ornek_listesi.csv` her dosyanın gerçek sınıfını, özgün veri kümesindeki yolunu, test sırasını ve kayıtlı model sınıflarını içerir.

## Kullanım

1. GitHub klonunda proje kökünde `py -3.12 scripts\fetch_demo_samples.py` komutuyla görüntüleri kaynaklarından indirin. Ham görseller depoda tutulmaz.
2. `.\.venv-app\Scripts\python.exe -m streamlit run app.py` komutuyla uygulamayı açın.
3. **Canlı tahmin** sayfasında, dosyanın `DB1` veya `DB2` klasörüne göre veri kümesini seçin.
4. PNG veya JPEG dosyasını yükleyip **Görüntüyü analiz et** düğmesine basın. Görüntüleri tek tek yükleyin; CSV dosyası uygulama girdisi değildir.
5. Ekrandaki ANFIS ve ANFIS-GA tahminlerini `ornek_listesi.csv` ile karşılaştırın.

| Dosya | Gerçek sınıf | ANFIS | ANFIS-GA |
|---|---|---|---|
| `DB1/01_DB1_Normal_test0488.png` | Normal | COVID-19 | COVID-19 |
| `DB1/02_DB1_Normal_test0489.png` | Normal | Normal | Normal |
| `DB1/03_DB1_Pnomoni_test1029.png` | Pnömoni | Pnömoni | Pnömoni |
| `DB1/04_DB1_Pnomoni_test1030.png` | Pnömoni | Pnömoni | Pnömoni |
| `DB1/05_DB1_COVID19_test0000.png` | COVID-19 | COVID-19 | COVID-19 |
| `DB2/06_DB2_TumorYok_test0000.jpg` | Tümör yok | Tümör yok | Tümör yok |
| `DB2/07_DB2_TumorYok_test0001.jpg` | Tümör yok | Tümör yok | Tümör yok |
| `DB2/08_DB2_TumorVar_test0003.jpg` | Tümör var | Tümör var | Tümör var |
| `DB2/09_DB2_TumorVar_test0004.jpg` | Tümör var | Tümör var | Tümör var |
| `DB2/10_DB2_TumorVar_test0006.jpg` | Tümör var | Tümör var | Tümör var |

İlk Normal görüntüdeki yanlış sınıflandırma, kayıtlı Colab deneyinde de vardır. Bu örnek, modelin sınırını göstermek için saklanmıştır. **Ham model skorları olasılık veya güven yüzdesi değildir.** Bu 10 örneğin gösterimi genel doğruluk ya da klinik geçerlilik ölçümü sayılmaz.

## Kaynak ve kontrol

- DB1: [COVID19+PNEUMONIA+NORMAL Chest X-Ray Image Dataset](https://www.kaggle.com/datasets/sachinkumar413/covid-pneumonia-normal-chest-xray-images), sürüm 1.
- DB2: [Brain Tumor](https://www.kaggle.com/datasets/jakeshbohaju/brain-tumor), sürüm 3; Kaggle lisans kaydı CC BY-NC-SA 4.0.
- Önceden bulunan beş görüntü mevcut `demo_samples/` doğrulama örneklerinden kopyalandı. Beş ek görüntü özgün Kaggle sürümlerinden indirildi. Önceden mevcut iki görüntünün indirilen kopyalarıyla SHA-256 eşleşti.
- 10 görüntü, yerel uygulamanın DenseNet-201 + ANFIS/ANFIS-GA akışında tekrar çalıştırıldı. **20 yerel sınıf tahmininin tamamı**, son deney ZIP'indeki seed 0 test sınıflarıyla eşleşti. Ham skorlar farklı ortamda sayısal yuvarlama nedeniyle birebir aynı olmayabilir.
