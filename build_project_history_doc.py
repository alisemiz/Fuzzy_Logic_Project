from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path

OUT = Path(r"C:\Users\ALİ\Desktop\Fuzzy_Pro\Proje_Surecinin_Tamami_Final.docx")
doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(.68); sec.bottom_margin = Inches(.68)
sec.left_margin = Inches(.78); sec.right_margin = Inches(.78)
NAVY="17365D"; BLUE="2F75B5"; PALE="EAF2F8"; PALE2="F4F7FA"
DARK="243447"; GRAY="5B6573"; WHITE="FFFFFF"
styles=doc.styles
styles["Normal"].font.name="Aptos"
styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"),"Aptos")
styles["Normal"].font.size=Pt(10); styles["Normal"].font.color.rgb=RGBColor.from_string(DARK)
styles["Normal"].paragraph_format.space_after=Pt(5)
styles["Normal"].paragraph_format.line_spacing=1.08
for name,size,color in [("Title",29,NAVY),("Subtitle",14,GRAY),("Heading 1",18,NAVY),("Heading 2",13,BLUE),("Heading 3",11,DARK)]:
    st=styles[name]; st.font.name="Aptos Display" if name!="Heading 3" else "Aptos"
    st._element.rPr.rFonts.set(qn("w:eastAsia"),st.font.name)
    st.font.size=Pt(size); st.font.bold=name!="Subtitle"; st.font.color.rgb=RGBColor.from_string(color)
    st.paragraph_format.space_before=Pt(10 if name.startswith("Heading") else 0)
    st.paragraph_format.space_after=Pt(5); st.paragraph_format.keep_with_next=True

hp=sec.header.paragraphs[0]; hp.text="FUZZY PRO  |  PROJE SÜREÇ RAPORU"; hp.alignment=WD_ALIGN_PARAGRAPH.RIGHT
for r in hp.runs: r.font.size=Pt(8); r.font.color.rgb=RGBColor.from_string(GRAY)
fp=sec.footer.paragraphs[0]; fp.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=fp.add_run("Süreç ve deney kaydı  •  13 Kasım 2026  |  Sayfa "); r.font.size=Pt(8); r.font.color.rgb=RGBColor.from_string(GRAY)
fld=OxmlElement("w:fldSimple"); fld.set(qn("w:instr"),"PAGE"); fp._p.append(fld)

def shade(cell,fill):
    pr=cell._tc.get_or_add_tcPr(); sh=pr.find(qn("w:shd"))
    if sh is None: sh=OxmlElement("w:shd"); pr.append(sh)
    sh.set(qn("w:fill"),fill)
def celltext(cell,text,bold=False,color=DARK,size=8.4):
    cell.text=""; p=cell.paragraphs[0]; p.paragraph_format.space_after=Pt(1); p.paragraph_format.space_before=Pt(1); p.paragraph_format.line_spacing=1
    r=p.add_run(str(text)); r.bold=bold; r.font.name="Aptos"; r._element.rPr.rFonts.set(qn("w:eastAsia"),"Aptos")
    r.font.size=Pt(size); r.font.color.rgb=RGBColor.from_string(color); cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
def table(headers,rows,widths=None,size=8.4):
    t=doc.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.style="Table Grid"; t.autofit=True
    row=t.rows[0]; pr=row._tr.get_or_add_trPr(); rep=OxmlElement("w:tblHeader"); rep.set(qn("w:val"),"true"); pr.append(rep)
    for i,h in enumerate(headers): shade(row.cells[i],NAVY); celltext(row.cells[i],h,True,WHITE,size)
    for ri,vals in enumerate(rows):
        cells=t.add_row().cells
        for i,v in enumerate(vals):
            if ri%2: shade(cells[i],PALE2)
            celltext(cells[i],v,size=size)
    if widths:
        for row in t.rows:
            for i,w in enumerate(widths): row.cells[i].width=Inches(w)
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
    return t
def para(text="",style=None,italic=False):
    p=doc.add_paragraph(style=style); r=p.add_run(text); r.italic=italic; return p
def bullet(text):
    p=doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after=Pt(2); p.add_run(text); return p
def numbered(text):
    p=doc.add_paragraph(style="List Number"); p.paragraph_format.space_after=Pt(2); p.add_run(text); return p
def callout(title,body,fill=PALE):
    t=doc.add_table(rows=1,cols=1); t.style="Table Grid"; c=t.cell(0,0); shade(c,fill); c.text=""
    p=c.paragraphs[0]; p.paragraph_format.space_after=Pt(3); r=p.add_run(title); r.bold=True; r.font.color.rgb=RGBColor.from_string(NAVY)
    p=c.add_paragraph(body); p.paragraph_format.space_after=Pt(4)
    for r in p.runs: r.font.size=Pt(9.4)
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
def field(label,text):
    p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(3)
    r=p.add_run(label); r.bold=True; p.add_run(text); return p
def issue(title,symptom,cause,action,status,note=None):
    doc.add_heading(title,level=3)
    field("Belirti: ",symptom); field("Neden: ",cause); field("Yapılan: ",action); field("Durum: ",status)
    if note: field("Not: ",note)

# Kapak
para("KOD, HATA AYIKLAMA VE DENEY SÜRECİ",style="Subtitle")
p=doc.add_paragraph(style="Title"); p.add_run("Fuzzy Projesinin\nA’dan Z’ye Süreç Raporu")
para("Rashed & Popescu (2024) makalesinin ANFIS–GA ve DenseNet-201 tabanlı yeniden üretim çalışması",style="Subtitle")
doc.add_paragraph()
callout("Bu rapor neyi belgeliyor?","Başlangıçtaki görev sözleşmesinden yerel sentetik testlere, Colab kurulumundan gerçek Kaggle verisiyle yürütülen ana çalışmaya, tanı deneylerine, görülen hatalara ve son ZIP denetimine kadar izlenebilir proje sürecini tek yerde toplar. Gerçek veride çalıştırılanlarla yerelde sentetik olarak doğrulananlar özellikle ayrılmıştır.")
table(["Öğe","Kayıt"],[
("Makale","Rashed & Popescu (2024), Mathematics 12(5), 633."),
("Proje kapsamı","Kod ve deney hattı; analiz, rapor ve sunum ayrı çalışma kapsamındadır."),
("Son incelenen teslim","Fuzzy_Pro_results_paper_aligned_offspring_mutation.zip"),
("Hazırlanma tarihi","13 Kasım 2026."),
("Kanıt türleri","Yerel pytest ve sentetik smoke testleri; kullanıcının Colab’da çalıştırdığı Kaggle sonuç ZIP’leri; arşivin yerel yapısal ve sayısal denetimi.")],widths=[1.55,5.8],size=9)
para("Önemli sonuç: Pipeline teknik olarak tamamlandı ve son sonuç paketi yapısal denetimlerden geçti. Bununla birlikte, tam GA koşularında kaydedilen eğitim maliyet eğrileri 1000 iterasyon boyunca düz kaldı. Makaledeki GA iyileştirme etkisinin başarılı biçimde yeniden üretildiği söylenemez.",italic=True)
doc.add_page_break()

# İçindekiler
doc.add_heading("İçindekiler ve okuma rehberi",level=1)
for x in ["1. Yönetici özeti ve nihai durum","2. Hedef, kapsam ve bağlayıcı kurallar","3. Uygulanan yöntem ve deney hattı","4. Aşamalar ve proje kararlarının kronolojisi","5. Veri kaynakları ve doğrulama","6. Yerel geliştirme, testler ve kanıt sınırları","7. Colab’da izlenen operasyon akışı","8. Hata, uyarı ve yöntem riski kayıtları","9. Kaç deneme yapıldı? Sayılabilenler ve sayılamayanlar","10. Son gerçek veri sonuçları","11. Son ZIP’in teknik denetimi","12. Makaleyle farklar, varsayımlar ve sınırlılıklar","13. Sonuç: ne tamamlandı, bilimsel olarak ne kaldı?","Ek A. İletilen sonuç/tanı ZIP’leri","Ek B. Sonuç klasörünün temel dosyaları","Ek C. Terimler ve kaynaklar"]:
    bullet(x)
callout("Nasıl okumalı?","“Doğrulandı” yalnızca ilgili test veya dosya denetimi gerçekten çalıştırılmışsa kullanılır. Colab çıktıları kullanıcının oturumundan alınmıştır; Windows çalışma alanı Kaggle’a bağlanıp gerçek veri eğitimini kendisi çalıştırmadı. Teknik teslim başarısı ile bilimsel sonuç yorumu birbirinden ayrıdır.","FFF2CC")
doc.add_page_break()

# 1
doc.add_heading("1. Yönetici özeti ve nihai durum",level=1)
para("Çalışma, tıbbi görüntülerden DenseNet-201 ile 1000 boyutlu özellik üretip WOA ile özellik alt kümesi seçen; ardından Sugeno ANFIS’i hibrit eğitim ve Genetik Algoritma ile değerlendiren bir deney hattı kurmayı hedefledi. İlk teslim kod ve deney altyapısıydı. Sonraki görüşmeler, tam makale ayrıntılarının kontrolü ve Colab’dan gelen gerçek veri çıktılarının tekrarlı denetimiyle genişledi.")
for x in [
"Modüler kod tamamlandı: veri adaptörleri, özellik çıkarımı, WOA, FCM başlangıcı, log-uzayında ANFIS, hibrit eğitim, GA, ablation, CSV/şekil dışa aktarımı ve Colab notebook akışı.",
"Yerel testler gerçek görüntü veya ImageNet ağırlığı kullanmadı; sentetik veriler ve sahte modellerle yürütüldü. En güncel yerel kayıtta 37 test geçti.",
"Gerçek Kaggle veri sayımları, DenseNet özellikleri, ana modeller ve A1–A6 ablationları kullanıcı tarafından Colab’da çalıştırılıp ZIP olarak iletildi.",
"Son ZIP 141 dosya içeriyor; 40 ana metrik satırı, 54 ablation satırı, 10 adet 1000 satırlı GA eğrisi ve gerekli dosyalar mevcut. ZIP bütünlük kontrolü başarılı.",
"Ana GA koşularında GA, başlangıç FCM-LSE çözümünden daha iyi eğitim maliyeti bulamadı: 10 eğrinin her biri tek bir maliyet değerinde kaldı.",
"Beş seed ortalamasında doğruluk ANFIS-GA ile her iki dataset’te daha düşüktü. Dört Wilcoxon p-değerinin hiçbiri 0.05’in altında değildi."]:
    bullet(x)
callout("Dürüst başarı değerlendirmesi","Mühendislik/iş akışı başarısı: evet — kod, veri kontrolü, koşular, ablation çıktıları ve arşiv denetimi tamamlandı. Makalenin hibrit GA başarımını bilimsel olarak yeniden üretme: kanıtlanmadı — ana GA düz kaldı ve metrikler tutarlı doğruluk kazanımı göstermedi.")

# 2
doc.add_heading("2. Hedef, kapsam ve bağlayıcı kurallar",level=1)
para("Hedef, makaledeki yaklaşımı izlenebilir biçimde yeniden kurmak ve çıktıları ayrı analiz aracının okuyabileceği sabit dosya/sütun sözleşmesiyle üretmekti. Kullanıcı, codex_gorev_dosyasi.md içindeki Bölüm 0, 6 ve 10’u bağlayıcı belirtti.")
doc.add_heading("Sabitlenen ilkeler",level=2)
for x in [
"Sayı uydurmamak; makaledeki sonuçları elle kopyalamamak; gerçek veride çalıştırılmayan adımı doğrulandı diye sunmamak.",
"Normalizasyon, WOA, FCM, ANFIS ve GA yalnızca dış eğitim bölümünü görsün; test verisi yalnızca son değerlendirmede kullanılsın.",
"Test sonuçlarına bakarak özellik, hiperparametre, seed veya durdurma kararı seçilmesin.",
"GA ayarları küçültülmesin: nPop=25, maxit=1000, pc=0.4, pm=0.7, mu=0.1, beta=8, gamma=0.7.",
"ANFIS ateşlemeleri log uzayında toplansın ve softmax ile normalize edilsin; yüksek boyutta çarpım sıfırlanmasın.",
"TensorFlow/ImageNet yerel venv’e kurulmasın; TensorFlow gecikmeli import edilsin, Colab paketleri ayrı requirements-colab.txt dosyasında tutulsun.",
"Çıktı isimleri sözleşmeye uysun; yerel testler sentetik veriyle yapılsın."]:
    bullet(x)
para("GA düz sonuç verdiğinde bu kurallar korundu: ayarlar küçültülmedi, test setine göre tuning yapılmadı; önce operatör akışı, sayı hassasiyeti ve train-only tanılar incelendi.")

# 3
doc.add_heading("3. Uygulanan yöntem ve deney hattı",level=1)
para("Son konfigürasyon, makalenin açıkça belirttiği değerleri koruyup eksik uygulama tariflerini ASSUMPTIONS.md içinde sabitleyen paper-aligned sürümdür. Bu isim, makaledeki tüm yazılım ayrıntılarının bilindiği anlamına gelmez.")
table(["Bileşen","Son çalıştırmada kullanılan yaklaşım"],[
("Veri bölme","Seed 0–4 için stratified %70 eğitim / %30 test."),
("Öznitelik","DenseNet-201, ImageNet, 224×224 RGB, /255, 1000-D pre-softmax logits."),
("WOA","Popülasyon 20, 100 iterasyon, KNN k=5, dış eğitim içinde %20 doğrulama; DB1 143, DB2 96 özellik."),
("Normalizasyon","Z-score yalnızca dış eğitim örneklerinden fit edildi."),
("FCM / ANFIS","Train-only FCM; Sugeno, Gaussian üyelikler, doğrusal sonuçlar; DB1 3 kural, DB2 2 kural."),
("Hibrit eğitim","1000 epoch, Adam lr=0.01, ridge=1e-6; LSE float64 ve least-squares fallback."),
("GA başlangıcı","Train-only FCM öncülleri ve bir train-only LSE çözümü; başlangıç kromozomu popülasyonda korunur."),
("GA operatörleri","Tek noktalı crossover; 10 çocuk; pm=.7 ile 7 çocuk mutasyon adayı; bu çocuklarda gen başına mu=.1 uniform yenileme."),
("GA seçimi","Train RMSE minimize edilir; eski popülasyon + mutasyondan geçmiş çocuklar içinden elitist en iyi 25 tutulur."),
("Hesap hassasiyeti","ANFIS parametreleri/eğitim float32; GA fitness ve son inference float64.")],widths=[1.45,5.95],size=8.2)
para("Makaledeki GA Tablo 3 değerleri korundu. Tek noktalı crossover’da gamma=.7 kaydedilir fakat etkin değildir. Makale metnindeki gen başına mutasyon olasılığının genellikle ≤.05 olması ile tabloda mu=.1 verilmesi çelişkisi çözülemedi; mu=.1 sabit tutulup varsayım olarak kaydedildi.")

# 4
doc.add_heading("4. Aşamalar ve kararların kronolojisi",level=1)
table(["Aşama","Yapılan iş ve karar","Somut sonuç"],[
("0","Görev sözleşmesi, çıktı şeması, test planı ve makale belirsizlikleri incelendi.","Kodlamadan önce riskler sunuldu; kullanıcı planı onayladı."),
("1","Depo iskeleti, seed/data/metrics/ANFIS/FCM/train-hybrid ve flatten/unflatten.","Sentetik testler eklendi."),
("2","WOA ve GA, sabit parametreler, elitizm/operatör testleri; CPU benchmark.","GA ayarları tam tutuldu; benchmark tahmin olarak etiketlendi."),
("3","features/experiments/export/plots ve uçtan uca sentetik smoke.","CSV sözleşmesi ve resume akışı sentetik veride kontrol edildi."),
("4","Colab notebook, README/ASSUMPTIONS/RUN_LOG ve kurulum yönergeleri.","Notebook yerel sözdizimi açısından denetlendi; burada çalıştırılmadı."),
("İlk Colab turu","Kaggle verisi/CSV eşlemesi, sınıf sayımları ve DenseNet features.","Veri eşleşmesi ve 1000-D features alındı."),
("İlk ana koşu","Seed-0 ve kalan seed’ler, sonuç tablosu/Wilcoxon/GA eğrileri.","ANFIS ile ANFIS-GA tahminleri 10 koşuda aynı çıktı; tanı süreci açıldı."),
("Paper-aligned","Tam makale PDF’si incelendi; kullanıcı tek noktalı crossover’ı seçti, gamma kullanılmayacak.","Yeni GA modu ve ayrı sonuç dizini."),
("Sayısal tanılar","GA telemetrisi, roulette yoğunluğu, çocuk/mutant ve float32/float64 probes.","Float32 batch hassasiyeti görüldü; ortak float64 değerlendirme yolu kuruldu."),
("Offspring mutation","Kullanıcı onayıyla pm çocuklara uygulandı; 7/10 mutasyon adayı.","Yeni GA revision id; eski GA checkpoint’leri dışlandı."),
("Son Colab","DB1/DB2 seed 0–4 ve A1–A6 çalıştırıldı.","40 ana satır, 54 ablation, 10 düz GA eğrisi.")],widths=[1.05,3.8,2.55],size=7.8)
para("Son çalışma çıktı üretimini tamamladı; GA’nın beklenen iyileştirme etkisi ise doğrulanmadı.")

# 5
doc.add_heading("5. Veri kaynakları ve doğrulama",level=1)
para("Colab’da iki Kaggle veri kümesi kullanıldı. DB2 dizininde iki CSV olasılığı görüldüğü için kayıt sayısı, sütunlar, sınıf dağılımı ve görüntü eşleşmeleri karşılaştırıldı.")
table(["Küme","Kaynak / etiket dosyası","Görüntü ve sınıf sayıları","Kontrol"],[
("DB1","sachinkumar413/covid-pneumonia-normal-chest-xray-images","5228; sınıf 1: 1802, 2: 1800, 3: 1626.","Tam eşleşme; unknown image 0."),
("DB2","jakeshbohaju/brain-tumor; Brain Tumor.csv","3762; sınıf 0: 2079, 1: 1683.","Tam eşleşme; missing/ambiguous 0.")],widths=[.65,2.35,2.1,2.25],size=8.1)
doc.add_heading("DB2 etiket CSV’si seçimi",level=2)
para("İlk keşifte Brain Tumor.csv (3762 kayıt) ile bt_dataset_t3.csv (1644 kayıt) birlikte görüldü. İkincinin Target dağılımı 1449/195 idi ve ana örnek sayısıyla uyuşmuyordu. Beklenen 3762 kayıt ve 2079/1683 dağılımını veren Brain Tumor.csv seçildi; böylece alternatif CSV yanlışlıkla ana analiz girdisi yapılmadı.")
doc.add_heading("Split ve features",level=2)
for x in [
"Beş seed için %70/%30 stratified split; son arşivde DB1 test=1569, DB2 test=1129 seed başına.",
"Colab’da DenseNet features: DB2 (3762, 1000), DB1 (5228, 1000); 1000-D pre-softmax logits.",
"WOA alt küme boyutları DB1 143, DB2 96 olarak sabit tutuldu.",
"Final metadata gerçek Kaggle kullanımını işaretler; bu, Kaggle’ın yerel Windows’ta çalıştırıldığı anlamına gelmez."]:
    bullet(x)

# 6
doc.add_heading("6. Yerel geliştirme, testler ve kanıt sınırları",level=1)
para("Yerel ortam Windows, Python 3.13.5, CPU-only PyTorch idi. TensorFlow/ImageNet ağırlıkları yerel ortama kurulmadı. Yerel testler gerçek görüntü özelliklerini veya Kaggle sonuçlarını değil, modül mantığını, leakage sınırlarını ve çıktı şemasını sentetik verilerle sınadı.")
table(["Kontrol","Kayıtlı sonuç","Anlamı / sınırı"],[
("Temel testler","24 passed (16.58 s), 27 passed (12.36 s), sonra LSE düzeltmesiyle 28 passed (13.33 s).","Sentetik birim testler; gerçek veri performansı değil."),
("Paper-aligned / ablation","32 passed (19.37 s); notebook JSON ve hücre sözdizimi kontrolü başarılı.","Notebook hücreleri sözdizimsel; Colab’da çalıştığı anlamına gelmez."),
("GA telemetri","34 passed (32.40 s), sonra 34 passed (13.37 s).","Tanı kodu ve telemetry davranışı sentetik test edildi."),
("Fitness hassasiyeti","35 passed (11.52 s).","Sentetik chunk-invariance testi geçti."),
("Float64 seed-0 hazırlığı","37 passed (20.67 s); notebook/ZIP kontrolü geçti.","Gerçek Colab koşusu o aşamada henüz yapılmamıştı."),
("Offspring mutasyon revision","37 passed (43.26 s), sayaç düzeltmesi sonrası 37 passed (23.80 s).","Yeni operatör akışı sentetik test edildi."),
("CPU GA benchmarkı","143 özellik, 3 kural, 2633 sentetik satır; 3 jenerasyon 0.423 s.","1000 jenerasyon süreleri yalnızca projeksiyondu."),
("Uçtan uca sentetik smoke","80×6; küçük açık override; 6.43 s.","Export/resume çalıştı; Kaggle performansı değildir.")],widths=[1.5,2.7,3.2],size=7.8)
para("RUN_LOG.md’de 10 başarılı pytest checkpoint’i kayıtlıdır: 24, 27, 28, 32, 34, 34, 35, 37, 37 ve 37 passed. Bu, 10 bağımsız araştırma deneyi anlamına gelmez; geliştirme boyunca tekrar koşulmuş test paketleridir. Son kayıt 37/37’dir.")
callout("Yerel doğrulama sınırı","Yerelde Kaggle indirme, DenseNet ImageNet çıkarımı, beş seed’li tam WOA/ANFIS/GA veya gerçek veri ablationı çalıştırılmadı. Bu adımlar kullanıcının Colab oturumunda yapıldı.")

# 7
doc.add_heading("7. Colab’da izlenen operasyon akışı",level=1)
doc.add_heading("Kurulum ve ilk veri/model hazırlığı",level=2)
for x in [
"Drive bağlandı; güncel src/, requirements-colab.txt ve ASSUMPTIONS.md dosyalarının Drive proje kökünde güncel olması gerektiği belirtildi.",
"Kaggle kimlik doğrulaması yapıldı; DB1 ve DB2 indirildi veya runtime cache’inden bulundu.",
"CSV’ler, sınıf etiketleri ve görüntü eşleşmeleri kontrol edildi. Önce alternatif DB2 CSV’si ayrıştırıldı, ardından ana CSV doğrulandı.",
"DenseNet201 ImageNet modeli indirildi ve features üretildi; kullanıcı (3762,1000) ile (5228,1000) şekillerini gördü.",
"Önce DB2 seed 0, sonra DB1 seed 0; ardından seed 1–4 resume ile çalıştırıldı."]:
    numbered(x)
doc.add_heading("Paper-aligned son tur ve ablationlar",level=2)
for x in [
"Yeni kod ayrı results_paper_aligned_offspring_mutation/ klasörüne yönlendirildi; eski çıktı üzerine yazılmadı.",
"Yeni Colab runtime için scikit-fuzzy kurulum hücresi eklendi. GA revision anahtarı nedeniyle eski operatör checkpoint’i yeniden kullanılmadı.",
"DB1/DB2 için seed 0–4 ana koşuları tamamlandı; A1–A6 hücreleri sırayla yürütüldü.",
"Kullanıcı hücre çıktıları: A1 8, A2 4, A3 6, A4 16, A5 12, A6 8 satır; toplam 54, duplicate 0.",
"Son kontrol: missing files [], main metrics 40, ablations 54, duplicate 0, ASSUMPTIONS.md mevcut.",
"ZIP indirildi ve yerelde içerik/bütünlük denetimine alındı."]:
    numbered(x)
para("Colab RUN_LOG.md restart/resume nedeniyle aynı aşama adlarını birden çok kez içerir. Bu süreleri toplayıp tek toplam çalışma süresi gibi sunmadık; logda cache hit’leri ve oturumlar karışmaktadır.")

# 8
doc.add_heading("8. Hata, uyarı ve yöntem riski kayıtları",level=1)
para("Aşağıdaki kayıtlar konuşma, yerel günlük ve ara/final ZIP’lerde görülen başlıca exception, veri seçimi, teslim kontrolü ve yöntem tanılarını birbirinden ayırır.")
doc.add_heading("8.1 Çalıştırma hataları ve düzeltmeler",level=2)
issue("1 — Örnek görüntü çiziminde shape/etiket uyuşmazlığı","ValueError: images must be an NHWC RGB batch aligned with labels.","Plot fonksiyonu NHWC RGB yığını ve aynı uzunlukta etiket dizisi bekliyordu; görüntü/label doğru beraber verilmemişti.","Örnekleri (images, labels) ikilisiyle geçecek notebook/plot çağrısı düzeltildi.","Düzeltildi; sonraki koşular metriklere ilerledi.")
issue("2 — A1’de singular LSE matrisi","torch.linalg.solve normal denklem matrisi singular olduğu için _LinAlgError verdi.","Normal denklemler float32’te sayısal olarak tekil/kötü koşullu hale geldi.","LSE normal denklemleri float64’te kuruldu/çözüldü; least-squares fallback eklendi; 28 sentetik test geçti.","Düzeltildi; A1 hücresi sonradan 8 satır verdi.")
issue("3 — FCM’de scikit-fuzzy eksik","ModuleNotFoundError: No module named skfuzzy; ardından Install scikit-fuzzy to initialize FCM.","Yeni Colab runtime temizdi ve rerun notebook’ta kurulum hücresi yoktu.","Drive mount sonrası scikit-fuzzy>=0.5 install/doğrulama hücresi eklendi; başarısız seed-0 hücresinden devam anlatıldı.","Son config scikit-fuzzy 0.5.0 kaydediyor.")
issue("4 — GA init isim uyuşmazlığı","A1’de ValueError: init must be 'anfis' or 'random'.","Experiment config açıklayıcı bir başlangıç etiketi kullanıyordu, fakat GA literal seçenek bekliyordu.","Ablation runner’da isim eşlemesi ve A2 random koluna açık override eklendi.","Düzeltildi; A1/A2 satırları üretildi.")
issue("5 — ASSUMPTIONS.md sonuç klasöründe yok","İlk sonuç kontrolünde ASSUMPTIONS.md False idi.","Export adımı config/log kopyalıyordu ama varsayımlar belgesini outputa koymuyordu.","Notebook copy/export adımı eklendi; kullanıcı sonraki kontrolde True ve eksik dosya [] gördü.","Son ZIP’te ASSUMPTIONS.md ve RUN_LOG.md var.")
issue("6 — Pytest temp dizin yazma izni","Pytest varsayılan temp alanında bazı Windows sandbox koşuları başlayamadı.","Sistem varsayılan geçici dizinine kısıtlı erişim vardı.","--basetemp .codex_tmp\\... ile geçici alan workspace içine alındı.","Çözüldü; test komutları çıktı/süreyle kaydedildi.")
doc.add_heading("8.2 Uyarı ve veri seçimi",level=2)
issue("7 — Wilcoxon RuntimeWarning","SciPy invalid value encountered in scalar divide uyarısı verdi.","İlk turda eşleştirilmiş ANFIS ve ANFIS-GA tahminleri aynıydı; fark dizisi tümüyle sıfırdı.","Uyarı fark bulunmadığı/istatistiğin tanımsızlığı olarak açıklandı; GA düzlüğü ayrıca teşhis edildi.","Eski sonuç GA kazanımı diye yorumlanmadı; final p değerleri ayrı hesaplandı.")
issue("8 — DB2’de iki CSV","Brain Tumor.csv (3762 kayıt) ve bt_dataset_t3.csv (1644 kayıt) bulundu; ikinci Target dağılımı 1449/195 idi.","CSV ismine göre seçim, yanlış eşlemeye yol açabilirdi.","Satır, sütun, sınıf sayısı ve image match karşılaştırıldı; 3762 kayıtlı Brain Tumor.csv seçildi.","Final metadata: eksik/belirsiz eşleşme 0.")
doc.add_heading("8.3 GA davranışı ve sayısal tutarlılık",level=2)
issue("9 — GA baseline ile aynı kaldı","İlk 10 seed’de parametreler/test tahminleri aynı, max fark 0; her 1000 satırlı eğri tek değerdeydi.","GA adım sayısını yürütse de daha iyi global kromozom kabul etmiyordu.","Train-only telemetri, diversity, roulette, offspring/mutation ve fitness probes eklendi.","İlk sürüm tanısı yapıldı; yeni paper-aligned sürüm de finalde düz kaldı.")
issue("10 — Float32 GA fitness chunk boyuna duyarlıydı","Gerçek Colab probe’unda DB2 aynı kromozomları chunk 1’de .2939514518, chunk 4/8’de .2939559221 verdi; aralık 4.47e-6. DB1 chunk 8 aralığı 2.98e-8 idi.","Float32 toplama/işlem sırası batch biçimiyle değişiyor; küçük görünen iyileşme sayısal gürültü seviyesindeydi.","rmse_batch float64’e taşındı, chunk-invariance testi eklendi. Colab v2 probe’u chunk 1/4/8 değerlerini eşit buldu.","Hassasiyet sorunu doğrulanıp düzeltildi; GA değerleri/RNG akışı küçültülmedi.")
issue("11 — Float64 batch ve forward aynı yolu kullanmıyordu","İlk float64 batch ile forward farkı DB2 1.1093e-4, DB1 8.1274e-5 idi.","Karşılaştırma yolları aynı precision ve çıkarım aritmetiğini kullanmıyordu.","Forward-double probe eklendi; v3’te farklar DB2 ~6.6e-15, DB1 ~2.1e-15 oldu. forward_double, final inference ve GA fitness ortaklandı.","Colab precision tanısı ve sentetik testler geçti; final config float64 kaydediyor.")
issue("12 — Mutasyonun hedefi çocuklar mı ebeveyn kopyaları mı?","Eski akış mutation’ı crossover çocuklarına değil ayrıca seçilen parent kopyalarına uyguluyordu; kullanıcı Şekil 8 akışını fark etti.","Kod operatör sırası figürle hizalı değildi; pm ve mu eşlemesi de tam açıklanmamıştı.","Kullanıcı öneriyi onayladı: pm=.7 ile 10 crossover çocuğundan 7’si seçilir; çocuk genleri mu=.1 ile uniform yenilenir. Yeni revision eski GA cache’lerini ayırdı.","Offspring mutation sürümü Colab’da çalıştı; survivor policy ve mu/metin çelişkisi belge varsayımı kaldı.")
issue("13 — Diagnostic crossover sayacı sınır kesimlerini iki kez saydı","Özet 5013/5009 gibi sayılar gösterdi; üç disjoint blok sayımı 5000 idi.","Toplam alanı blok sınırı kesimlerini tekrar ekliyordu; bu yalnızca özet sayaç problemiydi.","Hesap düzeltilip 37 sentetik test geçti; sonuç eğrileri/GA davranışı değişmedi.","Düzeltildi; gerçek olay sayısı 5 çift × 1000 jenerasyon = 5000 olarak okundu.")

# 9
doc.add_heading("9. Kaç deneme yapıldı? Sayılabilenler ve sayılamayanlar",level=1)
para("Deneme, pytest tekrarını, tanı ZIP’ini, Colab restart’ını, ana seed koşusunu veya ablation satırını ifade edebilir. Bunları tek bir toplama çevirmek yanıltıcıdır.")
table(["Sayım türü","Güvenilir sayı","Yorum"],[
("Başarılı pytest checkpoint’i","10 kayıtlı koşu","24, 27, 28, 32, 34, 34, 35, 37, 37, 37 passed; aynı testler kod geliştikçe tekrarlandı."),
("Son local test","37/37 geçti","Son kayıt diagnostic sayaç düzeltmesi sonrası 23.80 sn."),
("Kullanıcı ZIP paketleri","14 ad","Ek A’da listelenmiştir; bazıları güncelleme/tanı paketi, tam eğitim değil."),
("Ana metrik satırları","40","2 dataset × 2 model × 2 split × 5 seed."),
("Test prediction dosyası","20","2 dataset × 2 model × 5 seed."),
("GA maliyet eğrileri","10 × 1000 satır","Dataset × seed; her eğride tek benzersiz maliyet."),
("Ablation satırı","54","A1–A6, seed 0 kapsamı; dağılım aşağıda.")],widths=[1.8,1.45,4.15],size=8)
table(["Ablation","Satır","Kapsam"],[
("A1-WOA","4","WOA kolu."),
("A1-no-WOA","4","WOA’sız 1000 özellik kolu."),
("A2-fcm-lse","2","FCM+LSE GA başlangıcı, DB1 ve DB2."),
("A2-random","2","Random GA başlangıcı, DB1 ve DB2."),
("A3","6","Logistic Regression, SVM-RBF, KNN-5; iki dataset."),
("A4-R2/R3/R4/R5","16","Dört kural sayısı; her biri 4 kayıt."),
("A5 altı mapping","12","DB1 altı sınıf sıralaması; her biri 2 kayıt."),
("A6-div255 / A6-keras","8","İki preprocessing; her biri 4 kayıt."),
("Toplam","54","Ablation CSV’de tekrarlı kayıt yok.")],widths=[2.5,.65,4.25],size=8.1)
para("Colab RUN_LOG resume/restart nedeniyle bazı aşama isimleri ve süreler tekrarlanıyor; günlükten bağımsız sıfırdan koşu sayısı kesin çıkarılamaz. 14 ZIP, 14 tam eğitim demek değildir. Kesin ana koşu sayısı son çıktı sözleşmesinde 10 dataset/seed modeli ve 10 GA eğrisidir.")

# 10
doc.add_heading("10. Son gerçek veri sonuçları",level=1)
para("Ortalama ve örnek standart sapmalar, son ZIP’te metrics/metrics_all.csv içindeki test satırlarından 5 seed için hesaplandı. Accuracy 0–1 oranıdır.")
table(["Dataset","Model","Test RMSE ort. ± SD","Test accuracy ort. ± SD"],[
("DB1","ANFIS","0.3244 ± 0.0726","0.9383 ± 0.0103"),
("DB1","ANFIS-GA","0.3106 ± 0.0163","0.9036 ± 0.0123"),
("DB2","ANFIS","0.3061 ± 0.0061","0.8911 ± 0.0064"),
("DB2","ANFIS-GA","0.3125 ± 0.0032","0.8879 ± 0.0080")],widths=[.75,1.1,2.7,2.7],size=8.5)
doc.add_heading("Eşleştirilmiş Wilcoxon testleri",level=2)
table(["Dataset","Metrik","p","n","Yorum"],[
("DB1","RMSE",".6250","5","0.05’in altında değil."),
("DB1","accuracy",".0625","5","0.05’in altında değil."),
("DB2","RMSE",".0625","5","0.05’in altında değil."),
("DB2","accuracy",".6250","5","0.05’in altında değil.")],widths=[.8,1.0,.8,.55,4.1],size=8.4)
para("Hiçbir p değeri 0.05’in altında değil. Beş seed’li örneklem sınırlıdır; bulgu, bu kurulumda anlamlı fark saptanmadığını ifade eder, iki yöntemin kesin eşit olduğunu kanıtlamaz.")
doc.add_heading("GA eğrileri ve metriklerin yorumu",level=2)
for x in [
"10 eğrinin her biri 1000 kayıtlı iterasyon içeriyor; her birinde bir benzersiz best_train_rmse var. Başlangıç ve bitiş maliyeti aynı.",
"GA, ana koşulda başlangıç FCM-LSE train çözümünü geliştirmedi. İterasyonların tamamlanması optimizasyon kazanımı sayılmaz.",
"DB1’de GA RMSE ortalaması daha düşük, fakat doğruluk 0.9383’ten 0.9036’ya geriledi; Wilcoxon anlamlı değil.",
"DB2’de GA RMSE daha yüksek ve doğruluk az miktarda daha düşük; Wilcoxon anlamlı değil."]:
    bullet(x)
doc.add_heading("Seed-0 A2 ve A3 bulguları",level=2)
para("A2 random kolu: DB1 RMSE 1685.4238 / accuracy .3461; FCM-LSE .3361 / .8840. DB2 random 825.6783 / .4987; FCM-LSE .3081 / .8849. Tek seed’li sonuç, ana beş seed karşılaştırmasının yerini almaz.")
para("A3 tek seed keşif karşılaştırması: DB1’de SVM-RBF accuracy .9560, Logistic Regression .9503, KNN-5 .9420; DB2’de SVM-RBF .9123, KNN-5 .9043, Logistic Regression .8760. Bu değerler genel üstünlük/istatistiksel anlamlılık kanıtı değildir.")

# 11
doc.add_heading("11. Son ZIP’in teknik denetimi",level=1)
para("Fuzzy_Pro_results_paper_aligned_offspring_mutation.zip arşivi bütünlük kontrolünden geçirildi; içindeki CSV/JSON, tahmin ve şekil dosyaları sayıldı.")
table(["Denetim","Bulgu"],[
("ZIP","CRC/integrity başarılı; 141 dosya."),
("Metadata","config.json, data_summary.json, RUN_LOG.md ve ASSUMPTIONS.md mevcut."),
("CSV sözleşmesi","metrics_all 40 satır; ablation_summary 54 satır."),
("Tekrar kayıt","Ana metrik ve ablation tablolarında yinelenen kayıt yok."),
("Prediction","20 test prediction CSV’sinden metrikler tekrar hesaplandı; metrics_all ile eşleşti."),
("Confusion matrix","20 matris toplamı test boylarına uydu: DB1 1569, DB2 1129/seed."),
("GA eğrileri","10 × 1000 satır; hepsi non-increasing ve düz, her eğride tek maliyet."),
("Şekiller","41 PNG açılabilirlik kontrollerinden geçti."),
("Dataset sayımları","DB1 5228, DB2 3762; beklenen sınıf adetleriyle eşleşme; DB2 missing/ambiguous 0.")],widths=[1.5,5.9],size=8.1)
callout("Arşiv bütünlüğü ≠ bilimsel sonuç başarısı","Paketi açabilmek ve dosya kontrollerinin geçmesi pipeline’ın teslim edilebilir olduğunu gösterir. Düz GA eğrileri ve metrikler ise makaledeki iyileştirme etkisinin elde edildiğini göstermiyor.")

# 12
doc.add_heading("12. Makaleyle farklar, varsayımlar ve sınırlılıklar",level=1)
doc.add_heading("Makalede eksik bırakılan uygulama ayrıntıları",level=2)
for x in [
"WOA sürekli vektöründen sabit sayıda ikili özellik seçmek için top-k kullanıldı; makale tam projeksiyon kuralı vermiyor.",
"FCM sigma üretimi, başlatma/eşik ayrıntıları eksikti; eğitim-only FCM ve belgelenmiş sigma tabanı kullanıldı.",
"GA roulette dönüşümü açık değildi; exp(-beta × RMSE / ortalama RMSE) sabit tercih oldu.",
"GA popülasyon perturbasyonu ve sınırlar eksikti; aralık tabanlı perturbasyon ve blok sınırları belgelendi.",
"Survivor selection tarif edilmedi; eski popülasyon + mutasyondan geçmiş çocuklardan elitist 25 birey tutuldu.",
"Metindeki mutasyon olasılığı ≤.05 ile tabloda mu=.1 çelişiyor; mu=.1 korundu ve belirsizlik raporlandı.",
"Tek noktalı crossover’da gamma=.7 etkin değil; parametre kayıtta tutuldu.",
"Ordinal scalar ANFIS çıkışı sınıf koduna yuvarlama/kırpmayla çevrildi; sınıflandırma metrikleri bu varsayımla raporlandı."]:
    bullet(x)
doc.add_heading("Genellenebilirlik ve tekrar üretilebilirlik sınırları",level=2)
for x in [
"Ana karşılaştırma beş seed; Wilcoxon gücü sınırlı.",
"A1–A6 seed 0 kapsamlıdır; 5-seed ana ölçümle aynı kanıt gücünde değildir.",
"ANFIS skaler ordinal hedef tahmin edip sınıfa yuvarlanır; sınıflar arası sıra/mesafe varsayımı taşır.",
"Özellikler DenseNet logits katmanına ve preprocessing’e bağlıdır; A6 bu tercihi inceler.",
"Orijinal kaynak kodu, görüntü sıralaması ve kütüphane sürümleri birebir sabit değilse makale sayılarıyla aynı sonuç garanti edilemez.",
"GA eğrilerinin düz kalması, optimizasyon etkisinin doğrulanmadığı anlamına gelir; aynı ayarı tekrar etmek tek başına kanıt sağlamaz."]:
    bullet(x)

# 13
doc.add_heading("13. Sonuç: ne tamamlandı, ne kaldı?",level=1)
doc.add_heading("Tamamlanan işler",level=2)
for x in [
"TensorFlow olmadan geliştirilebilen modüler kod ve sentetik test paketi.",
"Colab Kaggle/DenseNet akışı, cache/resume düzeni ve kağıtla hizalı GA revision’ı.",
"İki veri kümesinde görüntü eşleşmesi ve sınıf sayımı kontrolü.",
"Beş seed’li ana sonuçlar ve A1–A6 ablation tabloları.",
"Float32 batch fitness sorununun bulunması; float64 ortak değerlendirme yolunun uygulanması.",
"Çaprazlama sonrası çocuk mutasyonu düzeltmesi ve eski GA checkpoint’lerinin ayrılması.",
"Son ZIP’in metrik, tahmin, confusion, eğri, şekil ve bütünlük kontrolleri."]:
    bullet(x)
doc.add_heading("Açık kalan bilimsel sonuç",level=2)
para("Ana GA eğrilerinin her seed’de aynı kalması, optimizer’ın FCM-LSE başlangıç çözümünü iyileştirmediğini gösteriyor. Bu veriler “GA, ANFIS’i iyileştirir” iddiasını desteklemiyor. Doğru sonuç, bu uygulama ve splitlerde beklenen GA kazanımının gözlenmemiş olmasıdır; makalenin iddiasına eşdeğer başarı yazılmamalıdır.")
callout("Pratik kapanış","Mevcut Colab deneyleri ve paket üretimi tamamlandı; aynı ayarlarla tekrar çalıştırmak zorunlu bir sonraki adım değil. Sonraki akademik adım bu bulguları analiz/rapor/sunuma doğru biçimde aktarmaktır. Yeni model ayarı denenirse ayrı ve önceden gerekçelendirilmiş deney olarak kaydedilmeli; test sonuçları tuning için kullanılmamalıdır.","E2F0D9")

# Ek A
doc.add_page_break()
doc.add_heading("Ek A. Kullanıcının ilettiği sonuç ve tanı ZIP’leri",level=1)
para("Konuşmada paylaşılmış 14 adlı ZIP ekinden derlendi. Paket sürüm sayısı, tam eğitim denemesi sayısı değildir.")
for name,desc in [
("Fuzzy_Pro_results (1).zip","İlk gerçek sonuç paketi."),
("Fuzzy_Pro_results_paper_aligned.zip","İlk paper-aligned sonuç turu."),
("ga_diagnostics_paper_aligned.zip","GA düz eğri için ilk tanı."),
("ga_diagnostics_paper_aligned_v2.zip","Roulette, crossover/mutation ve çeşitlilik telemetrisi."),
("ga_fitness_consistency_probe.zip","Aynı kromozomun batch/chunk fitness testi."),
("ga_fitness_consistency_probe_v2.zip","Float64 sonrası chunk tutarlılığı."),
("ga_fitness_consistency_probe_v3.zip","Forward-double ile batch fitness tutarlılığı."),
("Fuzzy_Pro_results_paper_aligned_f64_seed0.zip","Float64 seed-0 rerun sonucu."),
("ga_diagnostics_f64_seed0.zip","Float64 seed-0 GA operatör tanısı."),
("Fuzzy_Pro_results_paper_aligned_f64_full.zip","Float64 tam seed devamı."),
("Fuzzy_Pro_results_paper_aligned_f64_full_with_ablations.zip","Ablation eklenmiş float64 sonuç turu."),
("ga_diagnostics_A2_random_seed0.zip","A2 random başlangıç tanısı."),
("ga_offspring_mutation_diagnostic_seed0.zip","Offspring mutation revision seed-0 tanısı."),
("Fuzzy_Pro_results_paper_aligned_offspring_mutation.zip","Son tam çıktı paketi; bu raporun ana sonuç kaynağı.")]:
    p=doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after=Pt(3)
    r=p.add_run(name+" — "); r.bold=True; p.add_run(desc)

# Ek B
doc.add_heading("Ek B. Sonuç klasörünün temel dosyaları",level=1)
table(["Dizin / dosya","Rol"],[
("config.json","Dataset, seed, WOA/FCM/ANFIS/GA ayarları ve yazılım sürümleri."),
("data_summary.json","Sınıf/görüntü sayımları, eşleşmeler, feature boyutu ve split boyları."),
("metrics/metrics_all.csv","40 ana ölçüm; dataset/model/train-test/seed."),
("metrics/summary.csv","Ana metrik özetleri."),
("metrics/paper_reference.csv","Makaleden referans değerleri; ölçülen sonuçtan ayrı tutulur."),
("ablation/ablation_summary.csv","54 A1–A6 satırı."),
("stats/wilcoxon.csv","Eşleştirilmiş seed karşılaştırmaları."),
("predictions/ ve confusion/","Test tahminleri ve confusion matrisleri."),
("curves/ ve woa/","ANFIS/GA eğitim ve WOA arama kayıtları."),
("mf/ ve figures/","Üyelik fonksiyonları ve şekiller."),
("ASSUMPTIONS.md, RUN_LOG.md","Yöntem tercihleri/çelişkiler ve Colab aşama/resume logu.")],widths=[2.1,5.25],size=8.4)

# Ek C
doc.add_page_break()
doc.add_heading("Ek C. Terimler ve izlenebilir kaynaklar",level=1)
table(["Terim","Bu projedeki anlamı"],[
("ANFIS","Sugeno kuralları ve öğrenilen üyelik/sonuç parametreleri olan adaptif nöro-bulanık sistem."),
("FCM","Fuzzy C-Means; ANFIS öncül üyelik merkezlerini eğitim verisinden başlatır."),
("LSE","Least Squares Estimation; Sugeno sonuç parametreleri için en küçük kareler çözümü."),
("WOA","Whale Optimization Algorithm; eğitim içi doğrulamayla feature alt kümesi seçer."),
("GA","Genetic Algorithm; ANFIS parametre kromozomlarını train RMSE’ye göre arar."),
("Seed","Bölme ve rastgeleliği tekrar üretilebilir kılan başlangıç değeri."),
("Leakage","Test bilgisinin normalizasyon, seçim, eğitim veya tuning’e sızması.")],widths=[1.15,6.2],size=8.4)
doc.add_heading("İzlenebilir kaynaklar",level=2)
for x in [
"Rashed, M. & Popescu, D. (2024). “Medical Image-Based Diagnosis Using a Hybrid ANFIS Optimized by GA with a Deep Network Model for Features Extraction.” Mathematics, 12(5), 633. Kullanıcı PDF’si: mathematics-12-00633-with-cover.pdf.",
"codex_gorev_dosyasi.md — bağlayıcı görev sözleşmesi.",
"RUN_LOG.md — yerel sentetik testler ve geliştirme/tanı tarihçesi. Bu dosyanın önceki notları ile son ZIP içindeki Colab logu farklı kanıt türleridir.",
"ASSUMPTIONS.md — makale dışı teknik tercihler, GA belirsizlikleri ve leakage politikası.",
"Fuzzy_Pro_results_paper_aligned_offspring_mutation.zip — kullanıcı Colab’ından gelen gerçek Kaggle işaretli son sonuç arşivi."]:
    bullet(x)
para("Bu raporun metrik tablosu son arşivdeki ölçümlere dayanır; önceki ZIP’ler hata ayıklama ve yöntem evriminin izidir. Eski turdaki değerler son revizyon sonucu gibi aktarılmamalıdır.")

props=doc.core_properties
props.title="Fuzzy Projesinin A’dan Z’ye Süreç Raporu"
props.subject="Kod geliştirme, Colab deneyleri, hata ayıklama ve sonuç denetimi"
props.author="OpenAI Codex"
props.keywords="ANFIS, GA, WOA, DenseNet-201, Colab, proje süreci"
for p in doc.paragraphs:
    if p.style and p.style.name.startswith("Heading"): p.paragraph_format.keep_with_next=True
doc.save(OUT)
print(str(OUT)); print("bytes",OUT.stat().st_size,"paragraphs",len(doc.paragraphs),"tables",len(doc.tables))
