"""Sunum hazırlık ve anlatım raporu (Word): projenin aşamaları, şekil/tablo okuma rehberi,
kütüphaneler, kavramlar, canlı gösterim adımları ve olası sorular.

Kullanım: python scripts/sunum_raporu.py  ->  rapor/UGB_Sunum_Anlatim_Raporu.docx
"""
import pandas as pd

import rapor_olustur as ro
from rapor_olustur import COND, FP, PRF, A, T, t

F, TB, OUT = ro.F, ro.TB, ro.OUT
pc, hl, hp = ro.pc, ro.hl, ro.hp


def main():
    b = ro.Belge()
    h = {k: (A(hl, k), A(hl, k, "cor")) for k in COND}
    gain5 = (h[5][1] / h[1][1] - 1) * 100
    nz = {k: A(hl, k, "noise_l") for k in COND}
    f1nz = {k: PRF(hp, k, "noise_l") for k in COND}
    tm = pd.read_csv(TB / "Tablo_11_sure_olcumleri.csv")
    tms = [float(x.replace(",", ".")) for x in tm["Toplam (ms)"]]
    fps = [float(x.replace(",", ".")) for x in tm["FPS"]]

    b.kapak_karabuk("Kenar yapay zekâ çipinde çelik yüzey hata tespitinin bozulmalara dayanıklılığı",
                    "Uygulamalı Bilgisayarlı Görme", "Sunum Hazırlık ve Anlatım Raporu", "Enes BOZKURT", "2628133005",
                    "Dr. Öğr. Üyesi İdris KAHRAMAN", "Aralık 2026")
    b.icindekiler_sayfasi()
    b.govde_baslat()

    # 1
    b.baslik("1. Bu Raporun Amacı ve Tek Cümlelik Özet", 1)
    b.p("Bu rapor, ana proje raporunun yüz yüze sunumunu kolaylaştırmak için hazırlanmıştır. Her aşamada ne yapıldığı, "
        "neden yapıldığı, hangi dosya ve kütüphanenin kullanıldığı, her şeklin ve tablonun nasıl okunacağı ve sunumda ne "
        "söylenebileceği sırasıyla anlatılmaktadır. Sonda canlı gösterim adımları ve olası sorular yer almaktadır.")
    b.p(f"Projenin tek cümlelik özeti şöyledir: Çelik yüzey hatalarını bulan YOLO11n modelini 8 bitlik tamsayıya sıkıştırıp Raspberry "
        f"Pi 5 üzerindeki Hailo-10H çipinde çalıştırdık; gürültü doğruluğu en çok düşüren bozulmadır, bozuk görüntülerle "
        f"kalibrasyon işe yaramamıştır, medyan filtre ise yalnızca gürültü algılandığında uygulandığında temiz doğruluğu "
        f"bozmadan bozuk görüntülerde ortalama {T(gain5, 'e', yuzde=True)} varan iyileşme sağlamaktadır.")
    b.baslik("1.1. Önerilen Sunum Akışı (12–15 dakika)", 2)
    b.tablo("Önerilen sunum akışı", [
        ['Problem', '1 dk', 'Hat kamerasındaki gürültü, bulanıklık ve karanlık; modeli ucuz kenar cihazda çalıştırmak için INT8 sıkıştırma gerekir. Soru: bozuk görüntüde ne olur, nasıl korunur?'],
        ['Veri ve ayrım', '1 dk', 'NEU-DET, 6 sınıf, 1800 görüntü; 1260/270/270 dengeli ayrım (Şekil 1, Tablo 1).'],
        ['Bozulmalar', '1 dk', 'Altı bozuk test kümesi (Şekil 2).'],
        ['Yöntem akışı', '2 dk', 'Şekil 3 üzerinden eğitim ve ONNX ve iki INT8 yolu (PC ve Hailo) ve ortak ölçüm. Altı durumu Tablo 3 ile tanıtın.'],
        ['Ön işleme fikri', '1 dk', 'Şekil 4: sabit filtre temiz görüntüyü de değiştirir, kapılı filtre dokunmaz.'],
        ['Eğitim', '1 dk', 'Şekil 5 ve Tablo 5: üç tohum, aşırı öğrenme yok.'],
        ['Ana sonuç', '3 dk', 'Tablo 7 ve Şekil 6, ardından radar Şekil 7. Mesaj: gürültü en zararlı, kalibrasyon işe yaramıyor, kapılı medyan kazandırıyor.'],
        ['Platform farkı', '1 dk', "Şekil 8: PC benzetimi ile Hailo temiz kalibrasyonda aynı; karışık kalibrasyon Hailo'da bir tohumda temiz mAP'i düşürdü."],
        ['F1 ve karışıklık matrisi', '2 dk', 'Şekil 9–11: bozulmada model yanlış alarm vermiyor, hata kaçırıyor.'],
        ['Hız', '1 dk', "Şekil 13: Pi işlemcisi 12 FPS, Hailo 24 FPS; filtre ek yükü 1 ms'nin altında."],
        ['Canlı gösterim', '2 dk', 'Doğrulama paketi ile tek komut (Bölüm 6).'],
        ['Sonuç', '30 sn', '"Filtre mi, kalibrasyon mu?" sorusu "filtre ne zaman?" sorusuna dönüşüyor.']], ["Bölüm", "Süre", "İçerik"], sola=(0, 2), genislik=[3.5, 1.8, 10.7])

    # 2
    b.baslik("2. Aşama Aşama Yapılan İşler", 1)
    asamalar = [
        ("2.1. Veri Hazırlama", "NEU-DET görüntüleri ve Pascal VOC biçimindeki XML etiketleri YOLO biçimine (sınıf, merkez x, "
         "merkez y, genişlik, yükseklik; 0–1 aralığında) çevrildi. Her sınıftan 210/45/45 görüntü eğitim/doğrulama/test "
         "kümelerine ayrıldı (tohum 42).", "Sınıf dengesini korumak ve test kümesini hiçbir ayar seçiminde kullanmamak.",
         "scripts/prepare_data.py; OpenCV, NumPy", "data/yolo/ (images, labels, splits), Tablo 1, Şekil 1"),
        ("2.2. Bozuk Test Kümeleri", "270 test görüntüsüne Gauss gürültüsü (σ = 0,08 / 0,18), Gauss bulanıklığı (σ = 1 / 3) ve "
         "gama karartması (γ = 1,8 / 2,5) eklendi; temizle birlikte 7 küme.", "Gerçek hat koşullarını iki şiddette "
         "benzetmek (ImageNet-C düzeni).", "scripts/prepare_data.py ve common.py; OpenCV, NumPy", "data/corrupted/, Şekil 2"),
        ("2.3. Model Eğitimi", "YOLO11n, COCO ön eğitimli ağırlıklardan başlatılıp 150 epoch, 640 giriş, batch 16 ile üç farklı "
         "tohumla eğitildi.", "Tohum etkisini ölçmek ve sonuçları ortalama ± standart sapma ile vermek.",
         "scripts/train.py; Ultralytics 8.4.249, PyTorch 2.11 (RTX 4050)", "runs/yolo11n_s0..s2, Şekil 5, Tablo 5"),
        ("2.4. Modelin ONNX'e Aktarılması ve Kesilmesi", "Model ONNX'e aktarıldı ve Detect katmanının altı ham çıkışında "
         "kesildi (3 ölçek × kutu + sınıf).", "Hailo derleyicisi bu kesimi ister; ayrıca kutu çözme ve NMS her platformda aynı "
         "Python koduyla yapılsın diye.", "scripts/export_onnx.py; ONNX 1.24", "models/s*/heads.onnx"),
        ("2.5. Ön İşleme Ayarlarının Seçimi", "Doğrulama kümesinde 21 medyan + CLAHE ayarı denendi; ayrıca gürültü tahmini ile "
         "kapı eşiği (0,06) ve medyan çekirdeği (5 × 5) seçildi.", "Test kümesine dokunmadan en iyi ayarları bulmak.",
         "scripts/tune_preprocess.py, tune_gated.py; OpenCV", "results/preprocess_fixed.json, preprocess_gated.json, Şekil 4"),
        ("2.6. Bilgisayarda INT8 Nicemleme", "ONNX Runtime ile statik INT8 (QDQ) nicemleme; temiz (1024) ve karışık (512 + 512) "
         "kalibrasyon kümeleri.", "Hailo öncesi bir benzetim elde etmek ve platform farkını ölçmek.",
         "scripts/quantize_ort.py, eval_all.py; ONNX Runtime 1.26", "results/pc_test.csv, Tablo 6"),
        ("2.7. Hailo-10H için Derleme", "Hailo Dataflow Compiler 5.1.0, Windows üzerindeki WSL2 Ubuntu 22.04'e kuruldu. Her "
         "tohum ve kalibrasyon için ayrı HEF dosyası derlendi (6 dosya, her biri işlemcide yaklaşık 50 dk). Bias Correction "
         "adımı yaklaşık 18 GB geçici dosya yazdığı için derleme Linux diskinde yapıldı.",
         "Modeli Hailo çipinin anlayacağı ikili biçime çevirmek.", "scripts/compile_hef.py, compile_hef_data.py; Hailo DFC 5.1.0",
         "hef/yolo11n_s{0,1,2}_{clean,mixed}.hef"),
        ("2.8. Raspberry Pi 5 + Hailo-10H Ölçümleri", "HEF dosyaları Pi'ye kopyalandı, HailoRT 5.1.1 ile 6 durum × 3 tohum × "
         "7 küme ölçüldü. Ölçüm sırasında sıcaklık ve kısılma kaydedildi; Pi ekranında canlı durum paneli çalıştı.",
         "Sonuçları gerçek kenar donanımında elde etmek.", "scripts/eval_hailo.py, pi_dashboard/; hailo_platform, NumPy, OpenCV",
         "results/hailo_test.csv, Tablo 7, Şekil 6"),
        ("2.9. Analiz ve Raporlama", "mAP, rPC, kesinlik/duyarlılık/F1, karışıklık matrisi, platform karşılaştırması, süre ve "
         "hata analizi hesaplandı; tüm şekil ve tablolar tek betikle üretildi.", "Sonuçları ölçütlerle ve görsellerle "
         "açıklamak.", "scripts/analyze.py, metrics_prf.py, compare_platforms.py, make_figures.py, rapor_olustur.py; "
         "pandas, Matplotlib, python-docx", "sekiller_ve_tablolar/, rapor/"),
    ]
    for bas, ne, neden, kod, cikti in asamalar:
        b.baslik(bas, 2)
        b.tablo(bas.split(". ", 1)[1], [["Ne yapıldı", ne], ["Neden", neden], ["Kod ve kütüphane", kod], ["Çıktı", cikti]],
                ["Başlık", "Açıklama"], sola=(0, 1), genislik=[3.5, 12.5])

    # 3
    b.baslik("3. Şekil ve Tabloları Okuma Rehberi", 1)
    b.p("Aşağıda her şekil, ana rapordaki numarasıyla birlikte verilmiştir. \"Nasıl okunur\" kısmı grafiğin eksenlerini, "
        "\"Ne söylenir\" kısmı ise sunumda verilecek mesajı içerir.")
    rehber = [
        ("Sekil_01_veri_bolunmesi_sinif_dagilimi.png", "Şekil 1. Veri ayrımı",
         "Sol panelde her sınıfın görüntü sayısı, sağda etiketli kutu sayısı; renkler eğitim, doğrulama ve test kümeleridir.",
         "Görüntü sayısı her sınıfta eşittir. Kutu sayısı farklıdır, çünkü bir görüntüde birden fazla hata olabilir; "
         "kalıntı ve leke sınıflarında görüntü başına daha çok kutu vardır."),
        ("Sekil_02_bozulma_ornekleri.png", "Şekil 2. Bozulma örnekleri",
         "Satırlar hata sınıfı, sütunlar test kümesidir.",
         "Yüksek gürültüde (σ = 0,18) hatalar gözle de zor seçilmektedir; karanlık ise yapıyı korur."),
        ("Sekil_03_yontem_akisi.png", "Şekil 3. Yöntem akışı",
         "Üst satır eğitim ve nicemleme, alt satır test ve ölçüm adımlarıdır.",
         "Aynı model iki yoldan INT8'e çevrildi ve ölçümler aynı kodla yapıldı; bu, platform farkını adil ölçmemizi sağladı."),
        ("Sekil_04_on_isleme_ornegi.png", "Şekil 4. Ön işleme örneği",
         "Üst satır temiz, alt satır gürültülü görüntü; sütunlar girdi, sabit filtre, kapılı filtre ve histogramdır. σ̂ tahmin "
         "edilen gürültü düzeyidir.",
         "Temiz görüntüde σ̂ küçük olduğu için kapılı filtre devreye girmez; sabit filtre ise temiz görüntünün dağılımını da "
         "değiştirir."),
        ("Sekil_05_egitim_egrileri.png", "Şekil 5. Eğitim eğrileri",
         "(a) kayıp, (b) doğrulama mAP, (c) kesinlik ve duyarlılık; renkler tohumlardır.",
         "Doğrulama kaybı yükselmiyor, mAP düşmüyor: aşırı öğrenme yok. Üç tohum birbirine yakın."),
        ("Sekil_06_Hailo10H_bozulma_basina_mAP.png", "Şekil 6. Bozulma başına mAP",
         "Her grup bir test kümesi, her çubuk bir durumdur; hata çubukları tohumlar arası standart sapmadır.",
         f"Gürültüde çubuklar çok kısa; pembe (kapılı medyan) çubuk gürültüde en yüksek, temizde ise temel modelle aynı. "
         f"σ = 0,08'de mAP {T(nz[1], 'den')} {T(nz[5], 'e')} çıkıyor."),
        ("Sekil_07_radar_bozulma_ve_sinif.png", "Şekil 7. Radar grafikleri",
         "Her eksen bir test kümesi (a) veya bir sınıftır (b); merkezden uzaklık mAP değeridir. Çokgen ne kadar büyükse o kadar iyi.",
         "Kapılı medyan çokgeni yalnızca gürültü eksenlerinde dışa taşıyor; sabit filtre temiz ve karanlık eksenlerde içe çekiliyor."),
        ("Sekil_08_platform_karsilastirmasi_PC_Hailo.png", "Şekil 8. PC ve Hailo karşılaştırması",
         "Mavi PC'deki INT8 benzetimi, turuncu Hailo-10H'dir; numaralar Tablo 3'teki durumlardır.",
         "Temiz kalibrasyonda iki platform neredeyse aynı; karışık kalibrasyonda (3, 4, 6) Hailo ortalamada biraz daha düşük, fark tek tohumdan geliyor. Bozuk "
         "kalibrasyonun sonucu gerçek çipte tohuma bağlı ve daha az öngörülebilir."),
        ("Sekil_09_Hailo10H_kesinlik_duyarlilik_F1.png", "Şekil 9. Kesinlik, duyarlılık, F1",
         "Güven ≥ 0,25 ve IoU ≥ 0,5 çalışma noktasında; (a) temiz, (b) bozuk ortalama.",
         f"Bozulmada duyarlılık kesinlikten çok daha fazla düşüyor: model hata kaçırıyor. Gürültüde F1 {T(f1nz[1], 'den')} "
         f"{T(f1nz[5], 'e')} çıkıyor."),
        ("Sekil_10_radar_kesinlik_duyarlilik_F1.png", "Şekil 10. P/R/F1 radar", "Üç eksen kesinlik, duyarlılık ve F1'dir.",
         "Bozuk ortalamada pembe çokgen (kapılı medyan) en büyüktür."),
        ("Sekil_11_Hailo10H_karisiklik_matrisleri.png", "Şekil 11. Karışıklık matrisleri",
         "Satır tahmin, sütun gerçek sınıf; köşegen doğru tespit, son satır kaçırılan kutular, son sütun yanlış alarmlardır.",
         "Sınıflar birbirine pek karışmıyor; sorun kaçırma. Gürültüde kaçırma çok artıyor, kapılı medyan bunu azaltıyor."),
        ("Sekil_12_Hailo10H_rPC_isi_haritasi.png", "Şekil 12. rPC ısı haritası",
         "Her hücre bozuk mAP / temiz mAP oranıdır; 1'e yakın (koyu) daha dayanıklı.",
         "Gürültü sütunları en açık renkte; kapılı medyan satırında gürültü hücreleri koyulaşıyor."),
        ("Sekil_13_sure_karsilastirmasi.png", "Şekil 13. Süre karşılaştırması",
         "Yığılmış çubuklar girdi hazırlama, çıkarım ve son işlemedir.",
         f"Pi işlemcisinde INT8 {t(tms[1], 1)} ms, Hailo ile {t(tms[2], 1)} ms ({t(fps[2], 1)} FPS). Hailo'da süre artık son "
         f"işlemede; çipin ham hızı 225 FPS."),
        ("Sekil_14_hata_analizi_ornekleri.png", "Şekil 14. Hata analizi",
         "Sütunlar: gerçek etiket (yeşil), temiz tahmin (mavi), gürültülü tahmin (kırmızı), kapılı medyan (pembe).",
         "Gürültüde kaçırılan hataların bir kısmı kapılı medyanla geri geliyor."),
    ]
    for dosya, bas, oku, soyle in rehber:
        b.baslik(bas, 2)
        b.sekil(F / dosya, bas.split(". ", 1)[1], 14)
        b.p(f"Nasıl okunur: {oku} Sunumda söylenecek mesaj: {soyle}")
    b.baslik("3.1. Tablolar", 2)
    b.tablo("Ana rapordaki tabloların içeriği ve dosyaları", [
        ["1", "Veri ayrımı ve sınıf dağılımı", "Tablo_01_veri_bolunmesi.csv"],
        ["2", "Eğitim ayarları", "Tablo_02_egitim_ayarlari.csv"],
        ["3", "Karşılaştırılan altı durum", "Rapor içinde"],
        ["4", "Yazılım ve donanım sürümleri", "Tablo_12_yazilim_ve_donanim.csv"],
        ["5", "Eğitim sonuçları (doğrulama)", "Tablo_03_egitim_sonuclari_dogrulama.csv"],
        ["6", "PC INT8 mAP sonuçları", "Tablo_04_PC_ONNX_INT8_mAP.csv"],
        ["7", "Hailo-10H mAP sonuçları", "Tablo_05_Hailo10H_mAP.csv"],
        ["8", "PC ve Hailo farkı", "Tablo_07_PC_ve_Hailo_karsilastirmasi.csv"],
        ["9", "Kesinlik, duyarlılık, F1, tespit doğruluğu", "Tablo_08_kesinlik_duyarlilik_F1.csv"],
        ["10", "rPC", "Tablo_06_Hailo10H_rPC.csv"],
        ["11", "Sınıf bazında AP", "Tablo_09_sinif_bazinda_AP.csv"],
        ["12", "Süre ölçümleri", "Tablo_11_sure_olcumleri.csv"],
        ["13", "Araştırma sorularının özeti", "Rapor içinde"]],
        ["Rapor tablo no", "İçerik", "Dosya (sekiller_ve_tablolar/tablolar/)"], sola=(1, 2))
    b.p("Tüm tablolar ayrıca tek bir Excel dosyasında (Tum_Tablolar.xlsx) sayfa sayfa yer almaktadır.")

    # 4
    b.baslik("4. Kullanılan Kütüphaneler ve Görevleri", 1)
    b.tablo("Kütüphaneler, sürümler ve projede ne için kullanıldıkları", [
        ["Ultralytics", "8.4.249", "YOLO11n eğitimi, ONNX'e aktarma"],
        ["PyTorch (CUDA 12.8)", "2.11.0", "Eğitimin GPU'da çalışması"],
        ["ONNX", "1.24.0", "Modelin ara biçimi, Detect başının kesilmesi"],
        ["ONNX Runtime", "1.26.0 (PC), 1.32.0 (Pi)", "PC'de FP32/INT8 çıkarım, statik INT8 nicemleme; Pi işlemcisinde süre ölçümü"],
        ["Hailo Dataflow Compiler", "5.1.0", "ONNX modelini kalibrasyonla nicemleyip HEF dosyasına derleme"],
        ["HailoRT, hailo_platform", "5.1.1", "Pi üzerinde HEF dosyasını Hailo-10H'de çalıştırma"],
        ["OpenCV", "5.1.0 (PC), 4.10.0 (Pi)", "Görüntü okuma, bozulma ekleme, medyan filtre, CLAHE, yeniden boyutlandırma"],
        ["NumPy", "2.5.5 (PC), 2.2.4 (Pi)", "Kutu çözme, NMS, IoU, mAP ve gürültü tahmini hesapları"],
        ["pandas", "3.1.2", "Sonuç tablolarının birleştirilmesi ve özetlenmesi"],
        ["Matplotlib", "3.11.2", "Tüm grafikler (radar, çubuk, ısı haritası)"],
        ["SciPy", "1.18.1", "İstatistiksel yardımcı hesaplar"],
        ["python-docx, openpyxl", "1.x, 3.1.5", "Word raporu ve Excel tablolarının üretilmesi"]],
        ["Kütüphane", "Sürüm", "Görevi"], sola=(0, 2), genislik=[4, 3.5, 8.5])

    # 5
    b.baslik("5. Temel Kavramlar", 1)
    kav = [
        ("INT8 nicemleme", "Ağırlık ve ara çıkışların 32 bit kayan nokta yerine 8 bit tamsayıyla temsil edilmesi. Model ~4 kat "
         "küçülür ve NPU'da çok hızlı çalışır; karşılığında küçük bir doğruluk kaybı olabilir."),
        ("Kalibrasyon", "Nicemlemede her katmanın değer aralığını belirlemek için modelden geçirilen küçük görüntü kümesi. "
         "Bu projede temiz (1024) ve karışık (512 temiz + 512 bozuk) iki küme kullanıldı."),
        ("NPU / Hailo-10H", "Sinir ağı işlemcisi. Raspberry Pi AI HAT+ 2 kartında bulunur; HEF biçimindeki modelleri çalıştırır."),
        ("HEF", "Hailo derleyicisinin ürettiği, çipe yüklenen ikili model dosyası."),
        ("IoU", "Tahmin kutusu ile gerçek kutunun kesişim alanının birleşim alanına oranı."),
        ("mAP@50-95", "IoU eşiği 0,50'den 0,95'e kadar on eşikte hesaplanan ortalama hassasiyetin sınıf ortalaması; COCO'nun "
         "ana ölçütü. mAP@50 yalnızca 0,5 eşiğini kullanır ve daha yüksek çıkar."),
        ("Kesinlik / Duyarlılık / F1", "Kesinlik: bulunanların ne kadarı doğru. Duyarlılık: gerçek hataların ne kadarı bulundu. "
         "F1: ikisinin harmonik ortalaması."),
        ("Doğruluk (accuracy)", "Tespitte TN sayılamadığı için tanımlı değil; yerine TP/(TP+FP+FN) tespit doğruluğu verildi."),
        ("rPC", "Bozuk mAP / temiz mAP. 1'e yakınsa model o bozulmaya dayanıklıdır."),
        ("NMS", "Aynı nesneye ait üst üste binen kutulardan en güvenlisini tutup diğerlerini silme adımı."),
        ("Medyan filtre", "Her pikseli komşularının ortancasıyla değiştirir; tuz-biber ve Gauss gürültüsünü kenarları koruyarak azaltır."),
        ("CLAHE", "Görüntüyü karolara bölüp her karoda sınırlandırılmış histogram eşitleme yapan kontrast artırma yöntemi."),
        ("Kapılı medyan", "Immerkær yöntemiyle gürültü düzeyini tahmin edip yalnızca σ̂ > 0,06 olduğunda medyan filtre uygulamak."),
        ("Tohum (seed)", "Rastgele sayı üretecinin başlangıç değeri; farklı tohumlarla eğitim, sonuçların şansa bağlı olup "
         "olmadığını gösterir."),
    ]
    b.tablo("Sunumda geçen temel kavramlar", [[k, v] for k, v in kav], ["Kavram", "Açıklama"], sola=(0, 1), genislik=[4, 12])

    # 6
    b.baslik("6. Canlı Gösterim: Doğrulama Paketi", 1)
    b.p("Proje klasöründeki dogrulama_paketi klasörü, eğitim/test ayrımını ve test sonuçlarını hocanın önünde tek komutla "
        "yeniden üretmek için hazırlanmıştır. İçinde 7 test kümesinin tamamı, eğitim/doğrulama/test listeleri, 0 numaralı "
        "tohumun modeli (PyTorch, FP32 ONNX, INT8 ONNX ve Hailo HEF) ve beklenen sonuçlar bulunur.")
    b.baslik("6.1. Bilgisayarda (yaklaşık 3 dakika)", 2)
    for s in ["Komut istemini dogrulama_paketi klasöründe açın.",
              "python dogrula.py komutunu çalıştırın (gerekirse önce: pip install numpy opencv-python onnxruntime pandas).",
              "Çıktının ilk bölümünde üç kümenin görüntü sayıları ve \"Kümeler arasında ortak görüntü: YOK\" satırı görünür. "
              "Bu, test görüntülerinin eğitimde kullanılmadığını gösterir.",
              "İkinci bölümde her satırda ölçülen mAP, rapordaki beklenen değer ve uyum işareti görünür; ayrıca kesinlik, "
              "duyarlılık ve F1 yazılır.",
              "ciktilar/ornek_tahminler klasöründeki görüntülerde yeşil kutular gerçek etiket, kırmızı kutular modelin "
              "tahminidir; gürültülü ve kapılı medyanlı örnekleri yan yana açarak gösterebilirsiniz.",
              "Tüm 7 küme için: python dogrula.py --tam (yaklaşık 10 dakika)."]:
        b.madde(s)
    b.baslik("6.2. Raspberry Pi 5 ve Hailo-10H üzerinde (yaklaşık 2 dakika)", 2)
    for s in ["Paket Pi'de ~/dogrulama_paketi klasöründe hazırdır.",
              "Pi'de terminal açıp: cd ~/dogrulama_paketi && python3 dogrula_hailo.py",
              "Her satırda Hailo-10H'nin ölçtüğü mAP, beklenen değer, uyum işareti ve görüntü başına süre (≈ 42 ms, 23–24 FPS) görünür.",
              "Çipin ham hızını göstermek için: hailortcli run2 -t 10 set-net model/yolo11n_s0_clean.hef (≈ 225 FPS)."]:
        b.madde(s)

    # 7
    b.baslik("7. Olası Sorular ve Cevaplar", 1)
    sorular = [
        ("Test kümesi eğitimde veya ayar seçiminde kullanıldı mı?",
         "Hayır. Tüm ayarlar doğrulama kümesinde seçildi; doğrulama paketi kümeler arasında ortak görüntü olmadığını gösteriyor."),
        ("Neden doğruluk (accuracy) yok?",
         "Nesne tespitinde TN tanımlı değil. Bunun yerine mAP, kesinlik, duyarlılık ve F1 verildi; ayrıca TP/(TP+FP+FN) "
         "tespit doğruluğu da tabloda var."),
        ("Neden üç tohum?", "Sonuçların tek bir şanslı eğitime bağlı olmadığını göstermek ve standart sapma verebilmek için."),
        ("Bozuk kalibrasyon neden işe yaramadı?",
         "Kalibrasyon yalnızca değer aralıklarını ayarlar, gürültünün bozduğu bilgiyi geri getiremez. Hailo'da tohum 0 modelinde aralık "
         "genişlediği için temiz görüntüler daha kaba temsil edildi ve temiz doğruluk 0,402'den 0,357'ye düştü; diğer iki tohumda bu olmadı."),
        ("Sabit medyan + CLAHE neden zarar verdi?",
         "Model filtrelenmemiş görüntülerle eğitildi. Filtre her görüntüyü değiştirince temiz görüntüler de modelin alışık "
         "olmadığı dağılıma kayıyor."),
        ("Kapı eşiği 0,06 nereden geldi?",
         "Doğrulama kümesinde temiz görüntülerin σ̂ değeri %95 oranında 0,034'ün altında, gürültülülerinki 0,072'nin üstünde; "
         "eşik bu ikisinin arasından seçildi."),
        ("Mutlak mAP değerleri neden Ultralytics'in verdiğinden düşük?",
         "Ultralytics kendi doğrulamasında 672 piksellik dolgulu giriş kullanıyor. Burada tüm modeller aynı 640 girişle ve aynı "
         "kodla ölçüldü; karşılaştırmalar kendi içinde adil."),
        ("Hailo ham olarak 225 FPS ise neden 24 FPS ölçtünüz?",
         "24 FPS uçtan uca süre: görüntü hazırlama, Python'da kutu çözme ve NMS dahil, tek tek görüntü gönderiliyor. 225 FPS "
         "çipin yalnızca çıkarım hızı."),
        ("Eğitim neden Colab'da değil?", "Aynı kod yerel RTX 4050 GPU'da çalıştırıldı; sonuç etkilenmez, süre daha kısa oldu."),
        ("Bu çalışma literatürde ilk mi?",
         "Bildiğimiz kadarıyla, endüstriyel bir nesne tespiti görevinde klasik ön işlemeyi ve bozuk görüntülerle kalibrasyonu "
         "gerçek bir kenar NPU'su üzerinde aynı deney düzeninde karşılaştıran ilk çalışmalardan biridir. Seçmeli ön işleme "
         "fikri yeni değil: Lee ve Sohn (2026) Hailo-8L'de sınıflandırma için, Na ve arkadaşları (2019) öğrenilen bir kapıyla "
         "kullandı. Bu çalışmanın katkısı, bunun basit bir biçimini INT8 dedektöre uyarlayıp kalibrasyonla birlikte ölçmektir."),
        ("Bulanıklık ve karanlıkta neden kazanç yok?",
         "Kapı yalnızca gürültüye bakıyor. Bulanıklık ve karanlık için ayrı bir kapı (ör. keskinlik veya parlaklık ölçümü) "
         "sonraki çalışma olarak önerildi."),
    ]
    for s, c in sorular:
        b.baslik(s, 3)
        b.p(c)

    # 8
    b.baslik("8. Dosya ve Klasör Haritası", 1)
    b.tablo("Proje klasörünün yapısı", [
        ["rapor/", "Ana rapor ve bu anlatım raporu (Word ve PDF)"],
        ["sekiller_ve_tablolar/sekiller/", "Numaralı şekiller (PNG, 300 dpi)"],
        ["sekiller_ve_tablolar/tablolar/", "Numaralı tablolar (CSV) ve Tum_Tablolar.xlsx"],
        ["dogrulama_paketi/", "Tek komutla eğitim/test ayrımı ve sonuç doğrulaması (PC ve Pi)"],
        ["scripts/", "Tüm kaynak kodlar (veri, eğitim, nicemleme, derleme, ölçüm, analiz, rapor)"],
        ["results/", "Ham sonuç dosyaları (CSV), Pi süre ölçümleri, hata analizi görselleri"],
        ["runs/", "Eğitim kayıtları (results.csv, args.yaml) ve ağırlıklar"],
        ["hef/", "Hailo-10H için derlenmiş altı model"],
        ["bildiri_taslak.md", "Kısa bildiri taslağı"],
        ["README.md", "Kurulum, çalıştırma adımları ve sürümler"]],
        ["Klasör / dosya", "İçerik"], sola=(0, 1), genislik=[6, 10])

    out = b.kaydet(OUT / "UGB_Sunum_Anlatim_Raporu.docx")
    print(out)


if __name__ == "__main__":
    main()
