# Kenar Yapay Zekâ Çipinde Çelik Yüzey Hata Tespitinin Gürültüye Dayanıklılığı: Klasik Filtre mi, Kalibrasyon mu?

**Enes BOZKURT** , Karabük Üniversitesi, Fen Bilimleri Enstitüsü, Mekatronik Mühendisliği ABD
Uygulamalı Bilgisayarlı Görme dersi dönem projesi (Dr. Öğr. Üyesi İdris KAHRAMAN)

> **TASLAK (Aralık 2026).** Bilgisayar (ONNX Runtime INT8) ve Raspberry Pi 5 + Hailo-10H sonuçları
> üç tohumla tamamlanmıştır. Ayrıntılı sürüm: `rapor/UGB_Proje_Raporu.pdf`.

## Özet

Kenar yapay zekâ çipleri modelleri 8 bitlik tamsayılara (INT8) sıkıştırarak çalıştırır; bu
sıkıştırmanın bozuk görüntülerde doğruluğu nasıl etkilediği endüstriyel tespit görevlerinde az
çalışılmıştır. Bu çalışmada NEU-DET çelik yüzey hata verisinde eğitilen YOLO11n modeli INT8'e
sıkıştırılmış ve gürültü, bulanıklık ve karanlık altında dört koruma durumu aynı deney düzeninde
karşılaştırılmıştır: önlemsiz model, medyan filtre + CLAHE ön işleme, bozuk görüntülerle
kalibrasyon ve ikisinin birlikte kullanımı. Sonuçlar üç tohumun ortalamasıdır. Gürültü en zararlı
bozulmadır: σ = 0,08'de mAP@50-95 0,399'dan 0,080'e, σ = 0,18'de 0,003'e düşmektedir. Bozuk
görüntülerle kalibrasyon hiçbir bozulmada anlamlı fayda sağlamamıştır. Her görüntüye uygulanan
medyan + CLAHE gürültüde doğruluğu artırırken temiz görüntüde 0,399'dan 0,278'e düşürmüş ve
bozuk kümelerin ortalamasında da kayba yol açmıştır. Buna karşılık, gürültü düzeyini basit bir
formülle tahmin edip medyan filtreyi yalnızca gürültülü görüntüde devreye sokan kapılı ön işleme,
temiz doğruluğu korurken bozuk kümelerin ortalamasını 0,163'ten 0,199'a (%22) çıkarmıştır.
Raspberry Pi 5 üzerindeki Hailo-10H NPU'sunda önlemsiz modelin temiz mAP@50-95 değeri 0,408'dir;
kapılı medyan bozuk ortalamayı 0,151'den 0,186'ya (%23) çıkarmış, σ = 0,08 gürültüde F1 değerini
0,200'den 0,455'e yükseltmiştir. Uçtan uca süre görüntü başına 41,6 ms'dir (24 FPS); kapılı medyan
1 ms'nin altında ek yük getirir.

**Anahtar kelimeler:** INT8 nicemleme, kenar yapay zekâ, Hailo-10H, çelik yüzey hatası, gürültü
dayanıklılığı, medyan filtre, CLAHE

## 1. Giriş

Çelik saclardaki yüzey hataları üretim hattında kameralarla izlenir ve derin öğrenme tabanlı
tespit modelleriyle bulunur. Bu modellerin ucuz kenar cihazlarda çalışması, modelin INT8'e
nicemlenmesini gerektirir. Nicemlenmiş modellerin bozuk girdilere daha kırılgan olabileceği
sınıflandırmada (Xiao ve ark., 2023) ve genel nesne tespitinde (Karimov ve ark., 2025)
gösterilmiştir. Karimov ve arkadaşları, bozuk görüntülerle kalibrasyonun çoğu durumda yarar
sağlamadığını raporlamış; çalışmalarının tek bir model ailesi, COCO ve TensorRT ile sınırlı
olduğunu belirtmiştir.

Bu çalışma, aynı soruyu endüstriyel bir veri kümesinde ele almakta ve kalibrasyonu derste
işlenen klasik filtrelerle doğrudan karşılaştırmaktadır. Bildiğimiz kadarıyla, endüstriyel bir nesne tespiti
görevinde klasik ön işlemeyi ve bozuk görüntülerle kalibrasyonu gerçek bir kenar NPU'su üzerinde
aynı deney düzeninde karşılaştıran ilk çalışmalardan biridir. Seçmeli ön işleme fikri daha önce
Hailo-8L üzerinde sınıflandırma için (Lee ve Sohn, 2026) ve öğrenilen bir kapıyla nesne tespiti için
(Na ve ark., 2019) kullanılmıştır; buradaki katkı, bu fikrin tek eşikli basit bir biçiminin INT8 bir
dedektörde kalibrasyonla birlikte ölçülmesidir.

## 2. Yöntem

**Veri.** NEU-DET (He ve ark., 2020): 6 hata sınıfı × 300 görüntü, 200×200 gri, 4.189 kutu.
Sınıf dengesi korunarak %70/%15/%15 (1260/270/270) bölünmüştür (tohum 42). Tüm parametreler
doğrulama kümesinde seçilmiş, test kümesine yalnızca son ölçümde dokunulmuştur.

**Bozulmalar.** ImageNet-C ölçeğine (Hendrycks ve Dietterich, 2019) uygun iki şiddet:
Gauss gürültüsü σ = 0,08 / 0,18; Gauss bulanıklığı σ = 1 / 3 piksel; karanlık için gama
γ = 1,8 / 2,5. Bozuk görüntüler kayıpsız (PNG) saklanmıştır.

**Model.** YOLO11n, Ultralytics 8.4.249, 640 giriş, 150 epoch, üç tohum (0, 1, 2). Eğitim,
önerideki Colab yerine aynı kodla yerel bir RTX 4050 üzerinde yapılmıştır.

**Nicemleme.** Model, Detect katmanının altı ham çıkışında kesilmiştir (Hailo derleyicisinin
işlediği grafik); kutu çözümleme, NMS ve mAP hesabı tüm durumlarda aynı Python koduyla yapılır.
İki kalibrasyon kümesi kullanılmıştır: 1024 temiz eğitim görüntüsü ve 512 temiz + 512 bozuk
eğitim görüntüsü. Bu taslaktaki INT8 sonuçları ONNX Runtime statik nicemlemesiyle (QDQ, kanal
başına INT8 ağırlık, UINT8 aktivasyon, MinMax kalibrasyon) elde edilmiştir.
Kenar cihaz için aynı kesik ONNX modeli ve aynı kalibrasyon kümeleri Hailo Dataflow Compiler 5.1.0
ile (optimizasyon düzeyi 1, sıkıştırma 0) her tohum ve kalibrasyon türü için ayrı HEF dosyasına
derlenmiş (6 dosya), Raspberry Pi 5 üzerindeki AI HAT+ 2 kartında (Hailo-10H) HailoRT 5.1.1 ile
çalıştırılmıştır.

**Ön işleme.** (i) *Sabit*: medyan 3×3 ardından CLAHE (clip 1,0, karo 8×8); 21 ayar arasından
doğrulamada seçilmiştir. (ii) *Kapılı*: görüntünün gürültü standart sapması Immerkær (1996)
yöntemiyle tahmin edilir (σ̂); σ̂ > 0,06 ise 5×5 medyan uygulanır, değilse görüntüye
dokunulmaz. Eşik ve çekirdek doğrulamada seçilmiştir; doğrulamada temiz görüntülerin σ̂ değeri
%95 oranında 0,034'ün, gürültülü görüntülerinki 0,072'nin üzerindedir.

**Ölçütler.** mAP@50-95, mAP@50, sınıf bazında AP ve recall (IoU 0,5, güven 0,25), rPC
(Michaelis ve ark., 2019; bozuk mAP / aynı modelin temiz mAP'i), görüntü başına süre (ms) ve FPS.
Ölçüm kodu Ultralytics'in ONNX doğrulamasıyla karşılaştırılmıştır (0,4074 / 0,405).

## 3. Bulgular

**Tablo 1.** Test kümesi mAP@50-95 (3 tohum, ort. ± std).

| Durum | Temiz | Gürültü .08 | Gürültü .18 | Bulanık 1 | Bulanık 3 | Karanlık 1,8 | Karanlık 2,5 | Bozuk ort. |
|---|---|---|---|---|---|---|---|---|
| FP32 (referans) | 0,416 | 0,087 | 0,005 | 0,193 | 0,078 | 0,359 | 0,278 | 0,167 ± 0,003 |
| 1 INT8 temel | 0,399 | 0,080 | 0,003 | 0,214 | 0,094 | 0,333 | 0,253 | 0,163 ± 0,004 |
| 2 + medyan/CLAHE | 0,278 | 0,134 | 0,018 | 0,177 | 0,083 | 0,225 | 0,188 | 0,137 ± 0,004 |
| 3 bozuk kalibrasyon | 0,400 | 0,078 | 0,004 | 0,221 | 0,091 | 0,328 | 0,240 | 0,160 ± 0,003 |
| 4 kalibrasyon + medyan/CLAHE | 0,286 | 0,130 | 0,016 | 0,185 | 0,086 | 0,220 | 0,179 | 0,136 ± 0,004 |
| 5 + kapılı medyan | 0,399 | 0,193 | 0,105 | 0,214 | 0,094 | 0,333 | 0,252 | **0,199 ± 0,004** |
| 6 kalibrasyon + kapılı medyan | 0,400 | 0,194 | 0,102 | 0,221 | 0,091 | 0,328 | 0,239 | 0,196 ± 0,004 |

**Tablo 2.** Hailo-10H üzerinde test mAP@50-95 (3 tohum, ortalama).

| Durum | Temiz | Gürültü .08 | Gürültü .18 | Bulanık 1 | Bulanık 3 | Karanlık 1,8 | Karanlık 2,5 | Bozuk ort. |
|---|---|---|---|---|---|---|---|---|
| 1 INT8 temel | 0,408 | 0,085 | 0,005 | 0,191 | 0,074 | 0,326 | 0,223 | 0,151 ± 0,007 |
| 2 + medyan/CLAHE | 0,272 | 0,137 | 0,016 | 0,157 | 0,071 | 0,196 | 0,154 | 0,122 ± 0,008 |
| 3 bozuk kalibrasyon | 0,393 | 0,077 | 0,003 | 0,186 | 0,069 | 0,326 | 0,227 | 0,148 ± 0,010 |
| 4 kalibrasyon + medyan/CLAHE | 0,268 | 0,128 | 0,016 | 0,153 | 0,066 | 0,203 | 0,156 | 0,120 ± 0,012 |
| 5 + kapılı medyan | 0,408 | 0,195 | 0,107 | 0,191 | 0,074 | 0,326 | 0,221 | **0,186 ± 0,006** |
| 6 kalibrasyon + kapılı medyan | 0,393 | 0,187 | 0,098 | 0,186 | 0,069 | 0,326 | 0,226 | 0,182 ± 0,014 |

Ayrıntılı standart sapmalar ve rPC değerleri `results/table_map.csv` ve `results/table_rpc.csv`
dosyalarındadır. Şekil 1: `results/fig_map.png`.

**B1. Gürültü en zararlı bozulmadır.** INT8 temel modelde rPC gürültüde 0,20 ve 0,01'e iner;
bulanıklıkta 0,54/0,24, karanlıkta 0,83/0,63'tür.

**B2. Bu ölçümde INT8, FP32'den belirgin biçimde daha kırılgan değildir.** Temizde kayıp 0,017
puandır; gürültüde rPC FP32 ile aynıdır (0,21 / 0,20). Hipotezin bu kısmı ONNX Runtime
nicemlemesinde desteklenmemiştir. Hailo-10H'de temiz kalibrasyonlu modelin bilgisayardaki benzetimden
farkı temizde +0,008, bozuk ortalamada −0,012 puandır; INT8'in gürültüye kırılganlığı iki platformda
benzerdir.

**B3. Bozuk görüntülerle kalibrasyon fayda sağlamaz.** Durum 3, durum 1 ile tüm bozulmalarda
standart sapma içinde kalır (bozuk ort. 0,160 / 0,163); Karimov ve ark. (2025) ile tutarlıdır. Hailo-10H'de de kazanç yoktur
(0,148 / 0,151); üstelik tohum 0 modelinde karışık kalibrasyon temiz mAP'i 0,402'den 0,357'ye
düşürmüş, diğer iki tohumda fark 0,005'in altında kalmıştır. Bozuk kalibrasyon sonucu hedef
donanımda tohuma bağlı ve daha az öngörülebilir hale getirmektedir.

**B4. Sabit medyan + CLAHE net zararlıdır.** Gürültüde kazanç sağlar (0,080'den 0,134'e) ancak
temizde 0,399'dan 0,278'e'e, karanlıkta 0,333'ten 0,225'e'e düşürür. Doğrulamada denenen 21 ayardan
hiçbiri genel ortalamada ön işlemesiz modeli geçememiş, CLAHE her ayarda zarar vermiştir. Bunun
nedeni, modelin filtrelenmemiş görüntülerle eğitilmiş olması ve filtrenin her görüntüde bir
dağılım kayması yaratmasıdır.

**B5. Kapılı medyan, temiz doğruluğu düşürmeden koruma sağlar.** Temiz ve bulanık görüntülerde mAP
değişmez, karanlıkta fark en çok 0,001'dir; gürültüde mAP 0,080'den 0,193'e (σ = 0,08) ve 0,003'ten 0,105'e (σ = 0,18)
olur. Bozuk ortalaması 0,163'ten 0,199'a (%22) artar; Hailo-10H'de 0,151'den 0,186'ya (%23). Kalibrasyonla birlikte kullanım ek fayda
getirmez (durum 6).

**B6. Sınıf bazında.** Gürültüde (σ = 0,08) en büyük göreli kayıp *scratches* (0,539'dan 0,058'e),
*inclusion* (0,418'den 0,016'ya) ve *rolled-in scale* (0,254'ten 0,011'e) sınıflarındadır; *crazing* temiz
görüntüde de düşüktür (0,137). Önerideki "en çok crazing ve pitted surface etkilenir" beklentisi
yalnızca kısmen doğrulanmıştır. Kapılı medyan en büyük geri kazanımı *scratches* (0,058'den 0,441'e)
ve *inclusion* (0,016'dan 0,127'ye) sınıflarında sağlar (`results/table_class.csv`).

**Süre (Raspberry Pi 5 CPU, ONNX Runtime, 4 iş parçacığı).** Değerler medyandır; ölçüm boyunca
işlemci 2,4 GHz'de kalmış, kısılma veya düşük voltaj kaydedilmemiştir (`results/pi_timing.csv`).

| Adım | Süre (ms) |
|---|---|
| Sabit medyan + CLAHE | 0,60 |
| Kapılı medyan, temiz görüntü (yalnız gürültü tahmini) | 0,21 |
| Kapılı medyan, gürültülü görüntü (σ = 0,08) | 0,57 |
| Girdi hazırlama (640'a büyütme) | 1,9 |
| Çıkarım, FP32 / INT8 | 142,1 / 71,5 |
| Son işleme | 7,0 / 7,1 |

Uçtan uca süre INT8 modelde yaklaşık 81 ms (12 FPS), FP32 modelde 151 ms'dir (7 FPS). Kapılı
medyanın ek yükü INT8 sürenin %1'inden azdır. Hailo-10H ile girdi hazırlama 2,1 ms, NPU çıkarımı
27,9 ms, son işleme 11,6 ms olmak üzere toplam 41,6 ms'dir (24,0 FPS); kapılı medyanla 41,4 ms.
Hailo-10H, Pi işlemcisindeki INT8 çalıştırmadan yaklaşık 1,9 kat hızlıdır. `hailortcli` ile ölçülen
ham NPU hızı yaklaşık 225 FPS'dir; uygulamadaki darboğaz Python son işlemesi ve tekli çağrıdır.
Ölçüm boyunca Pi sıcaklığı 47–60 °C aralığında kalmış, kısılma görülmemiştir.

## 4. Hata analizi

`results/errors/` altında, gürültü σ = 0,08'de temel modelin en çok hata kaçırdığı altı test
görüntüsü (her sınıftan bir) gerçek etiket / temiz tahmin / gürültülü tahmin / kapılı medyan
sırasıyla gösterilmiştir. Gözlemler:
- *scratches_141* (1 çizik + 4 inklüzyon): gürültüde 5 hatanın 5'i kaçırılır ve çizik yanlış
  yere kutulanır; kapılı medyan ile çizik ve bir inklüzyon yeniden bulunur (kaçırılan 5'ten 3'e).
- *pitted_surface_171*: 4 hatanın 4'ü kaçırılırken, kapılı medyan ile 1'e iner.
- *inclusion_125*, *crazing_119*, *rolled-in_scale_102*: model temiz görüntüde de hataların çoğunu
  kaçırmaktadır; bu sınıflar küçük ve düşük kontrastlı nesnelerden oluştuğu için gürültüden önce
  zaten sınırdadır.

## 5. Sınırlılıklar

- Hailo derlemesi optimizasyon düzeyi 1 ile yapılmıştır; ince ayarlı nicemleme (daha yüksek düzey)
  GPU ve uzun derleme süresi gerektirdiği için denenmemiştir.
- Bozulmalar yapay olarak eklenmiştir; gerçek kamera gürültüsü Gauss dağılımına tam uymaz.
- Kapılı ön işleme önerinin kapsamına doğrulama bulgusu üzerine eklenmiştir; eşiği doğrulamada
  seçilmiş, testte sabit tutulmuştur.
- Ultralytics'in `.pt` doğrulaması (672 dolgulu giriş) 0,439 verir; burada tüm modeller aynı 640
  girişle ölçüldüğü için mutlak değerler bu rakamdan düşüktür.

## 6. Sonuç

Çelik yüzey hata tespitinde INT8 YOLO11n için gürültü en büyük tehdittir. Bozuk görüntülerle
kalibrasyon bu kaybı azaltmamaktadır. Her görüntüye uygulanan medyan + CLAHE temiz görüntüye
zarar verdiği için net olarak kötüleştirir; aynı klasik filtre yalnızca gürültü tahmin edildiğinde
devreye sokulduğunda temiz doğruluğu bozmadan bozuk ortalamayı %22 artırır. Aynı sonuç gerçek
Hailo-10H NPU'sunda da elde edilmiştir (%23, 24 FPS). Böylece "filtre mi, kalibrasyon mu?" sorusu
"filtre ne zaman?" sorusuna dönüşmektedir.

## Kaynakça

1. Karimov, T., Imani, H., Kazakov, A. (2025). Quantization Robustness to Input Degradations for Object Detection. ASYU 2025. DOI: 10.1109/ASYU67174.2025.11208310
2. Nagel, M. ve ark. (2021). A White Paper on Neural Network Quantization. arXiv:2106.08295.
3. Xiao, Y. ve ark. (2023). RobustMQ: Benchmarking Robustness of Quantized Models. Visual Intelligence. DOI: 10.1007/s44267-023-00031-w
4. Hendrycks, D., Dietterich, T. (2019). Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR 2019.
5. Michaelis, C. ve ark. (2019). Benchmarking Robustness in Object Detection: Autonomous Driving when Winter is Coming. NeurIPS 2019 ML4AD Workshop.
6. He, Y., Song, K., Meng, Q., Yan, Y. (2020). An End-to-End Steel Surface Defect Detection Approach via Fusing Multiple Hierarchical Features. IEEE TIM, 69(4), 1493–1504.
7. Lv, X. ve ark. (2020). Deep Metallic Surface Defect Detection: The New Benchmark and Detection Network. Sensors, 20(6), 1562.
8. Choi, R. ve ark. (2026). Noise-Resilient Masked Face Detection Using Quantized DnCNN and YOLO. Electronics, 15(1), 143.
9. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, 474–485.
10. Immerkær, J. (1996). Fast Noise Variance Estimation. Computer Vision and Image Understanding, 64(2), 300–302.
11. Ultralytics (2026). Hailo Export for Ultralytics YOLO Models. docs.ultralytics.com/integrations/hailo
12. Raspberry Pi Ltd. (2026). AI HAT+ / AI HAT+ 2 Documentation.
13. Lee, J. K., Sohn, Y.-H. (2026). Selective Preprocessing Policy for Agricultural Edge AI Under Image Degradation. Sensors, 26(23), 7451. DOI: 10.3390/s26237451
14. Na, T. ve ark. (2019). Mixture of Pre-processing Experts Model for Noise Robust Deep Learning on Resource Constrained Platforms. IJCNN 2019. DOI: 10.1109/IJCNN.2019.8851932
