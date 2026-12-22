# Doğrulama paketi

Bu klasör, çalışmadaki eğitim/test ayrımını ve test sonuçlarını tek komutla yeniden kontrol etmek için hazırlanmıştır. Sonuçlar 0 numaralı tohumla eğitilen modelle üretilir ve çalışmada raporlanan değerlerle karşılaştırılır.

## İçerik

| Klasör / dosya | Açıklama |
|---|---|
| `veri/yolo/` | NEU-DET görüntülerinin YOLO biçimi: `images/`, `labels/` ve `splits/` (train 1260, val 270, test 270 görüntü; her sınıftan 210/45/45) |
| `veri/test_kumeleri/` | 270 test görüntüsünün 7 hali: temiz, Gauss gürültüsü (σ = 0,08 ve 0,18), Gauss bulanıklığı (σ = 1 ve 3), karartma (γ = 1,8 ve 2,5). Etiketler her kümede aynıdır |
| `model/yolo11n_s0_best.pt` | Eğitilmiş YOLO11n ağırlıkları (PyTorch) |
| `model/yolo11n_s0_fp32.onnx` | Algılama başlığının ham çıkışlarında kesilmiş FP32 ONNX modeli |
| `model/yolo11n_s0_int8_temiz_kalibrasyon.onnx` | Temiz görüntülerle kalibre edilmiş statik INT8 model (ONNX Runtime) |
| `model/yolo11n_s0_clean.hef` | Aynı modelin Hailo-10H için derlenmiş hali (Dataflow Compiler 5.1.0) |
| `model/preprocess_*.json` | Medyan + CLAHE ve kapılı medyan ön işleme ayarları |
| `kod/` | Çalışmada kullanılan ortak ölçüm kodu (kutu çözme, NMS, mAP, kesinlik/duyarlılık/F1) |
| `beklenen_sonuclar_tohum0.csv` | Çalışmada elde edilen değerler (PC ve Hailo-10H) |

## Çalıştırma (PC, Windows/Linux)

```
pip install numpy opencv-python onnxruntime pandas
python dogrula.py            # yaklaşık 3 dakika: temiz ve gürültü σ=0,08
python dogrula.py --tam      # yaklaşık 10 dakika: 7 test kümesi
```

Betik önce eğitim, doğrulama ve test listelerinde ortak görüntü olmadığını ve bozulmuş kümelerin yalnızca test listesinden üretildiğini denetler. Ardından FP32 ve INT8 modelleri test kümelerinde çalıştırır; her satırda mAP@50-95 değerini beklenen değerle, ayrıca kesinlik, duyarlılık ve F1 değerlerini (IoU ≥ 0,5, güven ≥ 0,25) yazar. Örnek tahmin görüntüleri `ciktilar/ornek_tahminler/` klasörüne kaydedilir: yeşil kutular gerçek etiket, kırmızı kutular modelin tahminidir.

Ultralytics kuruluysa `python dogrula.py --ultralytics` komutu, eğitilmiş ağırlıklarla Ultralytics'in kendi test doğrulamasını da çalıştırır. Bu değer, Ultralytics'in farklı giriş dolgusu ve kendi mAP hesabı nedeniyle tablodaki değerden birkaç binde bir farklı olabilir.

Beklenen çıktı (PC):

```
fp32       none  Temiz            mAP50-95 0.4073  beklenen 0.4073  ✓   P 0.672 R 0.742 F1 0.705
fp32       none  Gürültü σ=0,08   mAP50-95 0.0865  beklenen 0.0865  ✓   P 0.552 R 0.118 F1 0.194
int8_clean none  Temiz            mAP50-95 0.4011  beklenen 0.4011  ✓   P 0.639 R 0.749 F1 0.690
int8_clean none  Gürültü σ=0,08   mAP50-95 0.0819  beklenen 0.0819  ✓   P 0.515 R 0.110 F1 0.181
int8_clean gated Temiz            mAP50-95 0.4011  beklenen 0.4011  ✓   P 0.639 R 0.749 F1 0.690
int8_clean gated Gürültü σ=0,08   mAP50-95 0.1852  beklenen 0.1852  ✓   P 0.646 R 0.334 F1 0.440
```

## Çalıştırma (Raspberry Pi 5 + AI HAT+ 2)

Klasörü Pi'ye kopyalayın (ör. `scp -r dogrulama_paketi pi5@<adres>:`) ve Pi üzerinde:

```
python3 dogrula_hailo.py
```

Betik aynı test görüntülerini Hailo-10H üzerinde çalıştırır, mAP@50-95 değerini ve görüntü başına süreyi yazar. Hailo sonuçları da çalışmadaki değerle karşılaştırılır.

Beklenen çıktı (Pi 5 + Hailo-10H):

```
Hailo-10H  none  clean    mAP50-95 0.4017  beklenen 0.4017  ✓  42.2 ms/görüntü (23.7 FPS)
Hailo-10H  none  noise_l  mAP50-95 0.0902  beklenen 0.0902  ✓  42.7 ms/görüntü (23.4 FPS)
Hailo-10H  gated clean    mAP50-95 0.4017  beklenen 0.4017  ✓  42.9 ms/görüntü (23.3 FPS)
Hailo-10H  gated noise_l  mAP50-95 0.1895  beklenen 0.1895  ✓  42.6 ms/görüntü (23.5 FPS)
```

Pi'de pandas gerekmez. Süre ölçümü Python döngüsünde tek görüntü üzerinden yapılır; Hailo-10H'nin ham çıkarım hızı (`hailortcli run2`) yaklaşık 225 FPS'tir.
