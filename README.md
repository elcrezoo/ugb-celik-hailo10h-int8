# INT8 Kenar NPU'da Çelik Yüzey Hata Tespiti: Klasik Filtre mi, Kalibrasyon mu?

Uygulamalı Bilgisayarlı Görme dönem projesi — Enes BOZKURT, Karabük Üniversitesi.

> **Durum (Aralık 2026):** Tüm deneyler tamamlandı. Bilgisayar (FP32 ve ONNX Runtime INT8) ve
> Raspberry Pi 5 + Hailo-10H (6 HEF, 3 tohum) sonuçları `results/` altında; raporlar `rapor/` altında.

## Teslim dosyaları

| Dosya / klasör | İçerik |
|---|---|
| `rapor/UGB_Proje_Raporu.docx` / `.pdf` | Ana akademik rapor (30 sayfa) |
| `rapor/UGB_Sunum_Anlatim_Raporu.docx` / `.pdf` | Yüz yüze sunum için aşama aşama anlatım, şekil okuma rehberi, olası sorular |
| `sekiller_ve_tablolar/` | Rapordaki tüm şekiller (`Sekil_NN_*.png`) ve tablolar (`Tablo_NN_*.csv`, `Tum_Tablolar.xlsx`) |
| `dogrulama_paketi/` | Eğitim/test ayrımını ve test sonuçlarını yeniden üreten paket (veri, model, kod, beklenen sonuçlar); bkz. `NASIL_CALISTIRILIR.md` |
| `bildiri_taslak.md` | Kısa bildiri taslağı |
| `hef/` | Hailo-10H derlemeleri (`yolo11n_s{0,1,2}_{clean,mixed}.hef`) |

Raporların yeniden üretimi: `scripts/make_figures.py`, `scripts/rapor_olustur.py`, `scripts/sunum_raporu.py`
(sayılar `results/*.csv` dosyalarından okunur), doğrulama paketi: `scripts/build_package.py`.

## Klasör yapısı

```
scripts/          tüm kod (aşağıda sırayla)
data/raw/         NEU-DET (resmî Google Drive, 19.12.2026)
data/yolo/        YOLO formatı, splits/{train,val,test}.txt (seed 42, sınıf dengeli 70/15/15)
data/corrupted/   7 test kümesi (PNG, kayıpsız): clean, noise_l/h, blur_l/h, dark_l/h
data/corrupted_val/  aynı bozulmalar doğrulama kümesinde (yalnız parametre seçimi için)
runs/             YOLO11n eğitimleri (yolo11n_s0..s2)
models/s*/        best.onnx, heads.onnx (Hailo'nun derleyeceği kesik grafik), int8_*.onnx
results/          CSV'ler, tablolar, şekiller, hata analizi
hef/              Hailo-10H derlemeleri (6 HEF)
```

Not: Proje yolu `RASPİ UGB` içindeki "İ" harfi OpenCV ve Ultralytics'te sorun çıkardığı için
komutlar ASCII bağlantı yolundan çalıştırılır: `C:\Users\Enes BOZKURT\ugb` (aynı klasöre junction).

## Deney ayarları

| Öğe | Değer |
|---|---|
| Veri | NEU-DET, 6 sınıf × 300 görüntü, 200×200 gri, 4.189 kutu; 1260/270/270 |
| Model | YOLO11n, imgsz 640, 150 epoch, tohum 0/1/2 (RTX 4050, Ultralytics 8.4.249) |
| Gürültü | Gauss, σ = 0,08 / 0,18 (ImageNet-C şiddet 1 ve 3) |
| Bulanıklık | Gauss, σ = 1 / 3 piksel (ImageNet-C gaussian_blur şiddet 1 ve 3) |
| Karanlık | gama, γ = 1,8 / 2,5 |
| Kalibrasyon | temiz: 1024 eğitim görüntüsü; karışık: 512 temiz + 512 bozuk eğitim görüntüsü |
| INT8 (geçici) | ONNX Runtime statik QDQ, ağırlık kanal başına INT8, aktivasyon UINT8, MinMax |
| Ön işleme (sabit) | medyan 3×3 + CLAHE (clip 1,0, tile 8) — doğrulamada seçildi |
| Ön işleme (kapılı) | gürültü tahmini σ̂ > 0,06 ise medyan 5×5, değilse dokunma — doğrulamada seçildi |
| Ölçütler | mAP@50-95, mAP@50, sınıf AP, sınıf recall (IoU 0,5, conf 0,25), rPC, ms |

## Yeniden üretme

```powershell
cd "C:\Users\Enes BOZKURT\ugb"
.\.venv\Scripts\python scripts\prepare_data.py      # veri, bölme, bozulmalar
.\.venv\Scripts\python scripts\train.py             # 3 tohum
.\.venv\Scripts\python scripts\export_onnx.py       # best.onnx + heads.onnx
.\.venv\Scripts\python scripts\check_metrics.py     # ölçüm kodu çapraz kontrolü
.\.venv\Scripts\python scripts\quantize_ort.py      # INT8 (temiz / karışık kalibrasyon)
.\.venv\Scripts\python scripts\tune_preprocess.py   # sabit filtre, yalnız doğrulama
.\.venv\Scripts\python scripts\tune_gated.py        # kapılı medyan, yalnız doğrulama
.\.venv\Scripts\python scripts\eval_all.py          # test: 3 model × 3 ön işleme × 3 tohum × 7 küme
.\.venv\Scripts\python scripts\analyze.py           # tablolar + şekil
.\.venv\Scripts\python scripts\error_analysis.py    # hata görselleri
```

Hailo adımları: WSL2'de (DFC 5.1.0, `CUDA_VISIBLE_DEVICES=""`, çalışma dizini Linux diskinde) `python scripts/compile_hef.py` → `hef/*.hef`; Pi'de
`python3 scripts/eval_hailo.py`. Pi'de CPU süre ölçümü: `.venv/bin/python scripts/pi_timing.py`.

## Ölçüm kodunun doğrulanması

Kendi decode/NMS/mAP kodumuz (`evalcore.py`) FP32 ve INT8 için aynıdır. Temiz testte (tohum 0)
0,4074 mAP@50-95 verir; Ultralytics'in aynı ONNX ile doğrulaması 0,405'tir (fark 101 noktalı
enterpolasyon ve bir yinelenen etiketten). Ultralytics'in `.pt` doğrulaması 0,439 verir, çünkü
dikdörtgen toplu işlemde girişi 672×672'ye dolgular; adil karşılaştırma için tüm modeller aynı
640×640 girişle ölçülmüştür.

## Ana sonuçlar (test, 3 tohum, mAP@50-95 ort. ± std)

Bkz. `results/table_map.csv`, `results/table_rpc.csv`, `results/fig_map.png`.

| Durum | temiz | gürültü .08 | gürültü .18 | bozuk ort. |
|---|---|---|---|---|
| FP32 (referans) | 0,416 ± 0,008 | 0,087 | 0,005 | 0,167 ± 0,003 |
| 1 INT8 temel | 0,399 ± 0,004 | 0,080 | 0,003 | 0,163 ± 0,004 |
| 2 + medyan/CLAHE | 0,278 ± 0,012 | 0,134 | 0,018 | 0,137 ± 0,004 |
| 3 bozuk kalibrasyon | 0,400 ± 0,009 | 0,078 | 0,004 | 0,160 ± 0,003 |
| 4 kalibrasyon + medyan/CLAHE | 0,286 ± 0,012 | 0,130 | 0,016 | 0,136 ± 0,004 |
| 5 + kapılı medyan | 0,399 ± 0,004 | 0,193 | 0,105 | **0,199 ± 0,004** |
| 6 kalibrasyon + kapılı medyan | 0,400 ± 0,009 | 0,194 | 0,102 | 0,196 ± 0,004 |
