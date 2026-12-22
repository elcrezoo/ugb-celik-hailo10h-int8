# UBG Projesi: INT8 Kenar NPU'da Çelik Hata Tespiti — Yapılacaklar

Kaynak: "UBG Proje Önerisi - INT8 Kenar NPU Çelik Hata Tespiti" (5 Aralık 2026) ve hocanın 19 Aralık notları.

## SON AŞAMA: 23 Aralık 2026 gecesi (Enes'in 22 Aralık talimatı)

Enes sabah revize verecek. Sıra aşağıdaki gibi; her madde bitince işaretlenir.

### A. Ölçümleri bitir (otomatik akışta)
- [x] 6 HEF'in 5'i hazır (s0, s1 clean/mixed; s2 clean), s2 mixed derleniyor (CPU, optimizasyon seviyesi 1)
- [x] Pi'de tohum 0 ve 1 Hailo-10H ölçümleri (42 + 42 koşu)
- [ ] Pi'de tohum 2 ölçümleri → sonuçlar PC'ye (`results/hailo_test_s*.csv`)
- [x] Pi ekranında 2 dakikada bir yenilenen durum ekranı ve geri sayım

### B. Analiz
- [ ] `analyze.py` ve `compare_platforms.py`: Hailo tabloları, PC INT8 ile karşılaştırma, rPC, sınıf bazında AP
- [ ] Kesinlik (precision), duyarlılık (recall), F1 (IoU 0,5, güven 0,25), sınıf bazında ve toplam
- [ ] Eğitim eğrileri (3 tohum), karışıklık matrisi, radar grafikleri (koşul × bozulma, sınıf bazında)
- [ ] Süre tablosu: Pi CPU FP32/INT8 vs Hailo-10H; `hailortcli run2` ham hız (225 FPS)
- [ ] Hata analizi görselleri Hailo sonuçlarıyla güncellenir

### C. Belgeler
- [ ] **Ana rapor (akademik):** Word (.docx) + PDF; akademik-yazim skill kuralları; kaynakça (IEEE, doğrulanmış)
- [ ] **Sunum anlatım raporu (Enes için):** tüm aşamalar, kullanılan kütüphaneler ve sürümler, her grafiğin/tablonun nasıl yorumlanacağı, hocaya anlatım sırası, olası sorular
- [ ] `sekiller_ve_tablolar/` klasörü: anlaşılır, numaralı dosya adları (ör. `Sekil_03_bozulma_basina_mAP.png`, `Tablo_02_Hailo_mAP.csv/.xlsx`)
- [ ] `dogrulama_paketi/`: tek komutla test kümesinde yeniden ölçüm (PC'de), test görüntüleri + etiketler + model; beklenen çıktılar; hocaya gösterim adımları
- [ ] Hocanın ifade kuralı: "bildiğimiz kadarıyla … ilk çalışmalardan biri"; "ilk" kesin söylenmez
- [ ] Bildiri taslağındaki ⟦HAILO⟧ yerleri doldurulur, README güncellenir

### D. GitHub (özel / private)
- [ ] Proje deposu `elcrezoo/ugb-celik-hailo10h-int8` (private): kod, sonuçlar, şekiller, raporlar, doğrulama paketi; ham veri ve büyük ara dosyalar hariç
- [ ] Commit mesajlarında ve dosyalarda yapay zekâ aracına dair ifade yok; yazar Enes Bozkurt
- [ ] Skill deposu (private): geliştirilmiş akademik-yazim skill'i ve bu çalışma için proje skill'i

### E. Skill
- [ ] akademik-yazim skill'ine bu çalışmadan çıkan kurallar eklenir (deney raporu şablonu, radar/karşılaştırma grafikleri, doğrulama paketi, sunum anlatım raporu)
- [ ] Gerekirse ayrı bir "kenar NPU deney raporu" skill'i; sabah Enes'e anlatılır

### F. Kapanış
- [ ] Pi'deki eski SSH anahtar satırı silinir (önceden kararlaştırıldı)
- [ ] Pi kapatılır (masaüstü oturumu üzerinden; olmazsa açık bırakılır)
- [ ] Son mesaj gönderilir, PC 5 dakika uyarıyla kapatılır (`shutdown /s /t 300`; iptal: `shutdown /a`)
- [ ] Enes sonra: Pi şifresini değiştirir

## Durum (19 Aralık 2026 akşamı)
- [x] Bölüm 2–5 ve 8'in bilgisayar tarafı tamam (veri, bozulmalar, eğitim, ONNX, INT8, ölçümler, tablolar, hata analizi, README, bildiri taslağı)
- [x] INT8 geçici olarak ONNX Runtime ile (temiz / karışık kalibrasyon) — `quantize_ort.py`
- [x] Eklenen durum: gürültüye duyarlı (kapılı) medyan — doğrulamada seçildi
- [ ] **Engel 1:** Hailo Developer Zone hesabı (aktivasyon maili gelmiyor; desteğe yazıldı, 21 Aralık itibarıyla yanıt yok; forum da aynı hesapla açılıyor, hesapsız yazılamıyor)
- [x] **Engel 2 kalktı (21 Aralık):** 50 sn yük testinde kısılma ve düşük voltaj yok; sıcaklık 79,6 °C'ye çıktı, uzun ölçümlerde izlenecek
- [ ] Engeller kalkınca: `compile_hef.py` (WSL2) → `eval_hailo.py` ve `pi_cpu_bench.py` (Pi) → bildirideki ⟦HAILO⟧ yerleri

## 0. Hocanın notları (bağlayıcı)
- [ ] "Özgün katkı" cümlesini yumuşat: "…aynı deney düzeninde karşılaştıran **ilk çalışma**" yerine
      "**bildiğimiz kadarıyla**, gerçek bir kenar NPU'su üzerinde aynı deney düzeninde karşılaştıran **ilk çalışmalardan biri**".
      Bildiri, sunum ve README'de aynı dili kullan; "ilk" iddiasını hiçbir yerde kesin söyleme.
- [x] Önerinin ders kapsamına uygunluğu onaylandı (ek iş yok).

## 1. Donanım ve ortam (Raspberry Pi 5 + AI HAT+ 2)
- [x] SSH anahtarla erişim (pi5@192.168.1.115)
- [x] Hailo-10H PCIe'de görünüyor, `/dev/hailo0` ve `hailo1x_pci` sürücüsü yüklü
- [x] HailoRT 5.1.1, firmware 5.1.1, `hailo_platform` 5.1.1 Python bağlaması, OpenCV 4.10, NumPy 2.2.4
- [x] Duman testi: hazır `yolov11m_h10.hef` ile `hailortcli run2` → ~71 FPS
- [ ] Pi'de proje klasörü ve Python venv (`--system-site-packages`, hailo_platform/cv2 sistemden gelsin)
- [ ] Sıcaklık/kısılma izleme betiği (ölçümler sırasında `vcgencmd get_throttled` kaydı); soğutucu kontrolü
- [ ] Not: `hailortcli run` H10'da çalışmıyor, `run2` kullanılmalı

## 2. Veri (NEU-DET)
- [ ] NEU-DET'i PC'ye indir, sağlamasını (dosya sayısı, 6×300) kontrol et
- [ ] Pascal VOC XML → YOLO txt dönüşümü
- [ ] Sınıf dengeli %70/%15/%15 bölme, seed=42; bölme listelerini dosyaya yaz (tekrarlanabilirlik)
- [ ] Test kümesini kilitle (sona kadar dokunulmayacak)

## 3. Bozulma betikleri
- [ ] Gauss gürültüsü σ = 0,08 / 0,18 (0–1 ölçeğinde)
- [ ] Bulanıklık: iki seviye **tanımla** (öneride değer yok; ImageNet-C ölçeğinden seç ve yaz)
- [ ] Karanlık: gamma γ = 1,8 / 2,5
- [ ] Sabit seed ile bozulmuş test kümelerini diske üret (7 küme: temiz + 6)
- [ ] Görsel kontrol: her bozulmadan örnek ızgara

## 4. Ön işleme (medyan + CLAHE)
- [ ] 3×3 medyan + CLAHE (clipLimit, tileGrid) — parametreleri **yalnız doğrulama kümesinde** seç
- [ ] Pi 5 CPU'da tek görüntü süresini ölç (ms)

## 5. Model eğitimi (Colab, Ultralytics YOLO11n)
- [ ] Giriş boyutunu karara bağla (200×200 görüntü → imgsz 320 mi 640 mı; Hailo derlemesiyle aynı olmalı)
- [ ] 3 tohumla eğitim; `best.pt` ve eğitim günlüklerini sakla
- [ ] FP32 referans: temiz + 6 bozuk test kümesinde mAP@50-95, mAP@50, sınıf bazında recall
- [ ] ONNX'e aktar (opset ve NMS'siz çıktı Hailo'ya uygun olacak şekilde)

## 6. Hailo derlemesi (PC, WSL2 Ubuntu, Hailo DFC)
- [ ] WSL2'de DFC kurulumu — **DFC sürümü Pi'deki HailoRT 5.1.1 ile uyumlu olmalı**
- [ ] Hailo Model Zoo / Ultralytics Hailo export yolunu doğrula (YOLO11n, hailo10h hedefi)
- [ ] Kalibrasyon kümeleri: (a) temiz, (b) 512 temiz + 512 bozuk **eğitim** görüntüsü
- [ ] Her tohum × 2 kalibrasyon = **6 HEF** (öneride "iki HEF" yazıyor, 3 tohumla birlikte 6 olmalı — metni düzelt)
- [ ] Emülatörde (SDK) INT8 doğruluk kontrolü; yedek plan olarak bu sonuçları da sakla

## 7. Pi üzerinde değerlendirme
- [ ] HEF + `hailo_platform` ile çıkarım betiği, YOLO son işleme/NMS, COCO tarzı mAP hesabı
- [ ] 4 durum × 7 test kümesi × 3 tohum çalıştır:
      1) INT8 temel, 2) INT8 + medyan/CLAHE, 3) INT8 bozuk kalibrasyon, 4) ikisi birlikte
- [ ] Süre: ön işleme ms, NPU çıkarım ms, uçtan uca ms ve FPS (ısınma turları hariç)
- [ ] Sonuçları CSV'ye yaz (durum, tohum, bozulma, seviye, metrikler, süre)
- [ ] rPC = bozuk mAP / temiz mAP; 3 tohum ortalama ± std

## 8. Analiz ve teslim
- [ ] Tablolar ve grafikler (renk körlüğüne uygun)
- [ ] Hipotez kontrolü: INT8 kaybı > FP32 kaybı mı, crazing/pitted en çok mu etkileniyor
- [ ] Modelin yanıldığı en az 5 görüntünün incelenmesi
- [ ] Bildiri (hoca notuna uygun "özgün katkı" dili), sunum, README, teslim paketi
- [ ] Bitince: Pi'deki eski SSH anahtar satırını temizle, Pi şifresini değiştir
