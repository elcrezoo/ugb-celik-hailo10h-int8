"""Ana akademik rapor (Word). Sayılar results/ ve sekiller_ve_tablolar/ dosyalarından okunur.

Kullanım: python scripts/rapor_olustur.py   ->  rapor/UGB_Proje_Raporu.docx
PDF için:  powershell -File <skill>/scripts/docx_pdf.ps1 -Docx rapor/UGB_Proje_Raporu.docx
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(Path(__file__).absolute().parent / "akademik"))
from docx_akademik import Belge  # noqa: E402

R = ROOT / "results"
F = ROOT / "sekiller_ve_tablolar" / "sekiller"
TB = ROOT / "sekiller_ve_tablolar" / "tablolar"
OUT = ROOT / "rapor"

pc = pd.read_csv(R / "pc_test.csv")
hl = pd.read_csv(R / "hailo_test.csv")
hp = pd.read_csv(R / "hailo_prf.csv")
pp = pd.read_csv(R / "pc_prf.csv") if (R / "pc_prf.csv").exists() else None
NSEED_H = hl.seed.nunique()
SETS = ["clean", "noise_l", "noise_h", "blur_l", "blur_h", "dark_l", "dark_h"]
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
COND = {1: ("int8_clean", "none"), 2: ("int8_clean", "fixed"), 3: ("int8_mixed", "none"),
        4: ("int8_mixed", "fixed"), 5: ("int8_clean", "gated"), 6: ("int8_mixed", "gated")}


def t(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def pct(x, n=0):
    return f"%{x:.{n}f}".replace(".", ",")


def A(df, k, c="clean", col="map50_95"):
    m, p = COND[k] if isinstance(k, int) else k
    d = df[(df.model == m) & (df.preprocess == p)]
    if c == "cor":
        return d[d.corruption != "clean"].groupby("seed")[col].mean().mean()
    return d[d.corruption == c][col].mean()


_BIR = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_ON = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
_EK = {  # son sözcük -> (yönelme, ayrılma, ek-fiil)
    "sıfır": ("a", "dan", "dır"), "bir": ("e", "den", "dir"), "iki": ("ye", "den", "dir"), "üç": ("e", "ten", "tür"),
    "dört": ("e", "ten", "tür"), "beş": ("e", "ten", "tir"), "altı": ("ya", "dan", "dır"), "yedi": ("ye", "den", "dir"),
    "sekiz": ("e", "den", "dir"), "dokuz": ("a", "dan", "dur"), "on": ("a", "dan", "dur"), "yirmi": ("ye", "den", "dir"),
    "otuz": ("a", "dan", "dur"), "kırk": ("a", "tan", "tır"), "elli": ("ye", "den", "dir"), "altmış": ("a", "tan", "tır"),
    "yetmiş": ("e", "ten", "tir"), "seksen": ("e", "den", "dir"), "doksan": ("a", "dan", "dır"), "yüz": ("e", "den", "dür"),
    "bin": ("e", "den", "dir")}


def _son_sozcuk(metin):
    rakam = re.sub(r"[^0-9,]", "", metin).split(",")[-1]
    n = int(rakam or 0)
    if n == 0:
        return "sıfır"
    if n % 10:
        return _BIR[n % 10]
    if n % 100:
        return _ON[(n // 10) % 10]
    return "yüz" if n % 1000 else "bin"


def T(x, tur, n=3, yuzde=False):
    """Sayı + Türkçe ek: tur 'e' (yönelme), 'den' (ayrılma), 'dir' (ek-fiil)."""
    m = x if isinstance(x, str) else (pct(x, 0) if yuzde else t(x, n))
    return f"{m}'{_EK[_son_sozcuk(m)][{'e': 0, 'den': 1, 'dir': 2}[tur]]}"


FP = ("fp32", "none")


def PRF(df, k, c="clean", col="f1", cls="all"):
    m, p = COND[k]
    d = df[(df["class"] == cls) & (df.model == m) & (df.preprocess == p)]
    if c == "cor":
        return d[d.corruption != "clean"].groupby("seed")[col].mean().mean()
    return d[d.corruption == c][col].mean()


def csv_tablo(b, dosya, baslik, not_=None, vurgu=None, sutunlar=None, filtre=None, genislik=None):
    df = pd.read_csv(TB / dosya, dtype=str).fillna("")
    if filtre is not None:
        df = filtre(df)
    if sutunlar:
        df = df[sutunlar]
    return b.tablo(baslik, df.values.tolist(), list(df.columns), vurgu=vurgu, not_=not_, genislik=genislik)


KAYNAK = {
    "neu": 'Y. He, K. Song, Q. Meng, and Y. Yan, "An end-to-end steel surface defect detection approach via fusing multiple hierarchical features," __IEEE Trans. Instrum. Meas.__, vol. 69, no. 4, pp. 1493–1504, 2020.',
    "lv": 'X. Lv, F. Duan, J.-J. Jiang, X. Fu, and L. Gan, "Deep metallic surface defect detection: The new benchmark and detection network," __Sensors__, vol. 20, no. 6, Art. no. 1562, 2020.',
    "yolo": 'J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in __Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)__, 2016, pp. 779–788.',
    "yolo11": 'R. Khanam and M. Hussain, "YOLOv11: An overview of the key architectural enhancements," arXiv:2410.17725, 2024.',
    "ultra": 'G. Jocher, J. Qiu, and A. Chaurasia, "Ultralytics YOLO," 2023. [Online]. Available: https://github.com/ultralytics/ultralytics',
    "jacob": 'B. Jacob __et al.__, "Quantization and training of neural networks for efficient integer-arithmetic-only inference," in __Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)__, 2018, pp. 2704–2713.',
    "krish": 'R. Krishnamoorthi, "Quantizing deep convolutional networks for efficient inference: A whitepaper," arXiv:1806.08342, 2018.',
    "nagel": 'M. Nagel, M. Fournarakis, R. A. Amjad, Y. Bondarenko, M. van Baalen, and T. Blankevoort, "A white paper on neural network quantization," arXiv:2106.08295, 2021.',
    "karimov": 'T. Karimov, H. Imani, and A. Kazakov, "Quantization robustness to input degradations for object detection," in __Proc. Innov. Intell. Syst. Appl. Conf. (ASYU)__, Bursa, Türkiye, 2025, doi: 10.1109/ASYU67174.2025.11208310.',
    "robustmq": 'Y. Xiao, A. Liu, T. Zhang, H. Qin, J. Guo, and X. Liu, "RobustMQ: Benchmarking robustness of quantized models," __Vis. Intell.__, vol. 1, Art. no. 30, 2023, doi: 10.1007/s44267-023-00031-w.',
    "hendrycks": 'D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in __Proc. Int. Conf. Learn. Represent. (ICLR)__, 2019.',
    "michaelis": 'C. Michaelis __et al.__, "Benchmarking robustness in object detection: Autonomous driving when winter is coming," in __NeurIPS Workshop Mach. Learn. Auton. Driving (ML4AD)__, 2019, arXiv:1907.07484.',
    "choi": 'R. Choi, H. Lee, B.-S. Kim, S. Kim, and M. Y. Kim, "Noise-resilient masked face detection using quantized DnCNN and YOLO," __Electronics__, vol. 15, no. 1, Art. no. 143, 2026.',
    "dncnn": 'K. Zhang, W. Zuo, Y. Chen, D. Meng, and L. Zhang, "Beyond a Gaussian denoiser: Residual learning of deep CNN for image denoising," __IEEE Trans. Image Process.__, vol. 26, no. 7, pp. 3142–3155, 2017.',
    "huang": 'T. Huang, G. Yang, and G. Tang, "A fast two-dimensional median filtering algorithm," __IEEE Trans. Acoust., Speech, Signal Process.__, vol. 27, no. 1, pp. 13–18, 1979.',
    "pizer": 'S. M. Pizer __et al.__, "Adaptive histogram equalization and its variations," __Comput. Vis. Graph. Image Process.__, vol. 39, no. 3, pp. 355–368, 1987.',
    "zuiderveld": 'K. Zuiderveld, "Contrast limited adaptive histogram equalization," in __Graphics Gems IV__, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474–485.',
    "immerkaer": 'J. Immerkær, "Fast noise variance estimation," __Comput. Vis. Image Underst.__, vol. 64, no. 2, pp. 300–302, 1996.',
    "voc": 'M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, and A. Zisserman, "The PASCAL visual object classes (VOC) challenge," __Int. J. Comput. Vis.__, vol. 88, no. 2, pp. 303–338, 2010.',
    "coco": 'T.-Y. Lin __et al.__, "Microsoft COCO: Common objects in context," in __Proc. Eur. Conf. Comput. Vis. (ECCV)__, 2014, pp. 740–755.',
    "padilla": 'R. Padilla, S. L. Netto, and E. A. B. da Silva, "A survey on performance metrics for object-detection algorithms," in __Proc. Int. Conf. Syst., Signals Image Process. (IWSSIP)__, 2020, pp. 237–242.',
    "ort": 'ONNX Runtime Developers, "ONNX Runtime," ver. 1.26.0, 2018. [Online]. Available: https://onnxruntime.ai (erişim: Aralık 2026)',
    "hailo": 'Hailo Technologies Ltd., "Hailo Dataflow Compiler user guide," ver. 5.1, 2025. [Online]. Available: https://hailo.ai/developer-zone/',
    "rpi": 'Raspberry Pi Ltd., "AI HATs," Raspberry Pi documentation, 2026. [Online]. Available: https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html (erişim: Aralık 2026)',
    "lee": 'J. K. Lee and Y.-H. Sohn, "Selective preprocessing policy for agricultural edge AI under image degradation," __Sensors__, vol. 26, no. 23, Art. no. 7451, 2026, doi: 10.3390/s26237451.',
    "na": 'T. Na, M. Lee, B. A. Mudassar, P. Saha, J. H. Ko, and S. Mukhopadhyay, "Mixture of pre-processing experts model for noise robust deep learning on resource constrained platforms," in __Proc. Int. Joint Conf. Neural Netw. (IJCNN)__, 2019, doi: 10.1109/IJCNN.2019.8851932.',
    "wang": 'Z. Wang, T. Ding, S. Liang, H. Cui, and X. Gao, "Workpiece surface defect detection based on YOLOv11 and edge computing," __PLoS One__, vol. 20, no. 7, Art. no. e0327546, 2025, doi: 10.1371/journal.pone.0327546.',
    "akhmedov": 'F. Akhmedov __et al.__, "Accuracy–efficiency trade-offs in embedded steel-surface defect detection," __J. Imaging__, vol. 12, no. 12, Art. no. 613, 2026, doi: 10.3390/jimaging12120613.',
    "zhang": 'F. Zhang and W. Shang, "Scenario-balanced calibration for post-training quantization of edge perception models," SSRN preprint, 2026, doi: 10.2139/ssrn.7685639.',
    "bondarenko": 'V. Bondarenko, T. Yermolenko, A. Grabarchuk, and E. Moroz, "Testing methodology for a computer vision system for glass container quality control on a robotic conveyor," in __Interactive Collaborative Robotics (ICR)__, ser. Lecture Notes in Computer Science, vol. 16791. Cham, Switzerland: Springer, 2026, pp. 86–98, doi: 10.1007/978-3-032-34384-0_7.',
    "ruangsang": 'W. Ruangsang and S. Aramvith, "INT8-quantization robustness for edge-FPGA license-plate recognition: A two-stage Thai ANPR system on the AMD Kria KV260," __IEEE Access__, vol. 14, pp. 176751–176774, 2026, doi: 10.1109/ACCESS.2026.3749451.',
    "sapkota": 'R. Sapkota, R. H. Cheppally, A. Sharda, and M. Karkee, "YOLO26: Key architectural enhancements and performance benchmarking for real-time object detection," arXiv:2509.25164, 2025.',
    "hailomz": 'Hailo Technologies Ltd., "Hailo Model Zoo: Hailo-10H object detection models," ver. 5.1.0 and 5.3.0, 2026. [Online]. Available: https://github.com/hailo-ai/hailo_model_zoo (erişim: Aralık 2026)',
    "zou": 'X. Zou, Y. Yao, J. Chen, C. Xu, and T. Liu, "Computer vision-based steel surface defect detection: A survey," __Sensors__, vol. 26, no. 21, Art. no. 6705, 2026, doi: 10.3390/s26216705.',
}


def main():
    OUT.mkdir(exist_ok=True)
    b = Belge(kaynaklar=KAYNAK)
    c = b.atif

    # ---- frequently used numbers
    fp_clean, fp_cor = A(pc, FP), A(pc, FP, "cor")
    pc1, pc1c = A(pc, 1), A(pc, 1, "cor")
    h = {k: (A(hl, k), A(hl, k, "cor")) for k in COND}
    p_ = {k: (A(pc, k), A(pc, k, "cor")) for k in COND}
    gain5 = (h[5][1] / h[1][1] - 1) * 100
    gain5_pc = (p_[5][1] / p_[1][1] - 1) * 100
    d_mixed = h[3][0] - p_[3][0]
    d_clean = h[1][0] - p_[1][0]
    _c = hl[(hl.corruption == "clean") & (hl.preprocess == "none")].pivot_table(index="seed", columns="model", values="map50_95")
    hs_c, hs_m = _c["int8_clean"], _c["int8_mixed"]          # tohum başına temiz mAP (Hailo)
    s_kotu = int((hs_c - hs_m).idxmax())                       # karışık kalibrasyonun en çok düşürdüğü tohum
    std_m = float(hs_m.std()); std_c = float(hs_c.std())
    nz = {k: A(hl, k, "noise_l") for k in COND}
    nzh = {k: A(hl, k, "noise_h") for k in COND}
    f1 = {k: (PRF(hp, k), PRF(hp, k, "cor")) for k in COND}
    f1nz = {k: PRF(hp, k, "noise_l") for k in COND}
    rnz = {k: PRF(hp, k, "noise_l", "recall") for k in COND}
    tm = pd.read_csv(TB / "Tablo_11_sure_olcumleri.csv")
    tms = [float(x.replace(",", ".")) for x in tm["Toplam (ms)"]]
    fps = [float(x.replace(",", ".")) for x in tm["FPS"]]
    tr3 = pd.read_csv(TB / "Tablo_03_egitim_sonuclari_dogrulama.csv", dtype=str)

    # ---- kapak, öz
    b.kapak_karabuk("Kenar yapay zekâ çipinde çelik yüzey hata tespitinin bozulmalara dayanıklılığı: "
                    "INT8 YOLO11n, klasik ön işleme ve kalibrasyonun Hailo-10H üzerinde karşılaştırılması",
                    "Uygulamalı Bilgisayarlı Görme", "Dönem Projesi Raporu", "Enes BOZKURT", "2628133005",
                    "Dr. Öğr. Üyesi İdris KAHRAMAN", "Aralık 2026")
    b.icindekiler_sayfasi()
    b.govde_baslat()
    b.baslik("Öz", 1)
    b.p(f"Kenar yapay zekâ çipleri derin öğrenme modellerini 32 bitlik ondalıklı sayılardan 8 bitlik tamsayılara (INT8) indirgeyerek çalıştırır; bu işleme nicemleme (quantization) denir. "
        f"Nicemlenmiş bir tespit modelinin gürültülü, bulanık veya karanlık görüntülerde nasıl davrandığı endüstriyel "
        f"denetim görevlerinde yeterince incelenmemiştir. Bu çalışmada NEU-DET çelik yüzey hata veri kümesinde üç farklı "
        f"tohumla eğitilen YOLO11n modeli INT8'e nicemlenmiş, Raspberry Pi 5'e takılı Hailo-10H sinir ağı işlemcisinde "
        f"çalıştırılmış ve altı koruma durumu yedi test kümesinde aynı deney düzeninde karşılaştırılmıştır. Durumlar; "
        f"önlemsiz INT8 model, her görüntüye medyan filtre ve CLAHE uygulanması, bozuk görüntülerle kalibrasyon, bu ikisinin "
        f"birlikte kullanımı ve gürültü düzeyi tahmin edilerek yalnızca gürültülü görüntüye medyan filtre uygulayan kapılı "
        f"ön işlemedir. Hailo-10H üzerinde önlemsiz modelin temiz test mAP@50-95 değeri {T(h[1][0], "dir")}; FP32 referans "
        f"model {t(fp_clean)} vermektedir. Gauss gürültüsü en zararlı bozulmadır: σ = 0,08'de mAP {T(nz[1], "e")}, σ = 0,18'de "
        f"{T(nzh[1], "e")} düşmektedir. Bozuk görüntülerle kalibrasyon bozuk kümelerde fayda sağlamamış, Hailo-10H'de "
        f"bir tohumda temiz doğruluğu {T(hs_c[s_kotu], "den")} {T(hs_m[s_kotu], "e")} indirerek sonucu tohuma bağlı hale getirmiştir. Sabit medyan + CLAHE temiz doğruluğu "
        f"{T(h[2][0], "e")} düşürmüştür. Kapılı medyan ise temiz doğruluğu değiştirmeden bozuk kümelerin ortalamasını "
        f"{T(h[1][1], "den")} {T(h[5][1], "e")} ({pct(gain5)}) çıkarmış, gürültülü kümede F1 değerini {T(f1nz[1], "den")} "
        f"{T(f1nz[5], "e")} yükseltmiştir. Hailo-10H'de görüntü başına uçtan uca süre {t(tms[2], 1)} ms ({t(fps[2], 1)} FPS) "
        f"olup Pi 5 işlemcisindeki INT8 çalıştırmadan yaklaşık {t(tms[1] / tms[2], 1)} kat hızlıdır; kapılı medyanın ek "
        f"yükü 1 ms'nin altındadır.")
    b.p("__Anahtar kelimeler:__ INT8 nicemleme, kenar yapay zekâ, Hailo-10H, YOLO11n, çelik yüzey hatası, "
        "gürültü dayanıklılığı, medyan filtre, CLAHE", girinti=False)
    b.baslik("Abstract", 1)
    b.p(f"Edge AI accelerators run deep networks after quantizing them to 8-bit integers (INT8), yet the behaviour of "
        f"quantized detectors on noisy, blurred or dark images is rarely studied for industrial inspection. A YOLO11n "
        f"detector was trained on the NEU-DET steel surface defect dataset with three seeds, quantized to INT8 and deployed "
        f"on a Hailo-10H neural processor attached to a Raspberry Pi 5. Six protection settings were compared on seven test "
        f"sets under one protocol: the plain INT8 model, median filtering plus CLAHE on every image, calibration with "
        f"corrupted images, their combination, and a noise-gated median filter that is applied only when the estimated "
        f"noise level is high. On the Hailo-10H the plain model reached a clean mAP@50-95 of {h[1][0]:.3f}, against "
        f"{fp_clean:.3f} for the FP32 reference. Gaussian noise was the most harmful corruption. Calibration with corrupted "
        f"images gave no gain under corruption and, on the Hailo-10H, lowered clean accuracy from {hs_c[s_kotu]:.3f} to "
        f"{hs_m[s_kotu]:.3f} for one of the three seeds, and fixed median + CLAHE lowered "
        f"clean accuracy to {h[2][0]:.3f}. The noise-gated median kept clean accuracy unchanged and raised the mean over "
        f"corrupted sets from {h[1][1]:.3f} to {h[5][1]:.3f} ({gain5:.0f}%). End-to-end latency on the Hailo-10H was "
        f"{tms[2]:.1f} ms per image ({fps[2]:.1f} FPS), about {tms[1] / tms[2]:.1f} times faster than INT8 on the Pi 5 CPU.")
    b.p("__Keywords:__ INT8 quantization, edge AI, Hailo-10H, YOLO11n, steel surface defects, noise robustness, "
        "median filter, CLAHE", girinti=False)

    # ---- 1 Giriş
    b.baslik("1. Giriş", 1, yeni_sayfa=True)
    b.p(f"Çelik sac üretiminde yüzey hataları hat üzerindeki kameralarla izlenir. Çatlak ağı, kalıntı, leke, oyuk yüzey, "
        f"hadde tufalı ve çizik gibi hataların erken bulunması hem kaliteyi hem de malzeme kaybını doğrudan etkiler. NEU-DET "
        f"veri kümesi {c('neu')} bu altı hata türü için kutu etiketleri sunan ve tespit modellerinin karşılaştırılmasında "
        f"yaygın olarak kullanılan bir kıyas kümesidir {c('lv')}. Tek aşamalı YOLO ailesi {c('yolo')} gerçek zamanlı "
        f"çalışabildiği için çelik yüzey denetiminde sık tercih edilmektedir {c('zou')}; bu çalışmada YOLO11 ailesinin en "
        f"küçük modeli olan YOLO11n {c('yolo11', 'ultra')} kullanılmıştır.")
    b.p(f"Modelin hattın yanında, düşük maliyetli ve düşük güçlü bir kenar cihazında çalışması için ağırlıkların ve "
        f"ara çıkışların 32 bitlik ondalıklı sayılardan (FP32) 8 bitlik tamsayılara (INT8) indirgenmesi gerekir. "
        f"Bu işleme nicemleme (quantization) denir {c('jacob', 'krish', 'nagel')}; model yaklaşık dört kat küçülür ve "
        f"tamsayı aritmetiğiyle çalışan NPU'larda çalıştırılabilir hale gelir. Nicemleme temiz "
        f"görüntülerde genellikle küçük bir doğruluk kaybıyla sonuçlanır. Bununla birlikte, nicemlenmiş modellerin doğal "
        f"bozulmalara karşı daha kırılgan olabileceği sınıflandırmada {c('robustmq')} ve genel nesne tespitinde, "
        f"özellikle gürültü altında {c('karimov')} gösterilmiştir. Karimov ve arkadaşları, bozuk görüntülerle yapılan kalibrasyonun çoğu durumda "
        f"belirgin yarar sağlamadığını raporlamış; çalışmalarının COCO veri kümesi ve TensorRT ile sınırlı kaldığını "
        f"belirtmiştir {c('karimov')}.")
    b.p("Endüstriyel kameralarda karşılaşılan bozulmaların başında sensör gürültüsü, odak kaçması veya titreşimden doğan "
        "bulanıklık ve yetersiz aydınlatma gelir. Bu bozulmalara karşı iki farklı yol düşünülebilir: modelin girdisini "
        "klasik görüntü işleme filtreleriyle iyileştirmek ya da nicemleme sırasında kalibrasyon kümesine bozuk "
        "görüntüler katarak modeli bu dağılıma hazırlamak. Bu çalışma, iki yolu aynı model, aynı veri ve aynı ölçüm "
        "koduyla, gerçek bir kenar sinir ağı işlemcisi (NPU) üzerinde karşılaştırmaktadır.")
    b.p("Çalışmanın araştırma soruları şunlardır:")
    b.madde("**AS1.** INT8 YOLO11n modelinin doğruluğu gürültü, bulanıklık ve karanlık altında ne kadar düşmektedir ve "
            "bu düşüş FP32 modelden farklı mıdır?")
    b.madde("**AS2.** Bozuk görüntülerle kalibrasyon, bozulmuş girdilerde doğruluğu artırmakta mıdır?")
    b.madde("**AS3.** Medyan filtre ve CLAHE gibi klasik ön işleme adımları doğruluğu nasıl etkilemektedir ve "
            "temiz görüntülere zarar vermeden kullanılabilir mi?")
    b.madde("**AS4.** Hailo-10H üzerindeki sonuçlar bilgisayardaki INT8 benzetimiyle ne ölçüde örtüşmekte ve "
            "kenar cihazda görüntü başına süre ne olmaktadır?")
    b.p(f"Bildiğimiz kadarıyla bu çalışma, endüstriyel bir nesne tespiti görevinde klasik ön işlemeyi ve bozuk "
        f"görüntülerle kalibrasyonu gerçek bir kenar NPU'su üzerinde aynı deney düzeninde karşılaştıran ilk çalışmalardan "
        f"biridir. Seçmeli ön işleme fikri daha önce Hailo-8L üzerinde sınıflandırma için {c('lee')} ve öğrenilen bir kapıyla "
        f"nesne tespiti için {c('na')} kullanılmıştır. Çalışmanın katkıları; altı koruma durumunun üç tohum ve yedi test "
        f"kümesinde Hailo-10H üzerinde ölçülmesi, bu fikrin tek eşikli basit bir biçiminin (kapılı medyan) INT8 bir "
        f"dedektöre uyarlanıp kalibrasyonla birlikte ölçülmesi ve aynı ölçüm kodunun bilgisayar ile kenar cihaz arasında "
        f"paylaşılarak platform farkının ayrıştırılmasıdır.")

    # ---- 2 İlgili çalışmalar
    b.baslik("2. İlgili Çalışmalar", 1)
    b.baslik("2.1. Çelik Yüzey Hatalarının Tespiti", 2)
    b.p(f"He ve arkadaşları NEU-DET kümesini tanıtmış ve çok katmanlı öznitelikleri birleştiren bir tespit ağıyla bu "
        f"kümedeki altı hata türünü kutu düzeyinde bulmuştur {c('neu')}. Lv ve arkadaşları metal yüzey hataları için daha "
        f"büyük bir kıyas kümesi ve tespit ağı önermiştir {c('lv')}. Bu iki çalışma temiz görüntülere odaklanmakta, "
        f"nicemleme ve görüntü bozulmalarını ele almamaktadır. Zou ve arkadaşlarının derlemesi bu alandaki derin öğrenme "
        f"yöntemlerini özetlemektedir {c('zou')}. Kenar cihazlara yönelik olarak Wang ve arkadaşları NEU-DET üzerinde "
        f"eğittikleri YOLOv11 modelini nicemleyip RK3568 NPU'suna taşımış {c('wang')}, Akhmedov ve arkadaşları ise "
        f"NEU-DET'te YOLO11 modellerinin INT8 nicemlemeyle bir Jetson cihazındaki doğruluk ve hız dengesini "
        f"incelemiştir {c('akhmedov')}. Bu çalışmalar bozuk girdiler altında bir karşılaştırma içermemektedir.")
    b.baslik("2.2. Nicemleme", 2)
    b.p(f"Jacob ve arkadaşları yalnızca tamsayı aritmetiğiyle çıkarım yapılmasını sağlayan nicemleme şemasını "
        f"tanımlamıştır {c('jacob')}. Eğitim sonrası statik nicemlemede ağırlıkların ölçek katsayıları doğrudan, "
        f"aktivasyonların ölçek katsayıları ise küçük bir kalibrasyon kümesi üzerinden belirlenir "
        f"{c('krish', 'nagel')}. Kalibrasyon kümesinin içeriği bu katsayıları, dolayısıyla modelin hangi değer aralığını "
        f"daha ince çözünürlükle temsil edeceğini belirler. Bozuk görüntüleri kalibrasyona katma fikri bu noktadan "
        f"doğmaktadır.")
    b.baslik("2.3. Bozulmalara Dayanıklılık", 2)
    b.p(f"Hendrycks ve Dietterich, sınıflandırma modelleri için gürültü, bulanıklık ve aydınlatma bozulmalarını farklı "
        f"şiddetlerde içeren bir kıyas düzeni önermiştir {c('hendrycks')}. Michaelis ve arkadaşları aynı yaklaşımı nesne "
        f"tespitine taşımış ve bozuk mAP'in temiz mAP'e oranı olan rPC ölçütünü tanımlamıştır {c('michaelis')}. Xiao ve "
        f"arkadaşları düşük bit genişliğindeki modellerin doğal bozulmalara daha duyarlı olduğunu göstermiştir "
        f"{c('robustmq')}. Karimov ve arkadaşları YOLO modellerinde Gauss gürültüsünün en zararlı bozulma olduğunu ve "
        f"bozulmaya duyarlı kalibrasyonun tutarlı bir kazanç sağlamadığını raporlamıştır {c('karimov')}. Choi ve "
        f"arkadaşları ise gürültüye karşı nicemlenmiş bir DnCNN gürültü giderici {c('dncnn')} ile YOLO dedektörünü art arda "
        f"çalıştırmış ve bir Jetson cihazında kazanç elde etmiştir {c('choi')}. Bu yaklaşım ikinci bir derin ağ "
        f"gerektirdiği için hesaplama yükünü artırmaktadır. Na ve arkadaşları, kısıtlı donanımlar için girdinin bozulma "
        f"türünü öğrenilen bir kapı ağıyla tanıyıp uygun ön işleme birimine yönlendiren bir yapı önermiştir {c('na')}. "
        f"Lee ve Sohn ise Raspberry Pi 5 ve Hailo-8L üzerinde, aralarında Immerkær gürültü tahmininin de bulunduğu dört "
        f"basit görüntü ölçüsünü değerlendiren seçmeli klasik ön işlemeyi bitki yaprağı sınıflandırmasında sabit ön "
        f"işlemeyle karşılaştırmıştır {c('lee')}. Bondarenko ve arkadaşları, cam kaplarda kusur tespitini Raspberry Pi 5 "
        f"ve Hailo-8L üzerinde hareket bulanıklığı ve aydınlatma değişimi altında sınamıştır {c('bondarenko')}. "
        f"Kalibrasyon tarafında Zhang ve Shang, normal ve bozuk sahneleri dengeleyen bir kalibrasyon kümesinin "
        f"YOLOv8n'de ortalama INT8 kaybını 1,52 mAP puanından 1,02 puana indirdiğini bildirmiştir; bu çalışma hakem "
        f"değerlendirmesinden geçmemiş bir ön baskıdır {c('zhang')}.")
    b.baslik("2.4. Çalışmanın Konumu", 2)
    b.p(f"Bozulma ve kalibrasyon üzerine yapılan çalışmalar genel veri kümeleri ve masaüstü hızlandırıcılarıyla "
        f"sınırlıdır {c('karimov', 'zhang')} ya da gürültü giderme için ek bir ağ kullanmaktadır {c('choi')}. NEU-DET'i bir kenar "
        f"NPU'sunda çalıştıran çalışmada {c('wang')} bozulma testi yoktur. Hailo-8L üzerinde endüstriyel kusur tespitini "
        f"bozulma altında sınayan çalışma {c('bondarenko')} kalibrasyonu ve klasik ön işlemeyi karşılaştırmamakta; Hailo üzerinde seçmeli klasik ön işlemeyi "
        f"inceleyen çalışma {c('lee')} ise bir sınıflandırma görevini ele almakta ve kalibrasyonla karşılaştırma "
        f"yapmamaktadır. Bu çalışma; endüstriyel bir nesne tespiti görevinde, Hailo-10H NPU'su üzerinde, klasik "
        f"filtreleri bozuk görüntülerle kalibrasyonla aynı protokol içinde karşılaştırmaktadır.")

    # ---- 3 Yöntem
    b.baslik("3. Materyal ve Yöntem", 1)
    b.p("Çalışmanın genel akışı Şekil 3'te verilmiştir. YOLO11n modeli bilgisayarda eğitildikten sonra ONNX biçimine "
        "aktarılmıştır. Aynı ONNX modeli iki ayrı araçla INT8'e nicemlenmiştir. Birincisi, Hailo-10H davranışını "
        "bilgisayarda önceden kestirmek için kullanılan ONNX Runtime statik nicemlemesidir. İkincisi, modeli Hailo-10H "
        "üzerinde çalışacak HEF dosyasına dönüştüren Hailo Dataflow Compiler'dır. Her iki platformda kutu çözme, "
        "örtüşen kutuların elenmesi (NMS) ve ölçüt hesapları aynı Python koduyla yapılmıştır; böylece iki platform "
        "arasındaki fark yalnızca nicemlemeden ve donanımdan kaynaklanmaktadır.")
    b.baslik("3.1. Veri Kümesi ve Eğitim/Test Ayrımı", 2)
    b.p(f"NEU-DET {c('neu')} her sınıftan 300 olmak üzere 1800 gri düzey görüntü (200 × 200 piksel) ve 4189 etiketli "
        f"kutu içerir. Görüntüler sınıf dengesi korunarak her sınıftan 210 eğitim, 45 doğrulama ve 45 test görüntüsü "
        f"olacak biçimde bölünmüştür (sabit tohum 42). Böylece eğitim kümesi 1260, doğrulama ve test kümeleri 270'er "
        f"görüntüden oluşur (Tablo 1, Şekil 1). Ön işleme ayarları ve kapı eşiği dahil tüm seçimler doğrulama kümesinde "
        f"yapılmış, test kümesi yalnızca son ölçümlerde kullanılmıştır. Kümeler arasında ortak görüntü bulunmadığı "
        f"doğrulama paketindeki betikle denetlenmiştir.")
    csv_tablo(b, "Tablo_01_veri_bolunmesi.csv", "Eğitim, doğrulama ve test kümelerinde sınıf başına görüntü ve kutu sayıları",
              vurgu=[6])
    b.sekil(F / "Sekil_01_veri_bolunmesi_sinif_dagilimi.png",
            "Veri ayrımı: (a) sınıf başına görüntü sayısı, (b) sınıf başına etiketli kutu sayısı. Görüntü sayısı "
            "dengelidir; kutu sayısı sınıfa göre değişmektedir.", 15.5)
    b.baslik("3.2. Görüntü Bozulmaları", 2)
    b.p(f"Test görüntülerine üç bozulma iki şiddette eklenmiştir. Gürültü ve bulanıklık değerleri ImageNet-C'nin "
        f"{c('hendrycks')} 1. ve 3. şiddet düzeylerinden alınmış, karartma bu çalışma için eklenmiştir: Gauss "
        f"gürültüsü (standart sapma σ = 0,08 ve 0,18; piksel değerleri 0–1 aralığında), Gauss bulanıklığı (σ = 1 ve 3 piksel) "
        f"ve gama dönüşümüyle karartma (γ = 1,8 ve 2,5). Temiz küme ile birlikte yedi test kümesi elde edilmiştir "
        f"(Şekil 2). Etiketler bozulmadan etkilenmez; bozuk görüntüler sabit tohumla üretilip kayıpsız PNG olarak "
        f"saklanmıştır.")
    b.sekil(F / "Sekil_02_bozulma_ornekleri.png", "Üç hata sınıfından örnek test görüntüleri ve uygulanan altı bozulma.", 16)
    b.sekil(F / "Sekil_03_yontem_akisi.png", "Çalışmanın akışı: veri ayrımı, eğitim, nicemleme, iki platformda çıkarım ve ortak ölçüm.", 16)
    b.baslik("3.3. Model ve Eğitim", 2)
    b.p(f"YOLO11n modeli {c('yolo11')} COCO ön eğitimli ağırlıklardan başlatılarak Ultralytics 8.4.249 {c('ultra')} ile "
        f"150 epoch eğitilmiştir. Tohum etkisini görebilmek için eğitim 0, 1 ve 2 tohumlarıyla üç kez tekrarlanmış; her "
        f"eğitimde doğrulama mAP@50-95 değeri en yüksek epoch'un ağırlıkları seçilmiştir. Eğitim ayarları ve "
        f"deneyde kullanılan bütün donanım (bilgisayar, Hailo derleme ortamı, Raspberry Pi 5 ve Hailo-10H) Tablo 2'de verilmiştir. Eğitim, öneride belirtilen Colab yerine aynı kodla yerel bir NVIDIA RTX 4050 dizüstü GPU'sunda "
        f"yapılmıştır.")
    b.p(f"Çalışma sırasında Ultralytics'in daha yeni bir modeli olan YOLO26 da bulunmaktadır. Eylül 2025'te duyurulan "
        f"bu model, örtüşen kutuları eleyen NMS adımını ve DFL kutu dağılımını kaldırarak tahminleri doğrudan "
        f"üretmektedir {c('sapkota')}. Buna karşın YOLO11n üç nedenle seçilmiştir. Birincisi, kenar cihazdaki HailoRT "
        f"5.1.1 ile birlikte kullanılan Dataflow Compiler 5.1 sürümünün Hailo-10H model havuzunda YOLO11n hazır bir "
        f"yapılandırmayla yer almaktadır; YOLO26 bu havuza ancak 5.3 sürümünde eklenmiştir {c('hailomz')}. İkincisi, "
        f"bu çalışmada model Detect katmanının ham çıkışlarında kesilmekte, kutu çözme ve NMS iki platformda da aynı "
        f"Python koduyla yapılmaktadır (Bölüm 3.4). NMS içermeyen bir model farklı bir son işleme gerektireceğinden bu "
        f"ortak düzen değişirdi. Üçüncüsü, NEU-DET üzerinde nicemlenmiş YOLO11 modellerini kenar cihazlarda inceleyen "
        f"yakın çalışmalar bulunmaktadır {c('wang', 'akhmedov')}; aynı model ailesi sonuçların bu çalışmalarla "
        f"karşılaştırılmasını kolaylaştırmaktadır.")
    csv_tablo(b, "Tablo_02_egitim_ayarlari.csv", "Eğitim ayarları ve kullanılan donanım", genislik=[5, 11])
    b.baslik("3.4. INT8 Nicemleme ve Hailo-10H Derlemesi", 2)
    b.p(f"Eğitilen model, Detect katmanının altı ham evrişim çıkışında (üç ölçek için kutu dağılımı ve sınıf skoru) "
        f"kesilerek ONNX biçimine aktarılmıştır. Bu kesim Hailo derleyicisinin işlediği grafikle aynıdır ve kutu çözme, "
        f"NMS ve ölçüt hesaplarının tüm modellerde aynı kodla yapılmasını sağlar. İki kalibrasyon kümesi kullanılmıştır: "
        f"eğitim kümesinden 1024 temiz görüntü (temiz kalibrasyon) ve 512 temiz ile 512 bozuk eğitim görüntüsü (karışık "
        f"kalibrasyon). Bozuk kalibrasyon görüntüleri her görüntü için test kümesinde kullanılan altı bozulmadan biri eşit olasılıkla rastgele seçilerek üretilmiştir.")
    b.p(f"Bilgisayarda ONNX Runtime {c('ort')} statik nicemlemesi (QDQ, kanal başına INT8 ağırlık, UINT8 aktivasyon, "
        f"MinMax kalibrasyon) kullanılmıştır. Kenar cihaz için Hailo Dataflow Compiler 5.1.0 {c('hailo')} ile optimizasyon "
        f"düzeyi 1, sıkıştırma düzeyi 0 ve aynı kalibrasyon kümeleri kullanılarak her tohum ve kalibrasyon türü için ayrı "
        f"bir HEF dosyası derlenmiştir (toplam altı HEF). Derleme, işlemcide yaklaşık 50 dakika sürmüştür. HEF dosyaları "
        f"Raspberry Pi 5 (8 GB) üzerine takılı AI HAT+ 2 kartındaki Hailo-10H işlemcisinde {c('rpi')} HailoRT 5.1.1 ile "
        f"çalıştırılmıştır. Modelin girişi 640 × 640 × 3 UINT8, çıkışları ise kayan noktaya çevrilmiş altı tensördür.")
    b.baslik("3.5. Ön İşleme Yöntemleri", 2)
    b.p(f"**Sabit ön işleme.** Her görüntüye önce 3 × 3 medyan filtre {c('huang')}, ardından CLAHE {c('pizer', 'zuiderveld')} "
        f"(kırpma sınırı 1,0, 8 × 8 karo) uygulanır. Ayarlar doğrulama kümesinde 21 aday arasından seçilmiştir.")
    b.p(f"**Kapılı ön işleme.** Görüntünün gürültü standart sapması Immerkær yöntemiyle {c('immerkaer')} tahmin edilir "
        f"(σ̂); aynı tahmin, Lee ve Sohn tarafından da seçmeli ön işlemede aday ölçülerden biri olarak kullanılmıştır {c('lee')}. Bu yöntem görüntüyü 3 × 3 bir Laplace farkı çekirdeğiyle evriştirip mutlak değerlerin ortalamasından σ̂'yi "
        f"tek geçişte hesaplar. σ̂ > 0,06 ise 5 × 5 medyan filtre uygulanır, aksi halde görüntüye dokunulmaz. Doğrulama "
        f"kümesinde temiz görüntülerin %95'inin σ̂ değeri 0,034'ün altında, σ = 0,08 gürültülü görüntülerin %95'inin "
        f"σ̂ değeri 0,072'nin üzerindedir; eşik bu iki dağılımın arasından seçilmiştir. Şekil 4'te iki ön işlemenin temiz "
        f"ve gürültülü bir görüntü üzerindeki etkisi gösterilmektedir. Sabit ön işleme temiz görüntünün gri düzey "
        f"dağılımını da değiştirirken kapılı ön işleme temiz görüntüyü aynen bırakmaktadır.")
    b.sekil(F / "Sekil_04_on_isleme_ornegi.png",
            "Ön işleme örneği (scratches_141): üst satır temiz, alt satır σ = 0,08 gürültülü görüntü. σ̂: tahmin edilen "
            "gürültü düzeyi. Kapılı medyan temiz görüntüde devreye girmez.", 16)
    b.baslik("3.6. Deney Tasarımı", 2)
    b.p("Önerideki dört duruma, doğrulama bulgularına dayanarak iki kapılı durum eklenmiştir. Her durum üç tohumun "
        "modeliyle yedi test kümesinde ölçülmüştür; böylece Hailo-10H üzerinde 6 durum × 3 tohum × 7 küme = 126 ölçüm, "
        "bilgisayarda FP32 referansla birlikte 147 ölçüm yapılmıştır (Tablo 3).")
    b.tablo("Karşılaştırılan durumlar", [
        ["1", "INT8 temel", "Temiz", "Yok"],
        ["2", "Medyan + CLAHE", "Temiz", "Sabit: medyan 3 × 3 + CLAHE"],
        ["3", "Bozuk kalibrasyon", "Karışık (512 + 512)", "Yok"],
        ["4", "Kalibrasyon + medyan/CLAHE", "Karışık (512 + 512)", "Sabit: medyan 3 × 3 + CLAHE"],
        ["5", "Kapılı medyan", "Temiz", "σ̂ > 0,06 ise medyan 5 × 5"],
        ["6", "Kalibrasyon + kapılı medyan", "Karışık (512 + 512)", "σ̂ > 0,06 ise medyan 5 × 5"],
        ["Ref.", "FP32", "Gerekmez", "Yok"]], ["No", "Durum", "Kalibrasyon kümesi", "Ön işleme"], sola=(1, 3))
    b.baslik("3.7. Değerlendirme Ölçütleri", 2)
    b.p(f"**mAP@50-95 ve mAP@50.** Bir tahmin, gerçek kutuyla kesişim/birleşim oranı (IoU) eşiği aştığında doğru kabul "
        f"edilir. Her sınıf için kesinlik-duyarlılık eğrisinin altındaki alan (AP) hesaplanır ve sınıflar üzerinden "
        f"ortalanır {c('voc', 'padilla')}. mAP@50 IoU = 0,5 eşiğini, mAP@50-95 ise 0,50'den 0,95'e 0,05 adımla on eşiğin "
        f"ortalamasını kullanır {c('coco')}. Ana ölçüt mAP@50-95'tir.")
    b.p("**Kesinlik, duyarlılık ve F1.** Güven eşiği 0,25 ve IoU eşiği 0,5 olan sabit bir çalışma noktasında tahminler "
        "gerçek kutularla en yüksek IoU sırasına göre birebir eşleştirilir. Doğru sınıfla eşleşen tahmin TP, eşleşmeyen "
        "veya yanlış sınıflı tahmin FP, bulunamayan gerçek kutu FN sayılır. Kesinlik P = TP/(TP+FP), duyarlılık "
        "R = TP/(TP+FN) ve F1 = 2PR/(P+R) olarak hesaplanır. Aynı eşleştirmeden arka plan satır ve sütunu eklenmiş 7 × 7 "
        "karışıklık matrisi elde edilir.")
    b.p("**Doğruluk (accuracy) hakkında.** Sınıflandırmada kullanılan doğruluk (TP+TN)/(tüm örnekler) oranı nesne "
        "tespitinde tanımlı değildir, çünkü bir görüntüde \"doğru biçimde tespit edilmemiş arka plan\" (TN) bölgelerinin "
        "sayısı belirsizdir. Bu nedenle tespit çalışmalarında doğruluk yerine mAP ile kesinlik, duyarlılık ve F1 "
        "raporlanır. Karşılaştırma kolaylığı için bu raporda TN içermeyen tespit doğruluğu TP/(TP+FP+FN) de "
        "verilmiştir (Tablo 9).")
    b.p(f"**rPC.** Bozulmaya göreli dayanıklılık, bir bozuk kümedeki mAP@50-95'in aynı modelin ön işlemesiz temiz mAP@50-95'ine oranıdır "
        f"{c('michaelis')}. Değer 1'e ne kadar yakınsa model o bozulmaya o kadar dayanıklıdır. **Süre** ölçümlerinde "
        f"girdi hazırlama, çıkarım ve son işleme süreleri görüntü başına medyan değer olarak alınmıştır.")
    b.baslik("3.8. Uygulama Ayrıntıları", 2)
    b.p("Yazılım ve donanım bileşenleri Tablo 4'te listelenmiştir. Hailo derleyicisi Windows üzerindeki WSL2 Ubuntu "
        "22.04 ortamında işlemci ile çalıştırılmıştır. Pi üzerindeki ölçümler sırasında işlemci sıcaklığı 47–63 °C "
        "aralığında kalmış, frekans kısılması (throttling) kaydedilmemiştir.")
    csv_tablo(b, "Tablo_12_yazilim_ve_donanim.csv", "Kullanılan yazılım kütüphaneleri ve donanım", genislik=[5.5, 10.5])

    b.baslik("3.9. Çalışma Süreci ve Deney Ortamı", 2)
    _tr = [float(x.replace(",", ".")) for x in tr3["Eğitim süresi (dk)"]] if "Eğitim süresi (dk)" in tr3 else []
    b.p("Çalışma toplam yaklaşık bir haftada tamamlanmıştır. İlk iki gün "
        "literatür taramasına ayrılmış; kenar cihazlarda nicemleme, bozulmalara dayanıklılık ve çelik yüzey hatası "
        "tespiti üzerine çalışmalar incelenmiş, kullanılan kaynaklar doğrulanmıştır. Bu taramaya dayanarak ilgili "
        "çalışmalar derlenmiş, model (YOLO11n) ve veri kümesi (NEU-DET) bir günde belirlenmiştir. Bir gün de veri "
        "kümesinin hazırlanması, bozulmaların üretilmesi, kodların yazılması ve deney düzeninin kurulmasıyla "
        "geçmiştir. Kalan sürede model eğitimi, nicemleme, Hailo derlemeleri, cihaz üzerindeki ölçümler ve raporlama "
        "yapılmıştır.")
    b.p(f"Deneylerin bu sürede tamamlanabilmesinde iki cihazın birlikte kullanılması belirleyici olmuştur. Modeller "
        f"dizüstü bilgisayarın GPU'sunda eğitilmiş (tohum başına {t(min(_tr), 0) if _tr else '30'}–{t(max(_tr), 0) if _tr else '42'} dk), "
        f"bilgisayardaki INT8 benzetimi ve Hailo derlemeleri aynı makinede yapılmıştır. Raspberry Pi 5 ve Hailo-10H "
        f"çipi elde bulunduğu için her derlenen model aynı gün gerçek donanımda ölçülebilmiş, bilgisayardaki sonuçlar "
        f"kenar cihazda doğrulanabilmiştir. Altı HEF dosyasının derlenmesi toplam yaklaşık 5 saat, bir tohumun Pi "
        f"üzerindeki 42 ölçümü yaklaşık 10 dakika sürmüştür. Uzun derlemeler sırasında Pi ekranında her 2 dakikada "
        f"güncellenen bir durum paneliyle ilerleme izlenmiştir.")
    b.p("Hailo tarafında karşılaşılan başlıca güçlükler şunlardır. Dataflow Compiler'a erişim üretici geliştirici "
        "portalı üzerinden sağlandığı için gecikmiş, bu sürede deneyler bilgisayardaki ONNX Runtime benzetimiyle "
        "sürdürülmüştür. Derleyici sürümü cihazdaki HailoRT 5.1.1 ile uyumlu olacak biçimde 5.1.0 seçilmiş ve WSL2 "
        "ortamında yalnızca işlemciyle çalıştırılmıştır. Bias Correction adımının yaklaşık 18 GB ara dosya yazması ve "
        "bellek gereksinimi nedeniyle derlemeler sıralı yürütülmüş, bellek yetersizliğiyle yarıda kesilen derlemeler "
        "yeniden başlatılmıştır.")

    # ---- 4 Bulgular
    b.baslik("4. Bulgular", 1)
    b.baslik("4.1. Eğitim Sonuçları", 2)
    vm = [float(x.replace(",", ".")) for x in tr3["Doğrulama mAP@50-95"]]
    b.p(f"Şekil 5'te üç tohumun eğitim ve doğrulama kayıpları ile doğrulama ölçütleri görülmektedir. Eğitim kaybı "
        f"150 epoch boyunca azalmaya devam ederken doğrulama kaybı yaklaşık 100. epoch'tan sonra yatay seyretmektedir; "
        f"doğrulama mAP@50-95 değerinde aşırı öğrenmeye işaret eden bir düşüş gözlenmemiştir. Son 10 epoch'ta mozaik "
        f"artırmanın kapatılmasıyla eğitim kaybında görülen kırılma beklenen bir davranıştır. En iyi epoch'taki doğrulama "
        f"mAP@50-95 değerleri {t(min(vm))}–{t(max(vm))} aralığındadır (Tablo 5); tohumlar arasındaki fark küçüktür.")
    b.sekil(F / "Sekil_05_egitim_egrileri.png",
            "Eğitim eğrileri: (a) eğitim (düz) ve doğrulama (noktalı) toplam kaybı, (b) doğrulama mAP@50-95, (c) doğrulama "
            "kesinliği (düz) ve duyarlılığı (noktalı).", 16)
    csv_tablo(b, "Tablo_03_egitim_sonuclari_dogrulama.csv", "Eğitim sonuçları (doğrulama kümesi, en iyi epoch)")
    b.baslik("4.2. Bilgisayarda INT8 Sonuçları", 2)
    b.p(f"Tablo 6, ONNX Runtime ile bilgisayarda elde edilen sonuçları özetlemektedir. INT8 nicemleme temiz test "
        f"mAP@50-95 değerini {T(fp_clean, "den")} {T(pc1, "e")} düşürmüştür ({t(fp_clean - pc1)} puan). Bozuk kümelerin "
        f"ortalaması FP32 için {t(fp_cor)}, INT8 için {T(pc1c, "dir")}; bu platformda INT8 model FP32 modelden belirgin "
        f"biçimde daha kırılgan değildir. Kapılı medyan bozuk ortalamayı {T(p_[1][1], "den")} {T(p_[5][1], "e")} "
        f"({pct(gain5_pc)}) çıkarmıştır.")
    csv_tablo(b, "Tablo_04_PC_ONNX_INT8_mAP.csv", "Bilgisayarda (ONNX Runtime) test mAP@50-95 değerleri (3 tohum, ortalama ± standart sapma)",
              vurgu=[5], not_="G: Gauss gürültüsü, B: Gauss bulanıklığı, K: karartma. Bozuk ort.: altı bozuk kümenin ortalaması.")
    b.baslik("4.3. Hailo-10H Üzerinde mAP Sonuçları", 2)
    b.p(f"Hailo-10H sonuçları Tablo 7 ve Şekil 6'da verilmiştir. Önlemsiz INT8 modelin (durum 1) temiz mAP@50-95 değeri "
        f"{T(h[1][0], "dir")}. Gauss gürültüsü en büyük kaybı doğurmaktadır: σ = 0,08'de {t(nz[1])}, σ = 0,18'de {t(nzh[1])}. "
        f"Bulanıklıkta değerler {t(A(hl, 1, 'blur_l'))} ve {t(A(hl, 1, 'blur_h'))}, karartmada {t(A(hl, 1, 'dark_l'))} ve "
        f"{T(A(hl, 1, 'dark_h'), "dir")}.")
    b.p(f"Bozuk görüntülerle kalibrasyon (durum 3) bozuk kümelerin ortalamasını artırmamış ({T(h[1][1], "den")} "
        f"{t(h[3][1])} düzeyine inmiştir). Temiz doğruluk ortalamada {T(h[3][0], "e")} gerilemiş, ancak tohumlar arası "
        f"standart sapma {T(std_c, "den")} {T(std_m, "e")} çıkmıştır. Sabit medyan + CLAHE (durum 2) gürültülü kümede "
        f"mAP'i {T(nz[1], "den")} {T(nz[2], "e")} çıkarmasına karşın temiz görüntüde {T(h[2][0], "e")}, karartmada "
        f"{T(A(hl, 2, 'dark_l'), "e")} düşürmüş; bozuk ortalaması {t(h[2][1])} ile durum 1'in altında kalmıştır. Kapılı "
        f"medyan (durum 5) temiz, bulanık ve karanlık kümelerde durum 1 ile neredeyse aynı sonucu verirken gürültülü kümelerde "
        f"mAP'i {t(nz[5])} ve {T(nzh[5], "e")} yükseltmiş, bozuk ortalamasını {T(h[5][1], "e")} ({pct(gain5)} artış) "
        f"çıkarmıştır. Kalibrasyonla kapılı medyanın birlikte kullanımı (durum 6, {t(h[6][1])}) ek bir kazanç "
        f"getirmemiştir.")
    csv_tablo(b, "Tablo_05_Hailo10H_mAP.csv",
              f"Hailo-10H üzerinde test mAP@50-95 değerleri ({NSEED_H} tohum, ortalama ± standart sapma)", vurgu=[4])
    b.sekil(F / "Sekil_06_Hailo10H_bozulma_basina_mAP.png",
            "Bozulma kümelerine göre mAP@50-95. Gri çubuk bilgisayardaki FP32 referans, diğerleri Hailo-10H üzerindeki altı "
            "durumdur. Hata çubukları tohumlar arası standart sapmadır.", 16)
    b.p("Şekil 7'deki radar grafikleri aynı sonuçları iki açıdan özetlemektedir. Solda her eksen bir test kümesidir; "
        "kapılı medyan (durum 5) çokgeni yalnızca gürültü eksenlerinde dışarı doğru genişlemekte, diğer eksenlerde "
        "durum 1 ile çakışmaktadır. Sabit medyan + CLAHE (durum 2) ise gürültü eksenlerinde genişlerken temiz ve karanlık "
        "eksenlerinde içeri çekilmektedir. Sağda σ = 0,08 gürültüde sınıf bazında AP verilmiştir; kapılı medyanın en "
        "büyük katkısı çizik ve kalıntı sınıflarındadır.")
    b.sekil(F / "Sekil_07_radar_bozulma_ve_sinif.png",
            "Radar karşılaştırması: (a) test kümelerine göre mAP@50-95, (b) σ = 0,08 gürültüde sınıf bazında AP@50-95. "
            "FP32 bilgisayarda, diğer durumlar Hailo-10H üzerinde ölçülmüştür.", 16)
    b.baslik("4.4. Bilgisayar ve Hailo-10H Karşılaştırması", 2)
    b.p(f"Aynı model ve aynı ölçüm koduyla iki platformun karşılaştırması Şekil 8'de verilmiştir. Temiz kalibrasyonlu "
        f"modellerde Hailo-10H ile bilgisayardaki INT8 benzetimi arasındaki fark temiz testte {t(d_clean)} puandır. Karışık "
        f"kalibrasyonlu modellerde ortalama fark {t(d_mixed)} puandır; ancak bu ortalama tek bir tohumdan "
        f"kaynaklanmaktadır. Tohum {s_kotu} için Hailo-10H'de karışık kalibrasyonlu modelin temiz mAP'i "
        f"{T(hs_m[s_kotu], "dir")} (temiz kalibrasyonda {t(hs_c[s_kotu])}); diğer iki tohumda iki kalibrasyon arasındaki fark "
        f"0,005 puanın altındadır. Derleyicinin raporladığı kutu çıkışı sinyal-gürültü oranı da bu tohumda "
        f"karışık kalibrasyonda belirgin biçimde düşüktür (yaklaşık 10–11 dB, temiz kalibrasyonda 17–18 dB); tohum 2'de "
        f"iki kalibrasyonun değerleri 0,5 dB içinde kalmıştır. Bozuk görüntüler aktivasyon aralığını genişlettiğinde "
        f"bazı katmanlarda temiz değerler daha kaba bir adımla temsil edilebilmektedir; bunun hangi modelde ortaya "
        f"çıkacağı önceden kestirilememektedir. Ayrıntılı karşılaştırma Tablo 8'dedir.")
    b.sekil(F / "Sekil_08_platform_karsilastirmasi_PC_Hailo.png",
            "Bilgisayar (ONNX Runtime INT8) ve Hailo-10H sonuçlarının karşılaştırılması: (a) temiz test, (b) bozuk "
            "kümelerin ortalaması. Durum numaraları Tablo 3'tekiyle aynıdır.", 16)
    csv_tablo(b, "Tablo_07_PC_ve_Hailo_karsilastirmasi.csv", "Bilgisayar ve Hailo-10H mAP@50-95 farkları (temiz ve bozuk ortalama)",
              filtre=lambda d: d[d["Küme"].isin(["Temiz", "Bozuk ort."])])
    b.baslik("4.5. Kesinlik, Duyarlılık ve F1", 2)
    b.p(f"Güven eşiği 0,25 ve IoU eşiği 0,5 çalışma noktasındaki sonuçlar Tablo 9, Şekil 9 ve Şekil 10'da verilmiştir. "
        f"Hailo-10H üzerinde durum 1'in temiz test F1 değeri {t(f1[1][0])} (kesinlik {t(PRF(hp, 1, 'clean', 'precision'))}, "
        f"duyarlılık {t(PRF(hp, 1, 'clean', 'recall'))}) iken bozuk kümelerin ortalamasında {T(f1[1][1], "e")} düşmektedir. "
        f"Bozulmalar altında kesinlik görece korunurken duyarlılık belirgin biçimde düşmektedir. Model bozuk "
        f"görüntülerde yanlış tahmin üretmekten çok hataları kaçırmaktadır. σ = 0,08 gürültüde durum 1'in duyarlılığı {T(rnz[1], "dir")}; kapılı medyan bu "
        f"değeri {T(rnz[5], "e")}, F1 değerini ise {T(f1nz[1], "den")} {T(f1nz[5], "e")} çıkarmaktadır. Sabit medyan + CLAHE temiz "
        f"F1 değerini {T(f1[2][0], "e")} düşürmektedir.")
    csv_tablo(b, "Tablo_08_kesinlik_duyarlilik_F1.csv",
              "Kesinlik, duyarlılık, F1 ve tespit doğruluğu (güven ≥ 0,25, IoU ≥ 0,5; ortalama ± standart sapma)",
              sutunlar=["Platform", "Durum", "Küme", "Kesinlik", "Duyarlılık", "F1", "Tespit doğruluğu TP/(TP+FP+FN)"],
              genislik=[1.9, 3.3, 1.7, 2.2, 2.2, 2.0, 2.7],
              not_="Tespit doğruluğu TN içermez; açıklama için bkz. Bölüm 3.7.")
    b.sekil(F / "Sekil_09_Hailo10H_kesinlik_duyarlilik_F1.png",
            "Hailo-10H üzerinde altı durumun kesinlik, duyarlılık ve F1 değerleri: (a) temiz test, (b) bozuk kümelerin ortalaması.", 16)
    b.sekil(F / "Sekil_10_radar_kesinlik_duyarlilik_F1.png",
            "Kesinlik, duyarlılık ve F1 için radar karşılaştırması (Hailo-10H): (a) temiz test, (b) bozuk kümelerin ortalaması.", 16)
    b.baslik("4.6. Karışıklık Matrisleri", 2)
    _cz = np.load(R / "hailo_confusion.npz")
    _cm = lambda pre, cor: sum(_cz[f"{s}|int8_clean|{pre}|{cor}"] for s in range(3)) / 3   # satır: tahmin, sütun: gerçek
    _t, _g = _cm("none", "clean"), _cm("none", "noise_l")
    b.p(f"Şekil 11'deki karışıklık matrisleri hataların türünü göstermektedir. Temiz görüntüde sınıflar arası karışma "
        f"çok azdır. Hataların çoğunluğu gerçek kutuyla eşleşmeyen tahminlerdir: temiz testte tohum başına ortalama "
        f"{_t[:6, 6].sum():.0f} yanlış tahmine karşılık {_t[6, :6].sum():.0f} kutu kaçırılmaktadır. σ = 0,08 gürültüde bu "
        f"denge tersine dönmekte, kaçırılan kutu sayısı {T(f"{_g[6, :6].sum():.0f}", "e")} çıkarken yanlış tahmin sayısı "
        f"{_g[:6, 6].sum():.0f} düzeyinde kalmaktadır. Çatlak ağı (crazing) ve hadde "
        "tufalı (rolled-in scale) sınıfları temiz görüntüde de en çok kaçırılan sınıflardır. Gürültülü görüntüde kaçırılan "
        "kutu oranı leke dışındaki tüm sınıflarda %80 düzeyine ya da üzerine çıkmakta ve arka plandaki gürültülü bölgelerin bir "
        "kısmı çatlak ağı olarak işaretlenmektedir. Kapılı medyan; çizik, leke, kalıntı ve oyuk yüzey sınıflarındaki "
        "kaçırmaları azaltmakta ve sahte çatlak ağı tahminlerini büyük ölçüde ortadan kaldırmaktadır. Buna karşılık "
        "çatlak ağı sınıfında kaçırma oranı artmaktadır: bu sınıfın ince çatlak dokusu medyan filtreyle "
        "yumuşamakta ve model bu dokuyu artık hata olarak görmemektedir.")
    b.sekil(F / "Sekil_11_Hailo10H_karisiklik_matrisleri.png",
            "Hailo-10H üzerinde karışıklık matrisleri (tohumlar birleştirilmiş). Sütunlar gerçek sınıfa göre normalize "
            "edilmiştir (%). Son sütun, gerçek kutuyla eşleşmeyen tahminlerin tohum başına ortalama sayısıdır.", 16)
    b.baslik("4.7. Göreli Dayanıklılık (rPC)", 2)
    rpc = pd.read_csv(TB / "Tablo_06_Hailo10H_rPC.csv", dtype=str)
    b.p(f"Tablo 10 ve Şekil 12, her durumun göreli dayanıklılığını vermektedir; payda, aynı modelin ön işlemesiz temiz "
        f"mAP değeridir. Durum 1'de rPC "
        f"gürültüde {rpc.iloc[0, 1]} ve {rpc.iloc[0, 2]}, bulanıklıkta {rpc.iloc[0, 3]} ve {rpc.iloc[0, 4]}, karartmada "
        f"{rpc.iloc[0, 5]} ve {T(rpc.iloc[0, 6], "dir")}. Payda ön işlemesiz temiz mAP olduğu için sabit ön işlemenin temiz "
        f"görüntüde yol açtığı kayıp rPC değerlerini yapay olarak yükseltmez; ön işlemeli durumların rPC değerleri doğrudan "
        f"temel modelle karşılaştırılabilir. Yine de rPC temiz kümedeki kaybı göstermediğinden mutlak mAP değerleriyle "
        f"birlikte okunmalıdır.")
    csv_tablo(b, "Tablo_06_Hailo10H_rPC.csv", "Hailo-10H üzerinde rPC değerleri (bozuk mAP / aynı modelin ön işlemesiz temiz mAP'i)")
    b.sekil(F / "Sekil_12_Hailo10H_rPC_isi_haritasi.png", "Hailo-10H üzerinde rPC ısı haritası.", 14)
    b.baslik("4.8. Sınıf Bazında Sonuçlar", 2)
    cl = pd.read_csv(TB / "Tablo_09_sinif_bazinda_AP.csv", dtype=str)
    b.p("Sınıf bazında AP değerleri Tablo 11'de verilmiştir. Gürültüden en çok etkilenen sınıflar çizik, kalıntı ve "
        "hadde tufalıdır; çatlak ağı sınıfının AP değeri temiz görüntüde de düşüktür. Önerideki \"en çok çatlak ağı ve "
        "oyuk yüzey etkilenir\" beklentisi yalnızca kısmen doğrulanmıştır. Kapılı medyan en büyük geri kazanımı çizik "
        "ve kalıntı sınıflarında sağlamaktadır. σ = 0,18 gürültüde temel modelin AP değerleri bütün sınıflarda "
        "0,03'ün altına inmektedir; kapılı medyan bu kümede leke sınıfında 0,027'den 0,357'ye, çizik sınıfında "
        "0,000'dan 0,173'e çıkmaktadır.")
    csv_tablo(b, "Tablo_09_sinif_bazinda_AP.csv", "Sınıf bazında AP@50-95 (temiz, σ = 0,08 ve σ = 0,18 gürültü)")
    b.baslik("4.9. Süre Ölçümleri", 2)
    b.p(f"Görüntü başına süreler Tablo 12 ve Şekil 13'te verilmiştir. Pi 5 işlemcisinde FP32 model {t(tms[0], 1)} ms "
        f"({t(fps[0], 1)} FPS), INT8 model {t(tms[1], 1)} ms ({t(fps[1], 1)} FPS) sürmektedir. Hailo-10H ile uçtan uca süre "
        f"{t(tms[2], 1)} ms'ye ({t(fps[2], 1)} FPS) inmektedir; bu sürenin yaklaşık 28 ms'si NPU çağrısı, 11 ms'si ise "
        f"Python'daki kutu çözme ve NMS adımıdır. Kapılı medyan ile süre {t(tms[3], 1)} ms olup ek yük 1 ms'nin "
        f"altındadır. Hailo-10H'nin ham çıkarım kapasitesi, Python döngüsü ve son işleme olmadan, hailortcli aracıyla "
        f"yaklaşık 225 FPS olarak ölçülmüştür; bu fark, uygulamada son işlemenin ve tekli görüntü çağrılarının darboğaz "
        f"olduğunu göstermektedir.")
    csv_tablo(b, "Tablo_11_sure_olcumleri.csv", "Raspberry Pi 5 üzerinde görüntü başına süreler (medyan)")
    b.sekil(F / "Sekil_13_sure_karsilastirmasi.png", "Görüntü başına süre bileşenleri ve FPS.", 16)
    b.baslik("4.10. Hata Analizi", 2)
    b.p("Şekil 14'te σ = 0,08 gürültüde durum 1'in en çok hata kaçırdığı örnek test görüntüleri, gerçek etiket, temiz "
        "tahmin, gürültülü tahmin ve kapılı medyanlı tahmin sırasıyla gösterilmiştir. Çizik örneğinde gürültülü görüntüde "
        "beş hatanın beşi de kaçırılmakta ve çizik yanlış konumda kutulanmaktadır; kapılı medyan ile çizik ve bir kalıntı "
        "yeniden bulunmaktadır. Oyuk yüzey örneğinde gürültüde hiçbir tahmin üretilmezken kapılı medyan büyük bölgeyi "
        "yeniden tespit etmektedir. Leke örneğinde ise gürültülü görüntüde yalnızca bir leke bulunmakta, kapılı medyanla "
        "ikinci leke de tespit edilmektedir.")
    b.sekil(F / "Sekil_14_hata_analizi_ornekleri.png",
            "Hata analizi örnekleri (σ = 0,08 gürültü). Sütunlar: gerçek etiket, temiz görüntüde tahmin, gürültülü "
            "görüntüde tahmin, kapılı medyan sonrasında tahmin.", 16)
    b.baslik("4.11. Araştırma Sorularının Değerlendirilmesi", 2)
    b.tablo("Araştırma sorularına ilişkin bulguların özeti", [
        ["AS1", f"Gürültü en zararlı bozulmadır (Hailo, σ = 0,08: {t(nz[1])}). PC'de INT8 ile FP32'nin dayanıklılığı benzerdir.", "Kısmen desteklendi"],
        ["AS2", f"Bozuk kalibrasyon bozuk kümelerde kazanç sağlamamış; Hailo-10H'de bir tohumda temiz mAP'i {T(hs_c[s_kotu], "den")} {T(hs_m[s_kotu], "e")} düşürmüştür.", "Desteklenmedi"],
        ["AS3", f"Sabit medyan + CLAHE net zararlı; kapılı medyan temiz mAP'i korurken bozuk ortalamayı {pct(gain5)} artırmıştır.", "Kapılı biçimde desteklendi"],
        ["AS4", f"Temiz kalibrasyonda platform farkı {t(d_clean)} puandır; Hailo-10H {t(fps[2], 1)} FPS ile Pi işlemcisinden {t(tms[1] / tms[2], 1)} kat hızlıdır.", "Desteklendi"]],
        ["Soru", "Bulgu", "Sonuç"], sola=(1,), genislik=[1.5, 11, 3.5])

    # ---- 5 Tartışma
    b.baslik("5. Tartışma", 1)
    b.baslik("5.1. Kalibrasyonun Sınırlı Etkisi", 2)
    b.p(f"Bozuk görüntülerle kalibrasyonun fayda sağlamaması, Karimov ve arkadaşlarının COCO üzerinde TensorRT ile "
        f"elde ettiği bulguyla {c('karimov')} uyumludur. Bu çalışmada aynı sonuç farklı bir veri kümesinde ve farklı bir "
        f"derleyicide de gözlenmiştir. Buna karşılık Zhang ve Shang, kalibrasyon görüntüleri bozulma türlerine göre "
        f"dengelendiğinde küçük bir kazanç bildirmiştir {c('zhang')}. Bu çalışmada bozuk kalibrasyon görüntüleri altı "
        f"bozulmadan rastgele seçilmiş, ayrı bir dengeleme ya da seçim adımı kullanılmamıştır; fark bundan "
        f"kaynaklanabilir. Kalibrasyon yalnızca aktivasyonların ölçek katsayılarını belirler; gürültünün "
        f"bozduğu öznitelikleri düzeltemez. Hailo-10H'de karışık kalibrasyonun bir tohumda temiz doğruluğu belirgin biçimde "
        f"düşürmesinin bir olası açıklaması, derleyicinin ölçekleri kalibrasyon kümesindeki uç değerlere göre seçmesidir; "
        f"bu çalışmada bu neden ayrıca doğrulanmamıştır. Ruangsang ve Aramvith de FPGA üzerinde, en küçük-en büyük "
        f"değer kalibrasyonuyla nicemlenen INT8 dedektörün on eğitim tohumundan birinde çöktüğünü göstermiştir {c('ruangsang')}. "
        f"Bilgisayardaki ONNX Runtime benzetimi aynı tohumda bu etkiyi göstermemiştir; dolayısıyla INT8 kararlarının yalnızca bilgisayarda "
        f"benzetimle verilmesi hedef donanımdaki davranışı yansıtmayabilir.")
    b.baslik("5.2. Klasik Filtre Ne Zaman Kullanılmalı?", 2)
    b.p("Sabit medyan + CLAHE gürültülü görüntüde kazanç sağlasa da her görüntüye uygulandığında modelin eğitildiği "
        "dağılımı değiştirmekte ve temiz görüntüdeki doğruluğu düşürmektedir. Model filtrelenmemiş görüntülerle "
        "eğitildiği için filtre, yalnızca gerçekten gerekli olduğunda devreye girmelidir. Benzer seçmeli yaklaşımlar "
        f"sınıflandırmada {c('lee')} ve öğrenilen bir kapıyla tespitte {c('na')} kullanılmıştır; kapılı medyan bu fikri tek bir "
        "gürültü tahmini ve bir eşikle uygulamaktadır. Ek hesap yükü 1 ms'nin altında kaldığı ve ikinci bir derin ağ "
        "gerektirmediği için kenar cihazlarda doğrudan kullanılabilir. Çalışmanın sorusu böylece \"filtre mi, kalibrasyon "
        "mu?\" yerine \"filtre ne zaman?\" biçimine dönüşmektedir.")
    b.baslik("5.3. Sınırlılıklar", 2)
    b.madde("Deneyler yalnızca YOLO11n ile yapılmıştır; YOLO26 gibi daha yeni mimarilerle tekrar edilmemiştir. NMS "
            "içermeyen bu mimarilerin nicemleme ve bozulmalar karşısındaki davranışı farklı olabilir.")
    b.madde("Bozulmalar yapay olarak eklenmiştir; gerçek kamera gürültüsü Gauss dağılımına tam uymayabilir.")
    b.madde("Kapılı ön işleme yalnızca gürültüye yanıt vermektedir; bulanıklık ve karanlık için ayrı bir kapı "
            "tasarlanmamıştır ve bu bozulmalarda kazanç yoktur.")
    b.madde("Kapı eşiği doğrulama kümesinde seçilmiştir. Farklı bir kamera veya aydınlatma düzeninde eşiğin yeniden "
            "ayarlanması gerekebilir.")
    b.madde("Hailo derlemesinde optimizasyon düzeyi 1 kullanılmıştır. Daha yüksek düzeyler (ör. ince ayarlı nicemleme) "
            "karışık kalibrasyonun tohuma bağlı kaybını azaltabilir; bu, işlemcide derleme süresi nedeniyle denenmemiştir.")
    b.madde("Ultralytics'in kendi doğrulaması 672 piksellik dolgulu giriş kullandığı için daha yüksek mAP "
            "vermektedir; bu çalışmada tüm modeller aynı 640 piksellik girişle ölçüldüğünden mutlak değerler bu rakamdan "
            "düşüktür, karşılaştırmalar ise kendi içinde tutarlıdır.")

    # ---- 6 Sonuç
    b.baslik("6. Sonuç", 1)
    kayip1 = (1 - h[1][1] / h[1][0]) * 100
    b.p(f"Bu çalışmanın amacı, çelik yüzey hatalarını bulan küçük bir derin öğrenme modelinin düşük maliyetli bir kenar "
        f"cihazında (Raspberry Pi 5'e takılı Hailo-10H yapay zekâ işlemcisi) kamera görüntüsü bozulduğunda ne kadar "
        f"başarılı kaldığını ölçmek ve bu kaybı azaltmak için önerilen iki basit yöntemi sınamaktı. Bunun için YOLO11n "
        f"modeli NEU-DET veri kümesinde üç kez eğitilmiş, kenar cihazın kullandığı 8 bitlik tamsayı (INT8) biçimine "
        f"nicemlenmiş, test görüntülerine gürültü, bulanıklık ve karanlık eklenmiş ve model altı farklı durumda hem "
        f"bilgisayarda hem de Hailo-10H üzerinde değerlendirilmiştir. Elde edilen sonuçlar dört başlıkta özetlenebilir.")
    b.madde(f"**Nicemleme ve kenar donanımı başarılıdır.** Hailo-10H üzerinde çalışan INT8 model temiz görüntülerde "
            f"mAP@50-95 = {t(h[1][0])} değerine ulaşmış, bilgisayardaki tam duyarlıklı (FP32) modelin "
            f"{t(fp_clean)} değerine çok yakın kalmıştır. Model saniyede {t(fps[2], 1)} görüntü işlemiş, Pi 5 "
            f"işlemcisindeki INT8 modelden {t(tms[1] / tms[2], 1)} kat, FP32 modelden {t(tms[0] / tms[2], 1)} kat hızlı "
            f"çalışmıştır. Bu nedenle modelin bu düşük maliyetli cihaza taşınması doğruluğu belirgin biçimde düşürmeden hızı önemli ölçüde artırmıştır.")
    b.madde(f"**Görüntü bozulmaları ciddi bir sorundur.** Hiçbir önlem alınmadığında bozuk görüntülerdeki ortalama "
            f"başarı {t(h[1][1])} değerine inmiştir; bu, temiz görüntüdeki başarının yaklaşık {pct(100 - kayip1)} kadarıdır. "
            f"En zararlı bozulma gürültüdür: güçlü gürültüde (σ = 0,18) model hataların neredeyse hiçbirini "
            f"bulamamaktadır (mAP@50-95 = {t(nzh[1])}).")
    b.madde(f"**Bozuk görüntülerle kalibrasyon işe yaramamıştır.** Nicemleme sırasında bozuk görüntülerin kullanılması "
            f"bozuk kümelerde başarıyı artırmamış ({t(h[1][1])} yerine {t(h[3][1])}), Hailo-10H'de bir eğitim tohumunda "
            f"temiz görüntüdeki başarıyı da düşürmüştür. Bu yöntemle ilgili hipotez (AS2) doğrulanmamıştır.")
    b.madde(f"**Filtrenin ne zaman uygulandığı belirleyicidir.** 3 × 3 medyan filtre ve CLAHE her görüntüye uygulandığında "
            f"gürültüde yardımcı olmuş, ancak temiz görüntüdeki başarıyı {t(h[1][0])} değerinden {t(h[2][0])} değerine "
            f"düşürdüğü için toplamda zararlı olmuştur. Buna karşılık 5 × 5 medyan filtre, CLAHE olmadan ve yalnızca "
            f"görüntüde gürültü ölçüldüğünde uygulandığında (kapılı medyan) temiz görüntüdeki başarı korunmuş, bozuk kümelerin ortalaması {t(h[1][1])} "
            f"değerinden {t(h[5][1])} değerine ({pct(gain5)} artış) çıkmıştır. Gürültülü görüntülerde (σ = 0,08) F1 skoru "
            f"{t(f1nz[1])} değerinden {t(f1nz[5])} değerine yükselmiş, ek işlem süresi 1 ms'nin altında kalmıştır. İki "
            f"yöntem filtre boyutu ve CLAHE kullanımı bakımından da farklı olduğu için aradaki farkın tamamı yalnızca "
            f"filtrenin uygulanma zamanına bağlanamaz.")
    b.p("Bu sonuçlara göre çalışma, sorduğu sorulara açık yanıtlar vermiştir ve kısmen başarılıdır. Başarılı olan "
        "taraf, modelin kenar cihazda gerçek zamana yakın hızda ve belirgin bir doğruluk kaybı olmadan çalışması ile kapılı medyan "
        "yönteminin gürültü sorununu ek donanım ya da ikinci bir model gerektirmeden önemli ölçüde azaltmasıdır. Yetersiz "
        "kalan taraf ise bulanıklık ve karanlık altında denenen hiçbir yöntemin kaybı geri kazandıramaması, güçlü "
        "gürültüde başarının kapılı medyanla bile düşük kalması ve bozuk görüntülerle kalibrasyonun beklenen faydayı "
        "vermemesidir.")
    b.p("Uygulama açısından çıkarılabilecek sonuç şudur: Bir üretim hattında bu tür bir kenar cihazı kurulacaksa model "
        "temiz görüntülerle nicemlenmeli, filtre her görüntüye değil yalnızca gürültü tespit edilen görüntülere "
        "uygulanmalı ve sonuçlar mutlaka hedef donanım üzerinde doğrulanmalıdır. Nitekim bilgisayardaki benzetim, "
        "Hailo-10H'de bir tohumda görülen kalibrasyon kaybını göstermemiştir. Sonraki adımlar olarak bulanıklık ve "
        "karanlık için de kapılı ön işleme tasarlanması, yöntemin gerçek üretim hattı görüntüleriyle sınanması ve son "
        "işlemenin de NPU'ya taşınarak uçtan uca hızın artırılması önerilmektedir.")

    b.kaynakca("Kaynaklar")
    out = b.kaydet(OUT / "UGB_Proje_Raporu.docx")
    print(out)


if __name__ == "__main__":
    main()
