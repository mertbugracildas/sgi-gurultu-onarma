# Gürültü Türünü Tanıyan Uyarlanabilir Görüntü Onarma Sistemi

Sayısal Görüntü İşleme dersi dönem projesi (Karamanoğlu Mehmetbey Üniversitesi, 2026-2027 Güz).
Mert Buğra Çildaş, Ender Konca.

Sistem, gürültülü bir görüntüden sayısal öznitelikler çıkarır; bir karar ağacı gürültünün türünü
(Gauss, düzgün, tuz, biber, tuz-biber, periyodik, karma) tahmin eder ve Set12'de o tür için seçilen
onarma filtresi uygulanır. Sonuç dört ölçümle karşılaştırılır: gürültülü görüntü, her görüntüye aynı
filtrenin uygulandığı "tek filtre", gerçek türü bilen "kâhin" ve her örnekte en iyi adayı seçen "tavan".
Kalite PSNR ve SSIM ile ölçülür.

## Kurulum
```bash
pip install -r requirements.txt
bash veri_indir.sh          # data/Set12 (12), data/BSD68 (68), data/Kodak24 (24)
```
Beklenen: `Set12: 12 görüntü, BSD68: 68 görüntü`

Sonuçların alındığı ortamlar (raporda Tablo 1 ve Bölüm 2.3):

| | Resmî koşular | Yeniden üretim |
|---|---|---|
| Bilgisayar | AMD Ryzen 7 7840HS, 32 GB, Ubuntu 24.04 LTS | Intel Core i7-12650H, 16 GB, Windows 11 Pro |
| Python | 3.11.18 | 3.14.6 |
| NumPy / SciPy | 2.4.6 / 1.17.1 | 2.5.5 / 1.18.1 |
| scikit-image / scikit-learn | 0.26.0 / 1.9.1 | 0.26.0 / 1.10.0 |
| pandas / Matplotlib / Pillow / joblib | 3.1.2 / 3.11.2 / 13.0.0 / 1.6.0 | 3.1.2 / 3.11.2 / 13.0.0 / 1.6.0 |

İki ortamda da aynı sonuçlar elde edildi. Ekran kartı gerekmez.

## Veri kümeleri
| Küme | Görüntü | Kullanım | Gürültülü örnek |
|---|---|---|---|
| Set12 | 12 | Doğrulama: filtre seçimi ve tanıyıcının eğitimi | 504 (7 tür × 3 şiddet × 2 tohum) |
| BSD68 | 68 | Test, yalnızca bir kez açıldı | 1.428 |
| Kodak24 | 24 (renkliden griye) | Bağımsız doğrulama: v1 ve v2 tanıyıcı | 504 |

Set12 ve BSD68 DnCNN deposundan, Kodak24'ün 500×500 sürümü FFDNet deposundan indirilir.

## Gürültü modelleri (hafif / orta / ağır)
| Gürültü | Şiddet |
|---|---|
| Gauss | σ = 10 / 20 / 30 |
| Düzgün | σ = 10 / 20 / 30 (a = σ√3) |
| Tuz, biber | %5 / %10 / %20 |
| Tuz-biber | toplam %10 / %25 / %40 |
| Periyodik | 1-2 sinüs, 0,05-0,30 devir/piksel, genlik 20 / 40 / 60 |
| Karma | Gauss σ = 10 / 15 / 20, ardından tuz-biber %5 / %10 / %15 |

## 1. Filtre testleri
```bash
python -m testler.test_filtreler
```
13 filtre yapılandırması, slayttaki formülün piksel piksel döngüyle yazılmış sürümüyle karşılaştırılır
(7×7 ders matrisi ve rastgele görüntü; en büyük fark 10⁻¹⁰'un altında). Son satır: `TÜM TESTLER GEÇTİ`

## 2. Doğrulama (filtre seçimi ve tanıma ağacının eğitimi)
```bash
python -m src.deney dogrulama --veri data/Set12 --cikti sonuclar
```
- 504 örneğin her biri 23 filtre yapılandırmasıyla işlenir, filtrelenmemiş hâli de ölçülür:
  504 × 24 = 12.096 sonuç.
- Her gürültü türüne ortalama PSNR'ı en yüksek seçenek atanır; tüm örneklerde en iyi olan
  `adaptif_medyan_11` tek filtre karşılaştırmasında kullanılır.
- Tanıma başarısı görüntü bazlı 5 katlı çapraz doğrulamayla ölçülür.
- Çıktılar: `secim.json`, `tanima_agaci.joblib` / `.txt`, `dogrulama_psnr_tablosu.csv`,
  `dogrulama_ozet.csv`, `dogrulama_karisiklik.csv`, `dogrulama_hata_maliyeti.csv`.

## 3. Test (yalnızca bir kez)
```bash
python -m src.deney test --veri data/BSD68 --cikti sonuclar
```
- 68 görüntü, 1.428 gürültülü örnek, doğrulamadan farklı tohum.
- `sonuclar/test.kilit` oluşur; aynı çıktı klasöründe test ikinci kez çalışmaz.
- Çıktılar: `test_ozet.csv` (gürültü türüne göre PSNR/SSIM; `adaptif` sütunu sistemin sonucudur),
  `test_ozet_seviye.csv`, `test_karisiklik.csv`, `test_hata_maliyeti.csv`, `test_ornek_bazli.csv`.

## 4. Tanıyıcının düzeltilmesi (v2) ve Kodak24 bağımsız doğrulaması
Ölçütler `on_kayit_v2.md` dosyasında, Kodak24 açılmadan önce kaydedildi. Kodak24 yalnızca bir kez
çalışır (`sonuclar/bagimsiz.kilit`).
```bash
bash kodak_indir.sh
python -m src.deney duzeltme --cikti sonuclar
python -m src.deney bagimsiz --veri data/Kodak24 --cikti sonuclar
```
v2'de değeri tam 255 ve tam 0 olan piksellerin oranı öznitelik listesinden çıkarıldı; yalıtılmış uç piksel
oranları kaldı.

## 5. Ek deneme: çentik ve bant durduran filtreler
```bash
python -m src.bant_deneyi --veri data/Set12 --cikti sonuclar
```
Set12'deki 72 periyodik örnekte ideal, Butterworth ve Gauss bant durduran filtreler (W = 4, 8, 16) çentik
filtresiyle karşılaştırılır. Sistemdeki filtre seçimi bu denemeden etkilenmez.

## 6. Şekiller ve demo
```bash
python -m src.gorsel --veri data/Set12 --cikti sonuclar
python -m src.demo --goruntu data/Set12/05.png --gurultu periyodik --seviye 1
```
Demo varsayılan olarak v2 tanıyıcıyı kullanır; `--surum v1` ile BSD68 testindeki sürüm seçilir.

## Hızlı deneme (birkaç saniye; sonuçlar gerçek değil)
```bash
python -m src.deney dogrulama --veri data/Set12 --cikti /tmp/deneme --en_fazla 4 --kucult 2 --tekrar 1
```

## Sonuçlar
Doğrulamada seçilen filtreler (Set12):

| Gürültü | Filtre | PSNR (dB) |
|---|---|---|
| Gauss, düzgün | Aritmetik ortalama 3×3 | 26,72 / 26,70 |
| Tuz, tuz-biber | Adaptif medyan, Smax = 11 | 31,23 / 29,96 |
| Biber | Adaptif medyan, Smax = 7 | 31,20 |
| Periyodik | Çentik (Butterworth, D0 = 4, n = 2) | 30,87 |
| Karma | Adaptif medyan (Smax = 7) + aritmetik ortalama 3×3 | 26,87 |
| Tek filtre | Adaptif medyan, Smax = 11 | 26,64 |

BSD68 testi (v1 tanıyıcı, 1.428 örnek):

| | Gürültülü | Tek filtre | Sistem | Kâhin | Tavan |
|---|---|---|---|---|---|
| PSNR (dB) | 17,57 | 26,42 | 28,59 | 28,75 | 29,08 |
| SSIM | 0,362 | 0,698 | 0,814 | 0,825 | 0,842 |

Tanıma doğruluğu %88,1. Sistem tek filtreden 2,17 dB önde; en büyük kazanç periyodik gürültüde
(19,20 → 30,76 dB).

Tanıyıcının iki sürümü:

| Küme | v1 tanıma | v2 tanıma | v1 PSNR | v2 PSNR |
|---|---|---|---|---|
| Set12 (çapraz doğrulama) | %94,0 | %95,8 | 29,04 | 29,06 |
| Kodak24 (bağımsız) | %87,7 | %93,1 | 29,16 | 29,43 |

Kodak24'teki parlak görüntülerde Gauss ve düzgün gürültünün "tuz" sanılma oranı %36'dan %0'a indi.
+0,27 dB farkın bootstrap %95 güven aralığı [−0,05; +0,81] dB.

Çentik ve bant durduran (Set12, 72 periyodik örnek): çentik 30,87 dB, en iyi bant durduran
(Gauss, W = 8) 28,92 dB, gürültülü 18,67 dB.

Özet tablolar `sonuc_ozetleri/`, şekiller `sonuc_ozetleri/sekiller/` klasöründedir.

## Dosyalar
| Dosya | İşlev |
|---|---|
| `src/gurultu.py` | 7 gürültü modeli, 3 şiddet düzeyi |
| `src/tanima.py` | Öznitelikler (yalıtılmış uç pikseller, gürültü std kestirimi, düz bölge basıklığı, Fourier tepe skoru) ve karar ağacı |
| `src/filtreler.py` | Ortalama ve sıra istatistiği filtreleri, adaptif medyan, otomatik çentik filtresi, aday listesi |
| `src/deney.py` | Doğrulama, test, düzeltme ve bağımsız doğrulama aşamaları; ölçüm ve tablolar |
| `src/bant_deneyi.py` | Çentik ve bant durduran filtre karşılaştırması |
| `src/gorsel.py` | Rapor şekilleri |
| `src/demo.py` | Sunum demosu |
| `testler/test_filtreler.py` | Filtrelerin slayt formülleriyle eşdeğerlik testi |
| `on_kayit.md`, `on_kayit_v2.md` | Test ve Kodak24 açılmadan önce kaydedilen kararlar |

## Yöntem ilkeleri
- Görüntüler 8 bit gibi ele alınır: gürültü sonrası yuvarlama ve [0, 255] aralığına kırpma.
- Filtre seçimi ve ağacın eğitimi yalnızca Set12'de yapılır; BSD68 testi kararlar sabitlendikten sonra bir kez
  çalıştırılır.
- Çapraz doğrulamada bir görüntünün bütün gürültülü kopyaları aynı katta tutulur (GroupKFold).
- Karar ağacı: en fazla 5 seviye, yaprak başına en az 3 örnek.
- Sabit tohumlar (doğrulama 42, test 2026, bağımsız doğrulama 7): aynı komut aynı sonucu verir.

## Açıklık notları
- Kod geliştirilirken programın çalışıp çalışmadığını denemek için BSD68'in ilk 3-4 görüntüsü küçültülmüş
  boyutta çalıştırıldı. Bu kısa çalıştırma filtre veya parametre seçimine katılmadı. Resmî test, ayarlar
  sabitlendikten sonra kümenin tamamında bir kez yapıldı.
- Bant genişliği aynı Set12 örneklerinden seçildiği için bant durduran sonuçları yeni görüntülerde daha düşük
  olabilir.

## Kaynaklar
- Gonzalez, R. C., Woods, R. E. (2008). *Digital Image Processing*, 3. baskı. Pearson Prentice Hall.
- Çınaroğlu, İ. Sayısal Görüntü İşleme ders notları: Görüntü Onarma (Image Restoration). KMÜ, 2026-2027 Güz.
- Zhang, K., Zuo, W., Chen, Y., Meng, D., Zhang, L. (2017). Beyond a Gaussian denoiser. *IEEE TIP*, 26(7), 3142-3155. doi:10.1109/TIP.2017.2662206
- Martin, D., Fowlkes, C., Tal, D., Malik, J. (2001). A database of human segmented natural images. *ICCV*, 2, 416-423. doi:10.1109/ICCV.2001.937655
- Zhang, K., Zuo, W., Zhang, L. (2018). FFDNet. *IEEE TIP*, 27(9), 4608-4622. doi:10.1109/TIP.2018.2839891
- Kodak Lossless True Color Image Suite. https://r0k.us/graphics/kodak/
- Hwang, H., Haddad, R. A. (1995). Adaptive median filters: New algorithms and results. *IEEE TIP*, 4(4), 499-502. doi:10.1109/83.370679
- Immerkær, J. (1996). Fast noise variance estimation. *Computer Vision and Image Understanding*, 64(2), 300-302. doi:10.1006/cviu.1996.0060
- Breiman, L., Friedman, J. H., Olshen, R. A., Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth.
- Wang, Z., Bovik, A. C., Sheikh, H. R., Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE TIP*, 13(4), 600-612. doi:10.1109/TIP.2003.819861
- van der Walt, S. vd. (2014). scikit-image: image processing in Python. *PeerJ*, 2, e453. doi:10.7717/peerj.453
- Pedregosa, F. vd. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825-2830.
