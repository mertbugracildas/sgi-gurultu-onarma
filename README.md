# Gürültü Türünü Tanıyan Uyarlanabilir Görüntü Onarma Sistemi

Sayısal Görüntü İşleme dersi dönem projesi (2026-2027 Güz).

Bir görüntüdeki gürültünün türü (Gauss, düzgün, tuz, biber, tuz-biber, periyodik, karma) otomatik
tanınır, o türe uygun onarma filtresi seçilip uygulanır. Sistem; her görüntüye aynı filtreyi uygulayan
"tek filtre" yaklaşımıyla, gürültü türünü önceden bilen "kâhin" ile ve her örnek için en iyi filtreyi
seçen "tavan" ile PSNR/SSIM üzerinden karşılaştırılır.

## Kurulum
```bash
pip install -r requirements.txt
bash veri_indir.sh          # data/Set12 (12), data/BSD68 (68), data/Kodak24 (24)
```
Beklenen: `Set12: 12 görüntü, BSD68: 68 görüntü`

## 1. Filtre testleri (önce bunu çalıştırın)
```bash
python -m testler.test_filtreler
```
Her filtre, slayttaki formülün piksel piksel döngüyle yazılmış sürümüyle karşılaştırılır
(slayttaki 7x7 örnek matris + rastgele görüntü). Son satır: `TÜM TESTLER GEÇTİ`

## 2. Doğrulama (filtre seçimi + tanıma ağacının eğitimi)
```bash
python -m src.deney dogrulama --veri data/Set12 --cikti sonuclar
```
- 12 görüntü × 7 gürültü × 3 şiddet × 2 tekrar = 504 bozuk görüntü, her birinde 24 filtre denenir.
- Çıktılar: `sonuclar/secim.json` (her gürültüye seçilen filtre), `tanima_agaci.joblib` / `.txt`,
  `dogrulama_psnr_tablosu.csv`, `dogrulama_karisiklik_oof.csv`.
- Ekranda: her gürültü türüne seçilen filtre ve tanıma başarısı (görüntü bazlı çapraz doğrulama, OOF).

## 3. Test (YALNIZCA BİR KEZ)
```bash
python -m src.deney test --veri data/BSD68 --cikti sonuclar
```
- Doğrulamadan bağımsız 68 görüntü, farklı rastgele tohum. 1.428 bozuk görüntü.
- `sonuclar/test.kilit` oluşur; ikinci kez çalıştırılırsa hata verir. Test sonucuna bakıp
  filtre/parametre değiştirmek yoktur.
- Çıktılar: `test_ozet.csv` (gürültü türüne göre PSNR/SSIM: gürültülü, tek filtre, adaptif, kâhin, tavan),
  `test_ozet_seviye.csv`, `test_karisiklik.csv`, `test_ornek_bazli.csv`.

## 3b. Hata analizi sonrası düzeltme ve bağımsız doğrulama (ön kayıt 2)
`on_kayit_v2.md`'ye bakın. Kodak24 yalnızca bir kez açılır (`sonuclar/bagimsiz.kilit`).
```bash
bash kodak_indir.sh                                   # data/Kodak24 (24 görüntü)
python -m src.deney duzeltme --cikti sonuclar         # v2 tanıyıcı, Set12'de v1 ile karşılaştırma
python -m src.deney bagimsiz --veri data/Kodak24 --cikti sonuclar
```

## 3c. Ek deneme: çentik ve bant durduran (yalnızca doğrulama, seçimi değiştirmez)
```bash
python -m src.bant_deneyi --veri data/Set12 --cikti sonuclar   # sonuclar/bant_deneyi_ozet.csv
```

## 4. Şekiller ve demo
```bash
python -m src.gorsel --veri data/Set12 --cikti sonuclar     # sonuclar/sekiller/*.png
python -m src.demo --goruntu data/Set12/05.png --gurultu tuz_biber --seviye 2
```

## Hızlı deneme (birkaç saniye; sonuçlar gerçek değil)
```bash
python -m src.deney dogrulama --veri data/Set12 --cikti /tmp/deneme --en_fazla 4 --kucult 2 --tekrar 1
```

## Dosyalar
| Dosya | Sorumlu | İşlev |
|---|---|---|
| `src/gurultu.py` | Tanıma | 7 gürültü modeli, 3 şiddet düzeyi |
| `src/tanima.py` | Tanıma | Öznitelikler (histogram, yalıtılmış uç pikseller, düz bölge basıklığı, std kestirimi, Fourier tepe skoru) + karar ağacı |
| `src/filtreler.py` | Onarma (Fourier kısmı: Tanıma) | Ortalama ve sıra istatistiği filtreleri, adaptif medyan, otomatik çentik filtresi, aday listesi |
| `testler/test_filtreler.py` | Onarma | Filtrelerin slayt formülleriyle eşdeğerlik testi |
| `src/deney.py` | Onarma | Doğrulama/test, seçim, ölçüm, tablolar |
| `src/gorsel.py` | Tanıma | Rapor şekilleri |
| `src/bant_deneyi.py` | Tanıma | Ek deneme: çentik ve bant durduran filtre karşılaştırması |
| `src/demo.py` | Onarma | Sunum demosu |

## Yöntem ilkeleri
- Görüntüler 8 bit gibi ele alınır: gürültü sonrası [0, 255] kırpma ve yuvarlama.
- Tüm seçimler (filtre, ağaç) yalnızca doğrulama kümesinde (Set12) yapılır; test (BSD68) bir kez açılır.
- Tanıma başarısı doğrulamada görüntü bazlı GroupKFold ile ölçülür (aynı görüntünün farklı gürültülü
  kopyaları hem eğitim hem doğrulama katında bulunmaz).
- Sabit tohumlar (doğrulama 42, test 2026): aynı komut aynı sonucu verir.

## Kaynaklar
- Gonzalez, R. C., Woods, R. E. (2008). *Digital Image Processing*, 3. baskı. Bölüm 3, 4, 5.
- Immerkær, J. (1996). Fast noise variance estimation. *Computer Vision and Image Understanding*, 64(2), 300-302.
- Wang, Z., Bovik, A. C., Sheikh, H. R., Simoncelli, E. P. (2004). Image quality assessment: from error visibility to structural similarity. *IEEE TIP*, 13(4), 600-612.
- Zhang, K. vd. (2017). Beyond a Gaussian denoiser (DnCNN). *IEEE TIP*, 26(7). (Set12 ve BSD68 test kümeleri bu çalışmanın deposundan alınmıştır.)
- Martin, D. vd. (2001). A database of human segmented natural images (BSD). *ICCV*.

## Açıklık notları
- Kod geliştirilirken programın çalışıp çalışmadığını denemek için BSD68'in ilk 3-4 görüntüsü yarı boyutta
  çalıştırıldı. Bu bir test değildi ve hiçbir filtre, eşik ya da öznitelik seçiminde kullanılmadı. Resmî test,
  kararlar dondurulduktan sonra kümenin tamamıyla bir kez yapıldı.
- Bant durduran filtre denemesinden (`src/bant_deneyi.py`) önce, farklı tohumla üretilmiş Set12 örneklerinde
  yalnız Butterworth bant durduranla geçici bir ön deneme yapıldı (çentik 30,93, en iyi bant 28,96 dB).
  Rapordaki bant durduran sayıları bu betikten alınır.
- Kodak24'teki tanıyıcı düzeltmesinin (v2) ölçütleri `on_kayit_v2.md` ile küme açılmadan önce kaydedildi.
