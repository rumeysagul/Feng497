# FENG497: çelik gerilmesi, kompozit ilk hasar, örgü kompozit yorulma ve crack propagation tahmini

Delikli bir çelik plakanın geometri ve yükleme parametrelerinden, plakanın
tamamındaki en yüksek von Mises gerilmesini MPa cinsinden tahmin eder.
Bu ilk aşama statik gerilme tahminidir. Çatlak boyutu veya ilerlemesini içermez.

Yeni kompozit aşaması, aynı geometride T300/5208 karbon/epoksi tek yönlü tek
tabakanın Tsai-Wu ilk hasar yükünü tahmin eder. Fiber açısı beşinci fiziksel
girdidir. Kompozit komutları, veri seti ve model dosyaları çelikten ayrıdır.

## LugCrackGrowth: pim yüklü kompozit lug (makro + meso)

`LugCrackGrowth_dataset`: T300/914 düz örgü (plain-weave) **300 lug tasarımı**
için makro statik lug FE analizi, ilk iplik çatlağı ve kritik noktadaki örgü
birim hücresinde yorulma çatlak ilerlemesi (R = 0.1, %2 iplik hacmine veya
10⁷ çevrime kadar). 240 eğitim / 60 ayrılmış test ayrımı `driver_static × n_plies`
üzerinde katmanlı ve sabit tohumlu (`42`) olarak `data/raw/lug_crack_growth_v1/split.csv`
içindedir. Büyük alan dosyaları (`fields/*.csv`, ~1 GB) ve `crack_growth.npz`
depoya eklenmez.

Veri setindeki iki fiziksel rejim `frac_45` ile birebir ayrılır:
- `frac_45 = 0` (tamamı 0°, 75 tasarım): ilk çatlak `shear`, %2 çatlakta ~%5.6 rijitlik kaybı (`E/E0` 0.9405–0.9470).
- `frac_45 > 0` (225 tasarım): ilk çatlak `transverse`, %2 çatlakta ~%0.3 rijitlik kaybı (`E/E0` 0.9957–0.9989).

6 tasarım (`transverse`, `growth_load_ratio` 0.6208–0.6286) %2'ye ulaşmadan 10⁷ çevrimde durmuştur (sağdan sansürlü).

```powershell
.\.venv\Scripts\python.exe -m feng497 inspect-lug
.\.venv\Scripts\python.exe -m feng497 train-lug
.\.venv\Scripts\python.exe -m feng497 train-lug-crack-map --data-dir <crack_growth.npz klasörü>
.\.venv\Scripts\python.exe -m feng497 predict-lug --D 10 --W-over-D 3.0 --e-over-D 2.5 `
    --n-plies 12 --frac-45 0.5 --F-max 2200 --load-ratio 0.78 --observed-size 0.5 --observed-logN 4.1
```

Model seçimi yalnızca 240 eğitim tasarımında 5 katlı katmanlı CV ile yapılır;
global GPR, rejim-ayrık GPR (`frac_45 = 0` / `> 0`) ve doğrusal regresyon
karşılaştırılır (`reports/lug_v1/cv_results.csv`).

### 60 ayrılmış test lug'unda sonuçlar

| Görev | Girdi seti | Hedef | Hata (tüm test) | `shear` (n=15) | `transverse` (n=45) |
|---|---|---|---:|---:|---:|
| İlk çatlak yükü | `design` (FE gerekmez) | `F_first_crack_N_static` | %2.01 MAPE | %1.10 | %2.32 |
| İlk çatlak yükü | `design` | `F_first_crack_N_1e3` | %2.01 MAPE | %1.11 | %2.32 |
| İlk çatlak yükü | `design` | `F_first_crack_N_1e6` | %2.14 MAPE | %1.12 | %2.48 |
| Büyüme eğrisi | `geometry_load` (FE gerekmez) | `growth_logN_1` / `growth_logN_2` | 0.233 / 0.237 log10 N | 0.091 / 0.096 | 0.281 / 0.287 |
| Büyüme eğrisi | `geometry_ratio` (statik FE oranı) | `growth_logN_1` / `growth_logN_2` | 0.014 / 0.029 log10 N | 0.022 / 0.029 | 0.011 / 0.029 |
| Rijitlik oranı | `geometry_ratio` | `growth_E_2` | 0.043 %puan | 0.091 %puan | 0.026 %puan |

**Forecast (%2 hedefi, n=57 sansürsüz test):** %0.25 gözlemde `0.029` (1.04×),
%0.50 gözlemde `0.025` (1.05×), %1.00 gözlemde `0.023` (1.03×) log10 N MAE
(gözlemsiz `geometry_load` eğrisi: `0.237`).

**3B çatlak haritası (%2 iplik hacmi, n=57 sansürsüz test):**

| Grup | ML IoU | Fizik baseline IoU | ML 1-eleman tol. IoU | Fizik tol. IoU |
|---|---:|---:|---:|---:|
| Tümü (57) | **0.802** | 0.310 | **0.991** | 0.899 |
| `transverse` (42) | **0.801** | 0.303 | **0.994** | 0.944 |
| `shear` (15) | **0.803** | 0.331 | **0.984** | 0.772 |

Hasarsız gerilmeden hesaplanan fizik kontrolü `growth_first_crack_logN` ile
ortalama `0.017` log10 N (S–N tablo adımı `0.01`) içinde uyuşur. Tüm koşular
aynı plain-weave birim hücresini paylaştığından yüksek IoU bu hücre geometrisi
içindir; farklı bir örgü geometrisinde genellenebilirlik ayrıca ölçülmelidir.

**Kapsam notu:** Bu paket makro (lug) ve meso (örgü birim hücre) ölçeklerini
birleştirir. Ayrı bir mikro ölçek (tek tek lif / lif–reçine arayüzü, Study A gibi)
simülasyonu içermez; iplik sabitleri `vf = 0.744` ile analitik olarak
homojenleştirilmiştir. Etiketler simülasyon çıktısıdır; deney doğrulaması yoktur.
Grafikler ve tablolar `reports/lug_v1/`, modeller `models/lug_v1/` altındadır.

## Study A: çekme altında lif–reçine ayrılması

Study A, 23 ayrı lif yerleşimi için ANSYS'ten alınan 910 kayıtlı çekme
adımını içerir. Model, başlangıç kusuru çevresindeki lif yerleşimi ve verilen
çekme geriniminden tam ayrılmış lif–reçine yüzeylerinin yüzdesini tahmin eder.
Yüzde, hasar indeksi en az 1 olan arayüz yüzeylerinin arayüzdeki toplam yüzey
sayısına oranıdır. Bu ölçü ağdaki yüzey sayısına dayanır.

Model her gerinim düzeyinde benzer eğitim yerleşimlerinin eğrilerine ağırlık
verir. 18 yerleşim eğitimde, 5 ayrı yerleşim testte kullanılır. Ayrım
simülasyon düzeyindedir. Bir simülasyon sonlandığı adımdan sonraki tahminlere
katkı vermez. Test hatası yalnızca kaydedilmiş adımlarda hesaplanır. Lif
yerleşimini kullanmayan ortalama eğri de aynı testte raporlanır.

PowerShell, proje kökünde:

```powershell
$studyA = 'C:/veri/StudyA_dataset.zip'
.\.venv\Scripts\python.exe -m feng497 train-studya --dataset $studyA
.\.venv\Scripts\python.exe -m feng497 predict-studya --dataset $studyA --seed 1 --strain-pct 0.90
.\.venv\Scripts\python.exe -m feng497 predict-studya --dataset $studyA --seed 1 --output ayrilma.csv
```

`0.90`, %0,90 gerinim anlamına gelir. Tahmin sırasında ZIP'ten yalnızca
geometri okunur. Aynı yapıda, ayrı bir geometri dosyası da `--geometry
<dosya.npz>` ile verilebilir. Model `models/studya_v1/` altında, test
sonuçları ve eğrileri `reports/studya_v1/` altında kaydedilir.
Kapsam Study A'daki enine çekme ve lif–reçine arayüzüdür.

## Örgü hücresinde fatigue crack propagation

`woven_crack_dataset_v1`: 190 progressive fatigue simülasyonu (ANSYS MAPDL). Her run bir
T300/BSL914C plain-weave hücresinin (4 × 4 mm, 12 × 48 × 48 eleman) x yönünde R = 0.1
cyclic yük altında, iplik hacminin %1'i çatlayana kadar her elementin hangi cycle'da
çatladığını verir. Hasar yalnızca weft ipliklerinde matrix crack olarak oluşur.
Train/test ayrımı sağlayıcıdan hazır gelir (150 / 40); model seçimi yalnızca train
run'larında 5 katlı CV ile yapılır.

Crack tek bir çatlak gibi ilerlemiyor: yeni çatlayan elementlerin ~%45'i mevcut
çatlağın yanında, kalanı başka yerde oluşuyor; %1'de hücrede ortalama ~79 ayrı küme var.
Bu yüzden "crack boyutu" = çatlamış iplik hacmi yüzdesi olarak tanımlandı.

```bash
python -m feng497 inspect-crack --data-dir <woven_crack_dataset.npz klasörü>   # growth_curves.csv
python -m feng497 train-crack
python -m feng497 train-crack-map --data-dir <woven_crack_dataset.npz klasörü>
python -m feng497 predict-crack --w-over-s 0.92 --T 0.24 --tm 0.014 --power 0.75 --smax 90 \
    --observed-size 0.5 --observed-logN 4.1
```

`.npz` dosyası (~120 MB) depoya konmaz; depoda `runs.csv`, sağlayıcının açıklamaları ve
ondan üretilen `growth_curves.csv` vardır. `train-crack` yalnızca bu tablolarla çalışır.

**Fizik kontrolü.** `crack.py`, sağlayıcının S–N tablosu, Hashin–Rotem kriteri ve 0.125 mm
ortalama kuralıyla hasarsız stress'ten her elementin crack initiation ömrünü hesaplar.
Bunun minimumu, dataset'teki ilk çatlak cycle'ını 190 run'ın hepsinde 0.02 log10 N içinde verir
(S–N tablosunun 0.01 adımı).
Aynı ömre göre sıralanan elementler ise gerçek %1 crack haritasıyla yalnızca ~%29 örtüşür
(IoU): crack büyürken stress yeniden dağılır, crack'in nereye ilerleyeceği hasarsız
stress'ten okunamaz. Redistribution hasarı yavaşlatır: %1'e ulaşma, hasarsız stress'le
hesaplanandan her run'da daha geç, ortalama 0.59 log10 N (~3.9 kat).

### 1. Crack growth curve

Geometri + Smax'ten ilk çatlak ve %0.1, %0.25, %0.5, %0.75, %1 crack boyutlarına ulaşılan
log10 N; her nokta için GPR, tahminler kümülatif maksimumla artan yapılır. 40 test run'ında
ortalama mutlak hata (log10 N) ve medyan faktör:

| Crack boyutu | Geometri + yük | + statik FE oranı (`ratio`) |
|---|---:|---:|
| İlk çatlak | 0.28 (1.68×) | 0.19 (1.34×) |
| %0.25 | 0.19 (1.42×) | 0.11 (1.14×) |
| %0.5 | 0.15 (1.35×) | 0.10 (1.20×) |
| %1 | 0.11 (1.23×) | 0.085 (1.18×) |

`ratio` = Smax / static_1pct_load bir statik FE çözümü gerektirir. Doğrusal regresyon
CV'de her noktada daha kötüdür (`reports/crack_v1/cv_results.csv`).

### 2. Forecast

Crack belli bir boyuta (%0.1, %0.25 veya %0.5) ulaştığında, daha büyük boyutlara ne zaman
ulaşılacağı. Girdi: geometri + Smax + gözlenen log10 N. %1 hedefi için test MAE:

| Gözlenen boyut | Sabit aralık baseline | Growth curve (gözlemsiz) | Forecast |
|---|---:|---:|---:|
| %0.1 | 0.395 | 0.112 | 0.110 |
| %0.25 | 0.231 | 0.112 | 0.106 |
| %0.5 | 0.132 | 0.112 | 0.073 |

Ne kadar çok hasar gözlenirse forecast o kadar iyileşir; erken gözlem geometri + yükün
söylediğinden fazlasını katmaz.

### 3. Crack map

Her iplik elementi için hasarsız stress'ten ve geometriden çıkarılan özelliklerle
(`crack.element_features`) histogram gradient boosting classifier, elementin %1'de çatlamış
olma olasılığını tahmin eder. Olasılığı en yüksek elementler iplik hacminin %1'ine kadar seçilir.

| 40 test run'ı | ML | Fizik baseline (redistribution yok) |
|---|---:|---:|
| IoU | 0.42 | 0.29 |
| 1 eleman toleranslı IoU | 0.95 | 0.87 |

`reports/crack_v1/test_crack_map.png` bir test run'ında üstten görünüşü karşılaştırır.
Stiffness kaybı %1 crack boyutunda en fazla %0.45 olduğu için ayrıca modellenmedi.

**Sınırlar:** Etiketler sağlayıcının progressive damage simülasyonundan gelir (Miner kuralı,
cycle jumping, 0.01 degradation); deney doğrulaması yoktur. Yalnızca x yönünde R = 0.1 sabit
genlikli yük ve %1 iplik hacmine kadar hasar kapsanır.

## Örgü (plain-weave) tek katman: rijitlik, gerilme alanı ve yorulma

`woven_dataset_v2` (Ege Mutlu, Aralık 2026): T300/BSL914C düz örgü karbon/epoksi
tek katmanının 1.000 birim hücresi. Bir katmanda hem 0° (çözgü, x boyunca) hem
90° (atkı, y boyunca) iplikleri vardır. TexGen + ANSYS çözümü veri sağlayıcısına
aittir; bu depoda yalnızca ML tahmini yapılır. Model girdileri dört geometri
parametresidir:

| Girdi | Anlamı | Aralık |
|---|---|---|
| `w_over_s` | iplik genişliği / iplik aralığı | 0.85–0.99 |
| `T_mm` | katman kalınlığı [mm] | 0.21–0.28 |
| `tm_mm` | her yüzeydeki reçine kalınlığı [mm] | 0.008–0.020 |
| `power` | iplik kesit şekli (1 = elips) | 0.4–1.0 |

Veri setinde hazır test grubu yoktur. `inspect-woven` sabit tohumla (42)
800 eğitim / 200 test ayrımı oluşturup `data/raw/woven_dataset_v2/split.csv`
dosyasına yazar. Model seçimi yalnızca eğitim hücrelerinde 5 katlı CV ile yapılır;
200 test hücresi en sonda bir kez kullanılır.

Dengeli örgüde y yükü x yükü ile aynı sonucu verir (sağlayıcı README 4d); y için
ayrı model yoktur. Tüm hücrelerde ilk çatlak iplikte enine çekmedir (`matrix_tension`).

### 1. Skaler model: rijitlik, statik ilk çatlak ve yorulma

```bash
python -m feng497 inspect-woven
python -m feng497 train-woven
python -m feng497 predict-woven --w-over-s 0.92 --T 0.24 --tm 0.014 --power 0.75
```

Her hedef için ayrı log hedefli GPR (Matérn 5/2, ARD) eğitilir: `Ex`, `nuxy`, `Gxy`
ve üç yükleme yolu (x, iki eksenli, kayma) × üç çatlak tanımı (en kötü eleman,
iplik hacminin %0.1'i, %1'i) × üç seviye (statik, 10³, 10⁶ çevrim).

Yorulma için iki yöntem eğitim içi CV ile karşılaştırıldı: "statik GPR × sabit oran"
ve "doğrudan GPR". x ve iki eksenli yollarda yorulma yükü statik yükün neredeyse
sabit bir katıdır (10⁶ çevrimde 0.6335 ± 0.0001), iki yöntem aynı sonucu verir.
Kaymada oran hücreden hücreye değiştiği için (0.539 ± 0.003) doğrudan GPR daha iyidir.
Seçimler `reports/woven_v1/fatigue_method_comparison.csv` içindedir.

200 test hücresinde ortalama yüzde hata (ana tanım: iplik hacminin %1'i):

| Hedef | Statik | 10³ çevrim | 10⁶ çevrim |
|---|---:|---:|---:|
| x (veya y) çekme | %0.68 | %0.74 | %0.68 |
| İki eksenli çekme | %0.74 | %0.74 | %0.75 |
| Düzlem içi kayma | %0.46 | %0.47 | %0.44 |

Rijitlik: `Ex` %0.03, `nuxy` %0.10, `Gxy` %0.11. Doğrusal regresyon referansı
CV'de 2–10 kat daha kötüdür. "En kötü tek eleman" tanımı mesh'e duyarlı olduğundan
hatası daha yüksektir (%1.6–2.3). Bütün tablolar `reports/woven_v1/` altındadır.

### 2. Gerilme alanı modeli: 65 536 elemanın gerilmesi

Her hücre 16 × 64 × 64 elemandır. Alan dosyaları (`data/case_XXXX.npz`, ~2 GB)
depoya konmaz; eğitim için paketin indirildiği klasör gösterilir. Model dosyası
(~150 MB) da Git'e eklenmez, aynı komutla yerelde üretilir (~10 dakika, ~5 GB RAM).

```bash
python -m feng497 train-woven-field --data-dir ~/Downloads/woven_dataset_v2
python -m feng497 predict-woven-field --w-over-s 0.92 --T 0.24 --tm 0.014 --power 0.75 \
    --sigma-x 100 --output alan.npz --png alan.png
```

Yöntem, delik kenarı modelindekiyle aynı fikirdir: her alan bloğu PCA ile 40
bileşene sıkıştırılır, bileşenler GPR ile dört girdiden tahmin edilir.

- **Simetri:** eyy yükü exx yükünün 90° döndürülmüş halidir; model yalnızca exx ve
  gxy yüklerini öğrenir. Gerçek ANSYS alanlarında yorulma yüklerini %0.12 içinde verir.
- **İki eksen:** Gerilme hem küresel eksende (alanı görmek, rijitlik) hem her elemanda
  ipliğin kendi ekseninde (1 = fiber; yorulma) öğrenilir. İlk denemede yorulma küresel
  alandan hesaplandı; çözgü/atkı sınırındaki birkaç hatalı eleman "en kötü eleman"
  sonucunu %78 bozdu. İplik ekseninde sınırdaki sıçramalar küçük olduğundan hata
  büyük ölçüde düştü.
- **Geometri:** İplik haritası, fiber eğimi ve eleman hacmi de aynı yöntemle tahmin
  edilir; rijitlik tahmin edilen alanın hacim ortalamasından hesaplanır.
- **Yorulma:** Sağlayıcının yöntemi (Shokrieh–Lessard S–N + Hashin–Rotem, R = 0.1)
  `woven_field.py` içinde yeniden yazıldı; gerçek alanlara uygulandığında
  `results.csv` değerlerini %0.05 içinde üretir.

200 test hücresinde alan hatası (ortalama bağıl L2, küresel eksen):

| Bileşen | x çekme (exx) | y çekme (eyy) | kayma (gxy) |
|---|---:|---:|---:|
| sx | %6.5 | %4.8 | %19.2 |
| sy | %4.7 | %6.5 | %19.2 |
| sxy | %34.2 | %34.3 | %5.4 |

Her yükte baskın bileşen %5–6.5 hatayla tahmin edilir; küçük bileşenlerin bağıl hatası
yüksektir çünkü değerleri sıfıra yakındır (`reports/woven_field_v1/test_field_errors.csv`).
İplik haritası elemanların %99.75'inde doğrudur; alandan hesaplanan rijitlik hatası
C11 %0.11, C66 %0.31'dir.

Tahmin edilen alandan hesaplanan ilk çatlak yükleri (ortalama yüzde hata):

| Yol | İplik hacminin %1'i, alandan | Aynı hedef, skaler GPR | En kötü eleman, alandan |
|---|---:|---:|---:|
| x çekme | %0.93 | %0.67 | %4.3 |
| İki eksenli | %1.04 | %0.74 | %3.2 |
| Kayma | %0.95 | %0.46 | %5.6 |

`reports/woven_field_v1/test_field_slice.png` bir test hücresinin orta kalınlık
kesitinde ANSYS alanını, ML alanını ve farkı gösterir.

Çatlak yükü sorusu için skaler model daha doğru ve hızlıdır. Alan modelinin amacı
gerilmenin hücre içinde nerede yoğunlaştığını göstermek ve rastgele düzlem içi
yükler için eleman gerilmesi vermektir.

### Kapsam ve sınırlar

Tahminler sağlayıcının FE + yorulma modelini yeniden üretir; fiziksel deney
doğrulaması değildir. Sağlayıcıya göre model ölçümlere göre biraz rijit (%4–17) ve
ilk çatlak ölçülen hasar başlangıcından 1.5–3 kat erkendir (muhafazakâr). Kapsam:
doğrusal elastik, yalnızca ilk çatlak (ilerleme yok), reçine cepleri yorulmada
kontrol edilmez, düzlem içi sabit genlikli yükleme, R = 0.1.

## Kompozit verisiyle eğitim ve tahmin

Veri sağlayıcısının `UD_composite_dataset_v1` paketinden `cases.csv`, açıklama
ve küçük doğrulama tabloları `data/raw/UD_composite_dataset_v1/` içine alınmıştır.
808 senaryonun 648'i eğitim, 100'ü `test_interp`, 60'ı `test_0_90` grubundadır.
Son grupta fiber açısı tam 0° olan 30 ve tam 90° olan 30 senaryo vardır.

Windows PowerShell, proje kökünde:

```powershell
.\.venv\Scripts\python.exe -m feng497 inspect-composite
.\.venv\Scripts\python.exe -m feng497 train-composite
.\.venv\Scripts\python.exe -m feng497 predict-composite --cap 30 --ex 0 --ey 0 --lam 0 --fib 0
.\.venv\Scripts\python.exe -m feng497 predict-composite --cap 30 --ex 0 --ey 0 --lam 0 --fib 90
```

`--fib` +x ekseninden ölçülen fiber açısıdır; `--fiber-angle` da kullanılabilir.
`lam=0` için yatay çekme altında `fib=0` fiberlere paralel, `fib=90` fiberlere
dik yüklemeyi temsil eder. `lam` sıfırdan farklıysa ek dikey gerilme de vardır.

**Hedef `100 * tw_R_global` [MPa]**: sabit yük oranıyla tüm yükler birlikte
ölçeklenirken plakanın herhangi bir yerinde ilk hasarı başlatan nominal
`sigma_x`. `sigma_y = lam * sigma_x`. Veri paketindeki `fail_load_tw_mpa`
yalnızca delik kenarını kapsar; 14 senaryoda ilk hasar başka yerde başladığından
global hedef farklıdır. Sağlayıcının delik kenarı için verdiği referans hata
oranları bu yeni global hedefin sonuçlarıyla doğrudan karşılaştırılamaz.

Model yalnızca `D, ex, ey, lam, fib` girdilerinden 11 özellik hesaplar: normalize
geometri, `cos(2*fib)`, `sin(2*fib)` ve kenar mesafeleri. Gerilme, hasar sonucu,
mesh bilgisi veya test etiketleri girdi olarak kullanılmaz. Sabit log hedefli
GPR ve doğrusal regresyon referansı, yalnızca 648 eğitim örneğinde aynı beş CV
bölmesiyle incelenir. Son GPR tüm eğitim grubuyla öğrenir. İki ayrılmış test
grubu final değerlendirmede kullanılır; 0° ve 90° sonuçları ayrıca raporlanır.
Test sonuçlarına göre hiperparametre değiştirilmez.

- Model: `models/composite_v1/kompozit_ilk_hasar_gpr.joblib`
- Kapsam, kaynak/model hash'leri ve eğitim kimlikleri: `models/composite_v1/model_bilgileri.json`
- Eğitim içi CV: `reports/composite_v1/cv_results.csv`
- Ayrılmış testler: `reports/composite_v1/test_results.csv`
- Fiber yönleri ayrı: `reports/composite_v1/test_0_90_sonuclari.csv`
- Senaryo tahminleri: `reports/composite_v1/test_predictions.csv`

Kaydedilmiş kompozit modelin test sonuçları:

| Grup | Senaryo | Ortalama mutlak hata (MPa) | Ortalama mutlak yüzde hata | En yüksek yüzde hata |
|---|---:|---:|---:|---:|
| Ara açılar | 100 | 0.195 | %0.73 | %5.79 |
| 0° ve 90° birlikte | 60 | 0.600 | %1.72 | %9.63 |
| 0° | 30 | 1.062 | %2.14 | %9.63 |
| 90° | 30 | 0.137 | %1.30 | %9.15 |

Beş katlı eğitim içi doğrulamada GPR'nin ortalama mutlak yüzde hatası %1.03,
doğrusal regresyon referansının %29.04'tür. Son GPR'nin kaydı yeniden
yüklenerek 160 test tahmininin aynı kaldığı kontrol edildi. GPR'nin bazı
çekirdek parametreleri optimizasyon sınırlarına yaklaştı; uyarılar
`reports/composite_v1/training_warnings.txt` içinde saklanır.

Merkezde 30 mm delik ve yalnızca yatay çekme (`lam=0`) için örnek ML tahmini,
fiber açısı 0°'de **82.36 MPa**, 90°'de **14.17 MPa**. Bu iki örnek tahmin
ayrı ANSYS çözümü veya test hatası olarak sunulmaz.

`train-composite` bu kompozit çıktılarını yeniden yazar. Eski çelik model ve
raporları korunur. Tam alan Parquet ve delik profil dosyaları, bu tek değer
modeli için gerekmediğinden depoya kopyalanmamıştır; eğitim `cases.csv` ile
çalışır. Tahmin komutu sağlayıcının geometri, minimum 10 mm kenar mesafesi,
yük oranı ve 0–90° açı kapsamının dışındaki girdileri reddeder.

Bu model sağlayıcının sabit malzeme dayanımları ve Tsai-Wu etkileşim katsayısı
varsayımına bağlıdır. Doğrusal elastik FE sonucundan ilk tabaka hasarı tahmin
eder; nihai taşıma kapasitesi, fiziksel deney doğrulaması, çatlak boyutu,
ilerlemesi veya hasar konumu modeli değildir. Çelik verileri bu eğitime katılmaz.
Von Mises, kompozit hasar hedefi olarak kullanılmaz.

## Delik kenarı gerilme dağılımı ve yorulma ömrü

`train-hole-stress`, yatay ve dikey birim yük için 360 açıda teğet gerilme
dağılımını 648 ANSYS plakasından öğrenir. Girdiler delik çapı, konumu ve
fiber açısıdır. Delik serbest kenar olduğundan tahmin edilen teğet gerilme
fiber boyunca, fibere dik ve kayma gerilmesine dönüştürülür. Yatay ve
dikey profiller, verilen nominal yüklerle ölçeklenip birleştirilir.

`predict-fatigue` varsayılan olarak bu gerilme tahminini S–N hesabına
verir. Hashin–Rotem ölçütü delik kenarındaki 360 noktada değerlendirilir;
çıktı en erken ilk çatlağa karşılık gelen çevrim sayısıdır. Kapsam sabit
genlikli, orantılı yükleme ve `R=0.1` ile 1–10⁹ çevrimdir. Dört yükleme
seçeneği aşağıda açıklanır.

```powershell
$unitLoads = 'C:/veri/UD_composite_unitloads_v1'  # data/ ve fatigue/ bulunan dizin
.\.venv\Scripts\python.exe -m feng497 train-hole-stress --data-dir $unitLoads
.\.venv\Scripts\python.exe -m feng497 predict-hole-stress --cap 30 --ex 0 --ey 0 --fib 90 --sigma-x 8 --sigma-y 0 --output gerilme.csv
.\.venv\Scripts\python.exe -m feng497 predict-fatigue --cap 30 --ex 0 --ey 0 --fib 90 --load-path x --peak-mpa 8
```

İki tahmin komutu kaydedilmiş model ve S–N dayanımlarıyla çalışır.
`reports/hole_stress_v1/` altında aynı 160 ayrılmış plakada hem doğrudan
ANSYS profillerine göre gerilme hatası hem de ANSYS + S–N referansına
göre çevrim hatası bulunur. Referans ömürler uyarlanmış S–N modeline
dayanır; fiziksel deneylerle doğrulanmaları gerekir.

## İlk yorulma çatlağı için doğrudan GPR

`UD_composite_unitloads_v1` paketindeki yatay ve dikey ANSYS birim yüklerinden
delik kenarındaki fiber ekseni gerilmeleri birleştirilir. Kod, sağlanan S–N
eğrileriyle Hashin–Rotem ilk hasar ölçütünü uygular ve 1–10⁹ çevrim arasında
37 tepe gerilmesi eşiği üretir. 1.000 ve 1.000.000 çevrim sonuçları paket
tablosuyla yuvarlama hassasiyetinde doğrulanır. Her yükleme biçimi için
648 plakanın eğrileriyle bir GPR eğitilir. Tahminde öğrenilen eğri tersine
çevrilerek verilen tepe gerilmesine karşılık gelen çevrim sayısı bulunur.

PowerShell, proje kökünde:

```powershell
$unitLoads = 'C:/veri/UD_composite_unitloads_v1'  # data/ ve fatigue/ bulunan dizin
.\.venv\Scripts\python.exe -m feng497 train-fatigue --data-dir $unitLoads
.\.venv\Scripts\python.exe -m feng497 predict-fatigue --method direct --cap 30 --ex 0 --ey 0 --fib 90 --load-path x --peak-mpa 8
```

Sabit genlikli ve orantılı yüklemede `R=0.1` kullanılır. `x` yalnız yatay, `y`
yalnız dikey, `biaxial` iki eksende eşit, `shear` iki eksende eşit büyüklükte
zıt işaretli gerilme uygular. Tepe gerilmesi MPa cinsinden pozitif nominal
büyüklüktür; `y` seçeneğinde dikey bileşene, diğerlerinde yatay bileşene aittir.
Eğrinin sınırlarını aşan yüklerde çıktı ilk çevrim içinde veya 10⁹ çevrimin
üzerinde olarak gösterilir.

- `models/fatigue_v1/` model ve veri hash'leriyle eğitim kapsamını içerir.
- `reports/fatigue_v1/test_cevrim_sonuclari.csv` ayrılmış 160 plakadaki sonuçları
  yükleme ve açı gruplarıyla verir. Hata, 1–100 MPa arasındaki ortak test
  yüklerinde referansın 1–10⁹ çevrim aralığına düştüğü durumlarda hesaplanır.
- `reports/fatigue_v1/test_cevrim_tahminleri.csv` her test yükünün
  tahminini ve aralık durumunu gösterir. Aralık dışı sonuçların log
  değerleri hesaplama amacıyla sınıra kırpılmıştır.

Ölçülen başarı, T300/5208'e ölçeklenen AS4/3501-6 S–N eğrileriyle elde edilen
referansların yeniden üretimini gösterir. Kapsam delik kenarında ilk
yorulma çatlağıdır. Fiziksel doğrulama için T300/5208 yorulma deneyleri, çatlak
büyümesi için çevrime bağlı çatlak boyutu verisi gerekir.

Aşağıdaki mevcut ders komutları ve çelik sonuçları önceki aşamaya aittir.

## Proje yapısı

```text
Feng497/
├── src/feng497/          # Python paketi ve terminal komutları
│   ├── __main__.py      # Komut seçimi
│   ├── paths.py         # Ortak dosya yolları ve girdi sütunları
│   ├── dataset.py       # Veri ve test grubu doğrulamaları
│   ├── modeling.py      # Ortak GPR oluşturma fonksiyonu
│   ├── inspect_data.py  # Veri inceleme
│   ├── plot_data.py     # Eğitim verisinin grafikleri
│   ├── baseline.py      # Ortalama ve doğrusal regresyon
│   ├── random_forest.py # Random Forest karşılaştırması
│   ├── gpr.py           # GPR karşılaştırması
│   ├── train.py         # Son eğitim, test ve model kaydı
│   ├── predict.py       # Kaydedilmiş modelle tahmin
│   ├── woven.py, train_woven.py, predict_woven.py   # Örgü: rijitlik, çatlak, yorulma
│   ├── woven_field.py, train_woven_field.py, predict_woven_field.py  # Örgü gerilme alanı
│   └── crack.py, train_crack.py, train_crack_map.py, predict_crack.py  # Crack propagation
├── data/raw/plate_hole_dataset_v2/
│   ├── README.txt       # Veri sağlayıcısının orijinal açıklaması
│   ├── data/cases.csv   # 535 simülasyonun sayısal özeti
│   └── validation/     # Sağlayıcının ANSYS doğrulama tabloları
├── data/raw/plate_hole_dataset_v1/ # Önceki veri sürümü
├── data/raw/woven_dataset_v2/  # Örgü özet tabloları, split.csv, sağlayıcı kodları (alanlar hariç)
├── data/raw/woven_crack_dataset_v1/  # Crack runs.csv, growth_curves.csv, açıklamalar (.npz hariç)
├── models/              # Eğitilmiş model ve kapsam/sürüm bilgileri
├── reports/             # Grafikler, metrikler ve tahmin tabloları
├── docs/                # Adım adım kullanım rehberi
├── tests/               # Paket, dosya yolları ve tahmin regresyon kontrolleri
├── pyproject.toml       # Paket kurulumu ve terminal giriş noktası
└── requirements.txt     # Sabitlenmiş bağımlılık sürümleri
```

## Kurulum

Python 3.9–3.12 gerekir. Windows örnekleri Python 3.11 kullanır.
Komutları deponun kök dizininde çalıştırın.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m feng497 --help
.\.venv\Scripts\python.exe -m feng497 predict --cap 30 --ex 0 --ey 0 --lam 0
```

### macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m feng497 --help
.venv/bin/python -m feng497 predict --cap 30 --ex 0 --ey 0 --lam 0
```

`pip install -e .`, `src/` altındaki paketi geliştirme modunda kurar ve
`requirements.txt` bağımlılıklarını da yükler. Kaynak kodundaki değişiklikler
yeniden kurulum gerektirmeden kullanılır. Ortam etkinleştirilmişse aşağıdaki
komutlarda doğrudan `python` veya `feng497` kullanılabilir.

VS Code'da **Python: Select Interpreter** komutuyla bu deponun `.venv`
ortamını seçin. Ortam dosyaları Git'e eklenmez.

## Komutlar

| Komut | İşlev | Çıktı konumu |
|---|---|---|
| `python -m feng497 inspect` | Eğitim verisini ve eksik değerleri inceleme | Terminal |
| `python -m feng497 plot` | Eğitim verisinin dağılım grafikleri | `reports/02_grafikler/` |
| `python -m feng497 baseline` | Ortalama ve doğrusal regresyon karşılaştırması | `reports/03_ilk_model/` |
| `python -m feng497 random-forest` | Random Forest karşılaştırması | `reports/04_random_forest/` |
| `python -m feng497 gpr` | Doğrudan ve log hedefli GPR karşılaştırması | `reports/05_gpr/` |
| `python -m feng497 train` | Sabit modelle son eğitim ve ayrılmış testler | `models/`, `reports/06_son_test/` |
| `python -m feng497 predict --cap 30 --ex 0 --ey 0 --lam 0` | Hazır modelle tahmin | Terminal |
| `python -m feng497 inspect-woven` | Örgü verisini incele, eğitim/test ayrımını oluştur | `data/raw/woven_dataset_v2/split.csv` |
| `python -m feng497 train-woven` | Örgü rijitlik, çatlak ve yorulma modelleri | `models/woven_v1/`, `reports/woven_v1/` |
| `python -m feng497 predict-woven --w-over-s 0.92 --T 0.24 --tm 0.014 --power 0.75` | Örgü tahmini | Terminal |
| `python -m feng497 train-woven-field --data-dir <paket>` | Örgü gerilme alanı modeli | `models/woven_field_v1/`, `reports/woven_field_v1/` |
| `python -m feng497 predict-woven-field ... --sigma-x 100 --png alan.png` | Hücre gerilme alanı | Terminal, `.npz`, `.png` |
| `python -m feng497 inspect-crack --data-dir <klasör>` | Crack dataset'inden growth curve tablosu | `data/raw/woven_crack_dataset_v1/growth_curves.csv` |
| `python -m feng497 train-crack` | Crack growth curve ve forecast modelleri | `models/crack_v1/`, `reports/crack_v1/` |
| `python -m feng497 train-crack-map --data-dir <klasör>` | Crack map modeli | `models/crack_v1/`, `reports/crack_v1/` |
| `python -m feng497 predict-crack --w-over-s 0.92 --T 0.24 --tm 0.014 --power 0.75 --smax 90` | Crack growth curve / forecast tahmini | Terminal |

`train` komutu mevcut modeli ve son test raporlarını yeniden yazar.
Yalnızca tahmin almak için yeniden eğitim gerekmez.
Python dosyalarını doğrudan çalıştırmak yerine `python -m feng497 ...`
komutlarını kullanın. Modül import etmek eğitim başlatmaz.

## Girdiler ve fiziksel kapsam

- `--cap`: delik çapı, mm. Yarıçap değildir.
- `--ex`, `--ey`: plaka merkezinden kaymalar, mm. Sağ ve yukarı yön pozitiftir.
- `--lam`: dikey/yatay nominal gerilme oranı.

Plaka 300 × 100 × 2 mm, malzeme izotropik doğrusal elastik çeliktir.
Yatay nominal gerilme 100 MPa, dikey nominal gerilme `lam * 100 MPa` olarak
tanımlıdır. Komut bu kapsam dışındaki malzeme veya plaka boyutlarını değiştirmez.

Model girdileri `dw, exw, eyw, lam`, hedefi `100 * kt_global` [MPa] değeridir.
`kt_global` bütün plakanın maksimumunu, `kt` yalnızca delik kenarının
maksimumunu ifade eder. Aynı hedefler değildir.

Model ölçekleme ve log/exp dönüşümünü içerir. `predict` çıktısı MPa'dır,
sonuca tekrar `exp` uygulanmaz veya 100 ile çarpılmaz.
Örnek merkezî 30 mm delik için v2 modelinin sonucu yaklaşık **337.76 MPa**'dır.

## Veri ve model dosyaları

Veri yolu `data/raw/plate_hole_dataset_v2/data/cases.csv` olarak tanımlıdır.
V2, önceki 380 senaryoyu ve 155 yeni büyük delik senaryosunu birlikte içerir;
v1 ve v2 dosyaları üst üste eklenmez. Eğitimde 425, testlerde 110 senaryo vardır.
Eğitimde delik çapı 10.11–80 mm aralığındadır. Sağlayıcının README'si tam veri
paketini anlatır. Büyük alan/mesh ve profil dosyaları bu küçük depoya dahil değildir;
maksimum gerilme modeli yalnızca `cases.csv` kullanır.

- `models/maksimum_von_mises_gpr.joblib`: kaydedilmiş log hedefli GPR.
- `models/model_bilgileri.json`: girdi sırası, birimler, eğitim kapsamı ve sürümler.
- `reports/06_son_test/test_results.csv`: son test metrikleri.
- `reports/06_son_test/test_predictions.csv`: her test örneğinin sonucu ve hatası.
- `models/archive/v1/`: önceki 300 senaryoyla eğitilmiş model ve metadata.
- `reports/archive/v1/`: v1 grafiklerinin, CV ve test sonuçlarının değişmeden kopyası.
- `reports/06_son_test/v1_v2_karsilastirma.csv`: aynı 110 test senaryosunda iki modelin karşılaştırması.

Dosya yolları `src/feng497/paths.py` içinde tanımlıdır. Geliştirme kurulumu,
komutu hangi klasörden çalıştırdığınıza bağlı olmadan bu depoyu bulur.
Başka bir veri/model deposunu kullanmak için `FENG497_ROOT` ortam değişkenini,
aynı `data/`, `models/`, `reports/` düzenini içeren kök klasöre ayarlayabilirsiniz.
Normal paket kurulumu kullanırsanız bu değişkeni veri deposuna yönlendirin.

## Değerlendirme

425 eğitim örneği içinde beş katlı çapraz doğrulama ile model karşılaştırılır.
50 `test_interp`, 30 `test_mid` ve 30 `test_big` örneği ayrı ayrı değerlendirilir.
Eski `test_extrap` grubu v2'de `test_mid` adını almıştır. Çaplar artık eğitim
aralığında olduğundan bu grup ekstrapolasyon testi olarak adlandırılmaz.
GPR yapısı, dört girdi ve `100 * kt_global` hedefi önceki sürümle aynıdır.
Test sonuçlarına göre yeni ayarlar seçilirse yeni bağımsız test verisi gerekir.

Depodaki mevcut son test sonuçları:

| Grup | Ortalama mutlak yüzde hata | Maksimum mutlak yüzde hata |
|---|---:|---:|
| `test_interp` — 50 küçük delik | %0.64 | %3.76 |
| `test_mid` — 30 orta delik | %1.01 | %5.51 |
| `test_big` — 30 büyük delik | %1.49 | %7.50 |

Aynı test senaryolarında v1 modelinin ortalama yüzde hataları sırasıyla %0.45,
%1.98 ve %11.23'tür. V2, orta ve büyük deliklerde daha iyi sonuç verdi; küçük
deliklerde ortalama yüzde hata hafifçe yükseldi. Ek veri her grupta otomatik
iyileşme sağlamaz. Karşılaştırma sonrası testlere göre ayar değiştirilmedi.

V2 geçişinin kapsamı ve çalıştırılan adımlar [docs/V2_GECIS.md](docs/V2_GECIS.md)
içinde kayıtlıdır.

Bu değerler yeni tasarımlar için hata garantisi değildir. Veri sağlayıcısının
README'sindeki delik kenarı `Kt` başarıları bu global hedefle karıştırılmamalıdır.
Veri sağlayıcısı kamuya açık yayın öncesinde izin istemektedir.

## Kontroller ve rehber

### GitHub Actions

[CI workflow](.github/workflows/ci.yml), `main` ve `project-structure` branch'lerine
push yapıldığında ve `main` hedefli PR açıldığında veya güncellendiğinde çalışır.
Python 3.11 ile Ubuntu ve Windows üzerinde projeyi kurar, bağımlılık uyumunu,
terminal giriş noktasını ve aşağıdaki entegrasyon testlerini kontrol eder.

Model yeniden eğitilmez; kayıtlı modelin mevcut tahminleri koruyup korumadığı
denetlenir. Bu kontrol yazılımın çalışmasını denetler; yeni senaryolardaki fiziksel
doğruluğun veya ANSYS doğrulamasının yerine geçmez.

Sonuçlar GitHub'ın **Actions** sekmesinde ve PR'ın **Checks** bölümünde görünür.
CI başarısız olduğunda birleştirmenin engellenmesi için ayrıca repo yöneticisinin
bu kontrolleri `main` koruma kuralında zorunlu yapması gerekir.

### Yerel kontroller

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Kontroller, çelik modelinin 110 ve kompozit modelinin 160 kayıtlı test
tahminini, veri/model hash'lerini, eski çelik senaryolarının korunduğunu ve
her iki modelin yalnızca eğitim satırlarıyla öğrendiğini doğrular. Farklı
çalışma dizininden tahmin, kompozit açı ve geometri kontrolleri ve import
sırasında eğitim başlamaması da denetlenir. Bu kontroller model seçimi veya
yeniden eğitim yapmaz.

Adım adım açıklamalar [docs/BASLANGIC.md](docs/BASLANGIC.md) içindedir.
Eski paylaşım paketinin hash listesi, geçmiş kaydı olarak
`docs/original-package-checksums.json` altında saklanır. Oradaki eski yollar
ve kaynak kodu hash'leri bu yeni klasör düzeni için bir doğrulama listesi değildir.
