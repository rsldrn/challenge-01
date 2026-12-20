# Neural FDIR: IMU için uçta arıza tespiti, izolasyonu ve sanal jiroskop

T3 Gemstone O1 kartındaki 9 eksenli IMU'nun (ivmeölçer, jiroskop, manyetometre) hangi sensör grubunun bozulduğunu kart üzerinde, C7x hızlandırıcısında çalışan küçük bir evrişimli ağla gerçek zamanlı bulan ve bozuk grubu yönelim hesabından çıkaran bir arıza tespit, izolasyon ve kurtarma (FDIR) sistemi.

## Problem ve kullanım senaryosu

Dron, robot ve el cihazlarının yönelim hesabı IMU'ya dayanır. Sensörlerden biri donduğunda, sıfır okuduğunda, gürültülendiğinde ya da yanına bir mıknatıs geldiğinde yönelim filtresi bozuk veriyi körü körüne kullanır ve açı hatası birkaç saniyede büyür. Neural FDIR üç sensör grubunun aynı fiziksel hareketi farklı biçimde ölçmesinden yararlanır. Kart döndüğünde jiroskop açısal hızı doğrudan ölçer; ivmeölçerdeki yerçekimi vektörü ve manyetometredeki yer manyetik alanı da aynı dönüşle birlikte döner. Model bu bağı öğrenir, bozulan grubu bulur ve o grup yönelim filtresinden çıkarılır.

Çıkarımın kartta (uçta) yapılmasının gerekçeleri:

- **Gecikme:** Arıza kararının 100 Hz örnekleme döngüsünün içinde (10 ms) verilmesi gerekir. Buluta gidip gelen bir istek bu süreye sığmaz.
- **Bağlantısızlık:** IMU kullanan araçlar çoğu zaman ağ bağlantısı olmayan ya da bağlantısı kesilebilen ortamlarda çalışır. Arıza tam da bağlantının koptuğu anda gelebilir.
- **Güç ve maliyet:** Ham 9 eksen veriyi sürekli göndermek yerine kararı kartta vermek hem bant genişliğini hem gücü korur.

## Donanım düzeneği

Ek donanım yok; yalnızca T3 Gemstone O1 (TI AM67A) ve kart üstü 9 eksenli IMU kullanılır.

- **Sensör:** ICM-20948 (ivmeölçer + jiroskop) ve aynı çipin içindeki AK09916 manyetometre.
- **Bağlantı:** kart üstü, SPI (`/dev/spidev0.3`, 1 MHz). Manyetometre, çipin dahili I2C yöneticisi üzerinden okunur; ayrı bir hat gerekmez.
- **Örnekleme:** 100 Hz, ivme ±2 g, jiroskop ±250 °/s; birimler m/s², rad/s, µT. Çekirdekte IMU sürücüsü kullanılmaz; okuma kullanıcı alanından `spidev` ile yapılır (`src/spi_reader.py`). Kullanıcının `spi` grubunda olması yeterlidir.
- **Zamanlama:** 5 dakikalık kayıtta örnekler arası süre 10,000 ms, en büyük sapma 0,2 ms'nin altında, atlanan örnek yok.
- **Arızalar:** sensöre fiziksel müdahale edilmez. Arızalar okunan veriye yazılımla eklenir (`InjectedSource`) ve ekranda her zaman "YAZILIMSAL ENJEKSİYON" olarak gösterilir. Genlik aralıkları eğitimdekiyle aynı tanımdan gelir (`training/faults.py`).

![Düzenek](docs/duzenek.jpg)

Şemada C7x'te çalışan kısım yeşil çerçevededir: Model A her pencerede, Model B yalnızca sanal mod açıkken. Okuma, ön işleme, karar motoru, iki yönelim süzgeci ve konsol Arm çekirdeklerinde çalışır.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Model dosyaları ve C7x derlemeleri (`model/model_a/artifacts`, `model/model_b/artifacts`) repoda hazırdır; kartta derleme gerekmez. `onnxruntime` bilerek `requirements.txt`'ye yazılmadı: sistemdeki TI paketinin `TIDLExecutionProvider`'ı ezilmesin diye sanal ortam `--system-site-packages` ile açılır.

```bash
# Kurulum
# Edge AI paketi kurulu değilse: kurulumdan sonra yeniden başlatma gerekir,
# aksi hâlde C7x ile IPC kurulamaz ve TIDL oturumu açılmaz.
sudo apt update && sudo apt install -y t3-gem-o1-edgeai && sudo reboot

git clone https://github.com/rsldrn/challenge-01.git && cd challenge-01
python3 -m venv --system-site-packages ~/venv
~/venv/bin/pip install -r takimlar/ussal/requirements.txt

# Uygulamayı çalıştırma: canlı FDIR döngüsü (kart üstü IMU, C7x üzerinde çıkarım)
# TIDL kök yetkisi ister. Tuşlar: 1/2/3 sensör grubu, f z d n m arıza, x kapat, r kilidi sıfırla, q çık.
sudo bash -c "source /opt/t3-edgeai-env && cd takimlar/ussal && ~/venv/bin/python src/live_demo.py --kaynak icm --saglayici tidl"

# Demo videosundaki senaryo (tuşsuz, 60 s): jiroskop gürültüsü, ardından manyetik bozulma
sudo bash -c "source /opt/t3-edgeai-env && cd takimlar/ussal && ~/venv/bin/python src/live_demo.py \
  --kaynak icm --saglayici tidl --roll-ofset 180 --sure 60 --seed 1 \
  --senaryo '10:gyro:noise,20:kapat,22:sifirla,32:mag:magdist,44:kapat,46:sifirla'"

# Sensörsüz deneme: bir kaydı oynatır (aynı döngü, aynı model)
#   ... src/live_demo.py --kaynak csv --csv <kayit.csv> --saglayici tidl

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim ussal
```

İlk 2 saniye açılış kalibrasyonudur; kart bu sırada sabit durmalıdır. Tuşlar: `1 2 3` grup seçer (ivme, jiroskop, manyetometre), `f z d n` seçili gruba donma, sıfır, sapma ve gürültü ekler, `m` manyetik bozulma ekler, `x` enjeksiyonu kapatır, `r` arıza kilidini sıfırlar, `q` çıkar. `--senaryo` aynı işleri zamanla yapar (`saniye:grup:tür`, `kapat`, `sifirla`). `--roll-ofset 180` yalnızca ekrandaki roll açısına eklenir; kartta IMU'nun z ekseni aşağı baktığı için gösterimi düzeltir. `--saglayici cpu` aynı döngüyü hızlandırıcısız çalıştırır.

### Canlı döngü

`src/live_demo.py` her 10 ms'de bir örnek okur, FDIR motorunu çalıştırır (Model A her 16 örnekte bir pencere sınıflandırır; karar art arda 6 pencerede 0,7 güvenin üzerindeyse kilitlenir, bkz. [Karar kilidi](#karar-kilidi-ve-çalışma-modu)), korumalı ve korumasız iki Madgwick yönelim süzgecini günceller. Korumasız süzgeç dokuz eksenin tamamını, korumalı süzgeç yalnızca sağlıklı sensörleri kullanır; konsol ikisini yan yana gösterir. Konsol ayrı bir süreçte çizilir ve sensör döngüsüne gerçek zaman önceliği verilir; konsol aynı süreçteyken çizim örnek kaçırmaya yol açıyordu. Bitişte örnek başına işlem süresi, atlanan örnek sayısı ve olayların zaman çizelgesi yazılır.

## Model

- **Mimari:** İki küçük genişletilmiş (dilated) evrişimli artık ağ. Model A (arıza sınıflandırıcı) 32 kanal, yaklaşık 26 bin parametre; Model B (sanal jiroskop) 64 kanal, yaklaşık 102 bin parametre. Giriş 128 örneklik (1,28 sn) 10 kanallı pencere. Ayrıntı: [Algoritma](#algoritma).
- **Model biçimi:** ONNX (opset 11), C7x için TIDL INT8 derlemesi.
- **Model dosyaları:** `model/model_a/` ve `model/model_b/` altında `model.onnx` ve `artifacts/`.
- **Görev türü:** Zaman serisi sınıflandırma (4 sınıf: Normal, İvme arızası, Jiroskop arızası, Manyetometre arızası) ve zaman serisi regresyonu (sanal jiroskop).
- **Başarım metriği ve gerekçesi:** 4 sınıflı makro-F1. Gerekçe: [Metrik gerekçesi](#metrik-gerekçesi).
- **Eğitim verisi:** Herkese açık BROAD veri seti (CC BY 4.0) ve kart verisine benzetilmiş artırmalarla ince ayar. Ayrıntı: [Eğitim verisi](#eğitim-verisi).
- **Test verisi:** BROAD'ın eğitimde hiç kullanılmamış 8 oturumundan 400 pencere, ayrıca gerçek mıknatıslı ve gerçek kart alt kümeleri. Ayrıntı: [Test seti](#test-seti-test-seti) ve [`test-seti/README.md`](test-seti/README.md).
- **Eğitim süreci:** PyTorch, CPU'da çalışır. Betikler `training/` altında (`egit_hepsi.py`, `train_a.py`, `train_b.py`, `export.py`, `verify_onnx.py`). Ayrıntı: [Eğitim verisi](#eğitim-verisi).
- **Hızlandırıcıya derleme:** edgeai-tidl-tools 11_00_06_00 ile AM67A (C7x) hedefine INT8. Model A kalibrasyonu 120 pencere (80 BROAD + 40 gerçek kart penceresi), Model B kalibrasyonu 80 BROAD penceresi. INT16 denendi, sanal jiroskop R²'sinde kazanç olmadığı için (+0,003) INT8 seçildi.
- **Hızlandırıcıda / CPU'da çalışan kısım:** İki model de tek TIDL alt-grafı olarak derlenir ve tüm düğümleri C7x'te çalışır. Ön işleme (10 kanala çevirme, normalize etme), karar kilidi ve yönelim filtresi CPU'dadır.
- **Hazır model kullanıldıysa:** Kullanılmadı; iki model de sıfırdan eğitildi.

### Algoritma

#### Giriş: 10 kanallı pencere

Model tek bir örneğe değil 128 örneklik (100 Hz'te 1,28 sn) bir pencereye bakar. Açılışta kartın ilk 200 örneği (2 sn) durağan kabul edilir ve ortamın manyetik taban şiddeti ‖m₀‖ ölçülür. Pencere şu 10 kanala çevrilir:

| Kanal | İçerik | Birim |
|---|---|---|
| 0–2 | ax, ay, az | m/s² |
| 3–5 | gx, gy, gz | rad/s |
| 6–8 | m / ‖m₀‖ | boyutsuz |
| 9 | ‖m‖ / ‖m₀‖ − 1 (manyetik şiddet sapması) | boyutsuz |

Manyetometreyi taban şiddete göre ölçeklemek, modelin farklı bir ortamda (farklı masa, bina demiri, kablo) yeniden eğitim gerektirmeden çalışmasını sağlar. Şiddet sapması kanalı saf dönüşte sıfıra yakın kalır, kartın yanına mıknatıs yaklaştığında keskin biçimde değişir.

Açılış kalibrasyonunda okunamayan (NaN) manyetometre örnekleri ortalamaya katılmaz; pencereye giren NaN değerler modele verilmeden 0,0 yapılır. Modele giren tensör normalize birimdedir (ivme / 9,81, jiroskop / 2, şiddet sapması ×10). Böylece INT8 nicemlemede tek bir ölçek tüm kanalları kabaca aynı aralıkta görür ve küçük genlikli şiddet sapması kanalı silinmez.

#### Model A: arıza tespiti ve izolasyonu

- Giriş `(1, 10, 1, 128)`, çıkış `(1, 4)`: Normal, İvme arızası, Jiroskop arızası, Manyetometre arızası.
- Mimari: bir giriş katmanı ve 4 artık blok; tüm evrişimler `kernel=(1,3)`, `stride=(1,1)`, genişleme 1, 2, 4, 8. Ardından GlobalAveragePool ve 1×1 evrişim. Kanal genişliği 32, yaklaşık 26 bin parametre.
- Alıcı alan pencerenin tamamını kapsar; böylece model ani darbeyi, doğrusal ivmelenmeyi ve yavaş büyüyen sapmayı pencere bağlamından ayırabilir.

#### Model B: sanal jiroskop

- Giriş `(1, 13, 1, 128)`: 10 kanal ve 3 sağlık maskesi (ivme, jiroskop, manyetometre). Arızalı grubun kanalları ve maskesi sıfırlanır. Çıkış `(1, 9, 1, 128)`: 9 kanallı temiz IMU tahmini.
- Mimari Model A ile aynı omurga, kanal genişliği 64 (yaklaşık 102 bin parametre), sonda 1×1 evrişim.
- Sanal değer pencerenin son örneğinden değil 111. sütundan (sondan 16 örnek geri, yaklaşık 160 ms gecikme) okunur. BROAD testinde pencere sonunda R² 0,48 iken pencere ortasına yakın okumada 0,82'dir; 111. sütun doğruluk ile gecikme arasında bir dengedir.
- **Yalnızca sanal jiroskop kullanılır ve raporlanır.** Model B'nin ürettiği sanal manyetometre ve sanal ivme kanalları kullanılmaz (bkz. [Sınırlamalar](#sınırlamalar)).

#### Karar kilidi ve çalışma modu

Canlı sistemde (`src/fdir_engine.py`, `CanliFdir`) Model A her 16 örnekte bir (160 ms) son 128 örneklik pencereyi sınıflar. Bir grup, Model A aynı arıza sınıfını art arda en az 6 pencerede 0,7 güvenin üstünde verirse sağlıksız sayılır. Tek pencerelik yanlış alarmlar böylece yönelimi bozmaz. Karar **kilitlenir** ve yalnızca elle sıfırlanınca (`r` tuşu) kalkar. Sebep: sapma tepe değerde sabit kalınca birkaç saniye sonra pencereler modelin eğitimde görmediği bir duruma girer ve model "Normal" diyebilir; arıza ise sürmektedir. Kilitliyken başka bir gruptaki yeni arıza dikkate alınmaz (tek arıza varsayımı).

Varsayılan mod **sanalsızdır**: sistem arızayı tespit edip izole eder ve arızalı grubu yönelim filtresinden çıkarır, ancak yerine sanal sinyal koymaz.

Varsayılanın sanalsız olmasının üç nedeni var:

- **Sanal sinyal yalnızca jiroskop için anlamlı.** Sanal ivme ve sanal manyetometrenin R²'si sıfırın altında (−0,07 ve −0,09, bkz. [Sınırlamalar](#sınırlamalar)). Bu iki grup için tek güvenli seçenek sensörü süzgeçten çıkarmaktır.
- **Sanal jiroskop henüz hedefe ulaşmadı.** C7x'te R² 0,741 (hedef 0,75); değer yaklaşık 160 ms geriden geliyor ve neredeyse yalnızca öteleme olan hareketlerde doğruluğu düşüyor. Hatalı bir sanal açısal hız doğrudan süzgece karışır; jiroskobu çıkarmak ise yönelimi ölçüm düzeltmesine bırakır.
- **Süzgeç arızalı grup olmadan da sürer.** Korumalı Madgwick süzgeci sağlıksız grubun katkısını atlar. Manyetometre çıkarılınca 6 eksenli çalışır (yaw yalnızca jiroskopla ilerler). İvme çıkarılınca eğim düzeltmesi durur ve yalnızca jiroskop entegre edilir; manyetometre düzeltmesi ivmeye bağlı olduğu için onunla birlikte atlanır. Jiroskop çıkarılınca dönüş ilerletilmez, yönelim ivme ve manyetometre düzeltmesiyle izlenir; bu sırada süzgeç kazancı (β) 0,05'ten 0,3'e çıkarılır, böylece süzgeç ölçümlere daha hızlı yaklaşır.

Sanal mod bir kayıt üzerinde `src/fdir_engine.py --sanal` ile denenebilir; canlı döngüde (`live_demo.py`) bu seçenek yoktur. Aynı komutta `--kilitsiz` kilidi kapatır: grup, art arda 3 pencerede başka sonuç gelince yeniden sağlıklı sayılır (kayıttan deneme için). `--b-adim`, sanal mod açıkken Model B'nin kaç örnekte bir çalışacağını belirler (varsayılan 1).

`degerlendir.sh` ise kilit kullanmaz: `test-seti/` içindeki her pencereyi tek başına sınıflar (pencere bazında makro-F1).

#### Neden iki ayrı model?

- **Nicemleme:** Sınıflandırma (Model A) INT8'e dayanıklıdır; sürekli sinyal üretimi (Model B) genlik hassasiyeti ister. Ayrı modeller, her birini kendine uygun biçimde derlemeye ve ayrı kalibre etmeye izin verir.
- **Koşullu çalışma:** Normal çalışmada yalnızca Model A koşar. Model B yalnızca sanal mod açıkken ve jiroskop arızası kilitlendiğinde devreye girer.

#### Hızlandırıcıya uygun tasarım

Her iki model de yalnızca Conv2d, BatchNorm2d, ReLU, artık Add ve GlobalAveragePool içerir; LSTM/GRU, LayerNorm ve dinamik Reshape yoktur (Model A'nın sonunda yalnızca statik bir Flatten vardır). Tüm evrişimler simetrik `stride=(1,1)` kullanır ve genişleme yalnızca stride 1 ile birlikte kullanılır. ONNX opset 11'dir. Bu kurallarla iki model de C7x'te tek alt-graf olarak çalışır.

### Eğitim verisi

Modeller herkese açık **BROAD** veri setiyle eğitildi, ardından kart verisine dayanıklılık için ince ayar yapıldı.

| | |
|---|---|
| **Kaynak** | BROAD — A Benchmark for Robust Inertial Orientation Estimation (Laidig vd., 2021), CC BY 4.0 |
| **İçerik** | 39 kayıt; 9 eksenli IMU (ivme, jiroskop, manyetometre) ve optik hareket yakalama referansı. Yavaş/hızlı dönüş, öteleme, karma hareket, molalı hareket; ayrıca hafif darbe, titreşim ve gerçek mıknatısla bozulmuş kayıtlar. |
| **Ön işleme** | 285,7 Hz'ten 100 Hz'e yeniden örnekleme (`training/broad_to_csv.py`), takımın CSV biçimine (m/s², rad/s, µT) dönüştürme, 128 örneklik pencereler |
| **Bölme** | Oturum (kayıt dosyası) bazında: eğitim, doğrulama ve test. Aynı kaydın pencereleri asla iki kümeye birden düşmez. Test için ayrılan 8 oturum eğitimde hiç kullanılmadı. |
| **Etiketleme** | Elle etiket yok. Etiketler eğitim sırasında temiz pencerelere bindirilen sentetik arızalardan otomatik üretilir (bkz. [Arıza enjeksiyonu](#arıza-enjeksiyonu)). |
| **Kişisel veri** | Yok; yalnızca hareket sensörü verisi. |

**Kart verisine ince ayar (model_v3).** Yalnızca BROAD ile eğitilen modeller kartta durağan kayıtlarda bile yanlış alarm verdi (%28–46). Sebep, BROAD'ın tek bir yerde kaydedilmiş olması ve modelin ivme ile manyetometre arasındaki açıyı (manyetik eğim) ezberlemesiydi. Model_v3 aynı ağırlıklardan şu veri artırmalarıyla ince ayarlandı:

- Rastgele manyetik eğim açısı (−90° ile +90° arası): model ivme ile manyetometre arasındaki açıya bağımlı kalmaz.
- Gerçekçi manyetometre gürültüsü (eksen başına ‖m₀‖'ın 0,003–0,03 katı).
- Okuma hızı farkından doğan tekrar eden manyetometre örnekleri (%0–25).

Model_v3 kartta eksen hizalaması gerektirmeden çalışıyor: hizalama varsayımıyla ve hizalamasız alınan sonuçlar neredeyse aynı (makro-F1 0,791 ile 0,799).

**Gürültülü manyetometreli kartlar için ince ayar (model_v4, repodaki sürüm).** Kart B'de manyetometre gürültüsü Kart A'nın yaklaşık iki katıydı ve v3 temiz kayıtlarda yanlış manyetometre alarmı veriyordu. Model A v3 ağırlıklarından kısa bir ince ayarla (15 epoch × 200 adım, lr 5e-4) güncellendi:

- Normal sınıfındaki manyetometre gürültüsü eksen başına 0,003–0,055 × ‖m₀‖'a genişletildi.
- Gürültü zamanca ilişkili de olabiliyor (1–16 örneklik hareketli ortalama); yavaş değişen gürültü v3'ü şaşırtan asıl bileşendi.
- En iyi epoch, kart gürültüsü eklenmiş doğrulama setiyle seçildi.

Model B v4'te değişmedi (v3 ile aynı ağırlıklar ve aynı C7x derlemesi). Gürültü aralığı ve INT8 kalibrasyonu Kart B'ye bakılarak seçildiği için v4'ün Kart B sonuçları bağımsız değildir (bkz. [Kart kayıtları](#kart-kayıtları)).

Yeniden üretme:

```bash
git clone --depth 1 https://github.com/dlaidig/broad.git
python training/broad_to_csv.py broad/data_hdf5 veri/
python training/egit_hepsi.py veri/ cikti/
```

### Arıza enjeksiyonu

Eğitimde her 128 örneklik temiz pencere ya Normal bırakılır ya da üç sensör grubundan birine aşağıdaki arızalardan biri bindirilir. Dört sınıf dengeli örneklenir. Arıza pencere içinde rastgele bir örnekte başlar ve pencere sonuna kadar sürer; bu, canlı sistemde arızanın pencereye kayarak girmesini taklit eder.

| Tip | Ne olur? | Genlik (ivme / jiroskop / manyetometre) |
|---|---|---|
| Donma (freeze) | Sinyal başlangıç anındaki değerde kilitlenir | — |
| Sıfıra düşme (zero) | Kanal akışı kesilir, sıfır okunur | — |
| Yavaş kayma (drift) | Rastgele yönde, pencere sonuna kadar doğrusal artan sapma | 1–4 m/s² / 0,15–1 rad/s / ‖m₀‖'ın 0,15–0,6 katı |
| Gürültü patlaması (noise) | Yüksek varyanslı rastgele gürültü | std 1–5 m/s² / 0,3–1,5 rad/s / 0,1–0,4 × ‖m₀‖ |
| Manyetik bozulma (magdist, yalnız mag) | Sabit yönlü, yükselerek büyüyen ek alan (mıknatıs yaklaşması) | ‖m₀‖'ın 0,3–3 katı |

**Etiket kuralı.** Arıza pencerenin son en az 24 örneğini (240 ms) kapsıyorsa pencere o arıza sınıfıyla, aksi hâlde Normal olarak etiketlenir. Fark edilemeyecek kadar küçük arızalar (örneğin durağan kartta jiroskop donması: sinyal zaten sıfıra yakındır) arızalı bölümdeki RMS değişim eşiğin altında kaldığı için Normal sayılır (eşikler: ivme 0,4 m/s², jiroskop 0,08 rad/s, manyetometre 0,04 × ‖m₀‖). Bu, etiket gürültüsünü ve yanlış alarmı azaltır. Eğitim, test seti ve `degerlendir.sh` aynı kuralı kullanır.

**Model B için maskeleme.** Model B eğitiminde bir grup rastgele gizlenir (kanalları ve maske biti sıfırlanır); hedef, aynı pencerenin temiz hâlidir.

Tüm rastgelelik sabit tohumla (2026) üretilir.

### Test seti (`test-seti/`)

`degerlendir.sh`'ın kullandığı test seti, eğitimde hiç kullanılmamış 8 BROAD oturumundan üretildi. Ayrıntılar ve alt kümelerin bağımsızlık durumu [`test-seti/README.md`](test-seti/README.md)'de.

- **400 pencere, sınıf başına 100** (Normal, İvme, Jiroskop, Manyetometre). Normal pencerelerin yarısı hızlı dönüş pencereleridir (hareketli pencerelerin en hızlı %25'i); yanlış alarm testi zor tutulsun diye.
- `ornekler/`: arızalı pencere; `hedef/`: aynı pencerenin temiz hâli (sanal jiroskop R²'si bununla ölçülür).
- `etiketler.csv`: dosya adı, sınıf, oturumun ‖m₀‖ değeri. `aciklama.csv`: her pencerenin oturumu, başlangıç örneği, arıza tipi ve başlangıcı.
- Etiket kuralı eğitimle aynıdır. Sabit tohum (2026); `training/test_seti_uret.py` ile yeniden üretilir.
- `ek_gercek_miknatis/`: BROAD'ın **gerçek mıknatısla bozulmuş** kayıtlarından 13 manyetometre arızası penceresi (sentetik değil).
- `ek_gercek_kart/` (Kart A), `ek_gercek_kart_bagimsiz/` (Kart B) ve `ek_gercek_kart_d/` (Kart D): kartta alınmış kayıtlardan 40'ar pencere. Ana metriğe katılmaz, ek metrik olarak raporlanır. Yalnızca Kart D alt kümesi v4 için bağımsızdır.

### Metrik gerekçesi

**Ana metrik: 4 sınıflı makro-F1** (Normal, İvme, Jiroskop, Manyetometre). `sonuc.json`'a yazılan başarım metriği budur.

- **Görev hem tespit hem izolasyon.** Doğru grubu bulmak, "bir şey bozuk" demek kadar önemlidir: yanlış grubu devre dışı bırakmak sağlam sensörü atıp bozuk olanla devam etmek demektir. Sınıf bazlı F1 bu iki hatayı da cezalandırır.
- **Makro ortalama her sınıfı eşit tartar.** Gerçek kullanımda pencerelerin büyük çoğunluğu Normal'dir; doğruluk (accuracy) ya da mikro ortalama, her şeye "Normal" diyen işe yaramaz bir modeli bile yüksek gösterir. Makro-F1'de bir sınıfı ihmal etmek skoru doğrudan düşürür.
- **Yanlış alarmı da kapsar.** Normal sınıfının F1'i, Normal pencereleri arıza sanmayı (kesinlik) ve gerçek arızayı kaçırmayı (duyarlılık) birlikte içerir.
- Test seti sınıf başına 100 pencereyle dengeli olduğu için makro-F1 kararlı ve yorumlanabilirdir.

**Yardımcı metrikler** (README'de raporlanır):

- **Yanlış alarm oranı (FPR):** Normal pencerelerin arıza sanılma oranı. Sahada sistemin kullanılabilirliğini belirleyen sayıdır.
- **Arıza tipine göre yakalama oranı:** makro-F1'in sakladığı zayıf noktaları (yavaş kayma) açıkça gösterir.
- **Tespit gecikmesi:** arıza başladıktan kaç ms sonra doğru izole edildiği.
- **Akışta kilit oranı:** canlı döngüde (`CanliFdir`) arızanın karar kilidine dönüştüğü deneme oranı. Pencere bazındaki oranlardan farklı bir ölçümdür.
- **Sanal jiroskop R² ve NRMSE:** Model B yalnızca jiroskop için raporlanır. R² sinyal varyansının ne kadarının açıklandığını gösterir ve eksenler arasında birimden bağımsız karşılaştırma sağlar.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde, kartta C7x INT8 (temiz `main`, Kart D):

| | Değer |
|---|---|
| Makro-F1 (4 sınıf, 400 pencere) | **0,8442** |
| Normal'de yanlış alarm | %2 |
| Manyetometre F1 | 0,947 |
| C7x ↔ CPU karar uyumu | %98 |
| Sanal jiroskop R² (Model B, jiroskop arızalı pencereler) | 0,741 |
| Gerçek mıknatıs (`ek_gercek_miknatis/`) | 13/13 manyetometre arızası |
| Görülmemiş kart alt kümesi (`ek_gercek_kart_d/`, 40 pencere) makro-F1 | 0,848 |
| Model A çıkarım gecikmesi, C7x (ortalama / p95) | 1,44 ms / 1,53 ms |
| Model B çıkarım gecikmesi, C7x (ortalama) | 1,52 ms |
| FPS | 693 |

FPS, Model A'nın tek başına çıkarım hızıdır (1 / ortalama gecikme). Canlı sistem bu hızda çalışmaz: sensör 100 Hz örneklenir ve her 16 örnekte (160 ms) bir pencere sınıflandırılır.

### Hızlandırıcı ve CPU karşılaştırması

**Model çıkarımı:**

| | C7x (INT8) | CPU (FP32) | Not |
|---|---|---|---|
| Model A | 1,44 ms | 1,30 ms | Bu boyutta C7x hızlandırmıyor (oran 0,90) |
| Model B | 1,52 ms | 3,72 ms | C7x 2,5 kat hızlı; varsayılan akışta kullanılmıyor. CPU süresi koşudan koşuya 3,3–3,7 ms arasında değişti |
| Makro-F1 (test-seti) | 0,8442 | — | C7x ↔ CPU karar uyumu %98 |

İki model de tek TIDL alt-grafı olarak derlenir; açılışta Model A için "Offloaded Nodes 25/25" görülür.

**Canlı döngü, 30 sn gerçek zamanlı çalışma, jiroskop arızası kilitli** (örnek başına motor + yönelim süresi; 100 Hz için bütçe 10 ms):

| Çıkarım | Gerçek zaman önceliği | Ortalama | En büyük | 10 ms'yi aşan örnek |
|---|---|---|---|---|
| C7x | var | 1,89 ms | 8,4 ms | 0 |
| C7x | yok | 1,94 ms | 8,7 ms | 0 |
| CPU | var | 1,95 ms | 8,4 ms | 0 |
| CPU | yok | 2,21 ms | 30,0 ms | 45 |

C7x döngüyü hızlandırmıyor, zamanlamayı kararlı tutuyor. Model A küçük olduğu için (26 bin parametre) C7x'e veri taşıma maliyeti hesaplama kazancını dengeliyor. Kazanç zamanlama kararlılığında: çıkarım işlemciden ayrıldığı için öncelik verilmese bile 100 Hz döngüde gecikme sıçraması olmuyor. Kart D'de 5 dk canlı çalışmada ortalama 1,94 ms/örnek, atlanan örnek 0.

### Kart kayıtları

BROAD dışında, modelin gerçek kartta nasıl davrandığını ölçmek için T3 Gemstone O1 kartlarındaki ICM-20948'den 100 Hz kayıtlar alındı. Arızalar kartta yazılımla enjekte edildi. Bu kayıtlar eğitimde kullanılmadı; v3 ve v4'ün ince ayar parametreleri seçilirken bakılan kartlar aşağıda belirtilmiştir.

| Kart | Rolü | Bağımsızlık |
|---|---|---|
| **Kart A** | İlk oturum kartı, `ek_gercek_kart/` | v3'ün kart artırmaları bu karta bakılarak seçildi; hiçbir model için bağımsız değil |
| **Kart B** | Asıl geliştirme kartı, `ek_gercek_kart_bagimsiz/`, canlı döngü | v3 için bağımsız; v4'ün gürültü aralığı ve kalibrasyonu bu karta göre seçildi, v4 için bağımsız değil |
| **Kart C** | Yalnızca C7x ölçüm tezgâhı (kayıt oynatma) | IMU yanıt vermiyor; sensör verisi yok |
| **Kart D** | Ayarda hiç kullanılmamış, IMU'su çalışan kart | **v3 ve v4 için bağımsız** |

Kartların sensörleri aynı model olsa da ölçtükleri ortam ve gürültü farklı:

| | Kart A | Kart B | Kart D |
|---|---|---|---|
| İvme büyüklüğü (m/s²) | 9,58 | 10,33 | 10,19 |
| Manyetik alan (µT) | 52,0 | 36,5 | 44,1 |
| İvme–alan yönü iç çarpımı | +0,43 | +0,08 | −0,74 |
| Manyetometre gürültüsü (taban alana oranı, eksen başına) | 0,020 | 0,041 | 0,035 |

Manyetometre kalibre edilmedi; kartlar arasındaki fark doğrudan modelin girdisine yansır.

#### Kart D: görülmemiş kartta doğrulama (v4)

v4, eğitimde ve hiçbir ayar adımında kullanılmamış Kart D'de doğrulandı. Kayıtlar v4 dondurulduktan sonra alındı.

**Canlı ve C7x (v4, INT8):**

| Ölçüm (Kart D) | Sonuç |
|---|---|
| `calistir.py`, temiz `main` | başarılı, makro-F1 0,8442, C7x kullanıldı |
| Canlı sensör, 5 dk temiz çalışma | yanlış kilit 0, atlanan örnek 0, ortalama 1,94 ms/örnek |
| Aynı 5 dk kaydın C7x'te oynatılması | yanlış kilit 0 |
| Jiroskop gürültüsü (canlı, 3 koşu) | kilit 1,1 s |
| Manyetik bozulma (canlı, 3 koşu) | kilit 1,2–1,4 s |
| Enjeksiyonlu kayıtlarda gürültü, sıfıra düşme, manyetometre donması | kilit 1,0–1,2 s |

Aynı C7x INT8 derlemesi kartlar arasında tekrarlanabilir: aynı kayıtlar üç farklı kartta oynatıldığında kilit kararları ve süreleri birebir aynı çıktı.

**Kayıt seti, pencere bazında (Model A, FP32):** 13 arıza enjeksiyonlu ve temiz kayıtlar. Bu kayıtlardan üretilen 40 pencerelik alt küme `test-seti/ek_gercek_kart_d/` altındadır.

| | model_v3 | model_v4 |
|---|---|---|
| `ek_gercek_kart_d/` (40 pencere) makro-F1, CPU FP32 | 0,874 | **0,896** |
| `ek_gercek_kart_d/` (40 pencere) makro-F1, C7x INT8 (`sonuc.json`) | ölçülmedi | 0,848 |
| Tüm pencereler (15 kayıt) makro-F1 | 0,870 | **0,898** |
| Temiz kayıtlar (2210 pencere, yaklaşık 6 dk): Normal | %99,8 | %100 |
| Arıza öncesi pencerelerde yanlış alarm (143 pencere) | 4 | 0 |
| Gürültü ve sıfıra düşme (üç grup), manyetik bozulma | %100 | %98–100 |
| Kayma: jiroskop / ivme / manyetometre | %95 / %0 / %100 | %100 / %17 / %95 |

Pencere bazında jiroskop kayması kayıt setinde yakalanıyor görünse de canlı denemelerde akıştaki kilit oranı düşük (bkz. [Sapma arızaları](#sapma-arızaları-pencere-bazında-ve-akışta)).

v3 de Kart D'de neredeyse temiz çalışıyor; Kart D'nin manyetometre gürültüsü Kart B'den düşük. Bu yüzden v4'ün v3'e üstünlüğünün kanıtı Kart B'dir: Kart B'nin üç temiz kaydında (toplam 6 dk 20 s, C7x INT8) model_v3 3 yanlış manyetometre kilidi veriyordu; model_v4 aynı kayıtlarda 0 veriyor. Pencere bazında Normal oranı %77'den %99'a çıktı. Kart A'nın 12 dakikalık temiz kaydında iki sürümde de yanlış kilit yok.

#### Kart B (v3 için bağımsız, v4 için aynı kartta yeni kayıt)

Pencere bazında, Model A, FP32. v4 sütunundaki Kart B rakamları bağımsız değildir; Kart B'de alınan yeni kayıtlar (canlı ölçüm dahil) v4 için **aynı kartta yeni kayıt** sayılır.

| | model_v3 | model_v4 (Kart B'ye göre ayarlı) |
|---|---|---|
| `ek_gercek_kart_bagimsiz/` (40 pencere) makro-F1 | 0,742 | 0,758 |
| Temiz kayıtlar, tüm pencereler: Normal | %73–81 | %99 |
| 16 kaydın toplam makro-F1'i | 0,634 | 0,769 |
| Temiz pencerelerde yanlış alarm | %25,0 | %2,9 |
| Gürültü ve sıfıra düşme (üç grup), manyetik bozulma | %100 | %98–100 |
| Jiroskop kayması / ivme kayması (pencere bazında) | %0 / %0 | %0 / %0 |
| `ek_gercek_kart/` (Kart A) makro-F1 | 0,777 | 0,777 |

#### Sapma arızaları: pencere bazında ve akışta

Pencere bazındaki oranlar her pencereyi tek başına sınıflar. Akışta kilit oranı ise canlı döngünün (`CanliFdir`) art arda pencerelerle kararı kilitlediği deneme oranıdır; iki ölçüm farklı şeyler söyler.

| v4, C7x, akışta kilit | Jiroskop sapması | Manyetometre sapması | İvme sapması |
|---|---|---|---|
| Kart D, canlı sensör (12'şer deneme) | 2/12 | 8/12 | — |
| Kart B, kayıt oynatma (12'şer deneme) | 6/12 | 9/12 | 0/11 |

Sonuç sapmanın genliğine göre sıralanmıyor, yönüne bağlı. Özetle: **jiroskop sapması güvenilir yakalanmıyor, manyetometre sapması çoğunda yakalanıyor, ivme sapması yakalanmıyor.**

Jiroskop sapması yakalandığında koruma etkili: Kart D'deki bir kayıtta yönelim hatası arıza süresince ortalama 77,6°'den 2,1°'ye indi (tek kayıt). Koruma her arızada yarar sağlamıyor: sıfır ortalamalı gürültüde ve sıfıra düşmede korumasız süzgeç de az etkileniyor.

### Klasik baz çizgilerle kıyas

Derin modelin gerçekten gerekli olup olmadığını göstermek için aynı BROAD test oturumlarında iki klasik yöntem çalıştırıldı (`src/baselines.py`). Klasik yöntemlerin parametreleri yalnızca doğrulama oturumlarıyla seçildi.

**1. Arıza tespiti: EKF yenilik χ² testi.** İki ayrık gözlemcili EKF (biri ivmeyle, biri manyetometreyle güncellenir) yönelimi jiroskopla ilerletir. Her ölçüm grubunun normalize yenilik karesi (NIS), 3 serbestlik dereceli χ² dağılımının %99 eşiğiyle (11,34) karşılaştırılır. 160 ms'lik bir dilimin en az yarısında eşik aşılırsa alarm verilir. Buna ivme normunun 1 g'den 0,5 g'den fazla sapması ve manyetik şiddetin %15'ten fazla değişmesi kuralları eklenir.

**2. Sanal jiroskop: g ve m türevinden En Küçük Kareler.** Yerçekimi ve manyetik alan yönlerinin zaman türevi (Savitzky–Golay süzgeciyle) dönüş hızını verir; açısal hız küçük bir Tikhonov düzenlemesiyle En Küçük Kareler ile çözülür.

**Arıza tespiti ve izolasyonu (BROAD test oturumları, 2372 pencere, FP32)**

| | Makro-F1 | Normal'i arıza sanma (FPR) | F1: Normal / İvme / Jiro / Mag |
|---|---|---|---|
| **Model A (v4)** | **0,865** | **%7,0** | 0,81 / 0,86 / 0,86 / 0,93 |
| Klasik EKF χ² | 0,456 | %44,1 | 0,56 / 0,45 / 0,19 / 0,62 |

**Sanal jiroskop (jiroskop gizli, ivme ve manyetometreden)**

| | R² (gx, gy, gz ort.) | NRMSE |
|---|---|---|
| **Model B** | **0,790** | 0,44 |
| Klasik LS türev | 0,354 | 0,79 |

- Klasik yöntem ani arızalarda iyi çalışır: sıfıra düşme ivme normunu, mıknatıs şiddeti hemen bozar. Derin modelin farkı hızlı hareketteki yanlış alarmda ve hangi grubun bozulduğunu ayırmada ortaya çıkar. BROAD'da açısal hız 25 rad/s'ye, ivme 3 g'nin üstüne çıkıyor; sabit χ² eşiği bu hareketleri arıza sanıyor (%44 yanlış alarm).
- Türevden sanal jiroskop doğrusal ivmeyi yerçekimi dönüşü sanar ve gürültüyü büyütür. Model B pencere bağlamıyla R²'yi 0,35'ten 0,79'a çıkarır.
- Model B, neredeyse yalnızca öteleme içeren kayıtlarda zayıftır (R² 0,29–0,59), çünkü orada jiroskop sinyalinin kendisi çok küçüktür.

Model A'nın arıza tipine göre yakalama oranı (BROAD test, v4): donma, sıfıra düşme ve gürültü patlaması %94–100; manyetik bozulma %96; manyetometre kayması %71; ivme kayması %29; jiroskop kayması %21. Tespit gecikmesi: arıza başladıktan 240 ms sonra pencerelerin %80'i doğru grupla izole ediliyor (80 ms'de %29, 160 ms'de %58).

### Sınırlamalar

- **Sapma arızaları zayıf.** Jiroskop sapması güvenilir yakalanmıyor, manyetometre sapması çoğunda yakalanıyor, ivme sapması yakalanmıyor. Akışta kilit oranları Kart D'de jiroskop 2/12, manyetometre 8/12; Kart B kaydında 6/12 ve 9/12. Sonuç sapmanın yönüne bağlı, genliğe göre sıralanmıyor. 1,28 sn'lik pencerede yavaş büyüyen sapma gerçek hareketten ayırt edilmesi güç; BROAD'da ivme ve jiroskop kayması yakalama %21–29.
- **Sabit sapmalı pencerelerle yeniden eğitim yapılmadı.** Eğitimde kayma her zaman pencere içinde başlayıp büyüyor; pencereden önce başlamış sabit sapmayı model görmedi. Bu açığı kapatmanın doğrudan yolu bu; teslim süresi içinde yapılmadı.
- **v4'ün bedeli.** Gürültülü manyetometreli kartlarda yanlış alarmı gidermek için Normal sınıfının gürültü aralığı genişletildi. Bunun bedeli yavaş değişen manyetometre sapmalarına daha az duyarlılık: BROAD'da manyetometre kayması yakalama %82'den %71'e, gerçek mıknatıs pencerelerinde %91'den %73'e düştü, FPR 1,5 puan arttı. Hızlı ve büyük mıknatıs bozulmaları (`ek_gercek_miknatis/` 13/13) hâlâ yakalanıyor.
- **Kart B sonuçları v4 için bağımsız değil.** v4'ün gürültü aralığı ve INT8 kalibrasyonu Kart B'ye bakılarak seçildi; Kart B'deki yeni kayıtlar aynı kartta yeni kayıttır. Bağımsız kart kanıtı Kart D'dir (tek kart).
- **Sanal manyetometre ve sanal ivme kullanılmıyor.** Sanal manyetometre R²'si −0,09, sanal ivme R²'si −0,07. Manyetik eğim açısı yere göre değiştiği için manyetometre ivme ve jiroskoptan kestirilemez. Sanal sensör yalnızca jiroskop içindir ve varsayılan olarak kapalıdır.
- **Sanal jiroskop gecikmeli ve eşiğin hemen altında.** Değer pencere sonundan 16 örnek geriden (yaklaşık 160 ms) okunur. C7x'te R² 0,741; hedeflenen 0,75'in hemen altında. Neredeyse yalnızca öteleme olan hareketlerde doğruluğu düşüktür.
- **Kartta hareketli veri yok.** Kartta üretilen bütün veri sabit duran kartlardan; hareketli durum yalnızca BROAD kayıtlarıyla sınandı. Sabit duran kartta ivme ve jiroskop donması ile jiroskopun sıfıra düşmesi ölçülen değeri değiştirmediği için fark edilemez; bu bir model hatası değildir.
- **Tek arıza varsayımı.** Karar kilitliyken başka bir gruptaki yeni arıza dikkate alınmaz; kilit elle sıfırlanır.
- **Eğitim verisi kartın kendisinden değil.** Modeller BROAD ile eğitildi ve kart verisine benzetilmiş artırmalarla ince ayarlandı; kart kayıtları yalnızca değerlendirmede ve INT8 kalibrasyonunda (40 pencere) kullanıldı.

## Demo videosu

https://www.youtube.com/watch?v=qLixvTnhIxA

70 saniyelik kesintisiz ekran kaydı. Kart üstü IMU'dan canlı okuma, C7x üzerinde çıkarım (açılışta "Offloaded Nodes 25/25", ekranda `TIDLExecutionProvider`). Çekim, yarışmanın uzaktan erişim kartlarından birinde yapıldı: model eğitilirken ve ayarlanırken hiç kullanılmamış Kart D. Videodaki veri canlı sensörden gelir; eğitim ya da test verisinin parçası değildir. Arızalar yazılımla eklenir ve ekranda "YAZILIMSAL ENJEKSİYON" olarak görünür. Çekim boyunca atlanan örnek 0.

| Saniye | Olay |
|---|---|
| 0–10 | Açılış kalibrasyonu (ilk 2 s kart sabit), tüm sensörler sağlıklı |
| 10 | YAZILIMSAL ENJEKSİYON: jiroskop gürültüsü; 1,1 s sonra jiroskop arızası kilitlenir, jiroskop süzgeçten çıkarılır |
| 22 | Kilit sıfırlanır |
| 32 | YAZILIMSAL ENJEKSİYON: manyetik bozulma; 1,2 s sonra manyetometre arızası kilitlenir |
| 46 | Kilit sıfırlanır; sonda süre ve olay özeti |

Arıza sırasında soldaki korumasız süzgecin açıları kayarken sağdaki korumalı süzgeç sabit kalır.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): eğitim, değerlendirme ve TIDL derleme betiklerinin, sensör okuyucunun, canlı döngünün ve terminal konsolunun yazımı ve hata ayıklaması; kart ölçüm betiklerinin hazırlanması ve sonuçların analizi; kod incelemesi; README taslakları ve düzenek şeması. Proje fikri, mimari ve model kararları ekip tarafından verildi; kart üzerindeki ölçümleri ekip çalıştırdı ve README'deki sonuçları ölçüm çıktılarıyla karşılaştırarak denetledi.

## Ekip içi adlar sözlüğü

Kodda ve `test-seti/README.md`'de geçen bazı adlar ekibin iç belgelerinden gelir:

| Ad | Anlamı |
|---|---|
| Sözleşme A | Kayıt CSV biçimi: `timestamp_ms,ax,ay,az,gx,gy,gz,mx,my,mz`, 100 Hz, m/s², rad/s, µT |
| Sözleşme B | 10 kanallı pencere (bkz. [Giriş](#giriş-10-kanallı-pencere)) |
| Sözleşme C | Model giriş/çıkışları: Model A `x_in (1,10,1,128) → logits (1,4)`, Model B `x_masked (1,13,1,128) → y_recon (1,9,1,128)` |
| Sözleşme D | Canlı konsolun gösterdiği durum sözlüğü (`fdir_engine.py` → `tui_console.py`) |
| K-06 | Model B kanal genişliği 64 |
| K-07 | Sanal çıktı `y_recon`'un 111. sütunundan okunur |
| K-08 | Etiket kuralı: pencerenin son en az 24 örneği arızalıysa pencere arızalı sayılır |

## Takım ve lisans

- **Takım:** ussal
- **Takım Kaptanı:** pnomokok
- **Üyeler:** rsldrn, pnomokok, isuyildiz
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Veri seti: BROAD (Laidig vd., 2021), CC BY 4.0. Atıf ve yapılan değişiklikler aşağıda.
  - Hazır model kullanılmadı.
  - Kütüphaneler (hiçbiri değiştirilmeden kullanıldı):

| Kütüphane | Nerede | Lisans |
|---|---|---|
| NumPy | kartta ve eğitimde | BSD-3-Clause |
| ONNX Runtime | kartta (TI'ın Edge AI paketindeki sürüm) ve PC'de | MIT |
| TIDL çalışma zamanı ve `TIDLExecutionProvider` (t3-gem-o1-edgeai) | kartta, C7x çıkarımı | Texas Instruments lisansı (SDK ile gelir) |
| edgeai-tidl-tools 11_00_06_00 | PC'de, modelleri C7x için derleme | Texas Instruments Text File License |
| Rich | kartta, terminal konsolu | MIT |
| PyTorch | yalnızca eğitim ve ONNX dışa aktarımı | BSD-3-Clause |
| SciPy | klasik baz çizgiler ve eğitim | BSD-3-Clause |
| scikit-learn | eğitimde metrikler | BSD-3-Clause |
| h5py | BROAD HDF5 dosyalarının okunması | BSD-3-Clause |
| Matplotlib | grafikler | Matplotlib lisansı (PSF tabanlı) |

### Veri seti lisansı ve atıf

Bu projede eğitim ve test için **BROAD** veri seti kullanılmıştır:

> D. Laidig, M. Caruso, A. Cereatti, T. Seel, "BROAD — A Benchmark for Robust Inertial Orientation Estimation", *Data*, 6(7), 2021. https://doi.org/10.3390/data6070072 — Veri: https://github.com/dlaidig/broad

BROAD, [Creative Commons Atıf 4.0 Uluslararası (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/deed.tr) lisansıyla dağıtılmaktadır.

**Yapılan değişiklikler** (CC BY 4.0 değişikliklerin belirtilmesini ister): kayıtlar 285,7 Hz'ten 100 Hz'e yeniden örneklendi, takımın CSV biçimine ve birimlerine dönüştürüldü, 128 örneklik pencerelere bölündü ve `test-seti/` pencerelerine sentetik arızalar bindirildi. `test-seti/` ve `ek_gercek_miknatis/` altındaki BROAD pencereleri BROAD'dan türetilmiştir ve aynı lisansa tabidir. Orijinal yazarlar bu çalışmayı onaylamış değildir.
