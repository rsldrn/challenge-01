# test-seti/

Jüri Heyeti'nin modeli test etmesi için gereken test verisini bu klasöre koyun (şartname md. 5). Görev türünüze uyan biçim için [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) sayfasına bakın; bu klasör, oradaki `test-seti/` kök klasörüne karşılık gelir.

- Eğitimde kullandığınız veriyi buraya koymayın. Demo videosunda, test verisinin modelin başarımında avantaj yaratmadığı gösterilmelidir (şartname md. 5).
- Test verisi kişisel veri ya da kişiyi tanımlayabilecek bilgi içermemelidir (şartname md. 8).

## test-seti v1 (BROAD, 16 Aralık)

- 400 pencere, sınıf başına 100: 0 normal, 1 ivme, 2 jiroskop, 3 manyetometre (`siniflar.txt`).
  Normal'in yarısı hızlı dönüş pencereleri (hareketli pencerelerin en hızlı %25'i).
- Kaynak: BROAD'ın eğitimde hiç kullanılmamış 8 test oturumu (`aciklama.csv` her örneğin oturumunu,
  başlangıç örneğini, arıza türünü ve arıza başlangıcını verir).
- `ornekler/` arızalı pencere, `hedef/` aynı pencerenin temiz hâli. 128 satır, Sözleşme A başlığı ve
  birimleri (m/s², rad/s, µT). Zaman damgası pencere başından ms.
- `etiketler.csv`: `dosya_adi,sinif,m0_norm`. m0_norm oturumun ilk 200 örneğinden (µT). Pencere
  `preprocess(acc, gyr, mag, m0_norm)` ile 10 kanala çevrilir.
- Etiket kuralı eğitimle aynı (K-08 + effective_label): arıza pencerenin son ≥24 örneğini kapsar ve
  fark edilebilir büyüklüktedir. Arıza türleri: donma, sıfıra düşme, yavaş kayma, gürültü patlaması,
  manyetik bozulma. Sabit seed (2026).
- `ek_gercek_miknatis/`: BROAD'ın gerçek mıknatıslı kayıtlarından 13 mag arızalı pencere (sentetik
  değil). Temiz hâli bilinmediği için `hedef/` yok.
- Yeniden üretme: `python training/test_seti_uret.py <broad_csv_klasoru> <cikti>`

- `ek_gercek_kart/`: kendi kartımızdaki (kart1, ICM-20948) kayıtlardan 40 pencere, sınıf başına 10. Normal
  pencereler `duragan_10dk` kaydından, arızalı pencereler kartta yazılımla arıza enjekte edilen kayıtlardan
  (`e2_*`, `enj_*`; `olaylar.csv` arıza aralığını verir). Etiket kuralı yukarıdakiyle aynı (K-08 + fark
  edilebilirlik); fark edilemeyen türler (ör. durağan kartta donma) alınmadı. Kaynak kayıt ve başlangıç
  örneği `aciklama.csv`'de. Temiz hâli bilinmediği için `hedef/` yok.
  **Bağımsız değildir:** bu kayıtlar model_v3'ün kart artırma parametreleri (manyetik eğim, mag gürültüsü,
  tekrar eden örnekler) seçilirken incelendi. Yalnızca kart verisinin biçimini ve etiket kuralını göstermek
  için tutuluyor; başarım iddiası için `ek_gercek_kart_bagimsiz/` kullanılır.
  Yeniden üretme: `python training/kart_degerlendir.py altkume <kayit_klasoru> <cikti>`
- `ek_gercek_kart_bagimsiz/`: model ayarlanırken hiç bakılmamış ikinci kartın (kart2) 18 Aralık kayıtlarından
  40 pencere, sınıf başına 10. Normal: üç temiz kayıt (`kart2_60s`, `kart2_duragan`, `kart2_duragan_5dk`).
  Arızalı: kartta yazılımla enjekte edilen kayıtlar (arıza 5–12 sn). Fark edilemeyen türler (ivme/jiro
  donma, jiro sıfır, mag donma) kurala göre dışarıda kaldı. Kalan türler: ivme kayma/gürültü/sıfır,
  jiro kayma/gürültü, mag kayma/bozulma/gürültü/sıfır. `aciklama.csv` kartı, kaynak kaydı, başlangıç
  örneğini ve arıza türünü; `kaynaklar.csv` her kaynak kaydın SHA-256'sını verir (kayıt adlarındaki kart öneki `kart2_` olarak yazıldı; SHA-256 dosya içeriğinden). Seçilen pencerelerin
  hiçbiri `ek_gercek_kart/` ile aynı değil (üretici bunu denetler). Temiz hâli bilinmediği için `hedef/` yok.
  Yeniden üretme: `python training/kart_bagimsiz_uret.py <kayit_klasoru> <cikti> --kart kart2
  --olaylar <kayit_klasoru>/<olay_dosyasi>.csv --eski-pencereler test-seti/ek_gercek_kart/ornekler`

## Sonuçlar (model_v3, #11)

Bu sette (400 pencere) model_v3, C7x INT8 (TIDL benzetimi; onnxruntime, `to_model_a_input` /
`from_model_b_output`):

| | Değer |
|---|---|
| Model A makro-F1 | 0,851 (FP32 0,850) |
| Normal'de yanlış alarm | %2 |
| C7x ↔ CPU karar uyumu | %99 |
| Sanal jiroskop R² (Model B, normal pencereler) | 0,741 |
| Gerçek mıknatıs (`ek_gercek_miknatis/`) | 13/13 mag arızası |

### Gerçek kart (Model A, FP32, onnxruntime)

| | model_v3 | model_v4 |
|---|---|---|
| `ek_gercek_kart_bagimsiz/` (kart2, 40 pencere) makro-F1 | 0,742 | 0,758 |
| kart2 temiz kayıtlar, tüm pencereler (adım 16, 2315 pencere): Normal | %73–81 | %99 |
| kart2 jiro kayması / ivme kayması yakalama | %0 / %0 | %0 / %0 |
| kart2 mag kayması yakalama | %95 | %29 |
| `ek_gercek_kart/` (kart1, bağımsız değil) makro-F1 | 0,777 | 0,777 |

Kart2'de manyetometre gürültüsü kart1'in yaklaşık iki katı; v3 temiz veride yanlış mag alarmı veriyor,
v4 bunu gideriyor ama mag kaymasını kaçırmaya başlıyor. İvme ve jiro kayması iki sürümde de bu kartta
yakalanmıyor (bilinen sınır). Gürültü, sıfıra düşme ve manyetik bozulma arızaları iki sürümde de
%98–100 yakalanıyor.
