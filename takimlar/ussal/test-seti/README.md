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

- Kart kayıtları dört uzaktan erişim kartından geliyor (T3 altyapısı, Minimal imaj, ICM-20948):
  - **Kart A:** ilk oturum kartı. `ek_gercek_kart/` buradan.
  - **Kart B:** asıl kart (Edge AI kurulumu, canlı döngü, ikinci kayıt seti). `ek_gercek_kart_bagimsiz/` buradan.
  - **Kart C:** yalnızca C7x ölçüm tezgâhı (kayıt oynatma). IMU yanıt vermiyor; bu karttan sensör verisi yok.
  - **Kart D:** daha önce hiç kullanılmamış, IMU'su çalışan kart (19 Aralık). Hiçbir model sürümü ayarlanırken
    bu karta ya da kayıtlarına bakılmadı; **v3 ve v4 için bağımsız** tek kart budur. Kayıt seti: temiz
    kayıtlar ve kartta yazılımla enjekte edilen 13 arıza kaydı (`kartD_olaylar.csv` arıza aralığını verir).
- `ek_gercek_kart/` (Kart A, **hiçbir model için bağımsız değil**): 40 pencere, sınıf başına 10. Normal
  pencereler `duragan_10dk` kaydından, arızalı pencereler kartta yazılımla arıza enjekte edilen kayıtlardan
  (`e2_*`, `enj_*`; `olaylar.csv` arıza aralığını verir). Etiket kuralı yukarıdakiyle aynı (K-08 + fark
  edilebilirlik); fark edilemeyen türler (ör. durağan kartta donma) alınmadı. Kaynak kayıt ve başlangıç
  örneği `aciklama.csv`'de. Temiz hâli bilinmediği için `hedef/` yok.
  Bu kayıtlar model_v3'ün kart artırma parametreleri (manyetik eğim, mag gürültüsü, tekrar eden örnekler)
  seçilirken incelendi; v4 de v3'ten ince ayarla geldiği için bağımsız sayılmaz. Yalnızca kart verisinin
  biçimini ve etiket kuralını göstermek için tutuluyor.
  Yeniden üretme: `python training/kart_degerlendir.py altkume <kayit_klasoru> <cikti>`
- `ek_gercek_kart_bagimsiz/` (Kart B, **v3 için bağımsız, v4 için bağımsız değil**): 40 pencere, sınıf
  başına 10. Bu kayıtlara v3 ayarlanırken hiç bakılmadı. v4'ün mag gürültü aralığı ve INT8 kalibrasyonu
  ise bu karta bakılarak seçildi; bu yüzden v4'ün bu alt kümedeki sonucu bağımsız değildir (aynı kartta yeni kayıt sayılır).
  Normal: üç temiz kayıt (`kartB_60s`, `kartB_duragan`, `kartB_duragan_5dk`, toplam 6 dk 20 s). Arızalı:
  kartta yazılımla enjekte edilen kayıtlar (arıza 5–12 sn). Fark edilemeyen türler (ivme/jiro donma, jiro
  sıfır, mag donma) kurala göre dışarıda kaldı. Kalan türler: ivme kayma/gürültü/sıfır, jiro
  kayma/gürültü, mag kayma/bozulma/gürültü/sıfır. `aciklama.csv` kartı, kaynak kaydı, başlangıç örneğini
  ve arıza türünü; `kaynaklar.csv` her kaynak kaydın SHA-256'sını verir (kayıt adlarındaki kart öneki
  `kartB_` olarak yazıldı; SHA-256 dosya içeriğinden). Seçilen pencerelerin hiçbiri `ek_gercek_kart/` ile
  aynı değil (üretici bunu denetler). Temiz hâli bilinmediği için `hedef/` yok.
  Yeniden üretme: `python training/kart_bagimsiz_uret.py <kayit_klasoru> <cikti> --kart kartB
  --olaylar <kayit_klasoru>/<olay_dosyasi>.csv --eski-pencereler test-seti/ek_gercek_kart/ornekler`

- `ek_gercek_kart_d/` (Kart D, **v3 ve v4 için bağımsız**): 40 pencere, sınıf başına 10. Hiçbir model
  sürümü ayarlanırken (artırma aralıkları, en iyi epoch seçimi, INT8 kalibrasyonu) Kart D'ye ya da
  kayıtlarına bakılmadı; kayıtlar v4 dondurulduktan sonra alındı. Normal: iki temiz kayıt (`kartD_60s`,
  `kartD_1219_temiz_5dk`, toplam 6 dk). Arızalı: kartta yazılımla enjekte edilen kayıtlar (arıza 5–12 sn).
  Fark edilemeyen türler (ivme/jiro donma, jiro sıfır, mag donma) kurala göre dışarıda kaldı. Dağılım:
  ivme kayma 4 / gürültü 3 / sıfır 3; jiro kayma 5 / gürültü 5; mag kayma 3 / bozulma 3 / gürültü 2 /
  sıfır 2. `aciklama.csv` ve `kaynaklar.csv` Kart B alt kümesiyle aynı biçimde. Üretici şunları denetledi:
  kaynak kayıtların hiçbiri Kart B kayıtlarıyla aynı dosya değil (SHA-256), seçilen pencerelerin hiçbiri
  `ek_gercek_kart/` ya da `ek_gercek_kart_bagimsiz/` ile aynı değil. Temiz hâli bilinmediği için `hedef/` yok.
  Yeniden üretme: `python training/kart_bagimsiz_uret.py <kayit_klasoru> <cikti> --kart kartD
  --olaylar <kayit_klasoru>/kartD_olaylar.csv --haric <kartB_kayit_klasoru> --eski-pencereler
  test-seti/ek_gercek_kart/ornekler test-seti/ek_gercek_kart_bagimsiz/ornekler`

## Sonuçlar (model_v4, #16)

Repodaki model v4 (Model A v4, Model B v3 derlemesi). C7x INT8, kartta `olcum/calistir.py`; v3 kıyas için:

| | model_v3 (#11) | model_v4 (#16) |
|---|---|---|
| Model A makro-F1 (400 pencere) | 0,851 | 0,844 (C7x 0,8442) |
| Normal'de yanlış alarm | %2 | %2 |
| Manyetometre F1 | 0,964 | 0,947 |
| C7x ↔ CPU karar uyumu | %99 | %98 |
| Sanal jiroskop R² (Model B, jiroskop arızalı pencereler) | 0,741 | 0,741 (Model B v3 ile aynı) |
| `ek_gercek_kart_bagimsiz/` (Kart B) makro-F1 | 0,746 | 0,753 (**v4 için bağımsız değil**) |
| Gerçek mıknatıs (`ek_gercek_miknatis/`) | 13/13 mag arızası | 13/13 mag arızası |

### Gerçek kart, pencere bazında (Model A, FP32, onnxruntime)

v4 sütunundaki Kart B rakamları bağımsız değildir (v4 bu karta bakılarak ayarlandı); v3 sütunu bağımsızdır.
Kart D satırları iki sürüm için de bağımsızdır.
Kart A satırı iki sürüm için de bağımsız değildir.

| | model_v3 | model_v4 (Kart B'ye göre ayarlı) |
|---|---|---|
| `ek_gercek_kart_bagimsiz/` (Kart B, 40 pencere) makro-F1 | 0,742 | 0,758 |
| Kart B temiz kayıtlar, tüm pencereler (adım 16, 2315 pencere): Normal | %73–81 | %99 |
| Kart B jiro kayması / ivme kayması: doğru sınıflanan arızalı pencere | %0 / %0 | %0 / %0 |
| Kart B mag kayması: doğru sınıflanan arızalı pencere (tek kayıt, genlik taban alanın 0,23 katı) | %95 | %29 |
| `ek_gercek_kart/` (Kart A) makro-F1 | 0,777 | 0,777 |
| `ek_gercek_kart_d/` (Kart D, 40 pencere) makro-F1 (**bağımsız**), CPU FP32 | 0,874 | 0,896 |
| `ek_gercek_kart_d/` (Kart D, 40 pencere) makro-F1 (**bağımsız**), C7x INT8 (`sonuc.json`) | ölçülmedi | 0,848 |
| Kart D, tüm pencereler (adım 16, 15 kayıt, **bağımsız**) makro-F1 | 0,870 | 0,898 |
| Kart D temiz kayıtlar (2210 pencere): Normal | %99,8 | %100 |
| Kart D arıza öncesi pencereler (13 kayıt, 143 pencere): yanlış alarm | 4 | 0 |
| Kart D jiro kayması / ivme kayması / mag kayması: doğru sınıflanan arızalı pencere | %95 / %0 / %100 | %100 / %17 / %95 |

Kart B'de manyetometre gürültüsü Kart A'nın yaklaşık iki katı (normalize, eksen başına 0,041 / 0,020); v3
temiz veride yanlış mag alarmı veriyor, v4 bunu gideriyor ama Kart B'deki mag kayması kaydını çoğunlukla
kaçırıyor. Gürültü, sıfıra düşme ve manyetik bozulma arızaları iki sürümde de
%98–100 yakalanıyor.

Bu tablo pencere bazındadır: her pencere tek başına sınıflanır. Akışta kilit oranı ayrı bir ölçümdür
(`CanliFdir`, art arda pencerelerle karar kilitlenir). v4, C7x, akışta kilit (12'şer deneme):

| | Kart B (kayıt oynatma) | Kart D (canlı sensör, bağımsız) |
|---|---|---|
| Jiroskop sapması | 6/12 | 2/12 |
| Mag sapması | 9/12 | 8/12 |
| İvme sapması | 0/11 | ölçülmedi |

Sapmanın yakalanıp yakalanmaması arızanın yönüne bağlı; sonuç genliğe göre sıralanmıyor. Özetle:
**jiro sapması güvenilir yakalanmıyor, mag sapması çoğunda yakalanıyor, ivme sapması yakalanmıyor**
(bilinen sınır).

v4'ün gürültü aralığı Kart B'nin gürültüsüne göre seçildi. Kart B'de alınan yeni kayıtlar (canlı ölçüm
dahil) bağımsız sonuç değil, aynı kartta yeni kayıttır.

### Görülmemiş kart: Kart D (model_v4)

Kart D ayarda hiç kullanılmadı; v4 bu kartta doğrulandı. Temiz `main` (f464433) üzerinde:

- C7x INT8, `olcum/calistir.py`: makro-F1 0,8442, C7x kullanıldı; `olcum/kontrol.py` 0 hata.
- Canlı sensör, 5 dk: yanlış kilit 0, atlanan örnek 0, ortalama 1,94 ms/örnek. Aynı kartın 5 dk
  kaydı oynatıldığında da yanlış kilit 0.
- Sensör: |a| 10,19 m/s², alan 44,1 µT, ivme–alan iç çarpımı −0,74; mag gürültüsü (normalize, eksen
  başına) 0,035, yani Kart A (0,020) ile Kart B arasında.
- Kayıt oynatmalı 18 arıza denemesi, önceki kartla satır satır aynı: INT8 sonuçları üç kartta tekrarlanabilir.
- Kart D kayıt seti, v4 FP32: temiz 6 dk %100 Normal, arıza öncesinde yanlış alarm 0. Gürültü, sıfıra
  düşme ve mag donma %100; manyetik bozulma %98; mag kayması %95.
- v3 de bu kartta neredeyse temiz (Kart D'nin mag gürültüsü Kart B'den düşük). Bu yüzden **v4'ün v3'e
  üstünlüğünün kanıtı hâlâ Kart B**; Kart D, v4'ün görülmemiş kartta da çalıştığını gösterir.
