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

- `ek_gercek_kart/`: kendi kartımızdaki (ICM-20948) kayıtlardan 40 pencere, sınıf başına 10. Normal
  pencereler `duragan_10dk` kaydından, arızalı pencereler kartta yazılımla arıza enjekte edilen kayıtlardan
  (`e2_*`, `enj_*`; `olaylar.csv` arıza aralığını verir). Etiket kuralı yukarıdakiyle aynı (K-08 + fark
  edilebilirlik); fark edilemeyen türler (ör. durağan kartta donma) alınmadı. Kaynak kayıt ve başlangıç
  örneği `aciklama.csv`'de. Temiz hâli bilinmediği için `hedef/` yok.
  **Bağımsız değildir:** bu kayıtlar model_v3'ün kart artırma parametreleri (manyetik eğim, mag gürültüsü,
  tekrar eden örnekler) seçilirken incelendi. Yalnızca kart verisinin biçimini ve etiket kuralını göstermek
  için tutuluyor; başarım iddiası için `ek_gercek_kart_bagimsiz/` kullanılır.
  Yeniden üretme: `python training/kart_degerlendir.py altkume <kayit_klasoru> <cikti>`
- `ek_gercek_kart_bagimsiz/` (hazırlanıyor): model ayarlanırken hiç bakılmamış yeni kart kayıtlarından
  (o1-15 kartı, 18 Aralık oturumu: 5 dk temiz + 13 enjeksiyonlu kayıt) aynı kurallarla seçilen pencereler. `aciklama.csv` kartı, kaynak kaydı, başlangıç örneğini
  ve arıza türünü; `kaynaklar.csv` her kaynak kaydın SHA-256'sını verir. Üretici, eski kayıtlarla aynı dosya
  ya da eski alt kümede bulunan bir pencere görürse durur.
  Yeniden üretme: `python training/kart_bagimsiz_uret.py <kayit_klasoru> <cikti> --kart o1-15
  --haric <eski_kayit_klasoru> --eski-pencereler test-seti/ek_gercek_kart/ornekler`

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

`ek_gercek_kart/` (FP32, bağımsız değil, yalnızca bilgi için): makro-F1 0,777, Normal'de yanlış alarm %0;
ivme kaymasının ve manyetometre pencerelerinin bir kısmı Normal sanılıyor. Bağımsız kart sonucu
`ek_gercek_kart_bagimsiz/` eklenince buraya yazılacak.
