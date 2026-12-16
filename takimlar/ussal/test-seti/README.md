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

model_v2 (normalize I/O) ile bu sette kontrol (onnxruntime, `to_model_a_input` / `from_model_b_output`):
Model A makro-F1 0.838, normal'i arıza sanma %8.0; sanal jiroskop R² 0.78 (normal pencereler);
gerçek mıknatıs pencerelerinin 13/13'ü mag arızası.
