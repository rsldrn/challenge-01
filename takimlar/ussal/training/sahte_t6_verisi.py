"""T6 biçiminde sahte veri klasörü üretir (gerçek veri gelmeden hattı uçtan uca denemek için).

Kullanım: python training/sahte_t6_verisi.py <broad_csv_klasoru> <cikti_klasoru>
BROAD kayıtlarından (broad_to_csv.py çıktısı):
  clean_sXX_*.csv        12 temiz oturum (gerçek hareket verisi, ekip adlandırmasıyla)
  real_mag_s01/s02.csv   gerçek mıknatıslı BROAD kayıtları; olay zamanları ‖m‖ sapmasından çıkarılır
  real_gyro_hil_s01.csv  temiz bir kayıtta iki aralıkta jiroskop 0'a çekilir (PWR_MGMT_2 taklidi)
  events.json            K-08 biçiminde (saniye, float)
Zaman damgaları 0'dan değil büyük bir sayıdan başlatılır (göreli zaman hesabını denemek için).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import os, glob, json
import numpy as np
from preprocessing import CSV_HEADER, load_csv

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
T0 = 1_734_200_000_000.0   # rastgele büyük monotonik başlangıç (ms)


def find(n):
    f = glob.glob(os.path.join(src, f"broad_{n:02d}_*.csv")); assert len(f) == 1, n; return f[0]


def write(name, t, a, g, m):
    np.savetxt(os.path.join(out, name), np.column_stack([t - t[0] + T0, a, g, m]), delimiter=",",
               fmt="%.6f", header=CSV_HEADER, comments="")


clean = {1: "yavas_donus", 2: "yavas_donus", 6: "hizli_donus", 8: "hizli_donus_mola", 10: "yavas_oteleme",
         13: "oteleme_mola", 15: "hizli_oteleme", 19: "karma_yavas", 22: "karma_hizli", 24: "hafif_darbe",
         5: "yavas_donus_mola", 3: "yavas_donus"}
for k, (n, desc) in enumerate(clean.items(), 1):
    write(f"clean_s{k:02d}_{desc}.csv", *load_csv(find(n)))

events = {}
for k, n in enumerate((28, 30), 1):
    t, a, g, m = load_csv(find(n))
    dev = np.abs(np.linalg.norm(m, axis=1) / np.linalg.norm(m[:200].mean(0)) - 1) > 0.15
    # 0.5 sn'den kısa boşlukları birleştir, 0.3 sn'den kısa olayları at
    idx = np.flatnonzero(np.diff(np.r_[0, dev.astype(int), 0]))
    segs = [[s, e] for s, e in zip(idx[::2], idx[1::2])]
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] < 50: merged[-1][1] = e
        else: merged.append([s, e])
    name = f"real_mag_s{k:02d}.csv"
    events[name] = [{"tur": "mag", "baslangic_s": round(s / 100, 2), "bitis_s": round(e / 100, 2)}
                    for s, e in merged if e - s >= 30]
    write(name, t, a, g, m)

t, a, g, m = load_csv(find(21))
g = g.copy(); events["real_gyro_hil_s01.csv"] = []
for s, e in ((40.0, 50.0), (90.0, 95.0)):
    g[int(s * 100):int(e * 100)] = 0.0
    events["real_gyro_hil_s01.csv"].append({"tur": "gyro", "baslangic_s": s, "bitis_s": e})
write("real_gyro_hil_s01.csv", t, a, g, m)
json.dump(events, open(os.path.join(out, "events.json"), "w"), indent=1, ensure_ascii=False)
print({k: len(v) for k, v in events.items()}, "->", out)
