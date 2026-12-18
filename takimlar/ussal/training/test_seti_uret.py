"""test-seti/ üretici (BROAD'ın eğitimde görülmemiş test oturumlarından, dengeli 4 sınıf).

Kullanım: python training/test_seti_uret.py <broad_csv_klasoru> <cikti_klasoru> [--adet 100] [--seed 2026]

Biçim (ekipçe kararlaştırılan):
  siniflar.txt           her satırda bir sınıf adı, model sırasıyla (0 normal ... 3 manyetometre)
  etiketler.csv          dosya_adi,sinif,m0_norm   (sinif: 0-3; m0_norm: oturumun ilk 200 örneğinden, uT)
  ornekler/ornek_001.csv 128 satır, Sözleşme A başlığı ve birimleri (arızalı pencere)
  hedef/ornek_001.csv    aynı pencerenin temiz hâli (Model B / sanal sensör hedefi)
  aciklama.csv           her örneğin kaynağı: oturum, başlangıç örneği, arıza türü, arıza başlangıcı
Ek (isteğe bağlı) klasör ek_gercek_miknatis/: BROAD'ın gerçek mıknatıslı kayıtlarından mag arızalı pencereler
  (temiz hâli bilinmediği için hedef/ yok; biçim aynı).

Etiket kuralı eğitimle aynı: arıza pencerenin son >=24 örneğini kapsar (K-08) ve fark edilebilir büyüklüktedir
(faults.effective_label). Fark edilemeyecek kadar küçük çıkan arıza yeniden çekilir, sınıflar dengeli kalır.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import argparse, glob, os
import numpy as np
from preprocessing import load_csv, preprocess, mag_baseline_norm, CSV_HEADER, WINDOW
from faults import inject, effective_label, FAULT_TYPES, GROUP_OF_CLASS
from dataset import SPLIT, LEAD_IN_S

SINIFLAR = ["normal", "ivme", "jiroskop", "manyetometre"]
GERCEK_MIKNATIS = [28, 29, 30, 31]       # sabit mıknatıs kayıtları (IMU mıknatısın yanından geçiyor)


def write_window(path, t_ms, win10, m0):
    """10 kanallı pencere -> Sözleşme A ham CSV (mag tekrar uT'ye çevrilir; kanal 9 yazılmaz)."""
    raw = np.column_stack([t_ms - t_ms[0], win10[0:3].T, win10[3:6].T, win10[6:9].T * m0])
    np.savetxt(path, raw, delimiter=",", fmt="%.6f", header=CSV_HEADER, comments="")


def sessions(src, nums):
    out = []
    for n in nums:
        f = glob.glob(os.path.join(src, f"broad_{n:02d}_*.csv")); assert len(f) == 1, n
        t, a, g, m = load_csv(f[0])
        m0 = mag_baseline_norm(m)
        x = preprocess(a, g, m, m0)
        ref = f[0].replace(".csv", "_ref.npz")
        start = max(0, int(np.argmax(np.load(ref)["movement"])) - int(LEAD_IN_S * 100)) if os.path.exists(ref) else 0
        out.append((os.path.basename(f[0])[:-4], t, x, m0, start))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--adet", type=int, default=100, help="sınıf başına pencere")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for d in ("ornekler", "hedef", "ek_gercek_miknatis/ornekler"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)

    # aday pencereler: test oturumları, çakışmasız (stride 128)
    S = sessions(a.src, SPLIT["test"])
    cand = [(si, i) for si, (_, t, x, _, st) in enumerate(S) for i in range(st, len(x) - WINDOW + 1, WINDOW)]
    gmax = np.array([np.linalg.norm(S[si][2][i:i + WINDOW, 3:6], axis=1).max() for si, i in cand])
    moving = gmax > 0.5
    fast = moving & (gmax >= np.percentile(gmax[moving], 75))
    order = rng.permutation(len(cand))
    used = set()

    def take(mask, k):
        picked = [j for j in order if mask[j] and j not in used][:k]
        assert len(picked) == k, "yeterli aday pencere yok"
        used.update(picked); return picked

    plan = [(0, j) for j in take(fast, a.adet // 2) + take(~fast, a.adet - a.adet // 2)]
    for c in (1, 2, 3):
        plan += [(c, j) for j in take(moving, a.adet)]       # arızalar hareketli pencerelere

    etiket, aciklama = ["dosya_adi,sinif,m0_norm"], ["dosya_adi,sinif,oturum,baslangic_ornek,ariza_turu,ariza_baslangic"]
    sira = rng.permutation(len(plan))                         # sınıflar dosya sırasından tahmin edilemesin
    for k, p in enumerate(sira, 1):
        c, j = plan[p]; si, i = cand[j]
        name, t, x, m0, _ = S[si]
        clean = x[i:i + WINDOW].T.copy()
        ft, on = "yok", -1
        if c:
            types = FAULT_TYPES[GROUP_OF_CLASS[c]]
            for _ in range(50):                                # fark edilebilir arıza çıkana kadar
                faulty, ft, on = inject(clean, c, rng, ftype=types[k % len(types)])
                if effective_label(clean, faulty, c, on) == c:
                    break
            else:
                raise RuntimeError("arıza enjeksiyonu başarısız")
        else:
            faulty = clean
        fn = f"ornek_{k:03d}.csv"
        write_window(os.path.join(a.out, "ornekler", fn), t[i:i + WINDOW], faulty, m0)
        write_window(os.path.join(a.out, "hedef", fn), t[i:i + WINDOW], clean, m0)
        etiket.append(f"{fn},{c},{m0:.6f}")
        aciklama.append(f"{fn},{c},{name},{i},{ft},{on}")
    open(os.path.join(a.out, "siniflar.txt"), "w").write("\n".join(SINIFLAR) + "\n")
    open(os.path.join(a.out, "etiketler.csv"), "w").write("\n".join(etiket) + "\n")
    open(os.path.join(a.out, "aciklama.csv"), "w").write("\n".join(aciklama) + "\n")

    # ek: gerçek mıknatıs pencereleri (son 24 örneğin tamamında |sapma| > 0.15 -> K-08'e göre mag arızası)
    ek = ["dosya_adi,sinif,m0_norm"]; k = 0
    for name, t, x, m0, st in sessions(a.src, GERCEK_MIKNATIS):
        dev = np.abs(x[:, 9])
        for i in range(st, len(x) - WINDOW + 1, 64):
            if np.all(dev[i + WINDOW - 24:i + WINDOW] > 0.15) and k < 40:
                k += 1; fn = f"gercek_{k:03d}.csv"
                write_window(os.path.join(a.out, "ek_gercek_miknatis", "ornekler", fn), t[i:i + WINDOW], x[i:i + WINDOW].T, m0)
                ek.append(f"{fn},3,{m0:.6f}")
    open(os.path.join(a.out, "ek_gercek_miknatis", "etiketler.csv"), "w").write("\n".join(ek) + "\n")
    print(f"{len(plan)} örnek (sınıf başına {a.adet}) + {k} gerçek mıknatıs penceresi -> {a.out}")


if __name__ == "__main__":
    main()
