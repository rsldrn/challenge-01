"""Gerçek kart kayıtları (olaylar.csv biçimi) üzerinde Model A / Model B değerlendirmesi
ve test-seti için "gerçek kart" alt kümesi üretimi.

Kullanım:
  python training/kart_degerlendir.py degerlendir <kayit_klasoru> <model_klasoru_onnx> [--eksen yz]
  python training/kart_degerlendir.py altküme     <kayit_klasoru> <cikti_klasoru> [--eksen yz]

olaylar.csv: dosya,grup,tur,ilk_ornek,son_ornek,baslangic_s,bitis_s,genlik_kaydedilen,genlik_olculen,m0_norm_ut
duragan_*.csv: arızasız durağan kayıtlar.
Kurallar:
  - İlk 200 örnek (2 sn) açılış geçişi/kalibrasyon: pencereye alınmaz (m0 yine bu örneklerden).
  - Zaman damgasında >15 ms boşluk içeren pencere atlanır (ör. duragan_10dk 488.98 sn).
  - Etiket (K-08): pencerenin son 24 örneğinin tamamı arıza aralığındaysa arızanın sınıfı.
  - Fark edilebilirlik (effective_label ile aynı eşikler): arızalı bölümün, arıza öncesi ortalamadan
    farkının gürültü dışı RMS'i DETECTABLE_RMS altındaysa (ör. durağan kartta jiroskop donması) Normal.
--eksen yz: manyetometre y ve z eksenlerinin işaretini çevir (AK09916 ↔ ivmeölçer eksen farkı denemesi).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import argparse, csv, glob, os
import numpy as np
from preprocessing import load_csv, preprocess, mag_baseline_norm, WINDOW, CSV_HEADER
from faults import DETECTABLE_RMS

CLS = {"acc": 1, "gyro": 2, "mag": 3}
SL = {"acc": slice(0, 3), "gyro": slice(3, 6), "mag": slice(6, 9)}
WARMUP = 200


def load(path, eksen=None):
    t, a, g, m = load_csv(path)
    if eksen == "yz":
        m = m * np.array([1.0, -1.0, -1.0])
    return t, a, g, m


def events(folder):
    p = os.path.join(folder, "olaylar.csv")
    return {r["dosya"]: r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}


def detectable(x, ev):
    g = ev["grup"]; s0, s1 = int(ev["ilk_ornek"]), int(ev["son_ornek"]) + 1
    pre = x[WARMUP:s0, SL[g]]
    mu = pre.mean(0)
    rms_c2 = ((pre - mu) ** 2).sum(1).mean()
    rms_f2 = ((x[s0:s1, SL[g]] - mu) ** 2).sum(1).mean()
    return np.sqrt(max(0.0, rms_f2 - rms_c2)) >= DETECTABLE_RMS[g]


def windows(path, ev=None, eksen=None, stride=16):
    t, a, g, m = load(path, eksen)
    x = preprocess(a, g, m, mag_baseline_norm(m))
    fault = np.zeros(len(x), int)
    if ev is not None and detectable(x, ev):
        fault[int(ev["ilk_ornek"]):int(ev["son_ornek"]) + 1] = CLS[ev["grup"]]
    gap = np.r_[False, np.diff(t) > 15.0]
    W, Y, I = [], [], []
    for i in range(WARMUP, len(x) - WINDOW + 1, stride):
        if gap[i + 1:i + WINDOW].any():
            continue
        tail = fault[i + WINDOW - 24:i + WINDOW]
        W.append(x[i:i + WINDOW].T); I.append(i)
        Y.append(int(tail[0]) if tail[0] and np.all(tail == tail[0]) else 0)
    return np.stack(W).astype(np.float32), np.array(Y), np.array(I), (t, a, g, m)


def degerlendir(folder, model_dir, eksen):
    import onnxruntime as ort
    from preprocessing import to_model_a_input
    sa = ort.InferenceSession(os.path.join(model_dir, "model_a.onnx"), providers=["CPUExecutionProvider"])
    run = lambda W: np.array([sa.run(None, {"x_in": to_model_a_input(w)})[0][0] for w in W])
    ev = events(folder); allY, allP = [], []
    print(f"{'dosya':18s} {'pencere':>7s} {'arızalı':>7s}  doğru(arızalı)  yanlış alarm(temiz)  dağılım N/İ/J/M")
    for f in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        n = os.path.basename(f)
        if n == "olaylar.csv":
            continue
        W, Y, _, _ = windows(f, ev.get(n), eksen)
        L = run(W); P = L.argmax(1); allY.append(Y); allP.append(P)
        fa = Y > 0
        print(f"{n[:-4]:18s} {len(Y):7d} {fa.sum():7d}  "
              f"{(P[fa] == Y[fa]).mean() if fa.any() else float('nan'):13.2f}  {(P[~fa] != 0).mean():18.3f}   {np.bincount(P, minlength=4)}")
    Y, P = np.concatenate(allY), np.concatenate(allP)
    from sklearn.metrics import f1_score
    print(f"TOPLAM makro-F1 {f1_score(Y, P, average='macro', labels=[0, 1, 2, 3]):.3f}  "
          f"yanlış alarm {(P[Y == 0] != 0).mean():.3f}  arızalı pencere doğruluğu {(P[Y > 0] == Y[Y > 0]).mean():.3f}")


def altkume(folder, out, eksen, per_class=10, seed=2026):
    """~40 pencere: 10 normal (durağan_10dk), sınıf başına 10 arızalı (fark edilebilir türlere yayılmış)."""
    rng = np.random.default_rng(seed); ev = events(folder)
    os.makedirs(os.path.join(out, "ornekler"), exist_ok=True)
    picks = []
    W, Y, I, raw = windows(os.path.join(folder, "duragan_10dk.csv"), None, eksen, stride=128)
    for k in sorted(rng.choice(len(W), per_class, replace=False)):
        picks.append(("duragan_10dk.csv", 0, I[k], raw))
    for grp, c in CLS.items():
        files = [n for n, e in ev.items() if e["grup"] == grp and os.path.exists(os.path.join(folder, n))]
        pool = []
        for n in files:
            W, Y, I, raw = windows(os.path.join(folder, n), ev[n], eksen, stride=32)
            pool.append([(n, c, i, raw) for i in I[Y == c]])
        pool = [p for p in pool if p]
        k = 0
        while sum(1 for p in picks if p[1] == c) < per_class and any(pool):   # türlere sırayla dağıt
            p = pool[k % len(pool)]
            if p:
                picks.append(p.pop(int(rng.integers(len(p)))))
            k += 1
    rows = ["dosya_adi,sinif,m0_norm"]; desc = ["dosya_adi,sinif,kaynak,baslangic_ornek"]
    for j, (n, c, i, (t, a, g, m)) in enumerate(picks, 1):
        fn = f"kart_{j:03d}.csv"; s = slice(i, i + WINDOW)
        np.savetxt(os.path.join(out, "ornekler", fn), np.column_stack([t[s] - t[i], a[s], g[s], m[s]]),
                   delimiter=",", fmt="%.6f", header=CSV_HEADER, comments="")
        rows.append(f"{fn},{c},{mag_baseline_norm(m):.6f}"); desc.append(f"{fn},{c},{n},{i}")
    open(os.path.join(out, "etiketler.csv"), "w").write("\n".join(rows) + "\n")
    open(os.path.join(out, "aciklama.csv"), "w").write("\n".join(desc) + "\n")
    print(f"{len(picks)} pencere -> {out}", np.bincount([p[1] for p in picks], minlength=4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", choices=["degerlendir", "altküme", "altkume"])
    ap.add_argument("kayit"); ap.add_argument("hedef")
    ap.add_argument("--eksen", choices=["yz"], default=None)
    a = ap.parse_args()
    if a.komut == "degerlendir":
        degerlendir(a.kayit, a.hedef, a.eksen)
    else:
        altkume(a.kayit, a.hedef, a.eksen)
