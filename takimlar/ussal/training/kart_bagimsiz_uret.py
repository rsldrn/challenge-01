"""test-seti/ek_gercek_kart_bagimsiz/ üretici: modeli ayarlarken hiç bakılmamış kart kayıtlarından pencereler.

ek_gercek_kart/ (40 pencere) model_v3'ün artırma parametreleri seçilirken incelenen kart kayıtlarından
(duragan_10dk, e2_*, enj_*) alındı; bu yüzden bağımsız sayılmaz. Bu betik aynı kuralları (kart_degerlendir.py)
yeni bir kayıt oturumuna uygular ve eski kayıtlardan hiçbir şeyin karışmadığını denetler.

Kullanım:
  python training/kart_bagimsiz_uret.py <kayit_klasoru> <cikti_klasoru> --kart kartB \
      [--haric <eski_kayit_klasoru_veya_sha256_listesi> ...] [--eski-pencereler test-seti/ek_gercek_kart/ornekler ...] \
      [--adet 10] [--seed 2026] [--eksen yz] [--model <model_a.onnx>]

Kayıt klasörü (kart_degerlendir.py ile aynı biçim):
  olaylar.csv    (ya da <önek>_olaylar.csv, ya da --olaylar) dosya,grup,tur,ilk_ornek,son_ornek,... (arıza enjekte edilen her kayıt için bir satır)
  *.csv          Sözleşme A kayıtları. olaylar.csv'de satırı olmayan kayıtlar arızasız sayılır
                 (durağan ya da hareketli; Normal havuzu bunların hepsinden çekilir).

Bağımsızlık denetimi (biri tutmazsa betik durur, çıktı yazılmaz):
  - --haric: verilen klasördeki .csv'lerin ya da listedeki SHA-256 değerlerinin hiçbiri yeni kayıtlarda yok.
  - --eski-pencereler: seçilen hiçbir pencere eski alt kümelerdeki (birden fazla klasör verilebilir) bir pencereyle aynı değil.
  - Her kaynak dosyanın SHA-256'sı kaynaklar.csv'ye yazılır; alt küme sonradan da doğrulanabilir.

Seçim: sınıf başına --adet pencere. Normal pencereler arızasız kayıtlara sırayla dağıtılır (stride 128,
çakışmasız); arızalı pencereler o gruptaki arıza türlerine sırayla dağıtılır (stride 32). Etiket K-08 +
fark edilebilirlik (kart_degerlendir.windows). Dosya sırası karıştırılır: sınıf dosya adından tahmin edilemez.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import argparse, glob, hashlib, os
import numpy as np
from preprocessing import mag_baseline_norm, WINDOW, CSV_HEADER
import csv
from kart_degerlendir import CLS, windows

SINIFLAR = ["normal", "ivme", "jiroskop", "manyetometre"]


def events(folder, path=None):
    """Olay dosyası: --olaylar ile verilen, yoksa klasördeki olaylar.csv ya da *_olaylar.csv (tek olmalı).
    Kullanılan sütunlar: dosya, grup, tur, ilk_ornek, son_ornek (diğerleri yok sayılır)."""
    if path is None:
        c = sorted(glob.glob(os.path.join(folder, "olaylar.csv")) + glob.glob(os.path.join(folder, "*_olaylar.csv")))
        if len(c) > 1:
            sys.exit(f"Birden fazla olay dosyası var, --olaylar ile seçin: {c}")
        if not c:
            return {}, None
        path = c[0]
    return {r["dosya"]: r for r in csv.DictReader(open(path))}, os.path.basename(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def haric_hashes(paths):
    """Klasör -> içindeki .csv'lerin SHA-256'ları; dosya -> satır başına bir SHA-256 (ilk sütun)."""
    out = set()
    for p in paths:
        if os.path.isdir(p):
            out |= {sha256(f) for f in glob.glob(os.path.join(p, "*.csv"))}
        else:
            out |= {ln.split(",")[0].strip().lower() for ln in open(p) if len(ln.split(",")[0].strip()) == 64}
    return out


def old_windows(folders):
    """Eski alt kümelerin pencereleri (ham 9 sütun, zaman damgası hariç), yuvarlanmış: birebir eşleşme için."""
    out = set()
    for f in (f for d in folders for f in glob.glob(os.path.join(d, "*.csv"))):
        d = np.loadtxt(f, delimiter=",", skiprows=1)[:, 1:]
        out.add(np.round(d, 4).tobytes())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kayit"); ap.add_argument("out")
    ap.add_argument("--olaylar", default=None, help="olay dosyası (varsayılan: klasördeki *olaylar.csv)")
    ap.add_argument("--kart", required=True, help="kaydın alındığı kart (ör. kartB); aciklama.csv'ye yazılır")
    ap.add_argument("--haric", nargs="*", default=[], help="kullanılmaması gereken eski kayıtlar")
    ap.add_argument("--eski-pencereler", nargs="*", default=[], help="eski alt kümelerin ornekler/ klasörleri")
    ap.add_argument("--adet", type=int, default=10, help="sınıf başına pencere")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eksen", choices=["yz"], default=None)
    ap.add_argument("--model", default=None, help="model_a.onnx: üretilen alt kümede hızlı kontrol")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    ev, ev_dosya = events(a.kayit, a.olaylar)
    kayitlar = sorted(n for n in map(os.path.basename, glob.glob(os.path.join(a.kayit, "*.csv")))
                      if n != ev_dosya and not n.endswith("olaylar.csv"))
    eksik = [n for n in ev if n not in kayitlar]
    if eksik:
        sys.exit(f"olaylar.csv'de olup klasörde olmayan kayıt: {eksik}")

    # 1) Kaynak dosyalar eski kayıtlarla aynı olmamalı
    hashes = {n: sha256(os.path.join(a.kayit, n)) for n in kayitlar}
    yasak = haric_hashes(a.haric)
    cakisan = sorted(n for n, h in hashes.items() if h in yasak)
    if cakisan:
        sys.exit(f"Bu kayıtlar eski (ayarlamada kullanılmış) kayıtlarla aynı: {cakisan}")

    # 2) Havuzlar
    pools = {c: [] for c in range(4)}       # sınıf -> [kaynak başına aday listesi]
    raws = {}
    for n in kayitlar:
        e = ev.get(n)
        stride = 128 if e is None else 32
        W, Y, I, raw = windows(os.path.join(a.kayit, n), e, a.eksen, stride=stride)
        ok = np.isfinite(W).all(axis=(1, 2))          # okunamayan (NaN) örnek içeren pencere alınmaz
        raws[n] = raw
        c = 0 if e is None else CLS[e["grup"]]
        sec = [(n, c, int(i)) for i, y, k in zip(I, Y, ok) if y == c and k]
        if sec:
            pools[c].append(sec)
    eski = old_windows(a.eski_pencereler)

    picks = []
    for c in range(4):
        pool = [list(p) for p in pools[c]]
        alinan, k = 0, 0
        while alinan < a.adet and any(pool):            # kaynaklara / arıza türlerine sırayla dağıt
            p = pool[k % len(pool)]; k += 1
            if not p:
                continue
            n, _, i = p.pop(int(rng.integers(len(p))))
            t, acc, g, m = raws[n]; s = slice(i, i + WINDOW)
            if np.round(np.column_stack([acc[s], g[s], m[s]]), 4).tobytes() in eski:
                sys.exit(f"{n}:{i} penceresi eski alt kümede de var: kayıtlar bağımsız değil")
            picks.append((n, c, i)); alinan += 1
        if alinan < a.adet:
            print(f"UYARI: {SINIFLAR[c]} için yalnızca {alinan}/{a.adet} pencere bulundu", file=sys.stderr)

    # 3) Yaz (sıra karıştırılmış)
    os.makedirs(os.path.join(a.out, "ornekler"), exist_ok=True)
    etiket = ["dosya_adi,sinif,m0_norm"]
    aciklama = ["dosya_adi,sinif,kart,kaynak,baslangic_ornek,ariza_turu"]
    for j, p in enumerate(rng.permutation(len(picks)), 1):
        n, c, i = picks[p]
        t, acc, g, m = raws[n]; s = slice(i, i + WINDOW)
        fn = f"bagimsiz_{j:03d}.csv"
        np.savetxt(os.path.join(a.out, "ornekler", fn), np.column_stack([t[s] - t[i], acc[s], g[s], m[s]]),
                   delimiter=",", fmt="%.6f", header=CSV_HEADER, comments="")
        etiket.append(f"{fn},{c},{mag_baseline_norm(m):.6f}")
        tur = ev[n]["tur"] if n in ev else "yok"
        aciklama.append(f"{fn},{c},{a.kart},{n},{i},{tur}")
    kullanilan = sorted({p[0] for p in picks})
    open(os.path.join(a.out, "etiketler.csv"), "w").write("\n".join(etiket) + "\n")
    open(os.path.join(a.out, "aciklama.csv"), "w").write("\n".join(aciklama) + "\n")
    open(os.path.join(a.out, "kaynaklar.csv"), "w").write(
        "kaynak,sha256\n" + "".join(f"{n},{hashes[n]}\n" for n in kullanilan))
    sayim = np.bincount([p[1] for p in picks], minlength=4)
    print(f"{len(picks)} pencere ({a.kart}, {len(kullanilan)} kayıttan) -> {a.out}  N/İ/J/M {sayim}")

    if a.model:
        kontrol(a.out, a.model)


def kontrol(out, model_path):
    """Üretilen alt kümede Model A: makro-F1, Normal'de yanlış alarm, karışıklık matrisi."""
    import onnxruntime as ort
    from preprocessing import load_csv, preprocess, to_model_a_input
    sa = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    Y, P = [], []
    for ln in open(os.path.join(out, "etiketler.csv")).read().split("\n")[1:]:
        if not ln:
            continue
        fn, c, m0 = ln.split(",")
        _, acc, g, m = load_csv(os.path.join(out, "ornekler", fn))
        w = preprocess(acc, g, m, float(m0)).T
        P.append(int(sa.run(None, {sa.get_inputs()[0].name: to_model_a_input(w)})[0][0].argmax()))
        Y.append(int(c))
    Y, P = np.array(Y), np.array(P)
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (Y, P), 1)
    f1 = []
    for c in range(4):
        tp, fp, fn_ = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
        if cm[c, :].sum():
            f1.append(2 * tp / max(1, 2 * tp + fp + fn_))
    print(f"Model A: makro-F1 {np.mean(f1):.3f}  Normal'de yanlış alarm {(P[Y == 0] != 0).mean():.3f}")
    print("karışıklık (satır gerçek, sütun tahmin N/İ/J/M):\n" + str(cm))


if __name__ == "__main__":
    main()
