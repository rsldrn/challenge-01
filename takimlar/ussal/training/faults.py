"""5 tip sentetik arıza enjeksiyonu (Sözleşme / Gün 1 görevi).

Tipler: freeze (donma), zero (sıfıra düşme), drift (yavaş kayma),
        noise (gürültü patlaması), magdist (manyetik bozulma — yalnız manyetometre).
Arıza pencere içinde rastgele bir 'onset' örneğinde başlar ve pencere sonuna kadar sürer
(canlı sistemde arızanın pencereye kayarak girmesini taklit eder).
Sınıflar: 0 Normal, 1 İvme, 2 Jiroskop, 3 Manyetometre.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from preprocessing import WINDOW, ACC_SCALE

# İvme genlikleri m/s^2 cinsinden yazıldı; kanal ölçeği (ACC_SCALE) ile çarpılır.
S = ACC_SCALE

# Arıza genlik aralıkları (uniform alt, üst). Canlı demodaki yazılımsal enjeksiyon
# (spi_reader.py) bu sabitleri doğrudan import eder; değiştirmek modeli ve test setini değiştirir.
# acc m/s^2 (ACC_SCALE öncesi), gyro rad/s, mag ||m0|| katı
FAULT_AMPLITUDES = {
    "drift": {"acc": (1.0, 4.0), "gyro": (0.15, 1.0), "mag": (0.15, 0.6)},
    "noise": {"acc": (1.0, 5.0), "gyro": (0.3, 1.5), "mag": (0.1, 0.4)},
}
# magdist: ek alan genliği ||m0|| katı; "rise" yükselme hızı (rampa çarpanı, 1 = pencere sonunda tepe)
MAGDIST_AMPLITUDE = {"amp": (0.3, 3.0), "rise": (1.0, 3.0)}
# --aug-kart: temiz (arıza öncesi) manyetometre gürültüsü, eksen başına std, ||m0|| katı (uniform alt, üst).
# v3: (0.003, 0.03). v4: o1-15 kartında 0.042 ölçüldü (o1-02: 0.020) -> üst sınır 0.055.
# En küçük mag "noise" arızası 0.1 olduğu için aralık bunun altında kalmalı.
MAG_NOISE_KART = (0.003, 0.055)
# Gürültü zamanca ilişkili de olabilir (o1-15): beyaz gürültü 0.042'de v3'ü şaşırtmıyor, ama aynı std'li
# alçak geçiren (k örneklik hareketli ortalama) gürültü yanlış mag alarmı üretiyor. k=1 beyaz gürültü.
MAG_NOISE_KERNELS = (1, 1, 2, 4, 8, 16)

GROUP_OF_CLASS = {1: "acc", 2: "gyro", 3: "mag"}
FAULT_TYPES = {"acc": ["freeze", "zero", "drift", "noise"],
               "gyro": ["freeze", "zero", "drift", "noise"],
               "mag": ["freeze", "zero", "drift", "noise", "magdist"]}


def _recompute_dev(win):
    win[9] = np.linalg.norm(win[6:9], axis=0) - 1.0


def _draw_amplitudes(ftype, rng):
    """Üç grubun hepsi için sırayla (acc, gyro, mag) çeker; yalnızca biri kullanılır.
    Çağrı sayısı ve sırası eski kodla aynı kalmalı: aynı seed aynı arızaları (ve test setini) üretir."""
    r = FAULT_AMPLITUDES[ftype]
    return {"acc": S * rng.uniform(*r["acc"]), "gyro": rng.uniform(*r["gyro"]),
            "mag": rng.uniform(*r["mag"])}


def inject(win, cls, rng, ftype=None, onset=None, min_len=24):
    """win: (10,128) temiz pencere -> (arızalı kopya, ftype, onset)."""
    w = win.copy()
    if cls == 0:
        return w, "none", WINDOW
    g = GROUP_OF_CLASS[cls]
    ftype = ftype or rng.choice(FAULT_TYPES[g])
    onset = int(rng.integers(0, WINDOW - min_len + 1)) if onset is None else int(onset)
    L = WINDOW - onset
    s = {"acc": slice(0, 3), "gyro": slice(3, 6), "mag": slice(6, 9)}[g]
    ramp = np.linspace(0, 1, L, dtype=np.float32)[None]
    d = rng.normal(size=(3, 1)).astype(np.float32); d /= np.linalg.norm(d)

    if ftype == "freeze":
        w[s, onset:] = w[s, onset:onset + 1]
    elif ftype == "zero":
        w[s, onset:] = 0.0
    elif ftype == "drift":
        amp = _draw_amplitudes("drift", rng)[g]
        w[s, onset:] += d * amp * ramp
    elif ftype == "noise":
        sd = _draw_amplitudes("noise", rng)[g]
        w[s, onset:] += rng.normal(0, sd, size=(3, L)).astype(np.float32)
    elif ftype == "magdist":
        # mıknatıs yaklaşması: gövde ekseninde sabit yönlü, yükselen ek alan (taban normun 0.3-3 katı)
        amp = rng.uniform(*MAGDIST_AMPLITUDE["amp"])
        shape = np.clip(ramp * rng.uniform(*MAGDIST_AMPLITUDE["rise"]), 0, 1) ** 2
        w[s, onset:] += d * amp * shape
    else:
        raise ValueError(ftype)
    if g == "mag":
        _recompute_dev(w)
    return w, str(ftype), onset


# Fark edilemeyecek kadar küçük "arıza" (ör. durağan kartta jiroskop donması ~ 0 zaten)
# Normal ile aynı görünür; bunları arıza diye etiketlemek etiket gürültüsüdür ve yanlış alarmı
# artırır. Arızalı bölümdeki RMS değişim bu eşiklerin altındaysa etiket 0 (Normal) yapılır.
DETECTABLE_RMS = {"acc": 0.4 * S, "gyro": 0.08, "mag": 0.04}


def effective_label(clean, faulty, cls, onset):
    if cls == 0:
        return 0
    g = GROUP_OF_CLASS[cls]
    s = {"acc": slice(0, 3), "gyro": slice(3, 6), "mag": slice(6, 9)}[g]
    rms = np.sqrt(((faulty[s, onset:] - clean[s, onset:]) ** 2).sum(0).mean())
    return cls if rms >= DETECTABLE_RMS[g] else 0


def make_batch_a(clean, rng):
    """Dengeli 4 sınıf: (B,10,128) temiz -> (x, y)."""
    B = len(clean)
    y = rng.integers(0, 4, size=B)
    x = np.empty_like(clean)
    for k in range(B):
        x[k], _, on = inject(clean[k], int(y[k]), rng)
        y[k] = effective_label(clean[k], x[k], int(y[k]), on)
    return x, y


def add_sensor_noise(win, rng, kart=False):
    """Küçük sensör gürültüsü/önyargısı — gerçek karttaki ICM-20948'e karşı sağlamlık.
    kart=True: gerçek kart ölçümlerine göre manyetometre gürültüsü (eksen başına MAG_NOISE_KART x ||m0||)
    ve okuma hızı farkından doğan tekrar eden örnekler (%0-25) de eklenir."""
    w = win.copy()
    w[0:3] += S * (rng.normal(0, 0.03, (3, 1)) + rng.normal(0, 0.02, w[0:3].shape))
    w[3:6] += rng.normal(0, 0.01, (3, 1)) + rng.normal(0, 0.005, w[3:6].shape)
    if kart:
        sd, k = rng.uniform(*MAG_NOISE_KART), int(rng.choice(MAG_NOISE_KERNELS))
        n = rng.normal(0, 1, (3, w.shape[1] + k - 1))
        if k > 1:   # std korunur: k bağımsız örneğin toplamı / sqrt(k)
            n = np.stack([np.convolve(r, np.ones(k), "valid") for r in n]) / np.sqrt(k)
        w[6:9] += sd * n
        p = rng.uniform(0.0, 0.25)
        idx = np.arange(w.shape[1]); rep = rng.random(w.shape[1]) < p; rep[0] = False
        for t in np.flatnonzero(rep):
            idx[t] = idx[t - 1]
        w[6:9] = w[6:9][:, idx]
    else:
        w[6:9] += rng.normal(0, 0.005, w[6:9].shape)
    _recompute_dev(w)
    return w.astype(np.float32)
