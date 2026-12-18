"""Gerçek arıza kayıtları (real_*.csv) + events.json ile değerlendirme.
real_gyro_hil_*.csv isteğe bağlıdır (jiroskop arızaları canlı demoda yazılımla enjekte ediliyor);
events.json içinde hangi dosyalar varsa onlar değerlendirilir.

events.json biçimi (K-08: zamanlar kaydın başından itibaren SANİYE, float):
{
  "real_mag_s01.csv":      [{"tur": "mag",  "baslangic_s": 12.0, "bitis_s": 19.5}],
  "real_gyro_hil_s01.csv": [{"tur": "gyro", "baslangic_s": 30.2, "bitis_s": 41.0}]
}
Alan adları için alternatifler de kabul edilir (events.json alanları henüz ekipçe kesinleşmedi):
  tür: tur | type | sensor | sinif  ->  acc/ivme/1, gyro/jiro/jiroskop/2, mag/manyetometre/3
  başlangıç: baslangic_s | baslangic | start_s | start ;  bitiş: bitis_s | bitis | end_s | end
Dosya adı anahtarı ".csv"siz de yazılabilir. Liste yerine {"olaylar": [...]} de olur.

Pencere etiketi (K-08): pencerenin son 24 örneğinin TAMAMI arıza aralığındaysa o arızanın sınıfı,
değilse Normal (0).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import os, json
import numpy as np
from preprocessing import load_csv, preprocess, WINDOW

K08_MIN = 24
_CLS = {"acc": 1, "ivme": 1, "1": 1, "gyro": 2, "jiro": 2, "jiroskop": 2, "2": 2,
        "mag": 3, "manyetometre": 3, "3": 3}


def _get(d, keys):
    for k in keys:
        if k in d:
            return d[k]
    raise KeyError(f"events.json olayında {keys} alanlarından biri yok: {d}")


def load_events(data_dir):
    p = os.path.join(data_dir, "events.json")
    if not os.path.exists(p):
        return {}
    raw = json.load(open(p))
    out = {}
    for fname, evs in raw.items():
        if isinstance(evs, dict):
            evs = evs.get("olaylar", evs.get("events", [evs]))
        key = fname if fname.endswith(".csv") else fname + ".csv"
        out[key] = [(_CLS[str(_get(e, ("tur", "type", "sensor", "sinif"))).lower()],
                     float(_get(e, ("baslangic_s", "baslangic", "start_s", "start"))),
                     float(_get(e, ("bitis_s", "bitis", "end_s", "end")))) for e in evs]
    return out


def labelled_windows(path, events, stride=16):
    """-> pencereler (K,10,128), etiketler (K,), pencere bitiş zamanları (s)."""
    t_ms, acc, gyr, mag = load_csv(path)
    x = preprocess(acc, gyr, mag)
    t = (t_ms - t_ms[0]) / 1000.0
    fault = np.zeros(len(x), int)
    for c, s, e in events:
        fault[(t >= s) & (t < e)] = c
    W, Y, T = [], [], []
    for i in range(0, len(x) - WINDOW + 1, stride):
        tail = fault[i + WINDOW - K08_MIN:i + WINDOW]
        W.append(x[i:i + WINDOW].T)
        Y.append(int(tail[0]) if (tail[0] > 0 and np.all(tail == tail[0])) else 0)
        T.append(t[i + WINDOW - 1])
    return np.stack(W).astype(np.float32), np.array(Y), np.array(T)


def detection_delays(pred, Y, T, events):
    """Her olay için: olay başlangıcından, doğru sınıfı veren ilk pencerenin bitişine kadar geçen süre (s)."""
    out = []
    for c, s, e in events:
        hit = np.flatnonzero((T >= s) & (T < e + 1.28) & (pred == c))
        out.append(round(float(T[hit[0]] - s), 3) if len(hit) else None)
    return out


def evaluate_real(data_dir, files, predict_fn, metrics_fn, baseline=None):
    """predict_fn: (K,10,128) -> sınıf. baseline: aynı arayüzlü klasik detektör (isteğe bağlı)."""
    ev = load_events(data_dir)
    res, allY, allP, allB = {}, [], [], []
    for f in files:
        name = os.path.basename(f)
        if name not in ev:
            res[name] = "events.json içinde bu dosya için olay yok — atlandı"; continue
        W, Y, T = labelled_windows(f, ev[name])
        p = predict_fn(W); allY.append(Y); allP.append(p)
        r = {"pencere": int(len(Y)), "arizali_pencere": int((Y > 0).sum()),
             "model_a": metrics_fn(Y, p), "model_a_tespit_gecikmesi_s": detection_delays(p, Y, T, ev[name])}
        if baseline is not None:
            b = baseline(W); allB.append(b)
            r["ekf_baz"] = metrics_fn(Y, b); r["ekf_baz_tespit_gecikmesi_s"] = detection_delays(b, Y, T, ev[name])
        res[name] = r
    if allY:
        Y, P = np.concatenate(allY), np.concatenate(allP)
        res["TOPLAM_model_a"] = metrics_fn(Y, P)
        if allB:
            res["TOPLAM_ekf_baz"] = metrics_fn(Y, np.concatenate(allB))
    return res
