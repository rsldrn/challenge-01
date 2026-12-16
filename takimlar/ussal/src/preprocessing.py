"""Sözleşme B — ortak ön işleme (eğitim, değerlendirme ve canlı sistemde BİREBİR aynı).

Giriş: Sözleşme A CSV'si (timestamp_ms,ax,ay,az,gx,gy,gz,mx,my,mz; SI birimler, 100 Hz).
Çıkış: 10 kanal float32
  0-2 ax, ay, az (m/s^2)        -> ACC_SCALE ile çarpılır (şu an 1.0 = ölçekleme yok)
  3-5 gx, gy, gz (rad/s)
  6-8 m_t / ||m_0||             (||m_0||: kaydın ilk 200 örneğinin vektör ortalamasının normu)
  9   ||m_t|| / ||m_0|| - 1     (manyetik şiddet sapması)

Not: Pencere matematiği (yukarıdaki 10 kanal) değişmez. ONNX giriş/çıkışı ise normalize
birimlerdedir (Sözleşme C): modele veri yalnızca to_model_a_input / to_model_b_input ile verilir,
Model B çıkışı from_model_b_output ile fiziksel birime döner. ACC_SCALE değişirse değişiklik
protokolü işletilmelidir.
"""
import numpy as np

FS = 100
WINDOW = 128
CALIB_SAMPLES = 200          # açılış kalibrasyonu: ilk 2 sn
ACC_SCALE = 1.0              # Sözleşme B: isteğe bağlı /9.81 — karar verilmedi, 1.0
CSV_HEADER = "timestamp_ms,ax,ay,az,gx,gy,gz,mx,my,mz"

# Model giriş/çıkış ölçekleri (Sözleşme C). INT8'de giriş tensörü tek ölçekle nicemlenir; ham
# birimlerde ivme ~±50, şiddet sapması ~±0.1 olduğundan sapma kanalı bir adımın altında kalıp
# silinir. Bu ölçeklerle tüm kanallar ~±1-5 aralığına gelir.
_G = 9.81 * ACC_SCALE
NET_IN_SCALE_10 = np.array([1 / _G] * 3 + [0.5] * 3 + [1.0] * 3 + [10.0], np.float32)
NET_IN_SCALE_13 = np.concatenate([NET_IN_SCALE_10, np.ones(3, np.float32)])
NET_OUT_SCALE_9 = np.array([_G] * 3 + [2.0] * 3 + [1.0] * 3, np.float32)
# Şiddet sapması ölçeklemeden önce kırpılır: güçlü mıknatısta sapma ~3'e (x10 ile ~30'a) çıkıp
# tek INT8 ölçeğini büyütür ve diğer kanalları kabalaştırırdı. ±0.5 üstü zaten açık mag arızası.
DEV_CLIP = 0.5


def net_input(x):
    """(..., C>=10, T) pencere(ler) -> ONNX'e verilecek normalize giriş (sapma kırpılır)."""
    x = np.array(x, dtype=np.float32, copy=True)
    x[..., 9, :] = np.clip(x[..., 9, :], -DEV_CLIP, DEV_CLIP)
    scale = NET_IN_SCALE_10 if x.shape[-2] == 10 else NET_IN_SCALE_13
    return x * scale[:, None]

ACC, GYRO, MAG = slice(0, 3), slice(3, 6), slice(6, 10)   # 10 kanallı düzende gruplar
GROUP_SLICES = {"acc": ACC, "gyro": GYRO, "mag": MAG}


def load_csv(path):
    """Sözleşme A CSV -> (t_ms, acc, gyr, mag) numpy dizileri."""
    with open(path) as f:
        header = f.readline().strip()
    if header != CSV_HEADER:
        raise ValueError(f"CSV başlığı Sözleşme A ile uyuşmuyor: {header!r}")
    d = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return d[:, 0], d[:, 1:4], d[:, 4:7], d[:, 7:10]


def mag_baseline_norm(mag):
    """||m_0||: ilk 200 örneğin vektör ortalamasının normu.
    Okunamayan manyetometre örnekleri (Sözleşme A: NaN) ortalamaya katılmaz."""
    head = np.asarray(mag[:CALIB_SAMPLES], dtype=np.float64)
    ok = np.isfinite(head).all(axis=1)
    if not ok.any():
        raise ValueError("Açılış kalibrasyonunda geçerli manyetometre örneği yok")
    return float(np.linalg.norm(head[ok].mean(axis=0)))


def preprocess(acc, gyr, mag, m0_norm=None):
    """(N,3)x3 SI diziler -> (N,10) float32 Sözleşme B kanalları."""
    if m0_norm is None:
        m0_norm = mag_baseline_norm(mag)
    m = mag / m0_norm
    dev = np.linalg.norm(mag, axis=1, keepdims=True) / m0_norm - 1.0
    x = np.concatenate([acc * ACC_SCALE, gyr, m, dev], axis=1)
    return x.astype(np.float32)


def preprocess_csv(path):
    _, acc, gyr, mag = load_csv(path)
    return preprocess(acc, gyr, mag)


def sliding_windows(x, stride=WINDOW // 2):
    """(N,10) -> (K,10,128)."""
    idx = np.arange(0, len(x) - WINDOW + 1, stride)
    return np.stack([x[i:i + WINDOW].T for i in idx]).astype(np.float32)


def to_model_a_input(win):
    """(10,128) -> x_in (1,10,1,128), normalize birimlerde."""
    return np.ascontiguousarray(net_input(win))[None, :, None, :]


def mask_window(win, health):
    """(10,128) + {"acc":bool,"gyro":bool,"mag":bool} -> (13,128) Model B girişi.
    Arızalı grubun sinyali 0.0 yapılır (mag ise 6-9 tümü), son 3 kanal sağlık maskesi."""
    x = np.array(win, dtype=np.float32, copy=True)
    masks = []
    for g in ("acc", "gyro", "mag"):
        ok = bool(health[g])
        if not ok:
            x[GROUP_SLICES[g]] = 0.0
        masks.append(np.full((1, x.shape[1]), 1.0 if ok else 0.0, np.float32))
    return np.concatenate([x] + masks, axis=0)


def to_model_b_input(win, health):
    """(10,128) -> x_masked (1,13,1,128), normalize birimlerde."""
    return np.ascontiguousarray(net_input(mask_window(win, health)))[None, :, None, :]


def from_model_b_output(y):
    """y_recon (1,9,1,128) normalize -> fiziksel birimler (m/s^2*ACC_SCALE, rad/s, mag/||m0||)."""
    return np.asarray(y, dtype=np.float32) * NET_OUT_SCALE_9[None, :, None, None]
