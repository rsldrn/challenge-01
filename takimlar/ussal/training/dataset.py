"""Oturum (kayıt) bazlı, sızıntısız veri bölme + pencere örnekleme + veri artırma.

Aynı kaydın pencereleri ASLA hem eğitimde hem testte bulunmaz.
Gerçek ekip verisi (clean_sXX_*.csv) gelince SPLIT sözlüğü dosya adlarıyla güncellenir.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import os, glob
import numpy as np
from preprocessing import preprocess_csv, WINDOW

# BROAD kayıt numarası -> bölüm. A/B/C tekrarları farklı bölümlere dağıtıldı;
# hızlı/yavaş, dönüş/öteleme/karma hepsi her bölümde temsil ediliyor.
SPLIT = {
    "train": [1, 2, 4, 6, 8, 10, 11, 13, 15, 17, 19, 20, 22, 24, 26],
    "val":   [5, 9, 14, 16],
    "test":  [3, 7, 12, 18, 21, 23, 25, 27],
    # gerçek manyetik bozulma / ofis / karışık: yalnızca nitel değerlendirme
    "real_mag": [28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39],
}
LEAD_IN_S = 5.0   # ilk hareketten önceki uzun durağanlığın yalnızca son 5 sn'si tutulur


def trial_files(data_dir, nums):
    out = []
    for n in nums:
        f = glob.glob(os.path.join(data_dir, f"broad_{n:02d}_*.csv"))
        assert len(f) == 1, (n, f)
        out.append(f[0])
    return out


def load_trials(data_dir, part, trim=True):
    """-> list of (name, (N,10) float32). m0 her kaydın kendi ilk 2 sn'sinden (Sözleşme A)."""
    res = []
    for f in trial_files(data_dir, SPLIT[part]):
        x = preprocess_csv(f)
        if trim:
            ref = np.load(f.replace(".csv", "_ref.npz"))
            start = max(0, int(np.argmax(ref["movement"])) - int(LEAD_IN_S * 100))
            x = x[start:]
        res.append((os.path.basename(f)[:-4], x))
    return res


def random_rotation(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float32)


def rotate_window(win, R):
    """Sensörü farklı yönde monte etmek = acc, gyro, mag vektörlerine aynı sabit dönüşü uygulamak.
    Fiziksel olarak tutarlı; kartın eksen yönü BROAD IMU'sundan farklı olsa da genelleme sağlar."""
    w = win.copy()
    for s in (slice(0, 3), slice(3, 6), slice(6, 9)):
        w[s] = R @ win[s]
    return w   # kanal 9 (norm sapması) dönüşten etkilenmez


class WindowSampler:
    """Kayıtlardan rastgele 128'lik pencere çeker (kayıt uzunluğuyla orantılı)."""
    def __init__(self, trials, seed=0, rotate=True):
        self.trials = [x for _, x in trials if len(x) > WINDOW]
        self.w = np.array([len(x) - WINDOW for x in self.trials], float); self.w /= self.w.sum()
        self.rng = np.random.default_rng(seed); self.rotate = rotate

    def sample(self, n):
        out = np.empty((n, 10, WINDOW), np.float32)
        ti = self.rng.choice(len(self.trials), size=n, p=self.w)
        for k, t in enumerate(ti):
            x = self.trials[t]; i = self.rng.integers(0, len(x) - WINDOW + 1)
            win = x[i:i + WINDOW].T
            out[k] = rotate_window(win, random_rotation(self.rng)) if self.rotate else win
        return out


def fixed_windows(trials, stride=WINDOW):
    """Değerlendirme için deterministik, çakışmasız pencereler + kayıt adı."""
    wins, names = [], []
    for name, x in trials:
        for i in range(0, len(x) - WINDOW + 1, stride):
            wins.append(x[i:i + WINDOW].T); names.append(name)
    return np.stack(wins).astype(np.float32), np.array(names)
