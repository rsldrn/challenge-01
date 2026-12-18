"""Oturum (kayıt) bazlı, sızıntısız veri bölme + pencere örnekleme + veri artırma.

Aynı kaydın pencereleri ASLA hem eğitimde hem testte bulunmaz.
Bölme kaynağı (öncelik sırasıyla):
  1) <veri>/split.json  -> {"train": [...csv], "val": [...], "test": [...], "real": [...]}
     (elle düzenlenebilir; dosya adları veri klasörüne göre)
  2) Ekip verisi (clean_*.csv) varsa otomatik bölme üretilir ve split.json olarak yazılır
  3) BROAD (broad_*.csv) -> aşağıdaki sabit SPLIT
"real": real_*.csv (real_mag_*, varsa real_gyro_hil_*) + events.json -> yalnız değerlendirme.
  (real_gyro_hil_* artık zorunlu değil: jiroskop arızaları canlı demoda yazılımla enjekte ediliyor.)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import os, glob, json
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
LEAD_IN_S = 5.0   # BROAD: ilk hareketten önceki uzun durağanlığın yalnızca son 5 sn'si tutulur


def auto_split(files):
    """Temiz oturumları deterministik böl: ~%70 eğitim, ~%15 doğrulama, ~%15 test (her biri en az 1).
    Oturumlar ada göre sıralanır; test ve doğrulama listeye yayılarak seçilir (farklı hareket tipleri)."""
    files = sorted(files)
    n = len(files)
    if n < 3:
        raise ValueError(f"En az 3 temiz oturum gerekli (bulunan: {n}). split.json'ı elle yazın.")
    n_test = max(1, round(0.15 * n)); n_val = max(1, round(0.15 * n))
    idx = np.linspace(0, n - 1, n_test + n_val + 2)[1:-1].round().astype(int)
    idx = list(dict.fromkeys(idx.tolist()))
    for k in range(n):                    # yuvarlamadan dolayı eksik kalırsa tamamla
        if len(idx) >= n_test + n_val: break
        if k not in idx: idx.append(k)
    test = [files[i] for i in idx[0::2]][:n_test]
    val = [files[i] for i in idx[1::2]][:n_val]
    train = [f for f in files if f not in test and f not in val]
    return {"train": train, "val": val, "test": test}


def get_split(data_dir):
    p = os.path.join(data_dir, "split.json")
    if os.path.exists(p):
        return json.load(open(p))
    clean = [os.path.basename(f) for f in glob.glob(os.path.join(data_dir, "clean_*.csv"))]
    if clean:
        sp = auto_split(clean)
        sp["real"] = sorted(os.path.basename(f) for f in glob.glob(os.path.join(data_dir, "real_*.csv")))
        json.dump(sp, open(p, "w"), indent=1, ensure_ascii=False)
        print(f"[bölme] otomatik split.json yazıldı: {p}")
        return sp
    sp = {}
    for part, nums in SPLIT.items():
        sp["real" if part == "real_mag" else part] = []
        for n in nums:
            f = glob.glob(os.path.join(data_dir, f"broad_{n:02d}_*.csv"))
            assert len(f) == 1, (n, f)
            sp["real" if part == "real_mag" else part].append(os.path.basename(f[0]))
    return sp


def is_broad(data_dir):
    return not glob.glob(os.path.join(data_dir, "clean_*.csv")) and \
        bool(glob.glob(os.path.join(data_dir, "broad_*.csv")))


def trial_files(data_dir, part):
    if part == "real_mag":
        part = "real"
    return [os.path.join(data_dir, f) for f in get_split(data_dir).get(part, [])]


def load_trials(data_dir, part, trim=True):
    """-> list of (name, (N,10) float32). m0 her kaydın kendi ilk 2 sn'sinden (Sözleşme A)."""
    res = []
    for f in trial_files(data_dir, part):
        x = preprocess_csv(f)
        ref_path = f.replace(".csv", "_ref.npz")
        if trim and os.path.exists(ref_path):          # yalnız BROAD
            ref = np.load(ref_path)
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


def load_trial_rotations(data_dir, part):
    """BROAD optik referansından gövde->dünya dönüşleri (N,3,3), load_trials ile aynı kırpma.
    Optik izleme kopan örnekler NaN. Referans yoksa (ekip verisi) None."""
    from scipy.spatial.transform import Rotation
    out = []
    for f in trial_files(data_dir, part):
        ref_path = f.replace(".csv", "_ref.npz")
        if not os.path.exists(ref_path):
            out.append(None); continue
        ref = np.load(ref_path); q = ref["opt_quat"]
        start = max(0, int(np.argmax(ref["movement"])) - int(LEAD_IN_S * 100))
        q = q[start:]
        ok = np.isfinite(q).all(1) & (np.linalg.norm(np.nan_to_num(q), axis=1) > 0.5)
        R = np.full((len(q), 3, 3), np.nan, np.float32)
        R[ok] = Rotation.from_quat(q[ok][:, [1, 2, 3, 0]]).as_matrix()
        out.append(R)
    return out


def change_dip(win, Rw, dip_deg, ref_dip_deg=68.0):
    """Manyetik eğim açısını (dip) değiştir: alan dünya çerçevesinde doğu ekseni etrafında döndürülür,
    gövde hareketi aynı kalır. BROAD (Berlin) eğimi ~68°. Kartın konumu / kalibrasyonu farklıysa
    ivme ile manyetik alan arasındaki açı farklı olur; bu artırma modeli o açıdan bağımsızlaştırır."""
    d = np.deg2rad(ref_dip_deg - dip_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(d), -np.sin(d)], [0, np.sin(d), np.cos(d)]], np.float32)
    mw = np.einsum("tij,jt->ti", Rw, win[6:9])                # gövde -> dünya
    mb = np.einsum("tji,tj->it", Rw, mw @ Rx.T)              # döndür, dünya -> gövde
    w = win.copy(); w[6:9] = mb
    w[9] = np.linalg.norm(w[6:9], axis=0) - 1.0
    return w


class WindowSampler:
    """Kayıtlardan rastgele 128'lik pencere çeker (kayıt uzunluğuyla orantılı).
    rots verilirse (load_trial_rotations) ve dip_range ayarlıysa manyetik eğim açısı rastgele değiştirilir."""
    def __init__(self, trials, seed=0, rotate=True, rots=None, dip_range=None, dip_p=0.8):
        keep = [k for k, (_, x) in enumerate(trials) if len(x) > WINDOW]
        self.trials = [trials[k][1] for k in keep]
        self.rots = [rots[k] for k in keep] if rots is not None else None
        self.dip_range, self.dip_p = dip_range, dip_p
        self.w = np.array([len(x) - WINDOW for x in self.trials], float); self.w /= self.w.sum()
        self.rng = np.random.default_rng(seed); self.rotate = rotate

    def sample(self, n):
        out = np.empty((n, 10, WINDOW), np.float32)
        ti = self.rng.choice(len(self.trials), size=n, p=self.w)
        for k, t in enumerate(ti):
            x = self.trials[t]; i = self.rng.integers(0, len(x) - WINDOW + 1)
            win = x[i:i + WINDOW].T
            if self.dip_range is not None and self.rots is not None and self.rots[t] is not None \
                    and self.rng.random() < self.dip_p:
                Rw = self.rots[t][i:i + WINDOW]
                if np.isfinite(Rw).all():
                    win = change_dip(win, Rw, self.rng.uniform(*self.dip_range))
            out[k] = rotate_window(win, random_rotation(self.rng)) if self.rotate else win
        return out


def fixed_windows(trials, stride=WINDOW):
    """Değerlendirme için deterministik, çakışmasız pencereler + kayıt adı."""
    wins, names = [], []
    for name, x in trials:
        for i in range(0, len(x) - WINDOW + 1, stride):
            wins.append(x[i:i + WINDOW].T); names.append(name)
    return np.stack(wins).astype(np.float32), np.array(names)
