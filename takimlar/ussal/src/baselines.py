"""Klasik baz çizgiler (Sözleşme: Zeynep Sude).

(1) chi2_detector: jiroskopla ileri yayılan yerçekimi/manyetik yön tahmininin yenilik (innovation)
    chi-kare testi + norm kontrolleri, sabit eşikli 4 sınıf karar kuralı.
    (Durumu yalnız yön vektörleri olan basitleştirilmiş EKF tahmin-düzeltme adımı.)
(2) ls_virtual_gyro: g ve m yön vektörlerinin sayısal türevinden En Küçük Kareler ile açısal hız.
    Gövde ekseninde sabit dünya vektörü v için: dv/dt = v x w  =>  [v]x w = dv/dt
    g ve m birlikte 6 denklem / 3 bilinmeyen.
"""
import numpy as np
from preprocessing import ACC_SCALE
from scipy.signal import savgol_filter

DT = 0.01


def _unit(v, eps=1e-6):
    return v / np.maximum(np.linalg.norm(v, axis=0, keepdims=True), eps)


def ls_virtual_gyro(win, sg_len=15, w_acc=0.3, w_mag=1.0, ridge=0.2):  # val ile ayarlandı
    """win: (10,128) Sözleşme B -> (3,128) tahmini açısal hız (rad/s).
    Savitzky-Golay ile yumuşatılmış türev; g ve m neredeyse paralel olduğunda patlamaması için
    küçük bir Tikhonov (ridge) düzenlemesi."""
    gu0, mu0 = _unit(win[0:3]), _unit(win[6:9])
    g = _unit(savgol_filter(gu0, sg_len, 2, axis=1))
    m = _unit(savgol_filter(mu0, sg_len, 2, axis=1))
    dg = savgol_filter(gu0, sg_len, 2, deriv=1, delta=DT, axis=1)
    dm = savgol_filter(mu0, sg_len, 2, deriv=1, delta=DT, axis=1)
    I = np.eye(3)[None]
    # normal denklemler: [v]x^T [v]x = I - v v^T ,  [v]x^T dv = dv x v
    AtA = (w_acc * (I - np.einsum("it,jt->tij", g, g)) + w_mag * (I - np.einsum("it,jt->tij", m, m))
           + ridge * I)
    Atb = w_acc * np.cross(dg.T, g.T) + w_mag * np.cross(dm.T, m.T)
    return np.linalg.solve(AtA, Atb[..., None])[..., 0].T.astype(np.float32)


def ls_virtual_gyro_batch(wins, **kw):
    return np.stack([ls_virtual_gyro(w, **kw) for w in wins])


# ---------------- (1) chi-kare yenilik testi ----------------
def innovation_stats(win, smooth=16):
    """Pencere -> [chi2_g, chi2_m, acc_norm_dev, mag_norm_dev] (normalize edilmemiş istatistikler).
    Tahmin: v_{t+1} = v_t + dt * (v_t x w_t)   (jiroskopla yayılım); yenilik = ölçülen - tahmin."""
    a, w, m = win[0:3].astype(np.float64), win[3:6].astype(np.float64), win[6:9].astype(np.float64)
    gu, mu = _unit(a), _unit(m)
    def nis(v):
        pred = v[:, :-1] + DT * np.cross(v[:, :-1].T, w[:, :-1].T).T
        r2 = ((v[:, 1:] - pred) ** 2).sum(0)
        k = np.ones(smooth) / smooth
        return np.convolve(r2, k, mode="valid").max()          # en kötü 16 örneklik dilim
    acc_dev = np.abs(np.linalg.norm(a, axis=0) - 9.81 * ACC_SCALE) / ACC_SCALE
    mag_dev = np.abs(win[9])
    k = np.ones(smooth) / smooth
    return np.array([nis(gu), nis(mu),
                     np.convolve(acc_dev, k, "valid").max(),
                     np.convolve(mag_dev, k, "valid").max()])


class Chi2Detector:
    """Sabit eşikli karar kuralı. Eşikler temiz doğrulama pencerelerinin q. persentilinden
    (yanlış alarm hedefi) seçilir; arızalı veri ile ayar YAPILMAZ (klasik yaklaşım)."""
    def fit(self, clean_wins, q=99.0):
        S = np.stack([innovation_stats(w) for w in clean_wins])
        self.sigma2 = np.median(S[:, :2], axis=0)              # yenilik varyans ölçeği
        Z = self._norm(S)
        self.thr = np.percentile(Z, q, axis=0)
        return self

    def _norm(self, S):
        Z = S.copy(); Z[:, :2] = S[:, :2] / self.sigma2
        return Z

    def predict(self, wins):
        Z = self._norm(np.stack([innovation_stats(w) for w in wins]))
        e = Z / self.thr                      # >1 ise ilgili test alarm veriyor
        cg, cm, an, mn = e.T
        y = np.zeros(len(wins), int)
        g_alarm = cg > 1; m_alarm = cm > 1
        # karar sırası: norm anomalisi en güçlü kanıt; ikisi birden yenilikte -> ortak neden jiroskop
        y[(g_alarm & m_alarm) & (an <= 1) & (mn <= 1)] = 2
        y[(mn > 1) | (m_alarm & ~g_alarm)] = 3
        y[(an > 1) | (g_alarm & ~m_alarm)] = 1
        both_norm = (an > 1) & (mn > 1)
        y[both_norm] = np.where(an[both_norm] >= mn[both_norm], 1, 3)
        return y
