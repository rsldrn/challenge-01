"""Klasik baz çizgiler.

(1) Chi2Detector: yönelim EKF'lerinin yenilik (innovation) chi-kare testi + norm kontrolleri,
    sabit eşikli 4 sınıf karar kuralı. İzolasyon için iki EKF'li ayrık gözlemci şeması
    (biri yalnız ivme, biri yalnız manyetometre ile düzeltir). EKF: çarpımsal (error-state) yönelim EKF'si,
    durum = dönme matrisi R (gövde->dünya) + 3 boyutlu hata açısı; tahmin jiroskopla,
    düzeltme ivme (yerçekimi yönü) ve manyetometre (manyetik alan yönü) ile.
    Her ölçüm grubu için NIS = v^T S^-1 v (3 serbestlik dereceli chi-kare).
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


# ---------------- (1) EKF yenilik chi-kare testi ----------------
def _skew(v):
    """(N,3) -> (N,3,3) çapraz çarpım matrisi."""
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                     np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def _exp_so3(phi):
    """Rodrigues: (N,3) -> (N,3,3)."""
    th = np.linalg.norm(phi, axis=-1)[..., None, None]
    K = _skew(phi)
    I = np.eye(3)
    small = th < 1e-8
    th_s = np.where(small, 1.0, th)
    A = np.where(small, 1.0, np.sin(th_s) / th_s)
    B = np.where(small, 0.5, (1 - np.cos(th_s)) / th_s ** 2)
    return I + A * K + B * (K @ K)


def _nunit(v, eps=1e-6):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


EKF_PARAMS = dict(sigma_gyro=0.05, sigma_acc=0.1, sigma_mag=0.03, p0=0.01, k_adapt=0.0)  # doğrulama oturumlarıyla seçildi (test hiç kullanılmadı)


def ekf_innovations(wins, sigma_gyro=0.02, sigma_acc=0.05, sigma_mag=0.03, p0=0.01, k_adapt=0.0,
                    use=("acc", "mag")):
    """Pencereler (N,10,T) üzerinde toplu EKF. Döner: nis_acc, nis_mag (N,T-1).
    Başlangıç: ilk örnekten TRIAD (ivme = yukarı, manyetometre = kuzey düzlemi).
    Dünya referansları da bu ilk örnekten alınır (eğim açısı pencereye özgü)."""
    a_raw = wins[:, 0:3].transpose(0, 2, 1).astype(np.float64)
    a = _nunit(a_raw)                                                 # (N,T,3)
    # uyarlamalı ivme gürültüsü: |a| 1 g'den saptıkça (doğrusal ivmelenme) ivmeye daha az güven
    acc_dev = np.abs(np.linalg.norm(a_raw, axis=-1) / (9.81 * ACC_SCALE) - 1.0)
    sa_t = sigma_acc * (1.0 + k_adapt * acc_dev / 0.1)                # (N,T)
    m = _nunit(wins[:, 6:9].transpose(0, 2, 1).astype(np.float64))
    w = wins[:, 3:6].transpose(0, 2, 1).astype(np.float64)
    N, T, _ = a.shape
    up = a[:, 0]; east = _nunit(np.cross(m[:, 0], up)); north = np.cross(up, east)
    R = np.stack([east, north, up], axis=1)                  # dünya <- gövde (satırlar gövde ekseninde)
    g_w = np.tile([0.0, 0.0, 1.0], (N, 1))
    m_w = np.einsum("nij,nj->ni", R, m[:, 0])
    P = np.tile(np.eye(3) * p0, (N, 1, 1))
    Q = np.eye(3) * (sigma_gyro * DT) ** 2
    # kullanılmayan ölçüm grubu filtreyi etkilemesin diye varyansı çok büyük (yalnız NIS hesaplanır)
    use_a, use_m = "acc" in use, "mag" in use
    BIG = 1e3
    nis_a = np.zeros((N, T - 1)); nis_m = np.zeros((N, T - 1))
    I3 = np.eye(3)
    for t in range(1, T):
        # tahmin: R <- R Exp(w dt);  hata kovaryansı F = Exp(-w dt) ≈ I - [w dt]x
        dphi = w[:, t - 1] * DT
        R = R @ _exp_so3(dphi)
        F = I3 - _skew(dphi)
        P = F @ P @ F.transpose(0, 2, 1) + Q
        # ölçüm: gövde eksenindeki g ve m yönü;  y ≈ y_hat + [y_hat]x dtheta
        ya = np.einsum("nji,nj->ni", R, g_w); ym = np.einsum("nji,nj->ni", R, m_w)
        H = np.concatenate([_skew(ya), _skew(ym)], axis=1)   # (N,6,3)
        v = np.concatenate([a[:, t] - ya, m[:, t] - ym], axis=1)
        HPH = H @ P @ H.transpose(0, 2, 1)
        ra = sa_t[:, t] ** 2; rm = np.full(N, sigma_mag ** 2)
        # NIS her zaman nominal ölçüm gürültüsüyle (kullanılmayan grup için de anlamlı olsun)
        Sa = HPH[:, :3, :3] + ra[:, None, None] * I3
        Sm = HPH[:, 3:, 3:] + rm[:, None, None] * I3
        # güncellemede kullanılmayan grubun varyansı çok büyük -> etkisiz
        rdiag = np.concatenate([np.repeat((ra if use_a else np.full(N, BIG))[:, None], 3, 1),
                                np.repeat((rm if use_m else np.full(N, BIG))[:, None], 3, 1)], 1)
        S = HPH + rdiag[:, :, None] * np.eye(6)
        nis_a[:, t - 1] = np.einsum("ni,ni->n", v[:, :3], np.linalg.solve(Sa, v[:, :3, None])[..., 0])
        nis_m[:, t - 1] = np.einsum("ni,ni->n", v[:, 3:], np.linalg.solve(Sm, v[:, 3:, None])[..., 0])
        K = P @ H.transpose(0, 2, 1) @ np.linalg.inv(S)
        dth = np.einsum("nij,nj->ni", K, v)
        R = R @ _exp_so3(dth)
        P = (I3 - K @ H) @ P
    return nis_a, nis_m


CHI2_3DOF_99 = 11.34     # 3 serbestlik dereceli chi-kare dağılımının %99 noktası
PERSIST = 16             # kalıcılık penceresi (160 ms)
PERSIST_FRAC = 0.5       # bu pencerenin en az yarısı eşik üstündeyse alarm
ACC_NORM_DEV_G = 0.5     # |a| 1 g'den 0.5 g'den fazla saparsa (ör. sıfıra düşme) ivme şüphesi
MAG_NORM_DEV = 0.15      # manyetik şiddet %15'ten fazla değişirse manyetometre şüphesi


def _persist(x):
    k = np.ones(PERSIST) / PERSIST
    return np.stack([np.convolve(r, k, "valid").max() for r in x])


def window_stats(wins):
    """Pencereler -> (N,4) alarm oranları [EKF-A yenilik, EKF-M yenilik, ivme normu, mag normu]:
    her biri, en kötü 160 ms'lik dilimde eşiği aşan örneklerin oranı (0..1)."""
    wins = np.asarray(wins)
    na, _ = ekf_innovations(wins, use=("acc",), **EKF_PARAMS)
    _, nm = ekf_innovations(wins, use=("mag",), **EKF_PARAMS)
    an = np.linalg.norm(wins[:, 0:3].astype(np.float64), axis=1) / (9.81 * ACC_SCALE)
    return np.stack([_persist(na > CHI2_3DOF_99), _persist(nm > CHI2_3DOF_99),
                     _persist(np.abs(an - 1) > ACC_NORM_DEV_G), _persist(np.abs(wins[:, 9]) > MAG_NORM_DEV)], 1)


class Chi2Detector:
    """Klasik, sabit eşikli FDI karar kuralı (ayrık gözlemci şeması):
      - yalnız EKF-A (ivme) yeniliği alarmda   -> İvme arızası
      - yalnız EKF-M (mag) yeniliği alarmda    -> Manyetometre arızası
      - ikisi birden alarmda                   -> Jiroskop arızası (ortak etken jiroskop)
      - |a| normu bozuk -> İvme; mag şiddeti bozuk -> Manyetometre (norm kontrolleri önceliklidir)
    Eşikler kuramsal/fiziksel sabitlerdir (chi-kare %99, 0.5 g, %15); veriyle ayarlanmaz.
    EKF gürültü parametreleri (EKF_PARAMS) doğrulama oturumlarıyla bir kez seçildi."""
    def fit(self, clean_wins=None, q=None):
        return self                    # sabit eşik: öğrenilecek bir şey yok (API uyumu için)

    def predict(self, wins):
        fa, fm, facc, fmag = (window_stats(wins) > PERSIST_FRAC).T
        y = np.zeros(len(fa), int)
        y[fa & fm] = 2
        y[fm & ~fa] = 3
        y[fa & ~fm] = 1
        y[fmag] = 3
        y[facc] = 1
        return y
