"""
Madgwick yönelim filtresi ve Neural FDIR için korumasız/korumalı ikili yönelim takibi.

Girdi birimleri (Sözleşme A): ivme m/s², jiroskop rad/s, manyetometre µT (ya da taban norma bölünmüş hâli;
filtre vektörlerin yalnızca yönünü kullanır). Üç sensörün eksenleri aynı gövde çerçevesinde olmalıdır.

Çerçeve: dünya ekseni z yukarı. Kart masada düz dururken ivmeölçer yaklaşık (0, 0, +9.81) okur.
Açılar: roll (x ekseni), pitch (y ekseni), yaw (z ekseni), derece, ZYX sırası.

Kullanım:
    yon = IkiliYonelim(dt=0.01)
    yon.baslat(acc_ilk200, mag_ilk200)            # açılıştaki 2 saniyelik sabit bölüm
    raw_rpy, fdir_rpy = yon.guncelle(acc, gyro, mag, saglik, sanal)

Komut satırı (bir CSV üzerinde çalıştırıp açıları özetler):
    python orientation.py kayit.csv
"""
import math

import numpy as np

DT = 0.01          # 100 Hz
BETA = 0.05        # Madgwick kazancı: büyüdükçe ivme/manyetometreye daha hızlı yaklaşır, gürültüye daha duyarlı olur


def _normalize(v):
    """Birim vektör; sıfıra yakın ya da NaN/inf içeren vektör için None (ölçüm yok sayılır)."""
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if np.isfinite(n) and n >= 1e-9 else None


def _gecerli_ortalama(ornekler):
    """(N,3) örneklerin, NaN/inf içermeyen satırlarının ortalaması; geçerli satır yoksa None."""
    if ornekler is None:
        return None
    x = np.asarray(ornekler, dtype=np.float64).reshape(-1, 3)
    x = x[np.all(np.isfinite(x), axis=1)]
    return x.mean(axis=0) if len(x) else None


def euler_den_kuaterniyon(roll, pitch, yaw):
    """Radyan cinsinden ZYX Euler açılarından birim kuaterniyon (w, x, y, z)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def kuaterniyon_den_euler(q):
    """Birim kuaterniyondan (roll, pitch, yaw) derece."""
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return tuple(math.degrees(a) for a in (roll, pitch, yaw))


def baslangic_kuaterniyonu(acc, mag):
    """Sabit duran karttan ivme (eğim) ve manyetometre (yön) ile başlangıç yönelimi."""
    ax, ay, az = acc
    roll = math.atan2(ay, az)
    pitch = math.atan2(-ax, math.hypot(ay, az))
    if mag is None:
        return euler_den_kuaterniyon(roll, pitch, 0.0)
    mx, my, mz = mag
    # Eğim telafili yatay manyetik bileşenler
    mxh = mx * math.cos(pitch) + my * math.sin(roll) * math.sin(pitch) + mz * math.cos(roll) * math.sin(pitch)
    myh = my * math.cos(roll) - mz * math.sin(roll)
    yaw = math.atan2(-myh, mxh)
    return euler_den_kuaterniyon(roll, pitch, yaw)


class Madgwick:
    """S. Madgwick (2010) gradyan iniş tabanlı AHRS filtresi."""

    def __init__(self, dt=DT, beta=BETA):
        self.dt = dt
        self.beta = beta
        self.q = np.array([1.0, 0.0, 0.0, 0.0])

    def baslat(self, acc, mag=None):
        self.q = baslangic_kuaterniyonu(acc, mag)

    def guncelle(self, gyro, acc=None, mag=None, dt=None):
        """
        Bir adım günceller. acc ya da mag None verilirse o sensörün düzeltmesi atlanır:
          - mag None   → 6 eksenli güncelleme (yaw yalnızca jiroskopla ilerler)
          - acc None   → yalnızca jiroskop entegrasyonu (eğim düzeltmesi yok)
          - gyro None  → bu adımda dönüş ilerletilmez (yalnızca düzeltme uygulanır)
        """
        dt = self.dt if dt is None else dt
        q0, q1, q2, q3 = self.q
        gx, gy, gz = (0.0, 0.0, 0.0) if gyro is None else gyro

        # Jiroskoptan kuaterniyon türevi: q̇ = 0.5 · q ⊗ (0, ω)
        q_dot = 0.5 * np.array([
            -q1 * gx - q2 * gy - q3 * gz,
            q0 * gx + q2 * gz - q3 * gy,
            q0 * gy - q1 * gz + q3 * gx,
            q0 * gz + q1 * gy - q2 * gx,
        ])

        a = None if acc is None else _normalize(acc)
        if a is not None:
            m = None if mag is None else _normalize(mag)
            adim = self._gradyan_marg(a, m) if m is not None else self._gradyan_imu(a)
            n = np.linalg.norm(adim)
            if n > 1e-12:
                q_dot = q_dot - self.beta * adim / n

        q = self.q + q_dot * dt
        self.q = q / np.linalg.norm(q)
        return self.q

    def _gradyan_imu(self, a):
        q0, q1, q2, q3 = self.q
        ax, ay, az = a
        f = np.array([
            2 * (q1 * q3 - q0 * q2) - ax,
            2 * (q0 * q1 + q2 * q3) - ay,
            2 * (0.5 - q1 * q1 - q2 * q2) - az,
        ])
        J = np.array([
            [-2 * q2, 2 * q3, -2 * q0, 2 * q1],
            [2 * q1, 2 * q0, 2 * q3, 2 * q2],
            [0.0, -4 * q1, -4 * q2, 0.0],
        ])
        return J.T @ f

    def _gradyan_marg(self, a, m):
        q0, q1, q2, q3 = self.q
        ax, ay, az = a
        mx, my, mz = m
        # Manyetik alanın dünya çerçevesindeki yönü: h = q ⊗ m ⊗ q*, yatay bileşen x eksenine alınır
        hx = (mx * (q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3) + 2 * my * (q1 * q2 - q0 * q3)
              + 2 * mz * (q1 * q3 + q0 * q2))
        hy = (2 * mx * (q1 * q2 + q0 * q3) + my * (q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3)
              + 2 * mz * (q2 * q3 - q0 * q1))
        bx = math.hypot(hx, hy)
        bz = (2 * mx * (q1 * q3 - q0 * q2) + 2 * my * (q2 * q3 + q0 * q1)
              + mz * (q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3))
        f = np.array([
            2 * (q1 * q3 - q0 * q2) - ax,
            2 * (q0 * q1 + q2 * q3) - ay,
            2 * (0.5 - q1 * q1 - q2 * q2) - az,
            2 * bx * (0.5 - q2 * q2 - q3 * q3) + 2 * bz * (q1 * q3 - q0 * q2) - mx,
            2 * bx * (q1 * q2 - q0 * q3) + 2 * bz * (q0 * q1 + q2 * q3) - my,
            2 * bx * (q0 * q2 + q1 * q3) + 2 * bz * (0.5 - q1 * q1 - q2 * q2) - mz,
        ])
        J = np.array([
            [-2 * q2, 2 * q3, -2 * q0, 2 * q1],
            [2 * q1, 2 * q0, 2 * q3, 2 * q2],
            [0.0, -4 * q1, -4 * q2, 0.0],
            [-2 * bz * q2, 2 * bz * q3, -4 * bx * q2 - 2 * bz * q0, -4 * bx * q3 + 2 * bz * q1],
            [-2 * bx * q3 + 2 * bz * q1, 2 * bx * q2 + 2 * bz * q0, 2 * bx * q1 + 2 * bz * q3,
             -2 * bx * q0 + 2 * bz * q2],
            [2 * bx * q2, 2 * bx * q3 - 4 * bz * q1, 2 * bx * q0 - 4 * bz * q2, 2 * bx * q1],
        ])
        return J.T @ f

    def euler(self):
        return kuaterniyon_den_euler(self.q)


class IkiliYonelim:
    """
    İki filtreyi yan yana çalıştırır (Sözleşme D'deki raw_rpy ve fdir_rpy):
      - korumasız (raw): her zaman ham sensörlerin hepsini kullanır; arızalı sensör açıları bozar.
      - korumalı (fdir): sağlıksız sensör grubunu kullanmaz; varsa yerine Model B'nin sanal sinyalini kullanır.
    """

    def __init__(self, dt=DT, beta=BETA):
        self.raw = Madgwick(dt, beta)
        self.fdir = Madgwick(dt, beta)

    def baslat(self, acc_ornekleri, mag_ornekleri=None):
        """Açılış: ivmeden roll/pitch, manyetometreden yaw. NaN içeren örnekler ortalamaya katılmaz;
        manyetometre hiç yoksa (None ya da tümü NaN) yaw 0'dan başlar."""
        acc0 = _gecerli_ortalama(acc_ornekleri)
        mag0 = _gecerli_ortalama(mag_ornekleri)
        self.raw.baslat(acc0, mag0)
        self.fdir.baslat(acc0, mag0)

    def guncelle(self, acc, gyro, mag, saglik=None, sanal=None, dt=None):
        """
        saglik: {"acc": bool, "gyro": bool, "mag": bool}; None ise hepsi sağlıklı sayılır.
        sanal:  {"acc": vektör, "gyro": vektör, "mag": vektör} (Model B çıktısından, isteğe bağlı).
        Döndürür: (raw_rpy, fdir_rpy) derece.
        """
        saglik = saglik or {"acc": True, "gyro": True, "mag": True}
        sanal = sanal or {}
        self.raw.guncelle(gyro, acc, mag, dt)

        def sec(ad, olculen):
            if saglik.get(ad, True):
                return olculen
            return sanal.get(ad)  # sanal yoksa None → o sensörün katkısı atlanır

        self.fdir.guncelle(sec("gyro", gyro), sec("acc", acc), sec("mag", mag), dt)
        return self.raw.euler(), self.fdir.euler()


def csv_oku(yol):
    """Sözleşme A biçimindeki CSV'yi okur: (zaman_ms, acc Nx3, gyro Nx3, mag Nx3)."""
    with open(yol, encoding="utf-8") as f:
        baslik = f.readline().strip()
    beklenen = "timestamp_ms,ax,ay,az,gx,gy,gz,mx,my,mz"
    if baslik != beklenen:
        raise ValueError(f"CSV başlığı Sözleşme A ile aynı değil:\n  okunan:   {baslik}\n  beklenen: {beklenen}")
    v = np.loadtxt(yol, delimiter=",", skiprows=1, dtype=np.float64)
    return v[:, 0], v[:, 1:4], v[:, 4:7], v[:, 7:10]


def main():
    import sys

    if len(sys.argv) < 2:
        sys.exit("Kullanım: python orientation.py kayit.csv")
    t, acc, gyro, mag = csv_oku(sys.argv[1])
    yon = IkiliYonelim()
    yon.baslat(acc[:200], mag[:200])
    print(f"{len(t)} örnek, {(t[-1] - t[0]) / 1000:.1f} s. Saniyede bir açı (roll, pitch, yaw):")
    for i in range(len(t)):
        dt = DT if i == 0 else (t[i] - t[i - 1]) / 1000.0
        raw, _ = yon.guncelle(acc[i], gyro[i], mag[i], dt=dt)
        if i % 100 == 0:
            print(f"  {t[i] / 1000:7.2f} s  roll {raw[0]:7.1f}  pitch {raw[1]:7.1f}  yaw {raw[2]:7.1f}")


if __name__ == "__main__":
    main()
