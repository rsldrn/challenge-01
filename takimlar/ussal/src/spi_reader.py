"""
Sensör kaynakları: ICM-20948 (SPI), CSV oynatma ve yazılımsal arıza enjeksiyonu.

Icm20948Source, T3 Gemstone O1 üzerindeki ICM-20948 ile denendi (aygıt yolu /dev/spidev0.3).

Bütün kaynaklar aynı arayüzü kullanır (SensorSource) ve her oku() çağrısında ortak CSV biçiminin birimlerinde
bir örnek döndürür: ivme m/s^2, jiroskop rad/s, manyetometre uT, timestamp_ms monotonik (ilk örnek 0).
Manyetometre okunamıyorsa mag NaN olur; neden mag_durumu özelliğinde yazar.

Kullanım (pencereleme ve model tarafı fdir_engine.CanliFdir'dedir):
    with InjectedSource(Icm20948Source()) as kaynak:
        for ornek in kaynak:
            state = canli.ornek(ornek.acc, ornek.gyro, ornek.mag)

Komut satırı (ortak CSV biçiminde kayıt ve zamanlama özeti):
    python3 spi_reader.py --kaynak icm --sure 60 --cikti kayit.csv
    python3 spi_reader.py --kaynak csv --csv girdi.csv --sure 10 --cikti kayit.csv
    python3 spi_reader.py ... --enjekte gyro:noise --enjekte-baslangic 4 --enjekte-bitis 7
    python3 spi_reader.py ... --enjekte mag:magdist            (enjeksiyonlu kayıtta kayit.olaylar.json da yazılır)
"""
import argparse
import ctypes
import json
import os
import pathlib
import signal
import struct
import sys
import time
from typing import NamedTuple

import numpy as np

from preprocessing import CALIB_SAMPLES, CSV_HEADER, FS, WINDOW, load_csv, mag_baseline_norm

# Arıza genlikleri eğitimdeki tanımdan alınır (tek kaynak); training/ yalnızca numpy ister.
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "training"))
from faults import FAULT_AMPLITUDES, MAGDIST_AMPLITUDE  # noqa: E402

# ---------------------------------------------------------------- AYARLAR
SPI_AYGIT = "/dev/spidev0.3"      # T3 Gemstone O1 üzerinde doğrulandı
SPI_HIZ_HZ = 1_000_000            # ICM-20948 üst sınırı 7 MHz
IVME_ARALIGI_G = 16               # 2, 4, 8, 16
JIROSKOP_ARALIGI_DPS = 2000       # 250, 500, 1000, 2000
DLPF_AYARI = 3                    # alçak geçiren süzgeç: ivme 50,4 Hz, jiroskop 51,2 Hz (-3 dB)
ORNEKLEME_BOLENI = 4              # çip içi örnekleme: 1125 / (1 + 4) = 225 Hz
MAG_ISARET = (1.0, -1.0, -1.0)    # AK09916 eksenleri -> ivme/jiroskop eksenleri (y ve z ters)
ISINMA_S = 2.0                    # sıfırlamadan sonra z ivmesinin oturması için beklenen süre
# ------------------------------------------------------------------------

PERIYOT_S = 1.0 / FS
STANDART_G = 9.80665


class Ornek(NamedTuple):
    timestamp_ms: float
    acc: np.ndarray     # m/s^2
    gyro: np.ndarray    # rad/s
    mag: np.ndarray     # uT, okunamadıysa NaN


def _bekle(hedef):
    """perf_counter cinsinden hedef ana kadar bekler."""
    while True:
        kalan = hedef - time.perf_counter()
        if kalan <= 0:
            return
        # Windows'ta kısa sleep ~15 ms sürebildiği için orada yoklayarak beklenir (yalnızca geliştirme).
        time.sleep(0 if os.name == "nt" else kalan)


class SensorSource:
    """Ortak kaynak arayüzü. with bloğu ile ya da ac()/kapat() ile kullanılır."""

    mag_durumu = "bilinmiyor"

    def ac(self):
        """Kaynağı hazırlar."""

    def oku(self):
        """Sıradaki örneğin zamanını bekler ve Ornek döndürür; kaynak bittiyse None."""
        raise NotImplementedError

    def kapat(self):
        """Kaynağı bırakır; birden çok kez çağrılabilir."""

    def __enter__(self):
        self.ac()
        return self

    def __exit__(self, *a):
        self.kapat()

    def __iter__(self):
        while (ornek := self.oku()) is not None:
            yield ornek


class CsvReplaySource(SensorSource):
    """Ortak biçimdeki (preprocessing.CSV_HEADER) bir CSV kaydını 100 Hz'de gerçek zamanlıymış gibi oynatır.

    timestamp_ms dosyadan değil, örneğin gerçekten verildiği andan gelir. Tüketici geç kalırsa
    örnek atlanmaz, gecikme kapanana kadar beklemeden verilir.
    gercek_zaman=False ise beklenmez ve timestamp_ms tam 10 ms aralıklı üretilir (hızlı deneme için)."""

    def __init__(self, yol, gercek_zaman=True):
        self.yol = yol
        self.gercek_zaman = gercek_zaman

    def ac(self):
        _, self._acc, self._gyro, self._mag = load_csv(self.yol)
        self._i = 0
        self._t0 = None
        self.mag_durumu = "kayıttan" if np.isfinite(self._mag).all() else "kayıtta eksik örnek var (NaN)"

    def oku(self):
        i = self._i
        if i >= len(self._acc):
            return None
        self._i += 1
        if not self.gercek_zaman:
            return Ornek(i * PERIYOT_S * 1000.0, self._acc[i].copy(), self._gyro[i].copy(), self._mag[i].copy())
        if self._t0 is None:
            self._t0 = time.perf_counter()
        _bekle(self._t0 + i * PERIYOT_S)
        t_ms = 0.0 if i == 0 else (time.perf_counter() - self._t0) * 1000.0
        return Ornek(t_ms, self._acc[i].copy(), self._gyro[i].copy(), self._mag[i].copy())


# ---------------------------------------------------------------- ICM-20948
class _Spi:
    """Linux spidev aygıtına doğrudan ioctl ile tam çift yönlü aktarım."""

    RD_MODE = 0x80016B01      # _IOR('k', 1, u8)
    WR_MODE = 0x40016B01      # _IOW('k', 1, u8)
    MESSAGE_1 = 0x40206B00    # _IOW('k', 0, struct spi_ioc_transfer[1]), 32 bayt

    def __init__(self, yol, hiz):
        import fcntl      # yalnızca Linux'ta vardır; CSV kaynağı diğer sistemlerde de çalışsın
        self._ioctl = fcntl.ioctl
        self._hiz = hiz
        self._fd = os.open(yol, os.O_RDWR)
        try:
            # ICM-20948 SPI kip 0 ve 3'ü destekler; aygıt zaten bunlardan birindeyse kipe dokunulmaz.
            kip = bytearray(1)
            self._ioctl(self._fd, self.RD_MODE, kip)
            if kip[0] & 3 not in (0, 3):
                self._ioctl(self._fd, self.WR_MODE, bytes([kip[0] & ~3]))
        except BaseException:
            self.kapat()
            raise

    def aktar(self, gonder):
        n = len(gonder)
        tx = ctypes.create_string_buffer(bytes(gonder), n)
        rx = ctypes.create_string_buffer(n)
        # tx_buf, rx_buf, len, speed_hz, delay_usecs, bits_per_word, cs_change, tx_nbits, rx_nbits, word_delay, pad
        mesaj = struct.pack("=QQIIHBBBBBB", ctypes.addressof(tx), ctypes.addressof(rx),
                            n, self._hiz, 0, 8, 0, 0, 0, 0, 0)
        self._ioctl(self._fd, self.MESSAGE_1, mesaj)
        return rx.raw

    def kapat(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


# Register'lar (bank, adres)
WHO_AM_I = (0, 0x00)
USER_CTRL = (0, 0x03)
LP_CONFIG = (0, 0x05)
PWR_MGMT_1 = (0, 0x06)
PWR_MGMT_2 = (0, 0x07)            # yalnızca okunur
I2C_MST_STATUS = (0, 0x17)
ACCEL_XOUT_H = (0, 0x2D)          # ardışık: ivme 6, jiroskop 6, sıcaklık 2, EXT_SLV_SENS_DATA (0x3B) 9 bayt
GYRO_SMPLRT_DIV = (2, 0x00)
GYRO_CONFIG_1 = (2, 0x01)
ACCEL_SMPLRT_DIV_1 = (2, 0x10)
ACCEL_SMPLRT_DIV_2 = (2, 0x11)
ACCEL_CONFIG = (2, 0x14)
I2C_MST_ODR_CONFIG = (3, 0x00)
I2C_MST_CTRL = (3, 0x01)
I2C_SLV0_ADDR = (3, 0x03)
I2C_SLV0_REG = (3, 0x04)
I2C_SLV0_CTRL = (3, 0x05)
I2C_SLV4_ADDR = (3, 0x13)
I2C_SLV4_REG = (3, 0x14)
I2C_SLV4_CTRL = (3, 0x15)
I2C_SLV4_DO = (3, 0x16)
I2C_SLV4_DI = (3, 0x17)
REG_BANK_SEL = 0x7F               # her bankta aynı adres

WHO_AM_I_DEGERI = 0xEA
PWR_MGMT_1_VARSAYILAN = 0x41      # sıfırlama sonrası: uykuda, otomatik saat

AK_ADRES = 0x0C
AK_WIA2, AK_WIA2_DEGERI = 0x01, 0x09
AK_ST1, AK_CNTL2, AK_CNTL3 = 0x10, 0x31, 0x32
AK_SUREKLI_100HZ = 0x08
AK_UT_LSB = 0.15


class _MagHatasi(Exception):
    pass


def taban_norm(mag_ilk):
    """Açılış kalibrasyonu: ||m0||. Hiç geçerli manyetometre örneği yoksa NaN (mag sağlıksız sayılır).

    Okunamayan örneklerin nasıl ele alınacağına preprocessing.mag_baseline_norm karar verir; o,
    geçerli örnek bulamazsa ValueError verebilir."""
    try:
        return mag_baseline_norm(np.asarray(mag_ilk, dtype=np.float64))
    except ValueError:
        return float("nan")


class Icm20948Source(SensorSource):
    """ICM-20948 ivme + jiroskop ve çipin dahili I2C master'ı üzerinden AK09916 manyetometre.

    Manyetometre açılamazsa ivme ve jiroskop yine akar: mag NaN olur, mag_durumu nedeni yazar.
    kapat() sensörü DEVICE_RESET ile varsayılan ayarlarına döndürür (kart paylaşımlıdır)."""

    def __init__(self, aygit=SPI_AYGIT, hiz=SPI_HIZ_HZ):
        self.aygit = aygit
        self.hiz = hiz
        self.atlanan = 0            # zamanında okunamayan örnek sayısı
        self._spi = None
        self._kimlik_tamam = False
        self._mag_acik = False
        self._ivme_olcek = IVME_ARALIGI_G / 32768.0 * STANDART_G
        # Veri sayfası duyarlılıkları: 131, 65.5, 32.8, 16.4 LSB/(derece/s)
        self._jiro_olcek = np.deg2rad(1.0 / {250: 131.0, 500: 65.5, 1000: 32.8, 2000: 16.4}[JIROSKOP_ARALIGI_DPS])

    # --- register erişimi
    def _spi_ac(self):
        return _Spi(self.aygit, self.hiz)

    def _bank_sec(self, bank):
        if bank != self._bank:
            self._spi.aktar([REG_BANK_SEL, bank << 4])
            self._bank = bank

    def _yaz(self, reg, deger, dogrula=True):
        self._bank_sec(reg[0])
        self._spi.aktar([reg[1], deger])
        if dogrula:
            okunan = self._oku_reg(reg)
            if okunan != deger:
                raise OSError(f"Bank {reg[0]} register 0x{reg[1]:02X}: 0x{deger:02X} yazıldı, 0x{okunan:02X} okundu")

    def _oku_blok(self, reg, n):
        self._bank_sec(reg[0])
        return self._spi.aktar([0x80 | reg[1]] + [0] * n)[1:]

    def _oku_reg(self, reg):
        return self._oku_blok(reg, 1)[0]

    # --- açılış ve kapanış
    def ac(self):
        self._bank = 0
        self._son = None
        self._t0 = None
        self._mag_nack = 0
        try:
            self._spi = self._spi_ac()
        except OSError as e:
            raise OSError(f"SPI aygıtı açılamadı: {self.aygit} ({e.strerror}). "
                          "Yol doğru mu, yetki var mı (sudo)?") from e
        try:
            self._kimlik_kontrol()
            self._sifirla()
            self._yapilandir()
            self._mag_baslat()
            # Kartta ölçüldü: sıfırlamadan sonraki ilk ~2 s'de z ivmesi ~0,16 m/s^2 kayarak oturuyor.
            # Bu süre açılış kalibrasyonuna (ilk 200 örnek) karışmasın diye örnek verilmeden beklenir.
            time.sleep(ISINMA_S)
        except BaseException:
            self.kapat()
            raise

    def _kimlik_kontrol(self):
        # Doğru aygıt olduğu anlaşılmadan hiçbir register'a yazılmaz. Tek istisna: REG_BANK_SEL geçerli
        # bir ICM-20948 bank değeri (1, 2, 3) gösteriyorsa bank 0 seçilip kimlik bir kez daha okunur.
        # Okuma yarıda kesilirse (ör. süreç öldürülürse) sensör bank 3'te kalır ve sonraki açılış
        # WHO_AM_I yerine başka bir register'ı okur; kartta bu durum görüldü.
        kimlik = self._oku_reg(WHO_AM_I)
        if kimlik != WHO_AM_I_DEGERI:
            bank = self._spi.aktar([0x80 | REG_BANK_SEL, 0])[1]
            if bank in (0x10, 0x20, 0x30):
                self._spi.aktar([REG_BANK_SEL, 0x00])
                self._bank = 0
                kimlik = self._oku_reg(WHO_AM_I)
        if kimlik != WHO_AM_I_DEGERI:
            bank = self._spi.aktar([0x80 | REG_BANK_SEL, 0])[1]
            raise OSError(
                f"{self.aygit}: WHO_AM_I 0x{kimlik:02X} okundu, beklenen 0x{WHO_AM_I_DEGERI:02X} (ICM-20948). "
                f"REG_BANK_SEL = 0x{bank:02X}. 0x00 ya da 0xFF genellikle yanlış aygıt yolu veya yanıt vermeyen "
                "hat demektir.")
        self._kimlik_tamam = True

    def _sifirla(self):
        """DEVICE_RESET: bütün ICM-20948 register'ları varsayılana döner (bank 0, uyku)."""
        self._yaz(PWR_MGMT_1, 0x80, dogrula=False)
        time.sleep(0.1)
        self._bank = 0
        durum = self._oku_reg(PWR_MGMT_1)
        if durum != PWR_MGMT_1_VARSAYILAN:
            raise OSError(f"DEVICE_RESET sonrası PWR_MGMT_1 0x{durum:02X}, beklenen 0x{PWR_MGMT_1_VARSAYILAN:02X}")

    def _yapilandir(self):
        self._yaz(PWR_MGMT_1, 0x01)                     # uykudan çık, en iyi saat kaynağı
        time.sleep(0.05)                                # jiroskop açılış süresi ~35 ms
        kapali = self._oku_reg(PWR_MGMT_2)
        if kapali:
            raise OSError(f"PWR_MGMT_2 0x{kapali:02X}: sıfırlamaya rağmen bazı eksenler kapalı")
        # I2C_MST_CYCLE (0x40) sıfırlama varsayılanıdır ve açık kalmalıdır: kartta 0x00 ile dahili
        # I2C master hiçbir aktarımı tamamlamadı. İvme ve jiroskop sürekli kipte kalır.
        self._yaz(LP_CONFIG, 0x40)
        self._yaz(USER_CTRL, 0x10)                      # çipin I2C uydu arayüzü kapalı, yalnızca SPI
        ivme_fs = {2: 0, 4: 1, 8: 2, 16: 3}[IVME_ARALIGI_G]
        jiro_fs = {250: 0, 500: 1, 1000: 2, 2000: 3}[JIROSKOP_ARALIGI_DPS]
        self._yaz(GYRO_SMPLRT_DIV, ORNEKLEME_BOLENI)
        self._yaz(GYRO_CONFIG_1, DLPF_AYARI << 3 | jiro_fs << 1 | 1)
        self._yaz(ACCEL_SMPLRT_DIV_1, 0x00)
        self._yaz(ACCEL_SMPLRT_DIV_2, ORNEKLEME_BOLENI)
        self._yaz(ACCEL_CONFIG, DLPF_AYARI << 3 | ivme_fs << 1 | 1)
        time.sleep(0.1)                                 # süzgeçlerin oturması

    def kapat(self):
        if self._spi is None:
            return
        try:
            if self._kimlik_tamam:
                if self._mag_acik:
                    # DEVICE_RESET AK09916'yı kapsamaz; o da kendi varsayılanına (ölçüm kapalı) döndürülür.
                    try:
                        self._ak_yaz(AK_CNTL3, 0x01)
                    except (_MagHatasi, OSError) as e:
                        print(f"UYARI: AK09916 sıfırlanamadı: {e}", file=sys.stderr)
                self._sifirla()
        finally:
            self._spi.kapat()
            self._spi = None
            self._kimlik_tamam = False
            self._mag_acik = False

    # --- manyetometre (AK09916, dahili I2C master)
    def _slv4(self, adres, reg, deger=None):
        """Tek baytlık AK09916 aktarımı; deger None ise okuma."""
        self._yaz(I2C_SLV4_ADDR, adres)
        self._yaz(I2C_SLV4_REG, reg)
        if deger is not None:
            self._yaz(I2C_SLV4_DO, deger)
        self._oku_reg(I2C_MST_STATUS)                   # eski durum bitlerini temizle (okuyunca silinir)
        self._yaz(I2C_SLV4_CTRL, 0x80, dogrula=False)   # EN; aktarım bitince kendiliğinden silinir
        son = time.perf_counter() + 0.1
        while time.perf_counter() < son:
            durum = self._oku_reg(I2C_MST_STATUS)
            if durum & 0x10:
                raise _MagHatasi(f"AK09916 yanıt vermedi (NACK, register 0x{reg:02X})")
            if durum & 0x40:
                return self._oku_reg(I2C_SLV4_DI) if deger is None else None
            time.sleep(0.001)
        raise _MagHatasi(f"dahili I2C aktarımı zaman aşımına uğradı (register 0x{reg:02X})")

    def _ak_oku(self, reg):
        return self._slv4(0x80 | AK_ADRES, reg)

    def _ak_yaz(self, reg, deger):
        self._slv4(AK_ADRES, reg, deger)

    def _mag_baslat(self):
        for deneme in range(3):
            try:
                self._mag_kur()
                self._mag_acik = True
                self.mag_durumu = "çalışıyor"
                return
            except (_MagHatasi, OSError) as e:
                hata = e
                # I2C_MST_RST: yarım kalmış aktarımda takılan master'ı sıfırlar (kendiliğinden silinir)
                self._yaz(USER_CTRL, 0x12, dogrula=False)
                time.sleep(0.01)
        self._yaz(I2C_SLV0_CTRL, 0x00)
        self._yaz(USER_CTRL, 0x10)                      # master kapalı; ivme ve jiroskop etkilenmez
        self.mag_durumu = f"okunamıyor: {hata}"

    def _mag_kur(self):
        self._yaz(I2C_MST_CTRL, 0x17)                   # 345,6 kHz, okumalar arasında STOP
        self._yaz(I2C_MST_ODR_CONFIG, 0x02)             # master hızı 1100 / 2^2 = 275 Hz
        self._yaz(USER_CTRL, 0x30)                      # I2C_MST_EN | I2C_IF_DIS
        time.sleep(0.01)
        kimlik = self._ak_oku(AK_WIA2)
        if kimlik != AK_WIA2_DEGERI:
            raise _MagHatasi(f"AK09916 kimliği 0x{kimlik:02X}, beklenen 0x{AK_WIA2_DEGERI:02X}")
        self._ak_yaz(AK_CNTL3, 0x01)                    # yazılımsal sıfırlama
        time.sleep(0.01)
        self._ak_yaz(AK_CNTL2, AK_SUREKLI_100HZ)
        kip = self._ak_oku(AK_CNTL2)
        if kip != AK_SUREKLI_100HZ:
            raise _MagHatasi(f"AK09916 100 Hz kipine geçmedi (CNTL2 = 0x{kip:02X})")
        # SLV0: her çip içi örneklemede ST1..ST2 (9 bayt) EXT_SLV_SENS_DATA'ya kopyalanır.
        # ST2 de okunmalıdır, yoksa AK09916 veri register'larını güncellemez.
        self._yaz(I2C_SLV0_ADDR, 0x80 | AK_ADRES)
        self._yaz(I2C_SLV0_REG, AK_ST1)
        self._yaz(I2C_SLV0_CTRL, 0x80 | 9)
        for _ in range(60):                             # ilk gerçek ölçüm (DRDY) görünene kadar
            time.sleep(0.005)
            if self._oku_blok(ACCEL_XOUT_H, 23)[14] & 0x01:
                return
        raise _MagHatasi("AK09916 ölçüm üretmiyor (DRDY gelmedi)")

    # --- örnek okuma
    def oku(self):
        simdi = time.perf_counter()
        if self._son is None:
            self._son = self._t0 = simdi
        else:
            self._son += PERIYOT_S
            gec = int((simdi - self._son) / PERIYOT_S)
            if gec > 0:                                 # geç kalındı: aynı veriyi arka arkaya okuma, atla
                self.atlanan += gec
                self._son += gec * PERIYOT_S
            _bekle(self._son)

        t = time.perf_counter()
        if self._t0 == self._son:
            self._t0 = t                                # ilk örnek 0 ms
        ham = self._oku_blok(ACCEL_XOUT_H, 23)
        if ham[:12] in (b"\x00" * 12, b"\xff" * 12):
            raise OSError("Sensör veri üretmiyor (bütün baytlar aynı): SPI hattı koptu ya da "
                          "sensörü başka bir süreç sıfırladı")
        v = struct.unpack(">6h", ham[:12])
        acc = np.array(v[:3], dtype=np.float64) * self._ivme_olcek
        gyro = np.array(v[3:], dtype=np.float64) * self._jiro_olcek
        return Ornek((t - self._t0) * 1000.0, acc, gyro, self._mag_coz(ham[14:]))

    def _mag_coz(self, ham):
        """ST1, HX, HY, HZ (küçük uçlu), TMPS, ST2 -> uT, ivme/jiroskop eksenlerinde."""
        if not self._mag_acik:
            return np.full(3, np.nan)
        if self._oku_reg(I2C_MST_STATUS) & 0x01:        # SLV0_NACK
            self._mag_nack += 1
            self.mag_durumu = f"okunamıyor: AK09916 yanıt vermiyor (art arda {self._mag_nack} örnek)"
            return np.full(3, np.nan)
        self._mag_nack = 0
        if ham[8] & 0x08:                               # ST2.HOFL: ölçüm aralığı aşıldı, değer geçersiz
            self.mag_durumu = "geçersiz: manyetik alan ölçüm aralığını aşıyor"
            return np.full(3, np.nan)
        self.mag_durumu = "çalışıyor"
        return np.array(struct.unpack("<3h", ham[1:7]), dtype=np.float64) * AK_UT_LSB * MAG_ISARET


# ---------------------------------------------------------------- YAZILIMSAL ARIZA
# Türler ve genlik aralıkları training/faults.py'den gelir (FAULT_AMPLITUDES, MAGDIST_AMPLITUDE).
# drift: sapmanın vektör normu; noise: eksen başına standart sapma; magdist: ek alanın tepe normu.
# mag genlikleri ||m0|| katıdır (faults.py normalize kanallarda çalışır), burada uT'ye çevrilir.
ARIZA_TURLERI = ("freeze", "zero", "drift", "noise", "magdist")     # magdist yalnızca mag


def genlik_araligi(grup, tur):
    """(alt, üst) ya da tür genlik almıyorsa None."""
    if tur == "magdist":
        return MAGDIST_AMPLITUDE["amp"]
    return FAULT_AMPLITUDES[tur][grup] if tur in FAULT_AMPLITUDES else None


class InjectedSource(SensorSource):
    """Başka bir kaynağı sarar ve seçilen sensör grubuna YAZILIMSAL arıza uygular.

    Sensöre hiçbir şey yazılmaz; yalnızca okunan örnek değiştirilir. Türler:
      freeze  açıldığı andaki örnekte donar
      zero    sıfıra düşer
      drift   rastgele yönde WINDOW örnekte doğrusal artan sapma, sonra sabit sapma
      noise   gürültü patlaması
      magdist mıknatıs yaklaşması (yalnızca mag): sabit yönlü ek alan, karesel yükselip tepe değerde kalır
    Aynı anda tek grup arızalanır. Açılış kalibrasyonu (ilk 200 örnek) bitmeden enjeksiyon açılamaz."""

    def __init__(self, kaynak, seed=None):
        self.kaynak = kaynak
        self.m0_norm = None
        self._rng = np.random.default_rng(seed)
        self._etkin = None
        self._mag_ilk = []

    @property
    def mag_durumu(self):
        return self.kaynak.mag_durumu

    @property
    def enjeksiyon(self):
        """Ekranda gösterilecek durum: {"etkin", "grup", "tur", "genlik", "etiket"}."""
        e = self._etkin
        if e is None:
            return {"etkin": False, "grup": None, "tur": None, "genlik": None, "yukselme": None,
                    "etiket": None}
        return {"etkin": True, "grup": e["grup"], "tur": e["tur"], "genlik": e["genlik"],
                "yukselme": e["yukselme"], "etiket": "yazılımsal enjeksiyon"}

    def enjeksiyon_ac(self, grup, tur, genlik=None):
        """grup: acc | gyro | mag. genlik drift/noise/magdist içindir (acc m/s^2, gyro rad/s, mag ||m0|| katı);
        verilmezse faults.py aralığından rastgele seçilir."""
        if grup not in ("acc", "gyro", "mag") or tur not in ARIZA_TURLERI:
            raise ValueError(f"Bilinmeyen arıza: {grup}:{tur}")
        if tur == "magdist" and grup != "mag":
            raise ValueError("magdist yalnızca mag grubuna uygulanır")
        if self.m0_norm is None:
            raise RuntimeError(f"Enjeksiyon açılış kalibrasyonundan (ilk {CALIB_SAMPLES} örnek) sonra açılabilir")
        if grup == "mag" and not np.isfinite(self.m0_norm):
            raise RuntimeError(f"Manyetometreye enjeksiyon yapılamaz, ||m0|| yok ({self.mag_durumu})")
        aralik = genlik_araligi(grup, tur)
        if aralik is not None:
            alt, ust = aralik
            genlik = float(self._rng.uniform(alt, ust)) if genlik is None else float(genlik)
            if not alt <= genlik <= ust:
                raise ValueError(f"{grup}:{tur} genliği {alt}-{ust} aralığında olmalı")
        elif genlik is not None:
            raise ValueError(f"{tur} için genlik verilmez")
        yon = self._rng.normal(size=3)
        yukselme = float(self._rng.uniform(*MAGDIST_AMPLITUDE["rise"])) if tur == "magdist" else None
        # Tek atama: başka iş parçacığından (ör. klavye) açılıp kapatılması güvenlidir.
        self._etkin = {"grup": grup, "tur": tur, "genlik": genlik, "yon": yon / np.linalg.norm(yon),
                       "yukselme": yukselme, "n": 0, "donan": None}

    def enjeksiyon_kapat(self):
        self._etkin = None

    def ac(self):
        self.kaynak.ac()
        self._etkin, self.m0_norm, self._mag_ilk = None, None, []

    def kapat(self):
        self.kaynak.kapat()

    def oku(self):
        ornek = self.kaynak.oku()
        if ornek is None:
            return None
        if self.m0_norm is None:
            self._mag_ilk.append(ornek.mag)
            if len(self._mag_ilk) == CALIB_SAMPLES:
                self.m0_norm = taban_norm(self._mag_ilk)
        e = self._etkin
        return ornek if e is None else ornek._replace(**{e["grup"]: self._boz(e, getattr(ornek, e["grup"]))})

    def _boz(self, e, v):
        tur, n = e["tur"], e["n"]
        e["n"] += 1
        if tur == "freeze":
            if e["donan"] is None:
                e["donan"] = v.copy()
            return e["donan"].copy()
        if tur == "zero":
            return np.zeros(3)
        genlik = e["genlik"] * (self.m0_norm if e["grup"] == "mag" else 1.0)
        rampa = min(1.0, n / (WINDOW - 1))
        if tur == "drift":
            return v + e["yon"] * genlik * rampa
        if tur == "magdist":
            return v + e["yon"] * genlik * min(1.0, rampa * e["yukselme"]) ** 2
        return v + self._rng.normal(0.0, genlik, 3)


# ---------------------------------------------------------------- KOMUT SATIRI
def zamanlama_ozeti(t_ms):
    """Örnekler arası sürenin ortalaması, standart sapması ve 10 ms'den en büyük sapması (ms)."""
    dt = np.diff(t_ms)
    return float(dt.mean()), float(dt.std()), float(np.abs(dt - PERIYOT_S * 1000.0).max())


def olay_dosyasi(yol):
    """kayit.csv -> kayit.olaylar.json"""
    return str(pathlib.Path(yol).with_suffix(".olaylar.json"))


def _olay_baslat(kaynak, ilk_ornek):
    e, m0 = kaynak.enjeksiyon, kaynak.m0_norm
    # Tam genliğe kaç örnekte ulaşılır: drift WINDOW, magdist yükselme hızına göre; diğerlerinde rampa yok.
    rampa = {"drift": WINDOW, "magdist": int(np.ceil((WINDOW - 1) / e["yukselme"])) + 1 if e["yukselme"] else None}
    return {"grup": e["grup"], "tur": e["tur"], "genlik": e["genlik"], "yukselme": e["yukselme"],
            "etiket": e["etiket"], "ilk_ornek": ilk_ornek, "son_ornek": None, "baslangic_s": None, "bitis_s": None,
            "rampa_ornek": rampa.get(e["tur"]), "m0_norm_ut": m0 if np.isfinite(m0) else None}


def kaydet(kaynak, sure_s, yol, enjekte=None, baslangic=None, bitis=None):
    """Açık kaynağı sure_s boyunca yol'a yazar; (N,10) diziyi döndürür.

    Enjeksiyon varsa arızalı örnek aralığı ve genlik, kaydın yanına olay dosyası olarak yazılır."""
    satirlar = []
    olay = None
    with open(yol, "x", encoding="utf-8", newline="\n") as f:      # var olan kaydın üzerine yazmaz
        f.write(CSV_HEADER + "\n")
        try:
            while len(satirlar) < round(sure_s * FS):
                if enjekte and len(satirlar) == round(baslangic * FS):
                    try:
                        kaynak.enjeksiyon_ac(*enjekte)
                    except RuntimeError as e:           # ör. manyetometre okunamıyorken mag enjeksiyonu
                        print(f"UYARI: enjeksiyon açılamadı, kayıt enjeksiyonsuz sürüyor: {e}", file=sys.stderr)
                        enjekte = None
                        continue
                    print(f"{baslangic:.2f} s: yazılımsal enjeksiyon açıldı: {kaynak.enjeksiyon}")
                    olay = _olay_baslat(kaynak, len(satirlar))
                acik = olay is not None and olay["son_ornek"] is None
                if acik and bitis is not None and len(satirlar) == round(bitis * FS):
                    kaynak.enjeksiyon_kapat()
                    print(f"{bitis:.2f} s: yazılımsal enjeksiyon kapatıldı")
                    olay["son_ornek"] = len(satirlar) - 1
                ornek = kaynak.oku()
                if ornek is None:
                    print("Kaynak, istenen süre dolmadan bitti.")
                    break
                satir = (ornek.timestamp_ms, *ornek.acc, *ornek.gyro, *ornek.mag)
                f.write(",".join(f"{v:.6f}" for v in satir) + "\n")
                satirlar.append(satir)
        except KeyboardInterrupt:
            print("\nKayıt kullanıcı tarafından durduruldu.")
    if olay and olay["ilk_ornek"] < len(satirlar):
        if olay["son_ornek"] is None:                   # enjeksiyon kaydın sonuna kadar sürdü
            olay["son_ornek"] = len(satirlar) - 1
        # Saniyeler kayıt başından, kayıttaki timestamp_ms'ten (ilk ve son arızalı örnek)
        olay["baslangic_s"] = round(satirlar[olay["ilk_ornek"]][0] / 1000.0, 4)
        olay["bitis_s"] = round(satirlar[olay["son_ornek"]][0] / 1000.0, 4)
        with open(olay_dosyasi(yol), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"kayit": os.path.basename(yol), "ornekleme_hz": FS, "ornek_sayisi": len(satirlar),
                       "olaylar": [olay]}, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"Olay dosyası -> {olay_dosyasi(yol)}")
    return np.array(satirlar, dtype=np.float64).reshape(-1, 10)


def _sinyalle_cik(*_):
    sys.exit("Süreç sonlandırıldı; sensör varsayılan ayarlarına döndürüldü.")


def main():
    p = argparse.ArgumentParser(description="Seçilen sensör kaynağını ortak CSV biçiminde kaydeder")
    p.add_argument("--kaynak", choices=("icm", "csv"), required=True)
    p.add_argument("--csv", help="--kaynak csv için oynatılacak kayıt")
    p.add_argument("--aygit", default=SPI_AYGIT, help=f"--kaynak icm için SPI aygıtı (varsayılan {SPI_AYGIT})")
    p.add_argument("--sure", type=float, required=True, help="kayıt süresi (s)")
    p.add_argument("--cikti", required=True, help="yazılacak CSV; var olan dosyanın üzerine yazılmaz")
    p.add_argument("--enjekte", metavar="GRUP:TUR",
                   help=f"yazılımsal arıza; GRUP acc|gyro|mag, TUR {'|'.join(ARIZA_TURLERI)}")
    p.add_argument("--enjekte-baslangic", type=float, default=CALIB_SAMPLES / FS, help="s (varsayılan 2)")
    p.add_argument("--enjekte-bitis", type=float, help="s (varsayılan: kaydın sonu)")
    a = p.parse_args()
    if a.kaynak == "csv" and not a.csv:
        p.error("--kaynak csv için --csv gerekli")
    enjekte = None
    if a.enjekte:
        enjekte = tuple(a.enjekte.split(":"))
        if (len(enjekte) != 2 or enjekte[0] not in ("acc", "gyro", "mag") or enjekte[1] not in ARIZA_TURLERI
                or (enjekte[1] == "magdist" and enjekte[0] != "mag")):
            p.error(f"geçersiz --enjekte: {a.enjekte}")
        if a.enjekte_baslangic < CALIB_SAMPLES / FS:
            p.error("--enjekte-baslangic açılış kalibrasyonundan (2 s) önce olamaz")

    # SSH koparsa (SIGHUP) ya da süreç sonlandırılırsa da sensör sıfırlanarak kapansın.
    for ad in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, ad):
            signal.signal(getattr(signal, ad), _sinyalle_cik)

    kaynak = CsvReplaySource(a.csv) if a.kaynak == "csv" else Icm20948Source(a.aygit)
    if enjekte:
        kaynak = InjectedSource(kaynak)
    try:
        with kaynak:
            print(f"Manyetometre: {kaynak.mag_durumu}")
            d = kaydet(kaynak, a.sure, a.cikti, enjekte, a.enjekte_baslangic, a.enjekte_bitis)
            print(f"Manyetometre (kayıt sonunda): {kaynak.mag_durumu}")
    except (OSError, ValueError) as e:
        sys.exit(f"HATA: {e}")

    print(f"{len(d)} örnek -> {a.cikti}")
    if len(d) < 2:
        return
    ort, std, sapma = zamanlama_ozeti(d[:, 0])
    print(f"Örnekler arası süre: ortalama {ort:.3f} ms, standart sapma {std:.3f} ms, "
          f"10 ms'den en büyük sapma {sapma:.3f} ms")
    if isinstance(kaynak, InjectedSource):
        kaynak = kaynak.kaynak
    if isinstance(kaynak, Icm20948Source):
        print(f"Geç kalındığı için atlanan örnek: {kaynak.atlanan}")
    print(f"Manyetometresi eksik örnek: {int(np.isnan(d[:, 7:10]).any(axis=1).sum())}")
    print("Kanal ortalamaları: " + ", ".join(f"{ad} {v:.3f}" for ad, v in
                                             zip(CSV_HEADER.split(",")[1:], d[:, 1:].mean(axis=0))))


if __name__ == "__main__":
    main()
