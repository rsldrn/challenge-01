"""
Canlı Neural FDIR döngüsü: sensör kaynağı -> FDIR motoru -> terminal konsolu.

Kaynak, kart üzerindeki ICM-20948 (--kaynak icm) ya da 100 Hz'de oynatılan bir kayıttır
(--kaynak csv). Arıza, sensöre dokunmadan YAZILIMLA enjekte edilir ve ekranın alt satırında
her zaman "YAZILIMSAL ENJEKSİYON" olarak gösterilir.

Kullanım:
    sudo python3 src/live_demo.py --kaynak icm
    python3 src/live_demo.py --kaynak csv --csv kayit.csv
    python3 src/live_demo.py --kaynak icm --senaryo "6:gyro:noise,14:kapat,16:sifirla,20:mag:zero,28:kapat"

Tuşlar (terminalden çalıştırıldığında):
    1 2 3   grup seç: ivme, jiroskop, manyetometre
    f z d n seçili gruba arıza: donma, sıfır, sapma, gürültü        m  manyetik bozulma (mag)
    x       enjeksiyonu kapat          r  arıza kilidini sıfırla          q  çık

--senaryo aynı işleri zamanla yapar (kesintisiz çekim için): virgülle ayrılmış "saniye:işlem";
işlem "grup:tür" (isteğe bağlı ":genlik"), "kapat" ya da "sifirla". Saniye ilk örnekten sayılır;
ilk 2 saniye açılış kalibrasyonudur, kart o sırada sabit durmalıdır.

Bitişte döngü süresi, atlanan örnek sayısı ve olayların zaman çizelgesi yazılır.
"""
import argparse
import multiprocessing
import os
import pathlib
import queue
import signal
import sys
import time

import numpy as np

from fdir_engine import CanliFdir, FdirMotoru
from preprocessing import CALIB_SAMPLES, FS
from spi_reader import SPI_AYGIT, CsvReplaySource, Icm20948Source, InjectedSource
from tui_console import Konsol

GRUP_TUSLARI = {"1": "acc", "2": "gyro", "3": "mag"}
TUR_TUSLARI = {"f": "freeze", "z": "zero", "d": "drift", "n": "noise", "m": "magdist"}
GRUP_ADI = {"acc": "İVME", "gyro": "JİROSKOP", "mag": "MANYETOMETRE"}
EKRAN_ADIMI = 10         # her 10 örnekte bir ekran güncellenir (10 Hz)


def _ekran_sureci(kuyruk, yenileme_hz, roll_ofset):
    """Ayrı süreçte çalışır ve konsolu çizer. Çizim kart işlemcisinde on milisaniyeler sürdüğü için
    sensör döngüsüyle aynı süreçte yapılırsa örnek kaçırılır."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)        # Ctrl+C'yi ana süreç karşılar ve ekranı kapatır
    ilk = kuyruk.get()                                  # açılış iletileri bitene kadar ekran açılmaz
    if ilk is None:
        return
    with Konsol(yenileme_hz=yenileme_hz, roll_ofset=roll_ofset) as konsol:
        konsol.guncelle(*ilk)
        while (mesaj := kuyruk.get()) is not None:
            konsol.guncelle(*mesaj)


class Ekran:
    """Konsolu ayrı süreçte çalıştırır; guncelle() beklemez, ekran yetişemezse kare atlanır."""

    def __init__(self, yenileme_hz=10, roll_ofset=0.0):
        self._kuyruk = multiprocessing.Queue(maxsize=4)
        self._surec = multiprocessing.Process(target=_ekran_sureci, args=(self._kuyruk, yenileme_hz, roll_ofset), daemon=True)
        self._surec.start()

    def guncelle(self, state, alt_bilgi):
        try:
            self._kuyruk.put_nowait((state, alt_bilgi))
        except queue.Full:
            pass

    def kapat(self):
        try:
            self._kuyruk.put(None, timeout=1.0)
        except queue.Full:
            pass
        self._surec.join(timeout=3.0)
        if self._surec.is_alive():
            self._surec.terminate()


def oncelik_yukselt():
    """Sensör döngüsüne gerçek zaman önceliği verir (root gerekir); verilemezse False döner."""
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(20))
        return True
    except (AttributeError, OSError):
        return False


class Klavye:
    """Engellemeyen tek tuş okuma. Terminal yoksa (ör. çıktı dosyaya yönlendirilmişse) tuş gelmez."""

    def __enter__(self):
        self._eski = None
        self._win = os.name == "nt"
        if not self._win and sys.stdin.isatty():
            import termios
            import tty
            self._termios = termios
            self._eski = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *a):
        if self._eski is not None:
            self._termios.tcsetattr(sys.stdin, self._termios.TCSADRAIN, self._eski)

    def tus(self):
        if self._win:
            import msvcrt
            return msvcrt.getwch().lower() if msvcrt.kbhit() else None
        if self._eski is None:
            return None
        import select
        return sys.stdin.read(1).lower() if select.select([sys.stdin], [], [], 0)[0] else None


def senaryo_coz(metin):
    """"6:gyro:noise,14:kapat" -> [(6.0, ("gyro", "noise", None)), (14.0, "kapat")], zamana göre sıralı."""
    adimlar = []
    for parca in filter(None, (p.strip() for p in (metin or "").split(","))):
        alan = parca.split(":")
        try:
            t = float(alan[0])
            if alan[1:] in (["kapat"], ["sifirla"]):
                adimlar.append((t, alan[1]))
            elif len(alan) in (3, 4) and alan[1] in GRUP_ADI and alan[2] in TUR_TUSLARI.values():
                adimlar.append((t, (alan[1], alan[2], float(alan[3]) if len(alan) == 4 else None)))
            else:
                raise ValueError
        except (ValueError, IndexError):
            raise ValueError(f"geçersiz senaryo adımı: {parca!r}") from None
    return sorted(adimlar, key=lambda a: a[0])


def model_yollari(a):
    """(model_a, model_b, artifacts_a, artifacts_b); artifacts klasörü yoksa None (CPU'da çalışır)."""
    kok = pathlib.Path(a.model_dizini)
    yollar = []
    for ad, verilen in (("model_a", a.model_a), ("model_b", a.model_b)):
        yollar.append(pathlib.Path(verilen) if verilen else kok / ad / "model.onnx")
    art = [y.parent / "artifacts" for y in yollar]
    eksik = [str(y) for y in yollar if not y.is_file()]
    if eksik:
        raise FileNotFoundError("model dosyası yok: " + ", ".join(eksik))
    return (str(yollar[0]), str(yollar[1]), *(str(k) if k.is_dir() else None for k in art))


class Dongu:
    """Kaynak, motor ve enjeksiyon durumunu bir arada tutar; tuş ve senaryo işlemleri buradan geçer."""

    def __init__(self, kaynak, motor, b_adim=1):
        self.kaynak, self.motor = kaynak, motor
        self.canli = CanliFdir(motor, b_adim=b_adim)
        self.grup = "gyro"
        self.olaylar = []            # (saniye, açıklama)
        self.t_s = 0.0
        self.mesaj = ""

    def _not(self, metin):
        self.olaylar.append((self.t_s, metin))
        self.mesaj = metin

    def enjekte(self, grup, tur, genlik=None):
        try:
            self.kaynak.enjeksiyon_ac(grup, tur, genlik)
        except (ValueError, RuntimeError) as e:
            self.mesaj = f"enjeksiyon açılamadı: {e}"
            return
        e = self.kaynak.enjeksiyon
        ek = "" if e["genlik"] is None else f" genlik {e['genlik']:.3g}"
        self._not(f"enjeksiyon açıldı: {grup}:{tur}{ek}")

    def kapat(self):
        if self.kaynak.enjeksiyon["etkin"]:
            self.kaynak.enjeksiyon_kapat()
            self._not("enjeksiyon kapatıldı")

    def sifirla(self):
        self.motor.sifirla()
        self._not("arıza kilidi sıfırlandı")

    def tus(self, t):
        """Tuşu işler; çıkış istenirse True döner."""
        if t == "q":
            return True
        if t in GRUP_TUSLARI:
            self.grup = GRUP_TUSLARI[t]
            self.mesaj = f"seçili grup: {GRUP_ADI[self.grup]}"
        elif t in TUR_TUSLARI:
            self.enjekte("mag" if t == "m" else self.grup, TUR_TUSLARI[t])
        elif t == "x":
            self.kapat()
        elif t == "r":
            self.sifirla()
        return False

    def adim(self, islem):
        if islem == "kapat":
            self.kapat()
        elif islem == "sifirla":
            self.sifirla()
        else:
            self.enjekte(*islem)

    def alt_bilgi(self, n):
        e = self.kaynak.enjeksiyon
        if n < CALIB_SAMPLES:
            durum = f"AÇILIŞ KALİBRASYONU {n}/{CALIB_SAMPLES} — kartı sabit tutun"
        elif e["etkin"]:
            ek = "" if e["genlik"] is None else f" (genlik {e['genlik']:.3g})"
            durum = f"YAZILIMSAL ENJEKSİYON: {GRUP_ADI[e['grup']]} {e['tur']}{ek}"
        else:
            durum = "enjeksiyon yok"
        return (f"{self.t_s:6.1f} s  |  {durum}  |  grup [{GRUP_ADI[self.grup]}]  1/2/3 seç  f z d n m arıza  "
                f"x kapat  r sıfırla  q çık" + (f"\n{self.mesaj}" if self.mesaj else ""))


def calistir(a):
    yollar = model_yollari(a)
    ekran = Ekran(roll_ofset=a.roll_ofset)   # hızlandırıcı ve sensör açılmadan önce ayrılır; ilk kareye kadar bekler
    try:
        return _dongu(a, yollar, ekran)
    finally:
        ekran.kapat()


def _dongu(a, yollar, konsol):
    taban = (CsvReplaySource(a.csv, gercek_zaman=not a.hizli) if a.kaynak == "csv"
             else Icm20948Source(a.aygit))
    kaynak = InjectedSource(taban, seed=a.seed)
    motor = FdirMotoru(*yollar, saglayici=a.saglayici, kilit=not a.kilitsiz)
    dongu = Dongu(kaynak, motor, a.b_adim)
    senaryo = senaryo_coz(a.senaryo)
    sureler, onceki_ms, onceki_aktif, n = [], None, None, 0
    oncelik = False if a.onceliksiz else oncelik_yukselt()

    with kaynak, Klavye() as klavye:
        while a.sure is None or n < round(a.sure * FS):
            ornek = kaynak.oku()
            if ornek is None:
                break
            t0 = time.perf_counter()
            dongu.t_s = ornek.timestamp_ms / 1000.0
            while senaryo and senaryo[0][0] <= dongu.t_s:
                dongu.adim(senaryo.pop(0)[1])
            dt = None if onceki_ms is None else (ornek.timestamp_ms - onceki_ms) / 1000.0
            onceki_ms = ornek.timestamp_ms
            state = dongu.canli.ornek(ornek.acc, ornek.gyro, ornek.mag, dt=dt)
            n += 1
            if motor.aktif != onceki_aktif:
                onceki_aktif = motor.aktif
                if not motor.aktif:
                    dongu._not("karar: tüm sensörler sağlıklı")
                elif state and state.get("virtual_active"):
                    dongu._not(f"karar: {GRUP_ADI[motor.aktif]} sağlıksız, sanal sensör devrede")
                else:
                    dongu._not(f"karar: {GRUP_ADI[motor.aktif]} sağlıksız, filtreden çıkarıldı")
            if n % EKRAN_ADIMI == 0:
                konsol.guncelle(state or {}, dongu.alt_bilgi(n))
                if dongu.tus(klavye.tus()):
                    break
            if state is not None:
                sureler.append((time.perf_counter() - t0) * 1000.0)
    return n, np.array(sureler), dongu, motor, taban, oncelik


def main():
    p = argparse.ArgumentParser(description="Canlı Neural FDIR döngüsü")
    p.add_argument("--kaynak", choices=("icm", "csv"), required=True)
    p.add_argument("--csv", help="--kaynak csv için oynatılacak kayıt")
    p.add_argument("--aygit", default=SPI_AYGIT, help=f"--kaynak icm için SPI aygıtı (varsayılan {SPI_AYGIT})")
    p.add_argument("--model-dizini", default=str(pathlib.Path(__file__).resolve().parents[1] / "model"),
                   help="model_a/ ve model_b/ klasörlerini içeren dizin (model.onnx, varsa artifacts/)")
    p.add_argument("--model-a", help="model_a.onnx yolu (model dizini yerine)")
    p.add_argument("--model-b", help="model_b.onnx yolu (model dizini yerine)")
    p.add_argument("--saglayici", choices=("auto", "tidl", "cpu"), default="auto")
    p.add_argument("--senaryo", help='zamanlı işlemler, ör. "6:gyro:noise,14:kapat,16:sifirla"')
    p.add_argument("--sure", type=float, help="saniye; verilmezse q tuşuna ya da kaydın sonuna kadar")
    p.add_argument("--kilitsiz", action="store_true", help="arıza kararı kilitlenmesin")
    p.add_argument("--b-adim", type=int, default=1, help="arıza kilitliyken Model B kaç örnekte bir çalışsın")
    p.add_argument("--hizli", action="store_true", help="csv kaynağında beklemeden oynat (deneme)")
    p.add_argument("--onceliksiz", action="store_true", help="sensör döngüsüne gerçek zaman önceliği verme")
    p.add_argument("--seed", type=int, help="enjeksiyon rastgeleliği için tohum")
    p.add_argument("--roll-ofset", type=float, default=0.0,
                   help="yalnızca ekrandaki roll açısına eklenen sabit (derece); sensör ters monteliyse 180")
    a = p.parse_args()
    if a.kaynak == "csv" and not a.csv:
        p.error("--kaynak csv için --csv gerekli")
    try:
        senaryo_coz(a.senaryo)
    except ValueError as e:
        p.error(str(e))

    # SSH koparsa ya da süreç sonlandırılırsa da sensör sıfırlanarak kapansın.
    for ad in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, ad):
            signal.signal(getattr(signal, ad), lambda *_: sys.exit("Süreç sonlandırıldı."))

    try:
        n, sureler, dongu, motor, taban, oncelik = calistir(a)
    except KeyboardInterrupt:
        sys.exit("\nDurduruldu.")
    except (OSError, ValueError) as e:
        sys.exit(f"HATA: {e}")

    print(f"\nİşlenen örnek: {n}  |  sağlayıcı: {motor.provider}  |  manyetometre: {taban.mag_durumu}  |  "
          f"gerçek zaman önceliği: {'var' if oncelik else 'yok'}")
    if len(sureler):
        print(f"Örnek başına işlem süresi (motor + yönelim): ortalama {sureler.mean():.2f} ms, "
              f"p95 {np.percentile(sureler, 95):.2f} ms, en büyük {sureler.max():.2f} ms; "
              f"10 ms'yi aşan örnek: {int((sureler > 1000.0 / FS).sum())}")
    if isinstance(taban, Icm20948Source):
        print(f"Geç kalındığı için atlanan örnek: {taban.atlanan}")
    print("Olaylar:")
    for t, metin in dongu.olaylar:
        print(f"  {t:7.2f} s  {metin}")


if __name__ == "__main__":
    main()
