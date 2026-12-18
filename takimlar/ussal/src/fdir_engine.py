"""
Neural FDIR çıkarım motoru (Sözleşme C ve D).

İki katman var:

1) FdirMotoru: tek bir 10x128 pencere alır, Sözleşme D'deki karar alanlarını döndürür.
       motor = FdirMotoru("model_a.onnx", "model_b.onnx",
                          artifacts_a="artifacts/model_a", artifacts_b="artifacts/model_b")
       karar = motor(pencere_10x128)
       # {"fault_class", "fault_conf", "sensor_health", "virtual_active",
       #  "latency_ms", "provider", "y_recon"}
   artifacts verilmez ya da kartta TIDLExecutionProvider yoksa CPU'da çalışır
   (PC'de deneme ve CPU/C7x kıyası için).

2) CanliFdir: örnekleri (acc, gyro, mag; SI birim) tek tek alır, ilk 200 örnekle
   kalibre olur, her `adim` örnekte bir Model A'yı çalıştırır, kilitli arızada o sensörü korumalı
   filtreden çıkarır (isteğe bağlı: jiroskop için Model B'nin sanal jiroskobu, 111. sütun). Sonucu
   orientation.IkiliYonelim'e verir ve Sözleşme D'deki
   state sözlüğünün tamamını döndürür (tui_console.py doğrudan basar).

Karar kuralı: Model A aynı arıza sınıfını en az `giris_say` ardışık pencerede `esik`
güveninin üstünde verirse o grup sağlıksız sayılır. Tek pencerelik yanlış alarmlar böylece
yönelimi bozmaz.
  - kilit=True (varsayılan, canlı sistem): karar KİLİTLENİR ve yalnızca motor.sifirla() ile
    kalkar. Sebep: sapma tepe değerde sabit kalınca birkaç saniye sonra pencereler modelin
    eğitimde görmediği bir duruma girer ve model "Normal" diyebilir; arıza ise sürmektedir.
    Kilitliyken başka bir gruptaki yeni arıza dikkate alınmaz (tek arıza varsayımı).
  - kilit=False (kayıttan deneme): `cikis_say` ardışık başka sonuç gelince grup yeniden
    sağlıklı sayılır.
Manyetometre okunamadığında (NaN) o örnekte mag kanalları 0.0 ile doldurulur ve mag sağlıksız
gösterilir; modele NaN ulaşmaz.

Model giriş/çıkış dönüşümleri yalnızca preprocessing.py'deki yardımcılarla yapılır
(to_model_a_input, to_model_b_input, varsa from_model_b_output). Ölçekleme değişirse bu dosya
değişmez.

Kayıttan deneme:
    python fdir_engine.py kayit.csv --model-a model_a.onnx --model-b model_b.onnx [--konsol]
"""
import argparse
import sys
import time
from collections import deque

import numpy as np
import onnxruntime as ort

from orientation import IkiliYonelim
import preprocessing as on
from preprocessing import ACC_SCALE, CALIB_SAMPLES, WINDOW, preprocess

# Sözleşme C ölçek değişikliği gelince preprocessing.from_model_b_output kullanılır;
# henüz yoksa Model B çıkışı zaten fiziksel birimdedir.
_b_cikisi_donustur = getattr(on, "from_model_b_output", lambda y: y)

SINIF_GRUP = {1: "acc", 2: "gyro", 3: "mag"}
SANAL_ADI = {"acc": "ACC", "gyro": "GYRO", "mag": "MAG"}
TIDL = "TIDLExecutionProvider"
CPU = "CPUExecutionProvider"


def oturum_ac(model_yolu, artifacts=None, tercih="auto"):
    """tercih: "auto" (TIDL varsa onu kullan; açılamazsa CPU'ya düş), "tidl" (yoksa hata), "cpu"."""
    if tercih != "cpu" and artifacts and TIDL in ort.get_available_providers():
        try:
            return ort.InferenceSession(model_yolu, providers=[TIDL, CPU],
                                        provider_options=[{"artifacts_folder": artifacts, "debug_level": 0}, {}])
        except Exception as e:  # ör. Edge AI ortamı kurulu ama kart yeniden başlatılmamış
            if tercih == "tidl":
                raise
            print(f"UYARI: {model_yolu} için TIDL oturumu açılamadı, CPU kullanılıyor ({e})", file=sys.stderr)
    if tercih == "tidl":
        raise RuntimeError(f"{TIDL} kullanılamıyor (artifacts={artifacts!r}, "
                           f"mevcut sağlayıcılar={ort.get_available_providers()})")
    return ort.InferenceSession(model_yolu, providers=[CPU])


def _nan_temizle(pencere):
    """Savunma: NaN/inf değerler 0.0 olur (Sözleşme A: okunamayan mag NaN gelir)."""
    p = np.asarray(pencere, dtype=np.float32)
    return p if np.all(np.isfinite(p)) else np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class FdirMotoru:
    def __init__(self, model_a, model_b, artifacts_a=None, artifacts_b=None, saglayici="auto",
                 esik=0.7, giris_say=6, kilit=True, cikis_say=3, sanal_gruplar=("gyro",)):
        self.oturum_a = oturum_ac(model_a, artifacts_a, saglayici)
        self.oturum_b = oturum_ac(model_b, artifacts_b, saglayici)
        self.provider = self.oturum_a.get_providers()[0]
        self.esik, self.giris_say, self.kilit, self.cikis_say = esik, giris_say, kilit, cikis_say
        self.sanal_gruplar = tuple(sanal_gruplar)   # __call__ Model B'yi yalnız bu gruplar için çalıştırır
        self.sifirla()

    def sifirla(self):
        """Arıza kararını temizler (canlı döngüdeki sıfırlama tuşu bunu çağırır)."""
        self.aktif = None          # sağlıksız sayılan grup: None | "acc" | "gyro" | "mag"
        self.kilit_guven = 0.0     # karar verildiği penceredeki güven
        self._aday, self._aday_say, self._normal_say = None, 0, 0

    # --- modeller -------------------------------------------------------------------------
    def siniflandir(self, pencere):
        """(10,128) -> (sınıf, güven, olasılıklar[4], süre_ms)."""
        x = np.ascontiguousarray(on.to_model_a_input(_nan_temizle(pencere)), dtype=np.float32)
        t0 = time.perf_counter()
        logits = self.oturum_a.run(["logits"], {"x_in": x})[0].reshape(-1)
        ms = (time.perf_counter() - t0) * 1000.0
        p = _softmax(logits.astype(np.float64))
        k = int(p.argmax())
        return k, float(p[k]), p, ms

    def sanal_uret(self, pencere, saglik):
        """(10,128) + sağlık -> (y_recon (9,128), süre_ms). Arızalı grup maskelenir."""
        x = np.ascontiguousarray(on.to_model_b_input(_nan_temizle(pencere), saglik), dtype=np.float32)
        t0 = time.perf_counter()
        y = self.oturum_b.run(["y_recon"], {"x_masked": x})[0]
        ms = (time.perf_counter() - t0) * 1000.0
        return np.asarray(_b_cikisi_donustur(y)).reshape(9, WINDOW), ms

    # --- karar ----------------------------------------------------------------------------
    def _histerezis(self, sinif, guven):
        grup = SINIF_GRUP.get(sinif) if guven >= self.esik else None
        if self.aktif is None:
            if grup is not None and grup == self._aday:
                self._aday_say += 1
            else:
                self._aday, self._aday_say = grup, (1 if grup else 0)
            if self._aday is not None and self._aday_say >= self.giris_say:
                self.aktif, self._normal_say, self.kilit_guven = self._aday, 0, guven
        elif not self.kilit:
            self._normal_say = 0 if grup == self.aktif else self._normal_say + 1
            if self._normal_say >= self.cikis_say:
                self.sifirla()

    def saglik(self):
        return {g: g != self.aktif for g in ("acc", "gyro", "mag")}

    def __call__(self, pencere):
        """Tek pencere: Model A -> histerezis -> (arıza varsa) Model B."""
        sinif, guven, _, ms_a = self.siniflandir(pencere)
        self._histerezis(sinif, guven)
        saglik = self.saglik()
        y, ms_b = (None, 0.0)
        if self.aktif is not None and self.aktif in self.sanal_gruplar:
            y, ms_b = self.sanal_uret(pencere, saglik)
        return {
            "fault_class": sinif,
            "fault_conf": guven,
            "sensor_health": saglik,
            "virtual_active": SANAL_ADI.get(self.aktif),
            "latency_ms": ms_a + ms_b,
            "provider": self.provider,
            "y_recon": y,
        }


# Model B'nin güvenilir çıktısı pencerenin 111. sütunu (sonraki 16 örnek bağlam olarak kullanılır).
SANAL_SUTUN = 111
# Varsayılan: sanal sensör kullanılmaz; arızalı sensör yalnızca filtreden çıkarılır (Madgwick 6 eksen /
# yalnız jiro / jiro'suz ivme+mag düzeltmesi ile sürer). Kart ve BROAD ölçümlerinde sanal jiroskop,
# jiroskobu yalnızca çıkarmaya göre ölçülebilir bir kazanç sağlamadı; ivme ve manyetometre için sanal
# çıktı (yerel manyetik eğim tahmin edilemediğinden) güvenilir değil. Sanal jiroskop SANAL_JIRO ile
# (komut satırında --sanal) açılabilir. Jiroskop sağlıksızken filtre ivme/mag düzeltmesine daha çok
# güvenir (BETA_SANAL_JIRO).
SANAL_GRUPLAR = ()
SANAL_JIRO = ("gyro",)
GRUP_SINIF = {g: k for k, g in SINIF_GRUP.items()}
BETA_SANAL_JIRO = 0.3


class CanliFdir:
    """Örnek örnek akış: kalibrasyon + pencere tamponu + Model A/B + ikili yönelim.

    b_adim: arıza kilitliyken Model B'nin kaç örnekte bir çalışacağı. Aradaki örneklerde son sanal
    değer kullanılır (CPU'da yük azaltmak için; C7x'te 1 bırakılabilir).
    """

    def __init__(self, motor, adim=16, dt=0.01, b_adim=1, sanal_gruplar=SANAL_GRUPLAR,
                 beta_sanal_jiro=BETA_SANAL_JIRO):
        self.motor, self.adim, self.dt, self.b_adim = motor, adim, dt, max(1, int(b_adim))
        self.sanal_gruplar, self.beta_sanal_jiro = tuple(sanal_gruplar), beta_sanal_jiro
        motor.sanal_gruplar = ()   # Model B'yi yalnız CanliFdir çağırır (b_adim ile); motor ayrıca çalıştırmaz
        self.yon = IkiliYonelim(dt=dt)
        self._beta = self.yon.fdir.beta
        self._kalib_acc, self._kalib_gyro, self._kalib_mag = [], [], []
        self.m0 = None             # ||m0||; açılışta hiç geçerli mag yoksa NaN (mag kanalları 0.0 kalır)
        self._tampon = deque(maxlen=WINDOW)
        self._sayac = 0
        self._sanal, self._b_sayac = None, 0
        self._karar = {"fault_class": 0, "fault_conf": 1.0, "sensor_health": motor.saglik(),
                       "virtual_active": None, "latency_ms": 0.0, "provider": motor.provider}

    def hazir(self):
        return self.m0 is not None

    def _satirlar(self, acc, gyro, mag):
        """(N,3)x3 -> (N,10) Sözleşme B; mag NaN olan örneklerde 6-9. kanallar 0.0."""
        x = preprocess(acc, gyro, mag, self.m0)
        x[:, 6:10] = np.where(np.isfinite(x[:, 6:10]), x[:, 6:10], 0.0)
        return x

    def _sanal_si(self, y_sutun):
        """Model B çıkışının bir sütunu (fiziksel birim, Sözleşme B) -> orientation için SI vektörler."""
        return {"acc": y_sutun[0:3] / ACC_SCALE, "gyro": y_sutun[3:6], "mag": y_sutun[6:9] * self.m0}

    def ornek(self, acc, gyro, mag, dt=None):
        """Bir örnek işler. Kalibrasyon bitene kadar None, sonra Sözleşme D state döner."""
        acc, gyro, mag = (np.asarray(v, dtype=np.float64) for v in (acc, gyro, mag))
        if self.m0 is None:
            self._kalib_acc.append(acc)
            self._kalib_gyro.append(gyro)
            self._kalib_mag.append(mag)
            if len(self._kalib_acc) < CALIB_SAMPLES:
                return None
            a, g, m = (np.array(v) for v in (self._kalib_acc, self._kalib_gyro, self._kalib_mag))
            try:
                self.m0 = on.mag_baseline_norm(m)      # NaN örnekler ortalamaya katılmaz (Sözleşme A)
            except ValueError:
                self.m0 = float("nan")                  # açılışta hiç geçerli mag yok
            self.yon.baslat(a, m)
            # Tampon kalibrasyonun son 128 örneğiyle dolar; ilk karar gecikmeden verilebilir.
            self._tampon.extend(self._satirlar(a[-WINDOW:], g[-WINDOW:], m[-WINDOW:]))
            return None

        mag_yok = not np.all(np.isfinite(mag))
        self._tampon.append(self._satirlar(acc[None], gyro[None], mag[None])[0])
        self._sayac += 1
        if self._sayac % self.adim == 0:
            self._karar = self.motor(np.array(self._tampon, dtype=np.float32).T)
            self._karar["latency_ms_a"] = self._karar["latency_ms"]

        saglik = dict(self._karar["sensor_health"])
        if mag_yok:
            saglik["mag"] = False      # okunamayan manyetometre: ölçüm yok, sağlıksız göster
        aktif = self.motor.aktif
        sanal = None
        if aktif in self.sanal_gruplar:
            if self._sanal is None or self._b_sayac % self.b_adim == 0:
                y, ms = self.motor.sanal_uret(np.array(self._tampon, dtype=np.float32).T, saglik)
                self._sanal = self._sanal_si(y[:, SANAL_SUTUN])
                self._karar["latency_ms"] = self._karar.get("latency_ms_a", 0.0) + ms
            self._b_sayac += 1
            sanal = {aktif: self._sanal[aktif]}
        else:
            self._sanal, self._b_sayac = None, 0
        # Jiroskop sağlıksızken (sanal da olsa, filtreden çıkarılmış da olsa) ivme/mag düzeltmesine
        # daha çok güvenilir; sanal_gruplar=() ile jiroskop yalnızca filtreden çıkarılır.
        self.yon.fdir.beta = self.beta_sanal_jiro if aktif == "gyro" else self._beta
        raw, fdir = self.yon.guncelle(acc, gyro, mag, saglik=saglik, sanal=sanal, dt=dt)
        state = {k: v for k, v in self._karar.items() if k not in ("y_recon", "latency_ms_a")}
        # fault_class/fault_conf FDIR kararını (kilit) gösterir; modelin o anki pencere sonucu ayrıca verilir.
        state["anlik_sinif"], state["anlik_guven"] = state["fault_class"], state["fault_conf"]
        state["kilitli"] = aktif is not None
        if aktif is not None:
            state["fault_class"], state["fault_conf"] = GRUP_SINIF[aktif], self.motor.kilit_guven
        else:
            state["fault_class"], state["fault_conf"] = 0, (state["anlik_guven"] if state["anlik_sinif"] == 0
                                                            else 1.0 - state["anlik_guven"])
        state["sensor_health"] = saglik
        state["virtual_active"] = SANAL_ADI[aktif] if aktif in self.sanal_gruplar else None
        state["raw_rpy"], state["fdir_rpy"] = raw, fdir
        return state


def main():
    from orientation import csv_oku

    p = argparse.ArgumentParser(description="Neural FDIR motorunu bir CSV kaydı üzerinde çalıştırır")
    p.add_argument("csv")
    p.add_argument("--model-a", required=True)
    p.add_argument("--model-b", required=True)
    p.add_argument("--artifacts-a")
    p.add_argument("--artifacts-b")
    p.add_argument("--saglayici", choices=["auto", "tidl", "cpu"], default="auto")
    p.add_argument("--konsol", action="store_true", help="tui_console ile canlıymış gibi göster")
    p.add_argument("--roll-ofset", type=float, default=0.0, help="konsolda roll'a eklenecek sabit açı (ör. 180)")
    p.add_argument("--kilitsiz", action="store_true", help="arıza kararı kilitlenmesin (kayıttan deneme)")
    p.add_argument("--hiz", type=float, default=1.0)
    p.add_argument("--b-adim", type=int, default=1, help="kilitliyken Model B kaç örnekte bir çalışsın")
    p.add_argument("--sanal", action="store_true", help="jiroskop arızasında Model B'nin sanal jiroskobunu kullan")
    a = p.parse_args()

    motor = FdirMotoru(a.model_a, a.model_b, a.artifacts_a, a.artifacts_b, a.saglayici, kilit=not a.kilitsiz)
    canli = CanliFdir(motor, b_adim=a.b_adim, sanal_gruplar=SANAL_JIRO if a.sanal else SANAL_GRUPLAR)
    t, acc, gyro, mag = csv_oku(a.csv)
    print(f"Sağlayıcı: {motor.provider}")

    sure_a, sinif_say, durumlar = [], np.zeros(4, int), []
    konsol = None
    if a.konsol:
        from tui_console import Konsol
        konsol = Konsol(roll_ofset=a.roll_ofset)
        konsol.__enter__()
    try:
        baslangic = time.perf_counter()
        for i in range(len(t)):
            dt = None if i == 0 else (t[i] - t[i - 1]) / 1000.0
            s = canli.ornek(acc[i], gyro[i], mag[i], dt=dt)
            if s is None:
                continue
            if canli._sayac % canli.adim == 0:
                sure_a.append(s["latency_ms"])
                sinif_say[s["anlik_sinif"]] += 1
                durumlar.append(s["virtual_active"])
            if konsol and i % 5 == 0:
                konsol.guncelle(s, f"{t[i] / 1000:6.1f} s  |  {a.csv}")
                bekle = (t[i] - t[0]) / 1000.0 / a.hiz - (time.perf_counter() - baslangic)
                if bekle > 0:
                    time.sleep(bekle)
    finally:
        if konsol:
            konsol.__exit__(None, None, None)

    sure_a = np.array(sure_a)
    print(f"Model A çağrısı: {len(sure_a)}  |  gecikme ort {sure_a.mean():.2f} ms, "
          f"p99 {np.percentile(sure_a, 99):.2f} ms")
    print("Sınıf dağılımı (Normal, İvme, Jiro, Mag):", sinif_say.tolist())
    print("Sanal sensör devrede olan karar sayısı:", sum(d is not None for d in durumlar))


if __name__ == "__main__":
    main()
