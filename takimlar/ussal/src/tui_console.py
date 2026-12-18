"""
Neural FDIR canlı terminal konsolu (ECAM/EICAS tarzı), rich ile.

Sözleşme D'deki state sözlüğünü ekrana basar:
    state = {
        "raw_rpy": (roll, pitch, yaw),      # korumasız filtre açıları (derece)
        "fdir_rpy": (roll, pitch, yaw),     # Neural FDIR korumalı açılar (derece)
        "sensor_health": {"acc": True, "gyro": True, "mag": False},
        "fault_class": 3,                   # FDIR kararı: 0 Normal, 1 İvme, 2 Jiroskop, 3 Manyetometre
        "fault_conf": 0.974,                # 0.0..1.0
        "kilitli": True,                    # isteğe bağlı: karar kilitli mi (fdir_engine.CanliFdir)
        "anlik_sinif": 3, "anlik_guven": 0.8,   # isteğe bağlı: modelin o anki pencere sonucu
        "virtual_active": "GYRO",           # None | "GYRO"
        "latency_ms": 2.6,                  # C7x çıkarım süresi
        "provider": "TIDLExecutionProvider",
    }

Canlı döngüde kullanım (roll_ofset: yalnızca gösterime eklenen sabit roll düzeltmesi, ör. sensörü
ters monte edilmiş kartta 180):
    konsol = Konsol(roll_ofset=0.0)
    with konsol:
        while ...:
            konsol.guncelle(state)

Kayıttan demo (fdir_engine.py hazır olmadan konsolu ve orientation.py'yi denemek için):
    python tui_console.py kayit.csv [--hiz 1.0]
Demo modunda arıza kararını Model A değil, basit bir kural verir: manyetik şiddet açılış değerinden
%30'dan fazla saparsa manyetometre sağlıksız sayılır. Ekranda "DEMO" olarak gösterilir.
"""
import argparse
import time

from rich.align import Align
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

SINIF_ADLARI = {0: "NORMAL", 1: "İVME ARIZASI", 2: "JİROSKOP ARIZASI", 3: "MANYETOMETRE ARIZASI"}
SENSOR_ADLARI = (("acc", "ACC"), ("gyro", "GYRO"), ("mag", "MAG"))
FARK_UYARI_DERECE = 5.0  # korumasız ile korumalı açı farkı bunu aşarsa vurgulanır


def _aci_sar(a):
    return (a + 180.0) % 360.0 - 180.0


def _aci_farki(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _aci_tablosu(rpy, baslik, renk, karsi=None):
    t = Table.grid(padding=(0, 2))
    t.add_column(justify="left", style="bold")
    t.add_column(justify="right", min_width=8)
    for ad, deger, k in zip(("ROLL", "PITCH", "YAW"), rpy, karsi or (None, None, None)):
        stil = "bold yellow" if k is not None and _aci_farki(deger, k) > FARK_UYARI_DERECE else renk
        t.add_row(ad, Text(f"{deger:7.1f}°", style=stil))
    return Panel(Align.center(t), title=baslik, border_style=renk, padding=(1, 2))


def _durum_paneli(state):
    saglik = state.get("sensor_health", {})
    sensorler = Text()
    for anahtar, ad in SENSOR_ADLARI:
        iyi = saglik.get(anahtar, True)
        sensorler.append(f" {ad} ", style="bold black on green" if iyi else "bold black on dark_orange")
        sensorler.append(" ")

    sinif = state.get("fault_class", 0)
    guven = state.get("fault_conf", 0.0)
    # Normal kararda yüzde gösterilmez (kilit yokken güven 1 - anlık arıza güvenidir, kafa karıştırır).
    ariza = Text(SINIF_ADLARI.get(sinif, "?") if sinif == 0 else f"{SINIF_ADLARI.get(sinif, '?')}  ({guven:.0%})",
                 style="bold green" if sinif == 0 else "bold dark_orange")
    if state.get("kilitli"):
        ariza.append("  KİLİTLİ", style="bold reverse dark_orange")
    anlik = None
    if "anlik_sinif" in state:
        anlik = Text(f"{SINIF_ADLARI.get(state['anlik_sinif'], '?')}  ({state.get('anlik_guven', 0.0):.0%})",
                     style="dim")

    sanal = state.get("virtual_active")
    cikarilan = [ad for anahtar, ad in SENSOR_ADLARI if not saglik.get(anahtar, True)]
    if sanal:
        sanal_metin = Text(f"SANAL {sanal} DEVREDE", style="bold cyan")
    elif cikarilan:
        sanal_metin = Text(f"{', '.join(cikarilan)} KORUMALI FİLTREDEN ÇIKARILDI", style="bold cyan")
    else:
        sanal_metin = Text("—", style="dim")

    saglayici = state.get("provider", "?")
    gecikme = Text(f"{state.get('latency_ms', 0.0):.2f} ms  ", style="bold")
    gecikme.append(saglayici, style="green" if saglayici == "TIDLExecutionProvider" else "yellow")

    t = Table.grid(padding=(0, 2))
    t.add_column(style="dim", justify="right")
    t.add_column()
    t.add_row("SENSÖRLER", sensorler)
    t.add_row("FDIR KARARI", ariza)
    if anlik is not None:
        t.add_row("ANLIK PENCERE", anlik)
    t.add_row("KORUMA", sanal_metin)
    t.add_row("ÇIKARIM", gecikme)
    return Panel(t, title="ECAM — SENSÖR DURUMU", border_style="white", padding=(0, 1))


def ciz(state, alt_bilgi=None, roll_ofset=0.0):
    """state sözlüğünden ekranın tamamını üretir (rich renderable)."""
    def duzelt(rpy):
        return (_aci_sar(rpy[0] + roll_ofset), rpy[1], rpy[2])
    raw = duzelt(state.get("raw_rpy", (0.0, 0.0, 0.0)))
    fdir = duzelt(state.get("fdir_rpy", (0.0, 0.0, 0.0)))
    ust = Table.grid(expand=True, padding=(0, 1))
    ust.add_column(ratio=1)
    ust.add_column(ratio=1)
    ust.add_row(_aci_tablosu(raw, "KORUMASIZ FİLTRE", "red", karsi=fdir),
                _aci_tablosu(fdir, "NEURAL FDIR KORUMALI", "green"))
    parcalar = [ust, _durum_paneli(state)]
    if alt_bilgi:
        parcalar.append(Text(alt_bilgi, style="dim"))
    return Panel(Group(*parcalar), title="[bold]T3 GEMSTONE O1 — NEURAL FDIR[/bold]", border_style="blue")


class Konsol:
    """Canlı döngü için: with Konsol() as k: k.guncelle(state)."""

    def __init__(self, yenileme_hz=20, roll_ofset=0.0):
        self.roll_ofset = roll_ofset
        self._live = Live(ciz({}), refresh_per_second=yenileme_hz, screen=False)

    def __enter__(self):
        self._live.__enter__()
        return self

    def __exit__(self, *a):
        return self._live.__exit__(*a)

    def guncelle(self, state, alt_bilgi=None):
        self._live.update(ciz(state, alt_bilgi, self.roll_ofset))


def demo(csv_yolu, hiz=1.0, ekran_hz=20, roll_ofset=0.0):
    import numpy as np

    from orientation import DT, IkiliYonelim, csv_oku

    t, acc, gyro, mag = csv_oku(csv_yolu)
    yon = IkiliYonelim()
    yon.baslat(acc[:200], mag[:200])
    m0 = float(np.linalg.norm(mag[:200].mean(axis=0)))
    adim = max(1, int(round(100 / ekran_hz)))
    baslangic = time.perf_counter()
    with Konsol(yenileme_hz=ekran_hz, roll_ofset=roll_ofset) as konsol:
        for i in range(len(t)):
            sapma = abs(float(np.linalg.norm(mag[i])) / m0 - 1.0)
            mag_iyi = sapma < 0.30
            saglik = {"acc": True, "gyro": True, "mag": mag_iyi}
            dt = DT if i == 0 else (t[i] - t[i - 1]) / 1000.0
            raw, fdir = yon.guncelle(acc[i], gyro[i], mag[i], saglik=saglik, dt=dt)
            if i % adim == 0:
                state = {
                    "raw_rpy": raw,
                    "fdir_rpy": fdir,
                    "sensor_health": saglik,
                    "fault_class": 0 if mag_iyi else 3,
                    "fault_conf": min(1.0, sapma / 0.30) if not mag_iyi else 1.0 - min(1.0, sapma / 0.30),
                    "virtual_active": None,
                    "latency_ms": 0.0,
                    "provider": "DEMO (model yok)",
                }
                konsol.guncelle(state, f"{t[i] / 1000:6.1f} s  |  {csv_yolu}  |  DEMO: arıza kararı kural tabanlı")
                hedef = (t[i] - t[0]) / 1000.0 / hiz
                bekle = hedef - (time.perf_counter() - baslangic)
                if bekle > 0:
                    time.sleep(bekle)


def main():
    p = argparse.ArgumentParser(description="Neural FDIR konsolu: CSV kaydından canlıymış gibi demo")
    p.add_argument("csv", help="Sözleşme A biçiminde kayıt")
    p.add_argument("--hiz", type=float, default=1.0, help="oynatma hızı (1.0 = gerçek zaman)")
    p.add_argument("--roll-ofset", type=float, default=0.0, help="gösterimde roll'a eklenecek sabit açı (ör. 180)")
    a = p.parse_args()
    demo(a.csv, a.hiz, roll_ofset=a.roll_ofset)


if __name__ == "__main__":
    main()
