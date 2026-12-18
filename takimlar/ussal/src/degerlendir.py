"""
Değerlendirme: test-seti/ üzerinde Model A (arıza sınıfı) ve Model B (sanal sensör) başarımı
ile çıkarım hızı. degerlendir.sh bu betiği çağırır ve $CIKTI_DIZINI/sonuc.json yazılır.

test-seti/ biçimi (README'de de tarif edilir):
    siniflar.txt          normal, ivme_arizasi, jiroskop_arizasi, manyetometre_arizasi (model sırası)
    etiketler.csv         dosya_adi,sinif,m0_norm   (sinif: ad ya da 0-3 numara)
    ornekler/<ad>.csv     128 satırlık pencere, Sözleşme A biçiminde (arızalı hâli)
    hedef/<ad>.csv        aynı pencerenin arızasız hâli (Model B için yer gerçeği; isteğe bağlı)

    ek_<ad>/              isteğe bağlı ek alt kümeler (ör. ek_gercek_kart, ek_gercek_miknatis): kendi
                          etiketler.csv ve ornekler/ klasörüyle; ana metriğe katılmaz, ek metrik olarak
                          <ad>_dogruluk ve <ad>_makro_f1 raporlanır.

Model klasörü:
    model/model_a/model.onnx  (+ model/model_a/artifacts/  → C7x TIDL)
    model/model_b/model.onnx  (+ model/model_b/artifacts/)
    (artifacts'sız deneme için model/model_a.onnx ve model/model_b.onnx de kabul edilir)
artifacts yoksa ya da kartta TIDLExecutionProvider yoksa CPU'da çalışır; hangisi kullanıldıysa
sonuc.json'daki ek_metrikler.c7x_kullanildi (1/0) ve ayrintilar.json gösterir.

Ana metrik: makro-F1 (4 sınıf, pencere başına Model A kararı; histerezis/kilit yok).
Model B: yalnızca sistemin sanal sensör olarak kullanabildiği jiroskop değerlendirilir. Etiketi
jiroskop arızası olan ve hedef/ dosyası bulunan pencerelerde jiroskop maskelenir (yalıtım doğru
varsayılır) ve sanal jiroskop yer gerçeğiyle karşılaştırılır (R², NRMSE). Sanal ivme/manyetometre
çıktısı sistemde kullanılmadığından raporlanmaz (README).
--cpu-kiyas ile, modeller C7x'te çalıştıysa aynıları CPU'da da çalıştırılır: hızlanma ve C7x-CPU
karar uyumu. TIDL kullanılmadıysa bu kıyas anlamsız olduğundan yazılmaz.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fdir_engine import TIDL, FdirMotoru
from preprocessing import CSV_HEADER, WINDOW, preprocess

GRUPLAR = {1: ("acc", slice(0, 3)), 2: ("gyro", slice(3, 6)), 3: ("mag", slice(6, 9))}
DEGERLENDIRILEN_SANAL = (2,)   # Model B yalnızca jiroskop arızalı pencerelerde çalıştırılır
ISINMA = 5  # ölçüme katılmayan ilk çağrılar


def pencere_oku(yol, m0):
    """Sözleşme A CSV (128 satır) -> (10,128) Sözleşme B."""
    with open(yol, encoding="utf-8") as f:
        if f.readline().strip() != CSV_HEADER:
            raise ValueError(f"{yol}: başlık Sözleşme A ile uyuşmuyor")
    d = np.loadtxt(yol, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    if d.shape != (WINDOW, 10):
        raise ValueError(f"{yol}: {d.shape} yerine ({WINDOW}, 10) bekleniyordu")
    return preprocess(d[:, 1:4], d[:, 4:7], d[:, 7:10], m0).T


def siniflari_oku(kok):
    siniflar = [s.strip() for s in (kok / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(siniflar) != 4:
        raise ValueError(f"siniflar.txt 4 sınıf içermeli, {len(siniflar)} var")
    return siniflar


def test_setini_oku(kok, siniflar=None):
    siniflar = siniflar or siniflari_oku(kok)
    ornekler = []
    with open(kok / "etiketler.csv", encoding="utf-8", newline="") as f:
        for satir in csv.DictReader(f):
            s = satir["sinif"].strip()
            y = int(s) if s.isdigit() else siniflar.index(s)
            ornekler.append((satir["dosya_adi"].strip(), y, float(satir["m0_norm"])))
    if not ornekler:
        raise ValueError("etiketler.csv boş")
    return siniflar, ornekler


def f1_tablosu(y, p, k=4):
    cm = np.zeros((k, k), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    f1 = []
    for c in range(k):
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    mevcut = [c for c in range(k) if cm[c, :].sum() > 0]
    makro = float(np.mean([f1[c] for c in mevcut]))
    return makro, f1, cm


def r2_nrmse(gercek, tahmin):
    g, t = np.concatenate(gercek, axis=1), np.concatenate(tahmin, axis=1)   # (3, N*128)
    hata = ((g - t) ** 2).sum(axis=1)
    sst = ((g - g.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    r2 = 1 - hata / np.maximum(sst, 1e-12)
    nrmse = np.sqrt(hata / g.shape[1]) / np.maximum(g.std(axis=1), 1e-12)
    return float(r2.mean()), float(nrmse.mean())


def yuzdelik(x, q):
    return float(np.percentile(x, q)) if len(x) else 0.0


def calistir(motor, pencereler, etiketler, hedefler):
    """Tüm pencerelerde Model A, arızalı + hedefli pencerelerde Model B. Süreler ms."""
    for p in pencereler[:ISINMA]:
        motor.siniflandir(p)
    tahmin, sure_a = [], []
    for p in pencereler:
        k, _, _, ms = motor.siniflandir(p)
        tahmin.append(k)
        sure_a.append(ms)
    b_gercek, b_tahmin, sure_b, ciktilar = {}, {}, [], []
    for p, y, h in zip(pencereler, etiketler, hedefler):
        if y not in DEGERLENDIRILEN_SANAL or h is None:
            continue
        ad, dilim = GRUPLAR[y]
        saglik = {g: g != ad for g in ("acc", "gyro", "mag")}
        out, ms = motor.sanal_uret(p, saglik)
        sure_b.append(ms)
        ciktilar.append(out)
        b_gercek.setdefault(ad, []).append(h[dilim])
        b_tahmin.setdefault(ad, []).append(out[dilim])
    return np.array(tahmin), np.array(sure_a), b_gercek, b_tahmin, np.array(sure_b), ciktilar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--model-dizini", default="model")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--saglayici", choices=["auto", "tidl", "cpu"], default="auto")
    ap.add_argument("--cpu-kiyas", action="store_true", help="aynı modelleri CPU'da da çalıştır")
    a = ap.parse_args()

    kok, md, cikti = Path(a.test_seti), Path(a.model_dizini).resolve(), Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    siniflar, ornekler = test_setini_oku(kok)

    pencereler, etiketler, hedefler, adlar = [], [], [], []
    for ad, y, m0 in ornekler:
        pencereler.append(pencere_oku(kok / "ornekler" / ad, m0))
        hy = kok / "hedef" / ad
        hedefler.append(pencere_oku(hy, m0) if hy.is_file() else None)
        etiketler.append(y)
        adlar.append(ad)
    etiketler = np.array(etiketler)
    print(f"{len(pencereler)} pencere, sınıf sayıları: {np.bincount(etiketler, minlength=4).tolist()}")

    def artifacts(ad):
        yol = md / ad / "artifacts"
        return str(yol) if yol.is_dir() else None

    def onnx_yolu(ad):
        yol = md / ad / "model.onnx"
        return str(yol if yol.is_file() else md / f"{ad}.onnx")

    motor = FdirMotoru(onnx_yolu("model_a"), onnx_yolu("model_b"),
                       artifacts("model_a"), artifacts("model_b"), a.saglayici)
    saglayici_a, saglayici_b = motor.oturum_a.get_providers()[0], motor.oturum_b.get_providers()[0]
    print(f"Model A: {saglayici_a}   Model B: {saglayici_b}")

    tahmin, sure_a, b_gercek, b_tahmin, sure_b, b_cikti = calistir(motor, pencereler, etiketler, hedefler)
    makro, f1, cm = f1_tablosu(etiketler, tahmin)
    ek = {
        "dogruluk": float((tahmin == etiketler).mean()),
        **{f"f1_{siniflar[c]}": float(f1[c]) for c in range(4)},
        "normal_yanlis_alarm_orani": float((tahmin[etiketler == 0] != 0).mean()) if (etiketler == 0).any() else 0.0,
        "model_a_gecikme_p99_ms": yuzdelik(sure_a, 99),
        "c7x_kullanildi": 1.0 if saglayici_a == TIDL else 0.0,
    }
    for ad in ("acc", "gyro", "mag"):
        if ad in b_gercek:
            r2, nrmse = r2_nrmse(b_gercek[ad], b_tahmin[ad])
            ek[f"sanal_{ad}_r2"], ek[f"sanal_{ad}_nrmse"] = r2, nrmse
    if len(sure_b):
        ek["model_b_gecikme_ort_ms"] = float(sure_b.mean())
        ek["model_b_gecikme_p99_ms"] = yuzdelik(sure_b, 99)

    for alt in sorted(p for p in kok.glob("ek_*") if (p / "etiketler.csv").is_file()):
        _, alt_ornekler = test_setini_oku(alt, siniflar)
        alt_p = [pencere_oku(alt / "ornekler" / ad, m0) for ad, _, m0 in alt_ornekler]
        alt_y = np.array([y for _, y, _ in alt_ornekler])
        alt_t = np.array([motor.siniflandir(p)[0] for p in alt_p])
        ek[f"{alt.name}_dogruluk"] = float((alt_t == alt_y).mean())
        ek[f"{alt.name}_makro_f1"] = f1_tablosu(alt_y, alt_t)[0]
        print(f"{alt.name}: {len(alt_p)} pencere, doğruluk {ek[f'{alt.name}_dogruluk']:.3f}")

    if a.cpu_kiyas and saglayici_a == TIDL:
        cpu = FdirMotoru(onnx_yolu("model_a"), onnx_yolu("model_b"), saglayici="cpu")
        t_cpu, s_cpu, gc, tc, sb_cpu, bc = calistir(cpu, pencereler, etiketler, hedefler)
        ek["cpu_makro_f1"] = f1_tablosu(etiketler, t_cpu)[0]
        ek["cpu_model_a_gecikme_ort_ms"] = float(s_cpu.mean())
        ek["hizlanma_model_a"] = float(s_cpu.mean() / max(sure_a.mean(), 1e-9))
        ek["c7x_cpu_karar_uyumu"] = float((t_cpu == tahmin).mean())
        if len(sure_b):
            ek["cpu_model_b_gecikme_ort_ms"] = float(sb_cpu.mean())
            ek["hizlanma_model_b"] = float(sb_cpu.mean() / max(sure_b.mean(), 1e-9))
            fark = [np.abs(x - y).mean() / max(np.abs(y).mean(), 1e-9) for x, y in zip(b_cikti, bc)]
            ek["model_b_c7x_cpu_bagil_fark"] = float(np.mean(fark))

    sonuc = {
        "metrik_adi": "makro-F1 (arıza sınıflandırma, 4 sınıf)",
        "metrik_degeri": round(makro, 4),
        "fps": round(1000.0 / max(sure_a.mean(), 1e-9), 1),
        "gecikme_ort_ms": round(float(sure_a.mean()), 3),
        "gecikme_p95_ms": round(yuzdelik(sure_a, 95), 3),
        "ornek_sayisi": len(pencereler),
        "ek_metrikler": {k: round(float(v), 4) for k, v in ek.items() if np.isfinite(v)},
    }
    (cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (cikti / "ayrintilar.json").write_text(json.dumps({
        "saglayici_model_a": saglayici_a, "saglayici_model_b": saglayici_b,
        "siniflar": siniflar, "karisiklik_matrisi": cm.tolist(),
        "tahminler": {ad: int(t) for ad, t in zip(adlar, tahmin)},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
