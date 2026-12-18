"""T6 için tek komut: CSV klasörü -> Model B + Model A eğitimi -> ONNX + kalibrasyon -> doğrulama -> rapor.

Kullanım:
  python training/egit_hepsi.py <veri_klasoru> <cikti_klasoru> [--init-a A.pt --init-b B.pt] [--hizli]

<veri_klasoru> içeriği (Sözleşme A):
  clean_sXX_*.csv              temiz oturumlar (eğitim / doğrulama / test)
  real_mag_sXX.csv             gerçek mıknatıs arızası (yalnız değerlendirme)
  real_gyro_hil_sXX.csv        (isteğe bağlı, eski) PWR_MGMT_2 jiroskop kesintisi; jiroskop arızaları artık
                               canlı demoda yazılımla enjekte edildiği için zorunlu değil
  events.json                  gerçek arızaların zamanları (bkz. real_eval.py)
  split.json (isteğe bağlı)    yoksa otomatik üretilir; elle düzenlenip komut yeniden çalıştırılabilir
--init-a/--init-b: BROAD ağırlıklarından ince ayar (önerilen; daha kısa sürer).
--hizli: yalnız hattın çalıştığını görmek için 2 epoch'luk deneme.

Çıktı: <cikti>/model/{model_a.onnx, model_b.onnx, calib_model_a.npy, calib_model_b.npy, ...},
       <cikti>/rapor.md (Türkçe özet tablo), <cikti>/grafikler/, <cikti>/log/
"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src")); sys.path.insert(0, HERE)
from preprocessing import load_csv          # noqa: E402
from dataset import get_split               # noqa: E402

WIDTH_A, WIDTH_B = 32, 64                    # K-06: Model B genişliği 64


def run(name, args, logdir):
    """Adımı ayrı süreçte çalıştır (torch ile onnx aynı süreçte çakışabiliyor)."""
    t0 = time.time(); log = os.path.join(logdir, f"{name}.log")
    print(f"==> {name} ...", flush=True)
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, os.path.join(HERE, args[0])] + args[1:], stdout=f,
                           stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    print(f"    {'tamam' if r.returncode == 0 else 'HATA'} ({time.time() - t0:.0f} sn) -> {log}", flush=True)
    if r.returncode != 0:
        print(open(log).read()[-3000:]); sys.exit(f"'{name}' adımı başarısız.")
    return open(log).read()


def check_csvs(data):
    """Sözleşme A kontrolü: başlık, 100 Hz, NaN, süre."""
    rows = []
    for f in sorted(glob.glob(os.path.join(data, "*.csv"))):
        t, a, g, m = load_csv(f)               # başlık yanlışsa burada hata verir
        dt = np.diff(t)
        rows.append({"dosya": os.path.basename(f), "sure_s": round((t[-1] - t[0]) / 1000, 1),
                     "dt_medyan_ms": round(float(np.median(dt)), 2), "dt_std_ms": round(float(dt.std()), 2),
                     "dt_max_ms": round(float(dt.max()), 1),
                     "nan": int(np.isnan(np.c_[a, g, m]).sum()), "m0_uT": round(float(np.linalg.norm(m[:200].mean(0))), 1)})
        r = rows[-1]
        if abs(r["dt_medyan_ms"] - 10) > 1 or r["nan"]:
            print(f"  UYARI {r['dosya']}: dt medyan {r['dt_medyan_ms']} ms, NaN {r['nan']}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--init-a"); ap.add_argument("--init-b")
    ap.add_argument("--hizli", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.out); data = os.path.abspath(a.data)
    logdir, mdir, gdir = (os.path.join(out, d) for d in ("log", "model", "grafikler"))
    for d in (logdir, mdir, gdir): os.makedirs(d, exist_ok=True)

    print("==> CSV kontrolü (Sözleşme A)")
    csvs = check_csvs(data)
    split = get_split(data)
    print("    bölme:", {k: len(v) for k, v in split.items()})

    if a.hizli:
        eb, ea = ["--epochs", "2", "--steps", "20"], ["--epochs", "2", "--steps", "20"]
    elif a.init_b or a.init_a:
        eb, ea = ["--epochs", "25", "--steps", "250"], ["--epochs", "20", "--steps", "200"]
    else:
        eb, ea = ["--epochs", "60", "--steps", "250"], ["--epochs", "40", "--steps", "200"]
    ib = ["--init", a.init_b, "--lr", "1e-3"] if a.init_b else []
    ia = ["--init", a.init_a, "--lr", "1e-3"] if a.init_a else []

    run("1_model_b_egitim", ["train_b.py", data, os.path.join(out, "b"), "--width", str(WIDTH_B)] + eb + ib, logdir)
    run("2_model_a_egitim", ["train_a.py", data, os.path.join(out, "a"), "--width", str(WIDTH_A)] + ea + ia, logdir)
    pa, pb = os.path.join(out, "a", "model_a.pt"), os.path.join(out, "b", "model_b.pt")
    run("3_onnx_kalibrasyon", ["export.py", data, pa, pb, mdir, "--width-a", str(WIDTH_A), "--width-b", str(WIDTH_B)], logdir)
    ver = run("4_sozlesme_c_dogrulama", ["verify_onnx.py", mdir], logdir)
    pos = run("5_okuma_noktasi", ["eval_position.py", data, pb, str(WIDTH_B)], logdir)
    run("6_grafikler", ["make_plots.py", data, pb, str(WIDTH_B), gdir], logdir)

    ra = json.load(open(os.path.join(out, "a", "model_a_report.json")))
    rb = json.load(open(os.path.join(out, "b", "model_b_report.json")))
    for f in ("model_a_report.json",): os.replace(os.path.join(out, "a", f), os.path.join(mdir, f))
    os.replace(os.path.join(out, "b", "model_b_report.json"), os.path.join(mdir, "model_b_report.json"))
    for f in (pa, pb): os.replace(f, os.path.join(mdir, os.path.basename(f)))
    json.dump(split, open(os.path.join(mdir, "split_kullanilan.json"), "w"), indent=1, ensure_ascii=False)
    write_report(out, csvs, split, ra, rb, json.loads(pos.strip().splitlines()[-1]), ver, a)
    print(f"\nBİTTİ. Özet: {os.path.join(out, 'rapor.md')}")


def f3(x): return "—" if x is None else f"{x:.3f}"


def write_report(out, csvs, split, ra, rb, pos, ver, a):
    t, tb = ra["test"], ra["test_baseline_chi2"]
    gb = rb["test"]
    L = ["# Model eğitimi özeti", "",
         f"Mod: {'HIZLI DENEME (sonuçlar anlamsız)' if a.hizli else ('ince ayar (BROAD ağırlıklarından)' if a.init_a or a.init_b else 'sıfırdan eğitim')}",
         f"Sözleşme C doğrulaması: **{'GEÇTİ' if 'SONUÇ: GEÇTİ' in ver else 'KALDI'}**", "",
         "## Veri", "", f"Eğitim {len(split['train'])}, doğrulama {len(split['val'])}, test {len(split['test'])} oturum; "
         f"gerçek arıza kaydı {len(split.get('real', []))}.", "",
         "| Dosya | Süre (s) | dt medyan (ms) | dt std (ms) | dt max (ms) | NaN | ‖m₀‖ (µT) |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['dosya']} | {r['sure_s']} | {r['dt_medyan_ms']} | {r['dt_std_ms']} | {r['dt_max_ms']} | {r['nan']} | {r['m0_uT']} |" for r in csvs]
    L += ["", "## Model B — sanal sensör (test oturumları, sentetik maskeleme)", "",
          "| | R² | NRMSE |", "|---|---|---|",
          f"| Sanal jiroskop (Model B) | {f3(gb['gyro_masked']['r2'])} | {f3(gb['gyro_masked']['nrmse'])} |",
          f"| Sanal jiroskop (klasik LS türev) | {f3(gb['baseline_ls_gyro']['r2'])} | {f3(gb['baseline_ls_gyro']['nrmse'])} |",
          f"| Sanal manyetometre (Model B) | {f3(gb['mag_masked']['r2'])} | {f3(gb['mag_masked']['nrmse'])} |",
          f"| Sanal ivme (Model B) | {f3(gb['acc_masked']['r2'])} | {f3(gb['acc_masked']['nrmse'])} |", "",
          f"Okuma noktasına göre sanal jiroskop R²: indeks 111 (K-07) **{f3(pos.get('111-112'))}**, "
          f"pencere sonu (127) {f3(pos.get('127-128'))}, pencere ortası {f3(pos.get('16-112'))}.", "",
          "## Model A — arıza tespiti (test oturumları, sentetik arıza)", "",
          "| | Makro-F1 | FPR | F1 Normal | F1 İvme | F1 Jiro | F1 Mag |", "|---|---|---|---|---|---|---|",
          f"| Model A | {f3(t['macro_f1'])} | {f3(t['fpr_normal_as_fault'])} | " + " | ".join(f3(v) for v in t["f1"].values()) + " |",
          f"| Klasik EKF χ² | {f3(tb['macro_f1'])} | {f3(tb['fpr_normal_as_fault'])} | " + " | ".join(f3(v) for v in tb["f1"].values()) + " |", "",
          "Arıza tipine göre yakalama oranı (Model A): " + ", ".join(f"{k} {v:.2f}" for k, v in ra["test_recall_per_fault_type"].items()), "",
          "Arıza süresine göre doğru izolasyon: " + ", ".join(f"{k} {v:.2f}" for k, v in ra["detection_vs_fault_duration"].items()), ""]
    real = ra.get("gercek_ariza_kayitlari")
    if real:
        L += ["## Gerçek arıza kayıtları (events.json, K-08 etiketi)", "",
              "| Dosya | Pencere | Arızalı | Model A Makro-F1 | Model A FPR | Model A gecikme (s) | EKF Makro-F1 | EKF FPR | EKF gecikme (s) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, r in real.items():
            if k.startswith("TOPLAM") or isinstance(r, str):
                continue
            L.append(f"| {k} | {r['pencere']} | {r['arizali_pencere']} | {f3(r['model_a']['macro_f1'])} | "
                     f"{f3(r['model_a']['fpr_normal_as_fault'])} | {r['model_a_tespit_gecikmesi_s']} | "
                     f"{f3(r['ekf_baz']['macro_f1'])} | {f3(r['ekf_baz']['fpr_normal_as_fault'])} | {r['ekf_baz_tespit_gecikmesi_s']} |")
        L += ["", "Not: Makro-F1, kayıtta bulunmayan sınıfları 0 sayar; tek arıza türlü kayıtta sınıf F1'lerine bakın (model_a_report.json)."]
    elif "real_magnet_trials" in ra:
        r = ra["real_magnet_trials"]
        L += ["## Gerçek mıknatıslı BROAD kayıtları", "",
              f"Sapması >0.15 olan pencerelerde mag arızası bulma oranı {r['disturbed_pred_mag_rate']:.2f}; "
              f"temiz pencerelerde yanlış alarm {r['clean_false_alarm_rate']:.2f}."]
    open(os.path.join(out, "rapor.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
