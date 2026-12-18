"""Model A (4 sınıflı arıza tespiti/izolasyonu) eğitimi + değerlendirme + χ² baz çizgi kıyası.

Kullanım: python train_a.py <veri_klasoru> <cikti_klasoru> [--epochs 40] [--width 32]
Çıktı: model_a.pt, model_a_report.json
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import argparse, json, os, time
import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix
from models import ModelA
from dataset import load_trials, WindowSampler, fixed_windows, load_trial_rotations
from faults import make_batch_a, add_sensor_noise, inject, effective_label, FAULT_TYPES, GROUP_OF_CLASS
from common import IN_SCALE_10
from baselines import Chi2Detector
from dataset import is_broad, trial_files
from real_eval import evaluate_real

CLASSES = ["Normal", "Ivme", "Jiroskop", "Manyetometre"]


def logits(model, x, bs=1024):
    model.eval(); out = []
    si = torch.as_tensor(IN_SCALE_10)[None, :, None, None]
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(model(torch.as_tensor(x[i:i + bs])[:, :, None, :] * si).numpy())
    return np.concatenate(out)


def fixed_fault_set(W, seed, reps=1):
    """Deterministik test seti: her temiz pencere için 4 sınıftan rastgele biri (dengeli)."""
    rng = np.random.default_rng(seed); X, Y, T, O = [], [], [], []
    for _ in range(reps):
        for k, w in enumerate(W):
            c = int(k % 4) if reps == 1 else int(rng.integers(0, 4))
            xf, ft, on = inject(w, c, rng)
            c = effective_label(w, xf, c, on)
            X.append(xf); Y.append(c); T.append(ft if c else "none"); O.append(on)
    return np.stack(X), np.array(Y), np.array(T), np.array(O)


def metrics(y, p):
    cm = confusion_matrix(y, p, labels=[0, 1, 2, 3])
    f1 = f1_score(y, p, labels=[0, 1, 2, 3], average=None)
    normal = y == 0
    return {"macro_f1": float(f1.mean()), "f1": dict(zip(CLASSES, f1.round(4).tolist())),
            "fpr_normal_as_fault": float((p[normal] != 0).mean()),
            "acc": float((y == p).mean()), "confusion": cm.tolist()}


def delay_curve(model, W, seed=1):
    """Arızalı örnek sayısına (= arıza başladıktan sonra geçen süre) göre doğru izolasyon oranı."""
    rng = np.random.default_rng(seed); res = {}
    for L in (8, 16, 24, 32, 48, 64, 96, 128):
        X, Y = [], []
        for k, w in enumerate(W):
            c = 1 + k % 3
            xf = inject(w, c, rng, onset=128 - L, min_len=1)[0]
            if effective_label(w, xf, c, 128 - L):
                X.append(xf); Y.append(c)
        p = logits(model, np.stack(X)).argmax(1)
        res[f"{L * 10}ms"] = float((p == np.array(Y)).mean())
    return res


def real_magnet_eval(model, data_dir):
    """BROAD gerçek mıknatıs/ofis kayıtları: |sapma|>0.15 olan pencereler 'gerçek mag arızası',
    <0.05 olanlar 'temiz' kabul edilir (yaklaşık etiket; yalnızca nitel kontrol)."""
    W, names = fixed_windows(load_trials(data_dir, "real_mag"), stride=64)
    dev = np.abs(W[:, 9]).max(1)
    p = logits(model, W).argmax(1)
    disturbed, clean = dev > 0.15, dev < 0.05
    return {"n_disturbed": int(disturbed.sum()), "n_clean": int(clean.sum()),
            "disturbed_pred_mag_rate": float((p[disturbed] == 3).mean()),
            "disturbed_pred_dist": np.bincount(p[disturbed], minlength=4).tolist(),
            "clean_false_alarm_rate": float((p[clean] != 0).mean()),
            "clean_pred_dist": np.bincount(p[clean], minlength=4).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--steps", type=int, default=200); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="ince ayar için başlangıç ağırlıkları (ör. BROAD model_a.pt)")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--aug-kart", action="store_true",
                    help="gerçek kart artırmaları: rastgele manyetik eğim açısı, gerçekçi mag gürültüsü ve tekrar eden örnekler")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); torch.set_num_threads(int(os.environ.get("NT", os.cpu_count())))
    rng = np.random.default_rng(a.seed)

    sampler = WindowSampler(load_trials(a.data, "train"), seed=a.seed,
                            rots=load_trial_rotations(a.data, "train") if a.aug_kart else None,
                            dip_range=(-90.0, 90.0) if a.aug_kart else None)
    Wval, _ = fixed_windows(load_trials(a.data, "val"))
    if a.aug_kart:
        # doğrulama da aynı kart gürültüsünü görsün; yoksa en iyi epoch seçimi artırmayı ödüllendirmez
        rv = np.random.default_rng(321)
        Wval_sec = np.stack([add_sensor_noise(w, rv, kart=True) for w in Wval])
    else:
        Wval_sec = Wval
    Xv, Yv, _, _ = fixed_fault_set(Wval_sec, seed=123, reps=2)
    model = ModelA(width=a.width)
    if a.init:
        model.load_state_dict(torch.load(a.init)); print("başlangıç ağırlıkları:", a.init)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * a.steps)
    si = torch.as_tensor(IN_SCALE_10)[None, :, None, None]
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    best, hist = -1, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = 0
        for _ in range(a.steps):
            clean = np.stack([add_sensor_noise(w, rng, kart=a.aug_kart) for w in sampler.sample(a.bs)])
            x, y = make_batch_a(clean, rng)
            out = model(torch.as_tensor(x)[:, :, None, :] * si)
            loss = lossf(out, torch.as_tensor(y))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        m = metrics(Yv, logits(model, Xv).argmax(1))
        hist.append({"epoch": ep, "loss": tl / a.steps, "val_macro_f1": m["macro_f1"], "val_fpr": m["fpr_normal_as_fault"]})
        print(f"ep {ep:2d} loss {tl / a.steps:.4f} val macroF1 {m['macro_f1']:.3f} FPR {m['fpr_normal_as_fault']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if m["macro_f1"] > best:
            best = m["macro_f1"]; torch.save(model.state_dict(), os.path.join(a.out, "model_a.pt"))

    model.load_state_dict(torch.load(os.path.join(a.out, "model_a.pt")))
    Wtest, _ = fixed_windows(load_trials(a.data, "test"))
    Xt, Yt, Tt, _ = fixed_fault_set(Wtest, seed=7, reps=2)
    pt = logits(model, Xt).argmax(1)
    per_type = {}
    for c in (1, 2, 3):
        for ft in FAULT_TYPES[GROUP_OF_CLASS[c]]:
            sel = (Yt == c) & (Tt == ft)
            per_type[f"{CLASSES[c]}/{ft}"] = float((pt[sel] == c).mean())
    # klasik baz çizgi: eşikler yalnız temiz doğrulama pencerelerinden
    det = Chi2Detector().fit(Wval, q=99.0)
    pb = det.predict(Xt)
    rep = {"width": a.width, "params": sum(p.numel() for p in model.parameters()),
           "best_val_macro_f1": best, "n_test_windows": int(len(Xt)),
           "test": metrics(Yt, pt), "test_recall_per_fault_type": per_type,
           "test_baseline_chi2": metrics(Yt, pb),
           "detection_vs_fault_duration": delay_curve(model, Wtest),
           "history": hist}
    if is_broad(a.data):
        rep["real_magnet_trials"] = real_magnet_eval(model, a.data)
    else:
        rep["gercek_ariza_kayitlari"] = evaluate_real(
            a.data, trial_files(a.data, "real"), lambda W: logits(model, W).argmax(1), metrics,
            baseline=lambda W: det.predict(W))
    json.dump(rep, open(os.path.join(a.out, "model_a_report.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rep.items() if k != "history"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
