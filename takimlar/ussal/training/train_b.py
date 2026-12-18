"""Model B (maskeli sanal sensör) eğitimi + değerlendirme.

Kullanım: python train_b.py <veri_klasoru> <cikti_klasoru> [--epochs 40] [--width 32]
Her adımda temiz pencerelerden bir grup (çoğunlukla jiroskop) maskelenir, ağ 9 kanalı geri kurar.
Çıktı: model_b.pt, model_b_report.json
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import argparse, json, os, time
import numpy as np
import torch
from models import ModelB
from dataset import load_trials, WindowSampler, fixed_windows, load_trial_rotations
from faults import add_sensor_noise
from preprocessing import mask_window
from common import IN_SCALE_13, OUT_SCALE_9, GROUP_CH9, r2_nrmse
from baselines import ls_virtual_gyro_batch

MASK_MODES = ["none", "acc", "gyro", "mag"]
MASK_P = [0.1, 0.2, 0.5, 0.2]      # T5 önceliği: sanal jiroskop


def health_of(mode):
    return {g: g != mode for g in ("acc", "gyro", "mag")}


def build_batch(clean, modes):
    x = np.stack([mask_window(w, health_of(md)) for w, md in zip(clean, modes)])
    y = clean[:, :9]
    return x[:, :, None, :], y[:, :, None, :]


def predict(model, x13, bs=1024):
    """Ham Sözleşme birimlerinde tahmin (ölçekler dahil)."""
    model.eval(); out = []
    si = torch.as_tensor(IN_SCALE_13)[None, :, None, None]; so = torch.as_tensor(OUT_SCALE_9)[None, :, None, None]
    with torch.no_grad():
        for i in range(0, len(x13), bs):
            out.append((model(torch.as_tensor(x13[i:i + bs]) * si) * so).numpy())
    return np.concatenate(out)[:, :, 0, :]


def evaluate(model, W, with_baseline=False):
    rep = {}
    for mode in ("gyro", "acc", "mag"):
        x, _ = build_batch(W, [mode] * len(W))
        P = predict(model, x)
        rep[f"{mode}_masked"] = r2_nrmse(W[:, GROUP_CH9[mode]], P[:, GROUP_CH9[mode]])
    x, _ = build_batch(W, ["none"] * len(W))
    P = predict(model, x)
    rep["none_masked_identity_r2"] = float(np.mean([r2_nrmse(W[:, s], P[:, s])["r2"] for s in GROUP_CH9.values()]))
    if with_baseline:
        rep["baseline_ls_gyro"] = r2_nrmse(W[:, 3:6], ls_virtual_gyro_batch(W))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--steps", type=int, default=150); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="ince ayar için başlangıç ağırlıkları (ör. BROAD model_b.pt)")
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
    model = ModelB(width=a.width)
    if a.init:
        model.load_state_dict(torch.load(a.init)); print("başlangıç ağırlıkları:", a.init)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * a.steps)
    si = torch.as_tensor(IN_SCALE_13)[None, :, None, None]
    so_inv = torch.as_tensor(1 / OUT_SCALE_9)[None, :, None, None]
    best, hist = -1e9, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = 0
        for _ in range(a.steps):
            clean = np.stack([add_sensor_noise(w, rng, kart=a.aug_kart) for w in sampler.sample(a.bs)])
            modes = rng.choice(MASK_MODES, size=a.bs, p=MASK_P)
            x, y = build_batch(clean, modes)
            x = torch.as_tensor(x) * si; y = torch.as_tensor(y) * so_inv
            # maskelenen grubun kanallarına 4 kat ağırlık
            wgt = torch.ones(a.bs, 9, 1, 1)
            for k, md in enumerate(modes):
                if md != "none":
                    wgt[k, GROUP_CH9[md]] = 4.0
            loss = (wgt * (model(x) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        r = evaluate(model, Wval)
        score = r["gyro_masked"]["r2"]
        hist.append({"epoch": ep, "loss": tl / a.steps, "val_gyro_r2": score,
                     "val_acc_r2": r["acc_masked"]["r2"], "val_mag_r2": r["mag_masked"]["r2"]})
        print(f"ep {ep:2d} loss {tl / a.steps:.4f} val R2 gyro {score:.3f} acc {r['acc_masked']['r2']:.3f} "
              f"mag {r['mag_masked']['r2']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if score > best:
            best = score; torch.save(model.state_dict(), os.path.join(a.out, "model_b.pt"))

    model.load_state_dict(torch.load(os.path.join(a.out, "model_b.pt")))
    Wtest, names = fixed_windows(load_trials(a.data, "test"))
    rep = {"width": a.width, "params": sum(p.numel() for p in model.parameters()),
           "best_val_gyro_r2": best, "n_test_windows": int(len(Wtest)),
           "val": evaluate(model, Wval, with_baseline=True),
           "test": evaluate(model, Wtest, with_baseline=True), "history": hist}
    # kayıt bazında jiroskop R^2 (hangi hareket tipinde zorlanıyor?)
    x, _ = build_batch(Wtest, ["gyro"] * len(Wtest)); P = predict(model, x)
    rep["test_gyro_r2_per_trial"] = {n: round(r2_nrmse(Wtest[names == n, 3:6], P[names == n, 3:6])["r2"], 3)
                                     for n in np.unique(names)}
    json.dump(rep, open(os.path.join(a.out, "model_b_report.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("params", "best_val_gyro_r2", "test", "test_gyro_r2_per_trial")}, indent=1))


if __name__ == "__main__":
    main()
