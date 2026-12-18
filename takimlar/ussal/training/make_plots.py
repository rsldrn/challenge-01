"""T5 raporu grafikleri.
Kullanım: python make_plots.py <veri_klasoru> <model_b.pt> <width_b> <cikti_klasoru>
1) Sanal jiroskop örneği (gerçek / Model B / klasik LS)
2) Manyetik şiddet sapması ayrışması: temiz test kayıtları vs gerçek mıknatıs kayıtları
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import sys, os
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from models import ModelB
from dataset import load_trials, fixed_windows
from train_b import build_batch, predict
from baselines import ls_virtual_gyro_batch

data, pt, width, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
os.makedirs(out, exist_ok=True)
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

m = ModelB(width=width); m.load_state_dict(torch.load(pt))
W, names = fixed_windows(load_trials(data, "test"))
x, _ = build_batch(W, ["gyro"] * len(W)); P = predict(m, x)[:, 3:6]
L = ls_virtual_gyro_batch(W)
energy = np.abs(W[:, 3:6]).mean((1, 2))
# orta düzeyde hareketli, art arda 3 pencere (3.84 sn) seç
cand = [i for i in range(len(W) - 2) if names[i] == names[i + 2] and np.all((energy[i:i + 3] > 0.6) & (energy[i:i + 3] < 2.5))]
if not cand:   # yavaş hareketli veri: en hareketli ardışık 3 pencere
    cand = [max((i for i in range(len(W) - 2) if names[i] == names[i + 2]), key=lambda i: energy[i:i + 3].sum())]
i0 = cand[len(cand) // 2]
t = np.arange(384) / 100
fig, ax = plt.subplots(3, 1, figsize=(8, 5.5), sharex=True)
for k, lab in enumerate(["gx", "gy", "gz"]):
    cat = lambda A: np.concatenate([A[i0 + j, k] for j in range(3)])
    ax[k].plot(t, cat(W[:, 3:6]), color=INK, lw=2, label="Gerçek jiroskop")
    ax[k].plot(t, cat(P), color=BLUE, lw=2, label="Model B (sanal)")
    ax[k].plot(t, cat(L), color=ORANGE, lw=1.2, label="Klasik LS (türev)")
    ax[k].set_ylabel(f"{lab} (rad/s)"); ax[k].grid(axis="y", color="#e5e5e5", lw=0.6)
    for j in (1.28, 2.56): ax[k].axvline(j, color="#cccccc", lw=0.6, ls=":")
ax[0].legend(loc="upper right", ncol=3, frameon=False)
ax[2].set_xlabel("zaman (s) — 3 ardışık 128'lik pencere, test kaydı: " + names[i0].replace("broad_", ""))
fig.suptitle("Jiroskop gizlendiğinde ivme + manyetometreden sanal jiroskop (BROAD test)", color=INK)
fig.tight_layout(); fig.savefig(os.path.join(out, "sanal_jiro_ornek.png"), dpi=150); plt.close(fig)

# 2) mag norm sapması ayrışması
Wc, _ = fixed_windows(load_trials(data, "test"), stride=64)
real = load_trials(data, "real_mag")
Wm, nm = fixed_windows(real, stride=64) if real else (np.zeros((0, 10, 128), np.float32), np.array([], str))
# gerçek mıknatıs kayıtları: ekip verisinde real_mag_*, BROAD'da 28-36 numaralı kayıtlar
mag_trials = np.array([("real_mag" in s) or any(f"broad_{n}_" in s for n in range(28, 37)) for s in nm], bool)
dc = np.abs(Wc[:, 9]).max(1); dm = np.abs(Wm[mag_trials, 9]).max(1)
bins = np.logspace(-1.7, 0.2, 50)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.hist(dc, bins, color=BLUE, alpha=0.75, label=f"Temiz test kayıtları (n={len(dc)})")
if len(dm): ax.hist(dm, bins, color=ORANGE, alpha=0.75, label=f"Gerçek mıknatıslı kayıtlar (n={len(dm)})")
ax.set_xscale("log"); ax.set_xlabel("pencere içi max |‖m‖/‖m₀‖ − 1|  (kanal 9)"); ax.set_ylabel("pencere sayısı")
ax.axvline(0.15, color=INK2, ls="--", lw=1); ax.text(0.16, ax.get_ylim()[1] * 0.9, "0.15", color=INK2)
ax.legend(frameon=False); ax.set_title("Manyetik şiddet sapması: temiz vs mıknatıs", color=INK)
fig.tight_layout(); fig.savefig(os.path.join(out, "mag_sapma_ayrisma.png"), dpi=150); plt.close(fig)
print("temiz: p95=%.3f p99=%.3f | mıknatıs: %s" % (np.percentile(dc, 95), np.percentile(dc, 99),
      "medyan=%.3f, >0.15 oranı=%.2f" % (np.median(dm), (dm > 0.15).mean()) if len(dm) else "kayıt yok"))
