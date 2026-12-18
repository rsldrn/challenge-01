"""Eğitilmiş ağırlıklar -> Sözleşme C'ye uygun model_a.onnx / model_b.onnx + dengeli calib_*.npy.

Kullanım: python export.py <veri_klasoru> <model_a.pt> <model_b.pt> <cikti_klasoru> [--width-a 32] [--width-b 32]
- ONNX giriş/çıkışı normalize birimlerde (preprocessing.NET_*_SCALE, Sözleşme C): ağ içi ölçekten
  kalan fark ilk Conv'a gömülür, Model B çıkışı normalize kalır (fdir_engine from_model_b_output ile çevirir).
  Böylece INT8'de tüm giriş kanalları benzer aralıkta nicemlenir.
- Opset 11, sabit şekil, BN Conv'a katlanır (eval + constant folding).
- PyTorch ile ONNX çıktısının aynı olduğu (max fark) ayrıca kontrol edilir: verify_onnx.py.
- calib: 80 pencere = 4 sınıf x 20; normal sınıfın yarısı hızlı dönüş pencerelerinden.
  --calib-kart <klasör>: gerçek kart pencereleri de eklenir (test-seti biçimi: etiketler.csv + ornekler/*.csv).
  INT8 aralıkları böylece kartın gerçek gürültü/eğim dağılımını da görür.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import argparse, csv, os
import numpy as np
import torch
from models import ModelA, ModelB
from dataset import load_trials, fixed_windows
from faults import inject, FAULT_TYPES, GROUP_OF_CLASS
from preprocessing import mask_window, net_input, NET_IN_SCALE_10, NET_IN_SCALE_13, load_csv, preprocess
from common import IN_SCALE_10, IN_SCALE_13, fold_scales, export_onnx

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("pt_a"); ap.add_argument("pt_b"); ap.add_argument("out")
ap.add_argument("--width-a", type=int, default=32); ap.add_argument("--width-b", type=int, default=32)
ap.add_argument("--calib-kart", action="append", default=[],
                help="gerçek kart pencereleri klasörü (etiketler.csv + ornekler/); birden çok verilebilir")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

ma = ModelA(width=a.width_a); ma.load_state_dict(torch.load(a.pt_a)); ma.eval()
mb = ModelB(width=a.width_b); mb.load_state_dict(torch.load(a.pt_b)); mb.eval()
# Ağ x*IN_SCALE bekliyor; ONNX'e x*NET_IN_SCALE gelecek -> kalan oran ilk Conv'a.
# Model B başı zaten fiziksel/OUT_SCALE_9 üretir (= normalize çıkış), çıkış ölçeği gömülmez.
fa = fold_scales(ma, IN_SCALE_10 / NET_IN_SCALE_10)
fb = fold_scales(mb, IN_SCALE_13 / NET_IN_SCALE_13)
export_onnx(fa, os.path.join(a.out, "model_a.onnx"), "x_in", "logits", 10)
export_onnx(fb, os.path.join(a.out, "model_b.onnx"), "x_masked", "y_recon", 13)

# --- dengeli kalibrasyon seti (eğitim kayıtlarından; test kayıtları kullanılmaz) ---
rng = np.random.default_rng(2026)
W, names = fixed_windows(load_trials(a.data, "train"), stride=64)
gyro_mag = np.linalg.norm(W[:, 3:6], axis=1).max(1)
moving = gyro_mag > 0.5
# "hızlı dönüş": hareketli pencerelerin en hızlı %25'i (dosya adından bağımsız; ekip verisinde de çalışır)
fast = moving & (gyro_mag >= np.percentile(gyro_mag[moving], 75))
pick = lambda pool, k: W[rng.choice(np.flatnonzero(pool), k, replace=False)]
normal = np.concatenate([pick(fast & moving, 10), pick(~fast & moving, 7), pick(gyro_mag < 0.2, 3)])
xa, xb, ya = [], [], []
for w in normal:
    xa.append(w); xb.append(mask_window(w, {"acc": True, "gyro": True, "mag": True})); ya.append(0)
for c in (1, 2, 3):
    g = GROUP_OF_CLASS[c]; types = FAULT_TYPES[g]
    for k, w in enumerate(pick(moving, 20)):
        xf, _, _ = inject(w, c, rng, ftype=types[k % len(types)])
        xa.append(xf); ya.append(c)
        # Model B kalibrasyonu: arızalı grup maskeli (canlı sistemde olduğu gibi)
        xb.append(mask_window(xf, {gg: gg != g for gg in ("acc", "gyro", "mag")}))
for d in a.calib_kart:
    for r in csv.DictReader(open(os.path.join(d, "etiketler.csv"))):
        t, acc, gyr, mag = load_csv(os.path.join(d, "ornekler", r["dosya_adi"]))
        w = preprocess(acc, gyr, mag, float(r["m0_norm"])).T.astype(np.float32); c = int(r["sinif"])
        xa.append(w); ya.append(c)
        g = GROUP_OF_CLASS.get(c)
        xb.append(mask_window(w, {gg: gg != g for gg in ("acc", "gyro", "mag")}))
    print("kart kalibrasyon pencereleri:", d, "toplam", len(xa))
xa = np.stack(xa)[:, :, None, :].astype(np.float32); xb = np.stack(xb)[:, :, None, :].astype(np.float32)
# calib dosyaları ONNX'e verilecek biçimde (normalize); referans için fiziksel kopyalar tutulur
xa_phys, xb_phys = xa, xb
xa = net_input(xa_phys[:, :, 0, :])[:, :, None, :]
xb = net_input(xb_phys[:, :, 0, :])[:, :, None, :]
# referans aynı kırpılmış girişten: fiziksel karşılığı = normalize / NET_IN_SCALE
xa_phys = xa / NET_IN_SCALE_10[None, :, None, None]
xb_phys = xb / NET_IN_SCALE_13[None, :, None, None]
np.save(os.path.join(a.out, "calib_model_a.npy"), xa)
np.save(os.path.join(a.out, "calib_model_b.npy"), xb)
np.save(os.path.join(a.out, "calib_labels.npy"), np.array(ya, np.int64))

# PyTorch referans çıktıları (katlanmamış model, fiziksel girişten) -> verify_onnx.py karşılaştırır
# Model B referansı normalize çıkıştır (ONNX çıkışıyla aynı birim).
with torch.no_grad():
    ref_a = (ma(torch.as_tensor(xa_phys) * torch.as_tensor(IN_SCALE_10)[None, :, None, None])).numpy()
    ref_b = (mb(torch.as_tensor(xb_phys) * torch.as_tensor(IN_SCALE_13)[None, :, None, None])).numpy()
np.savez(os.path.join(a.out, "torch_reference.npz"), a=ref_a, b=ref_b)
print("model_a.onnx, model_b.onnx, calib_a", xa.shape, "calib_b", xb.shape)
