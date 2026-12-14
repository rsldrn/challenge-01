"""BROAD (Laidig vd. 2021, CC BY 4.0) HDF5 -> Sözleşme A formatında 100 Hz CSV.

Kullanım: python broad_to_csv.py <broad/data_hdf5 klasörü> <çıktı klasörü>
- 285.71 Hz -> 100 Hz: polifaz yeniden örnekleme (7/20, anti-aliasing filtreli)
- Birimler zaten SI (m/s^2, rad/s, uT) -> dönüşüm yok
- Optik referans yönelim (opt_quat) ve 'movement' bayrağı ayrıca <ad>_ref.npz içine (AOE için)
"""
import sys, os, glob, json
import numpy as np
import h5py
from scipy.signal import resample_poly

UP, DOWN = 7, 20   # 2000/7 Hz * 7/20 = 100 Hz

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
index = {}
for fn in sorted(glob.glob(os.path.join(src, "*.hdf5"))):
    name = os.path.splitext(os.path.basename(fn))[0]
    with h5py.File(fn, "r") as f:
        fs = float(f.attrs["sampling_rate"])
        assert abs(fs * UP / DOWN - 100.0) < 1e-6, fs
        cols = [resample_poly(f[k][()], UP, DOWN, axis=0, padtype="line") for k in ("imu_acc", "imu_gyr", "imu_mag")]
        n = min(len(c) for c in cols)
        data = np.concatenate([c[:n] for c in cols], axis=1)
        src_idx = np.clip(np.round(np.arange(n) / 100.0 * fs).astype(int), 0, len(f["imu_acc"]) - 1)
        quat = f["opt_quat"][()][src_idx]
        movement = f["movement"][()][src_idx]
    t_ms = np.arange(n) * 10.0
    csv = os.path.join(out, f"broad_{name}.csv")
    np.savetxt(csv, np.column_stack([t_ms, data]), delimiter=",", fmt="%.6f",
               header="timestamp_ms,ax,ay,az,gx,gy,gz,mx,my,mz", comments="")
    np.savez_compressed(os.path.join(out, f"broad_{name}_ref.npz"), opt_quat=quat, movement=movement)
    index[name] = {"samples": int(n), "seconds": n / 100.0,
                   "first_movement_s": float(np.argmax(movement) / 100.0)}
    print(name, n)
json.dump(index, open(os.path.join(out, "index.json"), "w"), indent=1)
