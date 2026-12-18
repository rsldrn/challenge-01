"""Pencere içi konuma göre sanal jiroskop R^2 (canlı sistemde en yeni örnek = pencere sonu).
Kullanım: python eval_position.py <veri> <model_b.pt> <width>"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import sys, json, numpy as np, torch
from models import ModelB
from dataset import load_trials, fixed_windows
from train_b import build_batch, predict
from common import r2_nrmse
m = ModelB(width=int(sys.argv[3])); m.load_state_dict(torch.load(sys.argv[2]))
W, _ = fixed_windows(load_trials(sys.argv[1], "test"))
P = predict(m, build_batch(W, ["gyro"] * len(W))[0])
res = {}
for a, b in ((0, 16), (16, 112), (111, 112), (112, 128), (127, 128)):   # 111 = K-07 okuma noktası
    res[f"{a}-{b}"] = round(r2_nrmse(W[:, 3:6, a:b], P[:, 3:6, a:b])["r2"], 3)
print(json.dumps(res))
