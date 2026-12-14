"""Ortak yardımcılar: ağ içi ölçekleme, metrikler, ONNX'e ölçek gömme."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import copy
import numpy as np
import torch
from preprocessing import ACC_SCALE

# Ağ içi sabit ölçekler (yalnız eğitimi kolaylaştırır; dışa aktarımda Conv ağırlıklarına gömülür,
# böylece ONNX girişi/çıkışı birebir Sözleşme B/C birimlerindedir).
# ACC_SCALE (Sözleşme B açık sorusu: /9.81) değişirse ağ içi ölçek otomatik uyum sağlar.
G_CH = 9.81 * ACC_SCALE          # ivme kanalında 1 g'nin sayısal değeri
IN_SCALE_10 = np.array([1 / G_CH] * 3 + [1 / 2.0] * 3 + [1.0] * 4, np.float32)
IN_SCALE_13 = np.concatenate([IN_SCALE_10, np.ones(3, np.float32)])
OUT_SCALE_9 = np.array([G_CH] * 3 + [2.0] * 3 + [1.0] * 3, np.float32)

GROUP_CH9 = {"acc": slice(0, 3), "gyro": slice(3, 6), "mag": slice(6, 9)}


def r2_nrmse(y_true, y_pred):
    """(N,3,T) -> eksen başına R^2 ve NRMSE (= RMSE / std), ayrıca ortalamaları."""
    yt = y_true.transpose(1, 0, 2).reshape(3, -1).astype(np.float64)
    yp = y_pred.transpose(1, 0, 2).reshape(3, -1).astype(np.float64)
    sse = ((yt - yp) ** 2).sum(1); sst = ((yt - yt.mean(1, keepdims=True)) ** 2).sum(1)
    r2 = 1 - sse / sst
    nrmse = np.sqrt(sse / yt.shape[1]) / yt.std(1)
    rmse = np.sqrt(sse / yt.shape[1])
    return {"r2_axes": r2.round(4).tolist(), "r2": float(r2.mean()),
            "nrmse_axes": nrmse.round(4).tolist(), "nrmse": float(nrmse.mean()),
            "rmse_axes": rmse.round(4).tolist()}


def fold_scales(model, in_scale, out_scale=None):
    """Girdi ölçeğini ilk Conv'a, çıktı ölçeğini son 1x1 Conv'a göm (kopya döner).
    Sıfır dolgu ile uyumlu: 0 * s = 0, yani maske kanallarında da birebir eşdeğer."""
    m = copy.deepcopy(model).eval()
    stem_conv = m.backbone.stem[0]
    with torch.no_grad():
        stem_conv.weight.mul_(torch.as_tensor(in_scale)[None, :, None, None])
        if out_scale is not None:
            s = torch.as_tensor(out_scale)
            m.head.weight.mul_(s[:, None, None, None]); m.head.bias.mul_(s)
    return m


def export_onnx(model, path, in_name, out_name, in_ch):
    model.eval()
    torch.onnx.export(model, torch.zeros(1, in_ch, 1, 128), path, input_names=[in_name],
                      output_names=[out_name], opset_version=11, do_constant_folding=True,
                      dynamic_axes=None, dynamo=False)
