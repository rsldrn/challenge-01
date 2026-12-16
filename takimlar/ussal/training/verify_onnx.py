"""Sözleşme C doğrulaması (final modeller): isimler, şekiller, izinli operatörler, stride/dilation,
onnxruntime çıkarımı ve PyTorch ile sayısal eşdeğerlik.
Kullanım: python verify_onnx.py <klasor>      (onnx'i torch ile aynı süreçte import ETMEYİN)"""
import sys, os, numpy as np, onnx, onnxruntime as ort
d = sys.argv[1]
ALLOWED = {"Conv", "BatchNormalization", "Relu", "Add", "GlobalAveragePool", "Flatten"}
SPEC = {"model_a.onnx": ("x_in", [1, 10, 1, 128], "logits", [1, 4], "calib_model_a.npy", "a"),
        "model_b.onnx": ("x_masked", [1, 13, 1, 128], "y_recon", [1, 9, 1, 128], "calib_model_b.npy", "b")}
ref = np.load(os.path.join(d, "torch_reference.npz")) if os.path.exists(os.path.join(d, "torch_reference.npz")) else None
ok = True
def dims(v): return [x.dim_value for x in v.type.tensor_type.shape.dim]
for f, (iname, ishape, oname, oshape, cal, key) in SPEC.items():
    m = onnx.load(os.path.join(d, f)); onnx.checker.check_model(m, full_check=True)
    g = m.graph; ops = sorted({n.op_type for n in g.node})
    i, o = g.input[0], g.output[0]
    checks = {"opset": m.opset_import[0].version, "giriş": (i.name, dims(i)), "çıkış": (o.name, dims(o)),
              "isim/şekil uygun": i.name == iname and dims(i) == ishape and o.name == oname and dims(o) == oshape,
              "float32": i.type.tensor_type.elem_type == 1 and o.type.tensor_type.elem_type == 1,
              "operatörler": ops, "yasak op yok": set(ops) <= ALLOWED}
    strides = {tuple(a.ints) for n in g.node if n.op_type == "Conv" for a in n.attribute if a.name == "strides"}
    dil = sorted({tuple(a.ints) for n in g.node if n.op_type == "Conv" for a in n.attribute if a.name == "dilations"})
    checks["stride"] = strides; checks["dilation"] = dil; checks["stride simetrik"] = strides <= {(1, 1)}
    s = ort.InferenceSession(os.path.join(d, f), providers=["CPUExecutionProvider"])
    c = np.load(os.path.join(d, cal))
    ys = np.concatenate([s.run([oname], {iname: c[k:k + 1]})[0] for k in range(len(c))])
    checks["calib"] = (c.shape, str(c.dtype)); checks["ORT çıktı sonlu"] = (ys.shape, bool(np.isfinite(ys).all()))
    if ref is not None:
        diff = float(np.abs(ys - ref[key]).max()); checks["PyTorch ile max fark"] = diff
        ok &= diff < 1e-3
    if key == "a" and os.path.exists(os.path.join(d, "calib_labels.npy")):
        lab = np.load(os.path.join(d, "calib_labels.npy"))
        checks["calib doğruluk (ORT)"] = float((ys.argmax(1) == lab).mean())
    # INT8 giriş benzetimi: tek ölçekli (2'nin kuvveti) nicemlemede en küçük kanal kaç adım kaplıyor?
    amax = np.abs(c).max(axis=(0, 2, 3)); step = 2.0 ** np.ceil(np.log2(np.abs(c).max() / 127))
    checks["INT8 adım / en dar kanal aralığı"] = (float(step), float(amax[amax > 0].min()))
    ok &= amax[amax > 0].min() >= 8 * step   # her kanal en az ~8 adım
    checks["parametre"] = int(sum(np.prod(t.dims) for t in g.initializer))
    print("==", f); [print(f"  {k}: {v}") for k, v in checks.items()]
    ok &= checks["isim/şekil uygun"] and checks["float32"] and checks["yasak op yok"] and checks["stride simetrik"] and checks["ORT çıktı sonlu"][1]
print("SONUÇ:", "GEÇTİ" if ok else "KALDI"); sys.exit(0 if ok else 1)
