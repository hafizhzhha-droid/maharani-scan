"""Jalankan SEKALI di laptop (venv aktif, torch terinstall): python export_onnx.py
Hasil: model/model.onnx (dipakai server tanpa torch, jadi muat di hosting gratis)."""
import json
import numpy as np, torch, torch.nn as nn
from torchvision import models
meta = json.load(open("model/classes.json")); n = len(meta["classes"])
if meta.get("arch") == "resnet18": m = models.resnet18(); m.fc = nn.Linear(512, n)
else: m = models.mobilenet_v2(); m.classifier[1] = nn.Linear(1280, n)
m.load_state_dict(torch.load("model/model.pt", map_location="cpu")); m.eval()
x = torch.randn(1, 3, 224, 224)
kw = dict(input_names=["input"], output_names=["logits"], dynamic_axes={"input": {0: "batch"}}, opset_version=17)
try: torch.onnx.export(m, x, "model/model.onnx", dynamo=False, **kw)
except TypeError: torch.onnx.export(m, x, "model/model.onnx", **kw)
import onnxruntime as ort
d = np.abs(ort.InferenceSession("model/model.onnx").run(None, {"input": x.numpy()})[0] - m(x).detach().numpy()).max()
print("Selisih torch vs onnx:", d, "(harus < 0.001)"); print("OK: model/model.onnx dibuat")
