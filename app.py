import csv, io, json, os
from pathlib import Path
from fastapi import FastAPI, File, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

THRESHOLD = float(os.getenv("PHOTO_THRESHOLD", "0.5"))  # di bawah ini = "tidak dikenali" (atur lewat env)
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
net, CLASSES, DATA, probs = None, [], None, None
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# Mode foto: pakai ONNX (ringan, cocok untuk server gratis) bila ada; kalau tidak, pakai PyTorch.
# File model dicari di folder model/ lalu di folder utama. Barcode dan chatbot jalan tanpa model.
MODEL_DIR = next((d for d in (Path("model"), Path(".")) if (d / "classes.json").exists()
                  and ((d / "model.onnx").exists() or (d / "model.pt").exists())), None)
if MODEL_DIR is not None:
    from PIL import Image
    meta = json.load(open(MODEL_DIR / "classes.json"))
    CLASSES, DATA = meta["classes"], Path(meta["data_root"])
    if (MODEL_DIR / "model.onnx").exists():
        import numpy as np, onnxruntime as ort
        net = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), providers=["CPUExecutionProvider"])
        def probs(img):
            w, h = img.size; sc = 256 / min(w, h)  # setara Resize(256) + CenterCrop(224)
            img = img.resize((max(224, int(w * sc)), max(224, int(h * sc))), Image.BILINEAR)
            w, h = img.size; l, t = (w - 224) // 2, (h - 224) // 2
            a = (np.asarray(img.crop((l, t, l + 224, t + 224)), dtype=np.float32) / 255 - MEAN) / STD
            z = net.run(None, {"input": a.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
            e = np.exp(z - z.max()); return (e / e.sum()).tolist()
    else:
        import torch, torch.nn as nn
        from torchvision import models, transforms as T
        if meta.get("arch") == "resnet18":
            net = models.resnet18(); net.fc = nn.Linear(512, len(CLASSES))
        else:
            net = models.mobilenet_v2(); net.classifier[1] = nn.Linear(1280, len(CLASSES))
        net.load_state_dict(torch.load(MODEL_DIR / "model.pt", map_location="cpu")); net.eval()
        prep = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])
        def probs(img):
            with torch.no_grad(): return torch.softmax(net(prep(img).unsqueeze(0)), 1)[0].tolist()
print("Model foto:", "AKTIF dari " + str(MODEL_DIR) if MODEL_DIR else "TIDAK ditemukan", "| isi folder kerja:", sorted(p.name for p in Path(".").iterdir())[:30], flush=True)

def products():  # dibaca ulang tiap request, edit CSV langsung kebaca
    with open("products.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def card(p):
    img = p.get("image") or ""
    if not img and DATA and (DATA / p["class_name"]).exists():
        first = next((x for x in sorted((DATA / p["class_name"]).glob("*")) if x.suffix.lower() in IMG_EXT), None)
        img = f"/img/{p['class_name']}/{first.name}" if first else ""
    return {"found": True, "name": p["name"], "type": p["type"], "stock": int(p["stock"] or 0), "image": img}

from chat import router as chat_router

app = FastAPI(title="Maharani Scan API", version="1.0")

@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):  # format error seragam sesuai kontrak API
    return JSONResponse(status_code=422, content={"ok": False, "error": {"code": "INVALID_INPUT",
        "message": "Input tidak valid: pastikan field terisi dan panjangnya sesuai."}})
# Ganti "*" dengan domain website saat produksi
app.add_middleware(CORSMiddleware, allow_origins=[os.getenv("ALLOWED_ORIGIN", "*")], allow_methods=["*"], allow_headers=["*"])

@app.get("/api/health")
def health():
    return {"ok": True, "barcode": True, "photo_model": net is not None, "classes": len(CLASSES), "products": len(products()),
            "diagnosis": {"model_dir": str(MODEL_DIR), "folder_model": sorted(p.name for p in Path("model").glob("*")) if Path("model").exists() else None}}

@app.get("/api/barcode/{code}")
def barcode(code: str):
    for p in products():
        if p["barcode"].strip() == code.strip(): return card(p)
    return {"found": False, "message": f"Barcode {code} belum terdaftar"}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if net is None:
        return {"found": False, "message": "Model foto belum tersedia (belum ditraining)"}
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        return {"found": False, "message": "File bukan gambar yang valid"}
    pr = probs(img)
    names = {p["class_name"]: p["name"] for p in products()}
    order = sorted(range(len(pr)), key=lambda k: -pr[k])
    alts = [{"name": names.get(CLASSES[k], CLASSES[k]), "confidence": round(pr[k], 3)} for k in order[:3]]
    i, conf = order[0], pr[order[0]]
    if conf < THRESHOLD:
        return {"found": False, "alternatives": alts,
                "message": f"Produk tidak dikenali (tebakan terdekat: {alts[0]['name']}, {conf:.0%})"}
    p = next((p for p in products() if p["class_name"] == CLASSES[i]), None)
    if not p: return {"found": False, "message": "Produk belum ada di products.csv"}
    return {**card(p), "confidence": round(conf, 3), "alternatives": alts}

app.include_router(chat_router)
if DATA and DATA.exists(): app.mount("/img", StaticFiles(directory=DATA), name="img")
app.mount("/", StaticFiles(directory="static", html=True), name="static")
