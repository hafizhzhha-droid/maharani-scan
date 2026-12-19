"""Pakai: python train.py dataset.zip [--epochs 8]
Struktur zip: folder per produk, isinya foto. Contoh: dataset/indomie_goreng/1.jpg
"""
import argparse, csv, json, shutil, zipfile
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms as T

ap = argparse.ArgumentParser(); ap.add_argument("zip"); ap.add_argument("--epochs", type=int, default=8)
a = ap.parse_args()

root = Path("data"); shutil.rmtree(root, ignore_errors=True)
zipfile.ZipFile(a.zip).extractall(root)
EXT = (".jpg", ".jpeg", ".png", ".webp")

def find_root(p):
    subs = [d for d in p.iterdir() if d.is_dir() and not d.name.startswith(("__", "."))]
    if subs and all(any(f.suffix.lower() in EXT for f in d.iterdir()) for d in subs):
        return p
    for d in subs:
        r = find_root(d)
        if r: return r

data = find_root(root)
if not data: raise SystemExit("Folder kelas berisi gambar tidak ditemukan di zip.")
print("Dataset root:", data)
classes = [d for d in data.iterdir() if d.is_dir()]
counts = {d.name: sum(f.suffix.lower() in EXT for f in d.iterdir()) for d in classes}
print("Jumlah foto per kelas:", counts)
if len(classes) < 2: raise SystemExit("Minimal 2 kelas (folder produk). Ditemukan: %d" % len(classes))
if min(counts.values()) < 10: print("PERINGATAN: ada kelas dengan <10 foto, akurasi akan jelek.")

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tr = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1)), T.RandomHorizontalFlip(),
                T.ColorJitter(.3, .3, .3), T.ToTensor(), norm])
va = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])
ds_tr, ds_va = datasets.ImageFolder(data, tr), datasets.ImageFolder(data, va)
g = torch.Generator().manual_seed(0)
idx = torch.randperm(len(ds_tr), generator=g).tolist()
n_val = max(1, int(.15 * len(idx))) if len(idx) > 20 else 0
tl = DataLoader(Subset(ds_tr, idx[n_val:]), batch_size=16, shuffle=True)
vl = DataLoader(Subset(ds_va, idx[:n_val]), batch_size=32) if n_val else None

dev = "cuda" if torch.cuda.is_available() else "cpu"
m = models.mobilenet_v2(weights="DEFAULT")
for p in m.features.parameters(): p.requires_grad = False
m.classifier[1] = nn.Linear(1280, len(ds_tr.classes))
m.to(dev)
opt = torch.optim.Adam(m.classifier.parameters(), 1e-3); lossf = nn.CrossEntropyLoss()

for ep in range(a.epochs):
    m.train()
    for x, y in tl:
        x, y = x.to(dev), y.to(dev); opt.zero_grad(); lossf(m(x), y).backward(); opt.step()
    msg = f"epoch {ep+1}/{a.epochs}"
    if vl:
        m.eval(); ok = 0
        with torch.no_grad():
            for x, y in vl: ok += (m(x.to(dev)).argmax(1).cpu() == y).sum().item()
        msg += f" val_acc={ok/n_val:.2%}"
    print(msg)

Path("model").mkdir(exist_ok=True)
torch.save(m.cpu().state_dict(), "model/model.pt")
json.dump({"classes": ds_tr.classes, "data_root": str(data)}, open("model/classes.json", "w"))

if not Path("products.csv").exists():  # bikin template biar tinggal diisi
    with open("products.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["class_name", "barcode", "name", "type", "stock", "image"])
        for c in ds_tr.classes: w.writerow([c, "", c.replace("_", " ").title(), "", 0, ""])
    print("products.csv dibuat. Isi barcode, type, stock.")
print("Selesai. Jalankan: uvicorn app:app --host 0.0.0.0 --port 8000")
