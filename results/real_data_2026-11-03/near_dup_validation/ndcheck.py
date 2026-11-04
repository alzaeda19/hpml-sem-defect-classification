import sys, json, numpy as np, time
from pathlib import Path
from PIL import Image
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from semdefect.data.dataset import read_csv_rows, raw_to_index
from verify_dataset import dhash, near_duplicates
root = Path("data_real/carinthia"); rows = read_csv_rows(root/"data/carinthia.csv")
names = [r["file_name"] for r in rows]; y = np.array([raw_to_index(r["label"]) for r in rows])
t=time.time()
full = {}
small = np.zeros((len(rows), 64*64), np.float32)
h8 = {}
for i, r in enumerate(rows):
    im = Image.open(root/r["image_path"]).convert("L"); im = im.crop((0,0,im.size[0]-4,im.size[1]))
    h8[names[i]] = dhash(im, 8)
    small[i] = np.asarray(im.resize((64,64), Image.Resampling.BOX), np.float32).ravel()
print("load", time.time()-t)
def full_img(n):
    im = Image.open(root/f"data/images/{n}").convert("L"); a=np.asarray(im, np.float32)[:, :-4]; return a
def pair_metrics(a, b):
    A, B = full_img(a), full_img(b)
    mad = float(np.abs(A-B).mean())
    r = float(np.corrcoef(A.ravel(), B.ravel())[0,1])
    return mad, r
pairs, groups = near_duplicates(h8, 2, 64)
rng = np.random.default_rng(0)
idx = {n:i for i,n in enumerate(names)}
out = {}
for d in (0,1,2):
    P = [p for p in pairs if p["distance"]==d]
    sel = rng.choice(len(P), 150, replace=False)
    m = np.array([pair_metrics(P[k]["a"], P[k]["b"]) for k in sel])
    out[f"dhash8_d{d}"] = m
c3 = np.nonzero(y==2)[0]
rp = [(names[a], names[b]) for a,b in rng.choice(c3, (150,2)) if a!=b]
out["random_c3"] = np.array([pair_metrics(a,b) for a,b in rp])
ra = [(names[a], names[b]) for a,b in rng.choice(len(names), (150,2)) if a!=b]
out["random_any"] = np.array([pair_metrics(a,b) for a,b in ra])
for k,m in out.items():
    print(k, "n", len(m), "MAD pct[5,50,95]", np.percentile(m[:,0],[5,50,95]).round(2), "r pct[5,50,95,max]", np.percentile(m[:,1],[5,50,95,100]).round(3))
# all-pairs correlation at 64x64
Z = small - small.mean(1, keepdims=True); Z /= np.linalg.norm(Z, axis=1, keepdims=True)+1e-8
t=time.time(); C = Z @ Z.T; np.fill_diagonal(C, -1); print("corr", time.time()-t)
mx = C.max(1)
print("per-image max r64 pct[50,90,99,99.9,100]", np.percentile(mx,[50,90,99,99.9,100]).round(3))
iu = np.triu_indices(len(names), 1); allc = C[iu]
print("all-pairs r64 pct[50,99,99.9,99.99,100]", np.percentile(allc,[50,99,99.9,99.99,100]).round(3))
for th in (0.9,0.95,0.98,0.99):
    print("pairs r64 >=", th, int((allc>=th).sum()))
np.save(Path(sys.argv[1])/"maxr64.npy", mx)
