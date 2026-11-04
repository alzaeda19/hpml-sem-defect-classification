import sys, numpy as np, time
from pathlib import Path
from PIL import Image, ImageFilter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from semdefect.data.dataset import read_csv_rows, raw_to_index
from verify_dataset import dhash, near_duplicates
root = Path("data_real/carinthia"); rows = read_csv_rows(root/"data/carinthia.csv")
names = [r["file_name"] for r in rows]; y = np.array([raw_to_index(r["label"]) for r in rows])
R=128
hp = np.zeros((len(rows), R*R), np.float32); h8={}
for i, r in enumerate(rows):
    im = Image.open(root/r["image_path"]).convert("L"); im = im.crop((0,0,im.size[0]-4,im.size[1]))
    h8[names[i]] = dhash(im, 8)
    s = im.resize((R,R), Image.Resampling.BOX)
    a = np.asarray(s, np.float32); b = np.asarray(s.filter(ImageFilter.GaussianBlur(4)), np.float32)
    hp[i] = (a-b).ravel()
Z = hp - hp.mean(1, keepdims=True); Z /= np.linalg.norm(Z,axis=1,keepdims=True)+1e-8
C = Z@Z.T; np.fill_diagonal(C,-1)
iu = np.triu_indices(len(names),1); allc=C[iu]
print("hp128 all-pairs pct[50,99,99.9,99.99,100]", np.percentile(allc,[50,99,99.9,99.99,100]).round(3))
print("hp128 per-image max pct[50,90,99,100]", np.percentile(C.max(1),[50,90,99,100]).round(3))
hist,edges=np.histogram(allc,bins=np.arange(-0.2,1.0001,0.05)); print("hist all pairs (bin lo:count)", {round(e,2):int(h) for e,h in zip(edges,hist) if h})
pairs,_=near_duplicates(h8,2,64); idx={n:i for i,n in enumerate(names)}
pc=np.array([C[idx[p["a"]],idx[p["b"]]] for p in pairs])
print("hp128 over dhash8<=2 pairs pct[50,90,99,100]", np.percentile(pc,[50,90,99,100]).round(3), "n>=0.5", int((pc>=0.5).sum()))
for th in (0.3,0.4,0.5,0.6,0.7,0.8,0.9): print("all pairs hp128 >=",th, int((allc>=th).sum()))
top = np.argsort(-allc)[:12]
for t in top: a,b=iu[0][t],iu[1][t]; print(round(float(allc[t]),3), names[a], y[a]+1, names[b], y[b]+1)
np.save(Path(sys.argv[1])/"hpC_top.npy", np.stack([iu[0][np.argsort(-allc)[:400]], iu[1][np.argsort(-allc)[:400]]]))
# montage: top 3 hp pairs, 3 random dhash d0 pairs
rng=np.random.default_rng(1); d0=[p for p in pairs if p["distance"]==0]
sel=[(names[iu[0][t]],names[iu[1][t]]) for t in top[:3]]+[(d0[k]["a"],d0[k]["b"]) for k in rng.choice(len(d0),3,replace=False)]
M=Image.new("L",(2*240+10,6*240+50),255)
for j,(a,b) in enumerate(sel):
    for k,n in enumerate((a,b)):
        M.paste(Image.open(root/f"data/images/{n}").convert("L").resize((240,240)),(k*250,j*250))
M.save(Path(sys.argv[1])/"montage.png")
