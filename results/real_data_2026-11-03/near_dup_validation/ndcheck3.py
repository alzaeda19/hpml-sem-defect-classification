import sys, numpy as np, time
from pathlib import Path
from PIL import Image, ImageFilter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from semdefect.data.dataset import read_csv_rows, raw_to_index
from verify_dataset import dhash, near_duplicates
root = Path("data_real/carinthia"); rows = read_csv_rows(root/"data/carinthia.csv")
names = [r["file_name"] for r in rows]; y = np.array([raw_to_index(r["label"]) for r in rows])
R=160; m=np.ones((R,R),bool); m[R//4:3*R//4, R//4:3*R//4]=False
X=np.zeros((len(rows), int(m.sum())), np.float32); h8={}
t=time.time()
for i, r in enumerate(rows):
    im = Image.open(root/r["image_path"]).convert("L"); im = im.crop((0,0,im.size[0]-4,im.size[1]))
    h8[names[i]] = dhash(im, 8)
    s = im.resize((R,R), Image.Resampling.BOX)
    a=np.asarray(s,np.float32)-np.asarray(s.filter(ImageFilter.GaussianBlur(3)),np.float32)
    X[i]=a[m]
X-=X.mean(1,keepdims=True); X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-8
C=X@X.T; np.fill_diagonal(C,-1); print("t",time.time()-t)
iu=np.triu_indices(len(names),1); allc=C[iu]
print("bg all-pairs pct[50,99,99.9,99.99,100]", np.percentile(allc,[50,99,99.9,99.99,100]).round(3))
hist,edges=np.histogram(allc,bins=np.arange(-0.3,1.0001,0.05)); print({round(float(e),2):int(h) for e,h in zip(edges,hist) if h})
for th in (0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8): print("pairs >=",th,int((allc>=th).sum()))
idx={n:i for i,n in enumerate(names)}
print("first hp pair bg r", C[idx["6830f9ceb59a485681c6f5392493edc9.jpg"], idx["b76d11f40521489ca4d2bf47804d81d1.jpg"]])
pairs,_=near_duplicates(h8,2,64); pc=np.array([C[idx[p["a"]],idx[p["b"]]] for p in pairs])
print("bg over dhash8 pairs pct[50,99,100]", np.percentile(pc,[50,99,100]).round(3))
order=np.argsort(-allc)
for t in order[:25]: a,b=iu[0][t],iu[1][t]; print(round(float(allc[t]),3), names[a][:8], y[a]+1, names[b][:8], y[b]+1)
np.save(Path(sys.argv[1])/"bgC.npy", C)
# montage at quantiles of top tail
picks=[0,5,20, int((allc>=0.3).sum())-1, int((allc>=0.2).sum())-1, int((allc>=0.15).sum())-1]
M=Image.new("L",(2*240+10,len(picks)*250),255)
for j,k in enumerate(picks):
    t=order[k]; a,b=iu[0][t],iu[1][t]; print("montage row",j,round(float(allc[t]),3))
    for c,n in enumerate((names[a],names[b])):
        M.paste(Image.open(root/f"data/images/{n}").convert("L").resize((240,240)),(c*250,j*250))
M.save(Path(sys.argv[1])/"montage_bg.png")
