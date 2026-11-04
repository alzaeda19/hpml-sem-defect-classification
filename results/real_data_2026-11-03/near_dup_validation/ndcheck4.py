import sys, numpy as np
from pathlib import Path
from PIL import Image, ImageFilter
sys.path.insert(0, "src")
from semdefect.data.dataset import read_csv_rows, raw_to_index
root = Path("data_real/carinthia"); rows = read_csv_rows(root/"data/carinthia.csv")
names=[r["file_name"] for r in rows]; y=[raw_to_index(r["label"])+1 for r in rows]
top=np.load(Path(sys.argv[1])/"hpC_top.npy")
def load(n):
    im=Image.open(root/f"data/images/{n}").convert("L"); im=im.crop((0,0,im.size[0]-4,im.size[1]))
    a=np.asarray(im,np.float32); b=np.asarray(im.filter(ImageFilter.GaussianBlur(2)),np.float32)
    return a, b  # b = lightly denoised
res=[]
for a,b in top.T:
    A,Ab=load(names[a]); B,Bb=load(names[b])
    r=np.corrcoef(Ab.ravel(),Bb.ravel())[0,1]; mad=np.abs(A-B).mean()
    res.append((float(r),float(mad),int(a),int(b)))
res.sort(key=lambda t:-t[0])
rs=np.array([t[0] for t in res]); print("denoised full-res r over top400 hp pairs pct[0,50,90,99,100]", np.percentile(rs,[0,50,90,99,100]).round(3))
print("sorted top 15 r:", [round(t[0],3) for t in res[:15]])
print("gaps between consecutive top 15:", np.round(-np.diff(rs[:15]),3))
for t in res[:6]: print(round(t[0],3), round(t[1],2), names[t[2]], y[t[2]], names[t[3]], y[t[3]])
M=Image.new("L",(2*240+10,6*250),255)
for j,t in enumerate(res[:6]):
    for c,i in enumerate(t[2:]): M.paste(Image.open(root/f"data/images/{names[i]}").convert("L").resize((240,240)),(c*250,j*250))
M.save(Path(sys.argv[1])/"montage_full.png")
