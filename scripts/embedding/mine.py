"""re-mine hard negatives with a fine-tuned model, reusing tokenized chunks. usage: mine2.py <model_dir> <tag>"""
import os; os.environ.setdefault("USER","u")
import sys,glob,gzip,json,time,threading,queue,numpy as np,torch
sys.path.insert(0,"/work/scripts"); from lib import *
torch.Tensor.pin_memory=lambda s,*a,**k:s
M,TAG=sys.argv[1:3]; tok,m=load(M); todo=[]
for kind,d in(("pr","neg"),("gen","neg_gen")):
    o=f"/work/data/{d}{TAG}"; os.makedirs(o,exist_ok=True); todo+=[(kind,f,o+"/"+os.path.basename(f)) for f in sorted(glob.glob(f"/work/data/{d}/*.json")) if not os.path.exists(o+"/"+os.path.basename(f))]
Q=queue.Queue(16); it=iter(todo); lk=threading.Lock()
def prep():
  try:
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(M)
    while True:
        with lk: x=next(it,None)
        if x is None: Q.put(None); return
        kind,f,o=x; j=json.load(open(f))
        if j["split"]!="train" or not j["rows"]: continue
        z=np.load(f[:-5]+".npz"); I,O=z["ids"],z["off"]; ap={}
        if kind=="pr":
            c=np.load(f[:-5]+".cls.npy").astype(bool); r=json.load(gzip.open("/work/data/pr/"+os.path.basename(f)[:-5]+".json.gz")); ap={p["id"]:(p["allpos"],p["stale"]) for p in r["prs"]}; del r
        else: c=np.ones(len(O)-1,dtype=bool)
        Q.put((kind,j,o,I,O,c,ap,toks(tok,[PRE+x["title"] for x in j["rows"]],64),toks(tok,[PRE+x["desc"] for x in j["rows"]],256)))
  except Exception:
    import traceback; traceback.print_exc(); os._exit(1)
W=4; [threading.Thread(target=prep,daemon=True).start() for _ in range(W)]; t=time.time(); n=c_=done=0; ranks=[]
while done<W:
    x=Q.get()
    if x is None: done+=1; continue
    kind,j,o,I,O,c,ap,qt,qf=x; nc=len(O)-1; D=encode(m,[I[O[i]:O[i+1]] for i in range(nc)]).float(); E1=encode(m,qt).float(); E2=encode(m,qf).float(); C=torch.tensor(~c,device="cuda")
    for i,r in enumerate(j["rows"]):
        a,st=ap.get(r["id"],(r["pos"],[]))
        for w,S in(("title",E1[i]),("desc",E2[i])):
            S=D@S; s=S.clone(); s[C]=-9; s[torch.tensor(st,device="cuda",dtype=torch.long)]=-9; ps=S[r["pos"]]; s[torch.tensor(a,device="cuda",dtype=torch.long)]=-9; v,ix=s.topk(min(40,nc)); r["r_"+w]=((s[None]>ps[:,None]).sum(1)+1).tolist(); r["neg_"+w]=[p for p,b in zip(ix.tolist(),v.tolist()) if b>-5]
        if kind=="pr": ranks.append(min(r["r_title"]+r["r_desc"]))
    json.dump(j,open(o+".tmp","w")); os.replace(o+".tmp",o); n+=1; c_+=nc
    if n%200==0: a=np.array(ranks); print(n,len(todo),c_,f"{time.time()-t:.0f}s best rank top1/5/20",[round(float((a<=k).mean()),3) for k in(1,5,20)],flush=True)
print("DONE",n,c_,f"{time.time()-t:.0f}s")
