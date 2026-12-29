"""mine hard negatives for the cleaned queries. usage: mine_clean.py <model_dir>  reads out/fs/fixed.jsonl, writes data/neg3/*.json and out/fs/ver_in.jsonl"""
import os; os.environ.setdefault("USER","u")
import sys,gzip,json,time,collections,random,threading,queue,numpy as np,torch
sys.path.insert(0,"/work/scripts"); from lib import *
torch.Tensor.pin_memory=lambda s,*a,**k:s
tok,m=load(sys.argv[1]); B=collections.defaultdict(list)
for l in open("/work/out/fs/fixed.jsonl"): r=json.loads(l); B[r["b"]].append(r)
os.makedirs("/work/data/neg3",exist_ok=True); Q=queue.Queue(12); it=iter(sorted(B)); lk=threading.Lock()
def prep():
  try:
    while True:
        with lk: b=next(it,None)
        if b is None: Q.put(None); return
        z=np.load(f"/work/data/neg/{b}.npz"); c=np.load(f"/work/data/neg/{b}.cls.npy").astype(bool); r=json.load(gzip.open(f"/work/data/pr/{b}.json.gz")); Q.put((b,z["ids"],z["off"],c,r["chunks"],{p["id"]:(p["allpos"],p["stale"]) for p in r["prs"]}))
  except Exception:
    import traceback; traceback.print_exc(); os._exit(1)
W=5; [threading.Thread(target=prep,daemon=True).start() for _ in range(W)]; done=n=nq=0; t=time.time(); V=open("/work/out/fs/ver_in.jsonl","w"); rk=collections.defaultdict(list)
while done<W:
    x=Q.get()
    if x is None: done+=1; continue
    b,I,O,c,C,ap=x; nc=len(O)-1; D=encode(m,[I[O[i]:O[i+1]] for i in range(nc)]).float(); bad0=torch.tensor(~c,device="cuda"); out=[]; H={}
    qs=[(r,q) for r in B[b] for q in r["qs"]]; E=encode(m,toks(tok,[PRE+q["text"] for _,q in qs],256)).float()
    for (r,q),e in zip(qs,E):
        a,st=ap[r["id"]]; S=D@e; s=S.clone(); s[bad0]=-9; s[torch.tensor(sorted(set(a)|set(st)|set(r["right"])),device="cuda",dtype=torch.long)]=-9
        best=S[q["pos"]].max(); rk[q["w"]].append(int((s>best).sum())+1); v,ix=s.topk(min(40,nc)); neg=[i for i,y in zip(ix.tolist(),v.tolist()) if y>-5]
        if len(neg)<7: continue
        o=dict(id=r["id"]+"|"+q["w"],w=q["w"],text=q["text"],pos=q["pos"],neg=neg,mask=sorted(set(a)|set(r["right"]))); out.append(o); nq+=1
        if q["w"] in("kw","q"): H.setdefault(r["id"],{})[q["w"]]=o
    for k,h in H.items():
        if "q" not in h: continue
        ids=[h["q"]["pos"][0]]
        for i in h["q"]["neg"][:5]+h.get("kw",h["q"])["neg"][:4]:
            if i not in ids: ids.append(i)
        random.Random(k).shuffle(ids); V.write(json.dumps(dict(id=k,repo=B[b][0]["repo"],query=h["q"]["text"],ids=ids,cands=[dict(path=C[i][0],text=C[i][4][:1200]) for i in ids]))+"\n")
    json.dump(dict(b=b,repo=B[b][0]["repo"],rows=out),open(f"/work/data/neg3/{b}.json","w")); n+=1
    if n%200==0: print(n,len(B),nq,f"{time.time()-t:.0f}s",{w:(round(float(np.mean(np.array(y)==1)),3),round(float(np.mean(np.array(y)<=10)),3)) for w,y in rk.items()},flush=True)
print("DONE",n,nq,f"{time.time()-t:.0f}s",{w:(round(float(np.mean(np.array(y)==1)),3),round(float(np.mean(np.array(y)<=10)),3)) for w,y in rk.items()})
