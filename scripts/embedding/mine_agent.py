"""mine hard negatives for the agent-style searches. usage: mine_agent.py <model_dir>
reads out/fs/agent-style.jsonl, out/fs/fixed.jsonl and data/neg3; writes data/neg4/*.json = neg3 rows + agent rows"""
import os; os.environ.setdefault("USER","u")
import sys,gzip,json,time,collections,glob,threading,queue,numpy as np,torch
sys.path.insert(0,"/work/scripts"); from lib import *
torch.Tensor.pin_memory=lambda s,*a,**k:s
tok,m=load(sys.argv[1]); B=collections.defaultdict(list); RT={}
for l in open("/work/out/fs/fixed.jsonl"): r=json.loads(l); RT[r["id"]]=r["right"]
for l in open("/work/out/fs/agent-style.jsonl"): r=json.loads(l); B[r["b"]].append(r)
os.makedirs("/work/data/neg4",exist_ok=True); FS=sorted(os.path.basename(f)[:-5] for f in glob.glob("/work/data/neg3/*.json")); miss=set(B)-set(FS); assert not miss,miss
assert all(split(B[b][0]["repo"])=="train" for b in B)
Q=queue.Queue(12); it=iter(sorted(B)); lk=threading.Lock()
def prep():
  try:
    while True:
        with lk: b=next(it,None)
        if b is None: Q.put(None); return
        z=np.load(f"/work/data/neg/{b}.npz"); c=np.load(f"/work/data/neg/{b}.cls.npy").astype(bool); r=json.load(gzip.open(f"/work/data/pr/{b}.json.gz")); Q.put((b,z["ids"],z["off"],c,{p["id"]:(p["allpos"],p["stale"]) for p in r["prs"]}))
  except Exception:
    import traceback; traceback.print_exc(); os._exit(1)
W=5; [threading.Thread(target=prep,daemon=True).start() for _ in range(W)]; done=n=nq=0; t=time.time(); rk=[]; rows={}
while done<W:
    x=Q.get()
    if x is None: done+=1; continue
    b,I,O,c,ap=x; nc=len(O)-1; D=encode(m,[I[O[i]:O[i+1]] for i in range(nc)]).float(); bad0=torch.tensor(~c,device="cuda"); out=[]
    E=encode(m,toks(tok,[PRE+r["text"] for r in B[b]],256)).float()
    for r,e in zip(B[b],E):
        a,st=ap[r["id"]]; ok=set(a)|set(RT[r["id"]])|set(r["not_wrong"])|set(r["pos"]); S=D@e; s=S.clone(); s[bad0]=-9; s[torch.tensor(sorted(ok|set(st)),device="cuda",dtype=torch.long)]=-9
        rk.append(int((s>S[r["pos"]].max()).sum())+1); v,ix=s.topk(min(40,nc)); neg=[i for i,y in zip(ix.tolist(),v.tolist()) if y>-5]
        if len(neg)<7: continue
        out.append(dict(id=r["id"]+"|agent",w="agent",text=r["text"],pos=r["pos"],neg=neg,mask=sorted(ok))); nq+=1
    rows[b]=out; n+=1
    if n%200==0: print(n,len(B),nq,f"{time.time()-t:.0f}s first {np.mean(np.array(rk)==1):.3f}",flush=True)
for b in FS: J=json.load(open(f"/work/data/neg3/{b}.json")); J["rows"]+=rows.get(b,[]); json.dump(J,open(f"/work/data/neg4/{b}.json","w"))
print("DONE",n,nq,f"{time.time()-t:.0f}s first {np.mean(np.array(rk)==1):.3f} in10 {np.mean(np.array(rk)<=10):.3f}")
