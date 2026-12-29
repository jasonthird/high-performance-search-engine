import json,numpy as np
G=dict(title="pr",desc="pr",kw="kw",where="nl",how="nl",task="nl"); z=lambda x:(x-x.mean())/(x.std()+1e-9)
R={s:[json.loads(l) for l in open(f"/work/out/fs/k1_{s}.jsonl")] for s in("dev","test")}; S={s:{k.split("=")[0]:v for k,v in json.load(open(f"/work/out/fs/k1_{s}.sc.json")).items()} for s in R}
def rr(r,s,N,w):
    b=np.array(r["scores"]); o=np.arange(len(b))
    if s is not None and w>0: c=np.array(s)[:N]; h=(1-w)*z(b[:N])+w*z(c); o[:N]=np.argsort(-h,kind="stable")
    k=next((i for i,x in enumerate(o) if r["ids"][x] in r["rel"]),99); return (1/(k+1) if k<20 else 0,float(k==0))
rng=np.random.default_rng(0)
for v in("src","all"):
    for ce in("ce17","ce32","gte"):
        for N in(10,20):
            D=[r for r in R["dev"] if r["view"]==v]; w=max(np.arange(.1,1,.1),key=lambda w:np.mean([np.mean([rr(r,S["dev"][ce][r["id"]],N,w)[0] for r in D if G[r["mode"]]==g]) for g in("pr","kw","nl")]))
            for g in("pr","kw","nl"):
                T=[r for r in R["test"] if r["view"]==v and G[r["mode"]]==g]; b=np.array([rr(r,None,N,0) for r in T]); x=np.array([rr(r,S["test"][ce][r["id"]],N,w) for r in T]); d=(x-b)[:,0]; rp=np.array([r["repo"] for r in T]); u=np.unique(rp); s=np.array([d[rp==a].sum() for a in u]); c=np.array([(rp==a).sum() for a in u]); i=rng.integers(0,len(u),(3000,len(u))); q=np.percentile(s[i].sum(1)/c[i].sum(1),[2.5,97.5]); print(f"{v} {g} {ce} top{N} w{w:.1f}  MRR {b[:,0].mean():.4f}->{x[:,0].mean():.4f} {d.mean():+.4f} [{q[0]:+.4f},{q[1]:+.4f}]  S1 {b[:,1].mean():.3f}->{x[:,1].mean():.3f}",flush=True)
