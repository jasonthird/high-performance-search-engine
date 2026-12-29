"""encoder rescoring (50) + cross-encoder on the new top N. weights from dev, reported on test. usage: combo.py dev dscores test tscores ce_names"""
import json,sys,random,itertools,numpy as np
z=lambda x:(x-x.mean())/(x.std()+1e-9)
def load(p,s): return [json.loads(l) for l in open(p)],{k.split("=")[0]:v for k,v in json.load(open(s)).items()}
def met(f,ref): return next((1/(i+1) for i,x in enumerate(f[:20]) if x in ref),0.),float(f[0] in ref),sum(x in ref for x in f[:10])/len(ref)
def run(R,S,ce,N,a,w):
    o=[]
    for r in R:
        f=np.array([c.rsplit(":",1)[0] for c in r["ids"]]); X=np.array(r["scores"]); e=np.array(S["a500-cls"][r["id"]][:len(f)]); s=(1-a)*e+a*X[:,1]/max(X[:,1].max(),1e-9) if a is not None else X[:,0]
        k=np.argsort(-s,kind="stable")
        if ce: t=k[:N]; c=np.array(S[ce][r["id"]])[t]; t=t[np.argsort(-((1-w)*z(s[t])+w*z(c)),kind="stable")]; k=np.concatenate([t,k[N:]])
        o.append(met(list(f[k]),r["rel"]))
    return np.array(o)
D,SD=load(*sys.argv[1:3]); T,ST=load(*sys.argv[3:5]); g=[r["repo"] for r in T]; G=[[i for i,x in enumerate(g) if x==k] for k in dict.fromkeys(g)]; rng=random.Random(0); B=[[i for q in rng.choices(G,k=len(G)) for i in q] for _ in range(2000)]
def rep(n,x,b): d=x[:,0]-b[:,0]; c=np.percentile([d[i].mean() for i in B],[2.5,97.5]); return f"{n:38s} MRR %.4f S1 %.4f R10 %.4f"%tuple(x.mean(0))+f"  {d.mean():+.4f} [{c[0]:+.4f},{c[1]:+.4f}]"
b=run(T,ST,None,0,None,0); print(rep("base hybrid",b,b)); A=[.05,.1,.15,.2,.25,.3]
a=max(A,key=lambda a:run(D,SD,None,0,a,0)[:,0].mean()); e=run(T,ST,None,0,a,0); print(rep(f"new encoder a={a}",e,b))
for ce in sys.argv[5:]:
    for enc in(None,a):
        for N in(5,10,20):
            w=max(np.arange(.1,.95,.1),key=lambda w:run(D,SD,ce,N,enc,w)[:,0].mean()); x=run(T,ST,ce,N,enc,w); print(rep(f"{'new' if enc else 'old'} encoder + {ce} top{N} w{w:.1f}",x,b)+("   over new encoder "+rep("",x,e).split("  ")[-1] if enc else ""))
