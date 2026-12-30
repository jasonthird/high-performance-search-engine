import os; os.environ.setdefault("USER","u")
import sys,gzip,json,re,math,random,numpy as np,torch
from collections import Counter,defaultdict
sys.path.insert(0,"/work/scripts"); from lib import *
torch.Tensor.pin_memory=lambda s,*a,**k:s; torch.set_grad_enabled(False)
ns={"re":re}
for l in open("/work/scripts/mine_repos.py").read().split("\n"):
    if l.startswith("CODE=") or l.startswith("TEST="): exec(l,ns)
CODE=ns["CODE"]-{"css","scss"}; TEST=ns["TEST"]
def tk(s):
    o=[]
    for w in re.findall(r"[A-Za-z0-9_]+",s):
        o.append(w.lower()); p=[x.lower() for x in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+",w)]
        if len(p)>1: o+=p
    return o
F=((2,.25,8),(2,.25,1.5),(2,.25,3),(1,.75,95)); MS=dict(base="/work/models/CodeRankEmbed",a500="/work/out/a/s500",k1="/work/out/fs/m_k1/s1000",c2="/work/out/fs/m_c2/s1000"); A0=dict(base=.25,a500=.15,k1=.15,c2=.15)
if len(sys.argv)>3: MS={}; A0={}; [(MS.__setitem__(n,p),A0.__setitem__(n,float(a))) for n,p,a in (x.split(":") for x in sys.argv[3:])] # name:path:alpha
IN,OUT=sys.argv[1:3]; Q=json.load(open(IN)); by=defaultdict(list); [by[q["b"]].append(q) for q in Q]; X={}
for b,qs in by.items():
    C=json.load(gzip.open(f"/work/data/pr/{b}.json.gz"))["chunks"]; ok=torch.tensor([x[0].rsplit(".",1)[-1].lower() in CODE and not TEST.search(x[0]) for x in C])
    P=defaultdict(dict)
    for i,x in enumerate(C):
        t=x[3].split("::"); acc=Counter()
        for (w,bb,avg),s in zip(F,(t[0]," ".join(t[1:-1])," ".join(t[-1:]) if len(t)>1 else "",x[4][:6000])):
            T=tk(s); nn=1-bb+bb*len(T)/avg
            for a,k in Counter(T).items(): acc[a]+=w*k/nn
        for a,v in acc.items(): P[a][i]=v/(1.2+v)
    B=torch.zeros(len(qs),len(C))
    for qi,q in enumerate(qs):
        for a in set(tk(q["q"])):
            p=P.get(a)
            if p: B[qi,list(p)]+=math.log(1+(len(C)-len(p)+.5)/(len(p)+.5))*torch.tensor(list(p.values()),dtype=torch.float)
    X[b]=(C,ok,B)
for q in Q: q["top"]={}; q["ch"]={q["path"]:[q["i"]]} if "path" in q else {}
for M,p in MS.items():
    tok,m=load(p)
    for b,qs in by.items():
        C,ok,B=X[b]; D=encode(m,toks(tok,[x[3]+"\n"+x[4] for x in C],512),16384).float().cpu()
        E=encode(m,toks(tok,[PRE+q["q"] for q in qs],64)).float().cpu(); S=E@D.T
        for a in (.05,.1,.15,.25,.35):
            bb=B.masked_fill(~ok,0); s=((1-a)*S+a*bb/(bb.amax(1,keepdim=True)+1e-9)).masked_fill(~ok,-9); T=s.topk(min(300,len(C)),1).indices.tolist()
            for qi,q in enumerate(qs):
                seen=[]
                for c in T[qi]:
                    if ok[c] and C[c][0] not in [z[0] for z in seen]: seen.append((C[c][0],c))
                    if len(seen)==10: break
                q["top"][f"{M}/{a}"]=[z[0] for z in seen]
                if a==A0[M]:
                    for f,c in seen[:5]: q["ch"].setdefault(f,[]).append(c)
    del m; torch.cuda.empty_cache()
rng=random.Random(5)
for q in Q:
    C=X[q["b"]][0]; fs=list(q["ch"]); rng.shuffle(fs); q["cands"]=[dict(path=f,text="\n...\n".join(C[c][4][:1800] for c in sorted(set(q["ch"][f]))[:2])) for f in fs]; del q["ch"]
json.dump(Q,open(OUT,"w")); print("Q",len(Q),"cands",sum(len(q["cands"]) for q in Q)); 
for M in MS: print(M,"target first %.3f in10 %.3f"%tuple(np.mean([[q["top"][f"{M}/{A0[M]}"][0]==q["path"],q["path"] in q["top"][f"{M}/{A0[M]}"]] for q in Q],0)))
