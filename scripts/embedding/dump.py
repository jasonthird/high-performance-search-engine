"""full first-stage score dump per held-out repo. usage: fsdump.py <model_dir> <out_dir>"""
import os; os.environ.setdefault("USER","u")
import sys,glob,gzip,json,re,math,random,time,numpy as np,torch
from collections import Counter,defaultdict
sys.path.insert(0,"/work/scripts"); from lib import *; sys.path.insert(0,"/work/scripts/fs"); from kw import kwq
torch.Tensor.pin_memory=lambda s,*a,**k:s
M,OUT=sys.argv[1:3]; os.makedirs(OUT,exist_ok=True); LEX="/work/out/fs/lex"; os.makedirs(LEX,exist_ok=True); tok,m=load(M)
def tk(s):
    o=[]
    for w in re.findall(r"[A-Za-z0-9_]+",s):
        o.append(w.lower()); p=[x.lower() for x in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+",w)]
        if len(p)>1: o+=p
    return o
NLQ=json.load(open("/work/scripts/fs/nl_q.json")); F=((2,.25,8),(2,.25,1.5),(2,.25,3),(1,.75,95)); t0=time.time(); n=0
for f in sorted(glob.glob("/work/data/neg/*.json")):
    j=json.load(open(f))
    if j["split"] not in("dev","test") or not os.path.exists(f[:-5]+".cls.npy"): continue
    r=json.load(gzip.open("/work/data/pr/"+os.path.basename(f)[:-5]+".json.gz")); C=r["chunks"]; c=np.load(f[:-5]+".cls.npy").astype(bool); pr={p["id"]:p for p in r["prs"]}; z=np.load(f[:-5]+".npz"); I,O=z["ids"],z["off"]
    rows=j["rows"][:]; random.Random(j["repo"]).shuffle(rows); rows=rows[:25]
    if c.sum()<30 or len({C[i][0] for i in np.nonzero(c)[0]})<30 or len(C)>25000: continue
    qs=[]
    for x in rows:
        p=pr[x["id"]]
        if not any(c[a] for a in p["allpos"]): continue
        for w in("title","desc"):
            q=x[w]
            if len(q.split())<3 or (w=="desc" and q==x["title"]): continue
            qs.append((x["id"],w,q,p))
        k=kwq(random.Random(x["id"]),x["title"],x["desc"])
        if k: qs.append((x["id"],"kw",k,p))
    for w,t,i,g in NLQ.get(j["repo"],[]): qs.append((f"{j['repo']}#{i}",w,t,dict(stale=[],allpos=[i])))
    if not qs: continue
    b=os.path.basename(f)[:-5]; D=encode(m,[I[O[i]:O[i+1]] for i in range(len(C))],16384)
    q={f"q{L}":encode(m,toks(tok,[PRE+x[2] for x in qs],L)).cpu().numpy() for L in(64,128,256)}
    np.savez(f"{OUT}/{b}.npz",D=D.cpu().numpy(),**q)
    if not os.path.exists(f"{LEX}/{b}.npz"):
        P=[defaultdict(dict) for _ in range(2)]
        for i,x in enumerate(C):
            t=x[3].split("::"); A=[Counter(),Counter()]
            for fi,((w,bb,avg),s) in enumerate(zip(F,(t[0]," ".join(t[1:-1])," ".join(t[-1:]) if len(t)>1 else "",x[4][:6000]))):
                T=tk(s); nn=1-bb+bb*len(T)/avg
                for a,k in Counter(T).items():
                    A[0][a]+=w*k/nn
                    if fi<3: A[1][a]+=w*k/nn
            for pp,acc in zip(P,A):
                for a,v in acc.items(): pp[a][i]=v/(1.2+v)
        B=np.zeros((2,len(qs),len(C)),dtype=np.float32)
        for qi,x in enumerate(qs):
            for a in set(tk(x[2])):
                p0=P[0].get(a)
                if not p0: continue
                idf=math.log(1+(len(C)-len(p0)+.5)/(len(p0)+.5))
                for l in(0,1):
                    p=P[l].get(a)
                    if p: B[l,qi,list(p)]+=idf*np.fromiter(p.values(),float)
        fn={}; fid=np.array([fn.setdefault(x[0],len(fn)) for x in C],dtype=np.int32)
        np.savez(f"{LEX}/{b}.npz",B=B.astype(np.float16),fid=fid,cls=c)
        json.dump(dict(repo=j["repo"],split=j["split"],files=list(fn),q=[dict(id=x[0],mode=x[1],text=x[2],stale=x[3]["stale"],allpos=x[3]["allpos"]) for x in qs]),open(f"{LEX}/{b}.json","w"))
    n+=1
    if n%10==0: print(n,j["repo"],len(C),f"{time.time()-t0:.0f}s",flush=True)
print("DONE",n)
