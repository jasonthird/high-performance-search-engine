"""hybrid candidate pools (BM25F-style impacts + cosine, alpha .25) for held-out PR repos, source files only. usage: prpool.py <dev|test> <out.jsonl> <model_dir>"""
import os; os.environ.setdefault("USER","u")
import sys,glob,gzip,json,re,math,random,numpy as np,torch
from collections import Counter,defaultdict
sys.path.insert(0,"/work/scripts"); from lib import *
torch.Tensor.pin_memory=lambda s,*a,**k:s # the pinned cache grows without bound over many shapes
SP,OUT,M=sys.argv[1:4]; tok,m=load(M); A=float(sys.argv[4]) if len(sys.argv)>4 else .25
def tk(s):
    o=[]
    for w in re.findall(r"[A-Za-z0-9_]+",s):
        o.append(w.lower()); p=[x.lower() for x in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+",w)]
        if len(p)>1: o+=p
    return o
F=((2,.25,8),(2,.25,1.5),(2,.25,3),(1,.75,95)); out=open(OUT,"w"); nq=nr=0; base=[]
for f in sorted(glob.glob("/work/data/neg/*.json")):
    j=json.load(open(f))
    if j["split"]!=SP or not os.path.exists(f[:-5]+".cls.npy"): continue
    r=json.load(gzip.open("/work/data/pr/"+os.path.basename(f)[:-5]+".json.gz")); C=r["chunks"]; c=np.load(f[:-5]+".cls.npy").astype(bool); pr={p["id"]:p for p in r["prs"]}; z=np.load(f[:-5]+".npz")
    rows=j["rows"][:]; random.Random(j["repo"]).shuffle(rows); rows=rows[:25]
    if c.sum()<30 or len({C[i][0] for i in np.nonzero(c)[0]})<30 or len(C)>25000: continue
    print(j["repo"],len(C),sum(len(x[4]) for x in C)>>20,"MB","rss",int(open("/proc/self/statm").read().split()[1])>>18,"GB prs",len(r["prs"]),"stale",sum(len(p["stale"]) for p in r["prs"]),flush=True)
    I,O=z["ids"],z["off"]; D=encode(m,[I[O[i]:O[i+1]] for i in range(len(C))],16384).float().cpu().numpy(); post=defaultdict(dict)
    print("  encoded rss",int(open("/proc/self/statm").read().split()[1])>>18,flush=True)
    for i,x in enumerate(C):
        t=x[3].split("::"); acc=Counter()
        for (w,b,avg),s in zip(F,(t[0]," ".join(t[1:-1])," ".join(t[-1:]) if len(t)>1 else "",x[4][:6000])):
            T=tk(s); n=1-b+b*len(T)/avg
            for a,k in Counter(T).items(): acc[a]+=w*k/n
        for a,v in acc.items(): post[a][i]=v/(1.2+v)
    for x in rows:
        p=pr[x["id"]]; ok=c.copy(); ok[p["stale"]]=False; ok[p["allpos"]]=c[p["allpos"]]; ref=sorted({C[a][0] for a in p["allpos"] if c[a]})
        if not ref: continue
        for w in("title","desc"):
            q=x[w]
            if len(q.split())<3 or (w=="desc" and q==x["title"]): continue
            b=np.zeros(len(C))
            for a in set(tk(q)):
                P=post.get(a)
                if P: idf=math.log(1+(len(C)-len(P)+.5)/(len(P)+.5)); b[list(P)]+=idf*np.fromiter(P.values(),float)
            s=D@encode(m,toks(tok,[PRE+q],64)).float().cpu().numpy()[0]; b[~ok]=0; h=(1-A)*s+A*b/(b.max()+1e-9); h[~ok]=-9; ids=[];seen=set()
            for i in np.argsort(-h):
                if h[i]<-5 or len(ids)==50: break
                if C[i][0] in seen: continue
                seen.add(C[i][0]); ids.append(int(i))
            base.append(next((1/(k+1) for k,i in enumerate(ids[:20]) if C[i][0] in ref),0)); nq+=1
            out.write(json.dumps(dict(suite="pr-"+SP,id=x["id"]+":"+w,task=j["repo"],repo=j["repo"],mode=w,query=q,rel={a:1 for a in ref},ids=[f"{C[i][0]}:{C[i][1]}-{C[i][2]}" for i in ids],scores=[[float(h[i]),float(b[i]),float(s[i])] for i in ids],texts=[C[i][0]+"\n"+C[i][4] for i in ids]))+"\n")
    nr+=1
print(SP,"repos",nr,"queries",nq,"hybrid MRR",round(float(np.mean(base)),4))
