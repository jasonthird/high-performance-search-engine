"""find repos that share code across splits, by hashed chunk bodies"""
import json,gzip,glob,os,hashlib,collections,sys
from concurrent.futures import ProcessPoolExecutor
def one(f):
    try: C=json.load(gzip.open(f))
    except Exception as e: return os.path.basename(f)[:-8],None,0,0
    s={int(hashlib.md5(c[4].strip().encode()).hexdigest()[:12],16) for c in C["chunks"] if len(c[4])>150}
    return os.path.basename(f)[:-8],s,len(C["chunks"]),len(C["prs"]),C.get("license"),C.get("repo")
if __name__=="__main__":
    F=sorted(glob.glob("/work/data/pr/*.json.gz")); sp={os.path.basename(f)[:-5]:json.load(open(f))["split"] for f in glob.glob("/work/data/neg/*.json")}
    R={}
    with ProcessPoolExecutor(10) as ex:
        for x in ex.map(one,F,chunksize=8): R[x[0]]=x
    T=collections.defaultdict(list); df=collections.Counter()
    for b,x in R.items():
        for h in x[1] or (): df[h]+=1
        if sp.get(b)=="train":
            for h in x[1] or (): T[h].append(b)
    out={}
    for b,x in R.items():
        s=sp.get(b,"unused")
        if s=="train" or not x[1]: continue
        c=collections.Counter(t for h in x[1] for t in T.get(h,()) ); top=c.most_common(2); hit=sum(1 for h in x[1] if h in T)/len(x[1]); out[b]=dict(split=s,chunks=x[2],prs=x[3],lic=x[4],repo=x[5],share=round(hit,3),top=[(t,round(n/len(x[1]),3)) for t,n in top])
    json.dump(out,open("/work/out/fs/dedup.json","w")); 
    for s in("test","dev"): print(s,[(b,o["share"],o["top"][:1]) for b,o in out.items() if o["split"]==s and o["share"]>.03])
    U=[(b,o) for b,o in out.items() if o["split"]=="unused"]; ok=[(b,o["chunks"],o["prs"],o["lic"]) for b,o in U if o["share"]<=.03]; print("unused",len(U),"clean",len(ok)); print(ok); print("leaky",[(b,o["share"],o["top"][0][0]) for b,o in U if o["share"]>.03])
