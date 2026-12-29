"""tokenize PR queries, positives and hard negatives for ModernBERT-vocab rerankers"""
import os; os.environ.setdefault("USER","u")
import glob,gzip,json,random,re,sys,numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,"/work/scripts")
os.environ["TOKENIZERS_PARALLELISM"]="false"
from lib import clean,title
CAP=60; BAD={"textualize/rich","willmcgugan/rich","tiangolo/fastapi","fastapi/fastapi","encode/httpx","psf/requests","kennethreitz/requests"}
IDP=re.compile(r"\b(?:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+|\w*_\w+|[a-z]+[A-Z]\w*|[A-Z][a-z0-9]+[A-Z]\w*)\b")
T=None
def one(f):
    global T
    if T is None:
        from transformers import PreTrainedTokenizerFast; T=PreTrainedTokenizerFast(tokenizer_file="/work/models/rr/ettin-reranker-17m-v1/tokenizer.json")
    j=json.load(open(f)); sp=j["split"]
    if sp=="test" or j["repo"].lower() in BAD: return None
    r=json.load(gzip.open("/work/data/pr/"+os.path.basename(f)[:-5]+".json.gz")); C=r["chunks"]; c=np.load(f[:-5]+".cls.npy"); rows=j["rows"][:]; random.Random(j["repo"]).shuffle(rows); rows=rows[:CAP if sp=="train" else 40]
    use={}; g=lambda x:use.setdefault(x,len(use)); out=[]
    for x in rows:
        qs=[]
        d=x["desc"]; t=x["title"]; ids=list(dict.fromkeys(IDP.findall(d)))[:8]
        for w,q in(("title",t),("desc",d)):
            if len(q.split())<3: continue
            if sp=="train":
                ps=[p for p,k in zip(x["pos"],x["r_"+w]) if k<=50]; ng=[n for n in x["neg_"+w][:40] if c[n]]
                if ps and len(ng)>=4: qs.append((w,q,[g(p) for p in ps],[g(n) for n in ng]))
            else: # ranked top 20 of the base model, positives put back at their rank
                L=list(x["neg_"+w][:20])
                for k,p in sorted(zip(x["r_"+w],x["pos"])):
                    if k<=20: L.insert(k-1,p)
                qs.append((w,q,[g(p) for p in x["pos"] if p in L[:20]],[g(n) for n in L[:20]]))
        if qs and ids and sp=="train": qs.append(("ident"," ".join(ids[:random.Random(t).randint(1,5)]),qs[-1][2],qs[-1][3]))
        if qs: out.append([(w,T(q,add_special_tokens=False)["input_ids"][:256],p,n) for w,q,p,n in qs])
    if not out: return None
    D=T([C[i][0]+"\n"+C[i][4] for i in use],add_special_tokens=False,truncation=True,max_length=512)["input_ids"]
    return sp,j["repo"],out,[np.asarray(d,dtype=np.uint16) for d in D]
if __name__=="__main__":
    import pickle
    with ProcessPoolExecutor(12) as ex: R=[x for x in ex.map(one,sorted(glob.glob("/work/data/neg/*.json")),chunksize=8) if x]
    pickle.dump(R,open("/work/data/rr/ce.pkl","wb"),protocol=4)
    for s in("train","dev"): print(s,"repos",sum(r[0]==s for r in R),"prs",sum(len(r[2]) for r in R if r[0]==s),"queries",sum(len(q) for r in R if r[0]==s for q in r[2]),"docs",sum(len(r[3]) for r in R if r[0]==s))
