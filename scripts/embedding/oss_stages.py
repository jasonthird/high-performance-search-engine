"""OSS issues (repos blocked from training) for each training stage, cosine only and RRF with the stored BM25 list. EVALUATION ONLY."""
import os; os.environ.setdefault("USER","u")
import sys,json,re,collections,numpy as np,torch
sys.path.insert(0,"/work/scripts"); from transformers import AutoModel,AutoTokenizer
PRE="Represent this query for searching relevant code: "
J=json.load(open("/work/data/oss/chunks.json")); QS=[json.loads(l) for l in open("/work/data/oss/queries.jsonl")]; BM={r["id"]:r["bm25"]["hits"] for l in open("/work/data/oss/base_raw.jsonl") for r in json.loads(l)["results"]}
MS=dict(base="/work/models/CodeRankEmbed",a500="/work/out/a/s500",k1="/work/out/fs/m_k1/s1000",c2s500="/work/out/fs/m_c2/s500",c2="/work/out/fs/m_c2/s1000",c1fresh="/work/out/fs/m_c1/s1000")
@torch.inference_mode()
def enc(tok,m,ts,L):
    o=sorted(range(len(ts)),key=lambda i:len(ts[i])); v=torch.empty(len(ts),768); k=0
    while k<len(o):
        n=32 if len(ts[o[min(k+31,len(o)-1)]])<1200 else 12; ix=o[k:k+n]; k+=n
        b=tok([ts[i] for i in ix],padding=True,truncation=True,max_length=L,return_tensors="pt").to("cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16): h=m(**b)[0][:,0]
        v[ix]=torch.nn.functional.normalize(h.float(),dim=1).cpu()
    assert torch.isfinite(v).all(); return v
f_=lambda x:x.rsplit(":",1)[0]
SRC=lambda p:not re.search(r"(^|/)(tests?|docs?|docs_src|examples?|benchmarks?|scripts|\.github)(/|$)|(^|/)test_|_test\.|\.(md|rst|txt|json|ya?ml|toml|cfg|lock|html|css|svg)$",p)
def mrr(h,ref,src):
    fs=[x for x in dict.fromkeys(map(f_,h)) if not src or SRC(x)]; return next((1/(k+1) for k,x in enumerate(fs[:20]) if x in ref),0)
R=collections.defaultdict(dict); rp=lambda t:re.sub(r"[_-]\d+$","",t)
print("queries",len(QS),"tasks by repo",collections.Counter(rp(t) for t in {q["task"] for q in QS}),"source refs",sum(any(SRC(x) for x in q["refs"]) for q in QS),flush=True)
for M,p in MS.items():
    tok=AutoTokenizer.from_pretrained(p); m=AutoModel.from_pretrained(p,trust_remote_code=True).cuda().eval()
    V=enc(tok,m,J["texts"],512).half().cuda(); Q=enc(tok,m,[PRE+q["query"][:8000] for q in QS],64).cuda()
    for n,q in enumerate(QS):
        C=J["tasks"][q["task"]]; D=V[torch.tensor([i for _,i in C],device="cuda")].float(); h=[C[i][0] for i in (D@Q[n]).topk(min(400,len(C))).indices.tolist()]; s=collections.Counter()
        for l in(h[:50],BM[q["id"]][:50]):
            for k,x in enumerate(l): s[x]+=1/(60+k+1)
        rr=sorted(s,key=lambda x:-s[x]); ref=set(q["refs"]); 
        for v,src in(("all",0),("src",1)): R[M][q["id"],v,"cos"]=mrr(h,ref,src); R[M][q["id"],v,"rrf"]=mrr(rr,ref,src)
    del m,V; torch.cuda.empty_cache()
def ci(a,b,qs):
    g=collections.defaultdict(list)
    for q,x,y in zip(qs,a,b): g[q["task"]].append(x-y)
    G=list(g.values()); s=np.array([sum(x) for x in G]); c=np.array([len(x) for x in G]); i=np.random.default_rng(0).integers(0,len(G),(4000,len(G))); t=s[i].sum(1)/c[i].sum(1); return "%+.3f [%+.3f,%+.3f]"%(s.sum()/c.sum(),*np.percentile(t,[2.5,97.5]))
for v in("src","all"):
    for w in("cos","rrf"):
        for md in("all","issue","idq","agent"):
            qs=[q for q in QS if md in("all",q["mode"]) and (v=="all" or any(SRC(x) for x in q["refs"]))]; g=lambda M:[R[M][q["id"],v,w] for q in qs]
            for M in MS: x=g(M); print(f"{v} {w} {md:5s} n={len(qs)} {M:8s} MRR {np.mean(x):.4f} first {np.mean(np.array(x)==1):.3f} | vs base {ci(x,g('base'),qs)}"+(f" | vs k1 {ci(x,g('k1'),qs)}" if M in("c2","c2s500","c1fresh") else "")+(f" | vs a500 {ci(x,g('a500'),qs)}" if M=="k1" else ""),flush=True)
for r in sorted({rp(q["task"]) for q in QS}):
    qs=[q for q in QS if rp(q["task"])==r and any(SRC(x) for x in q["refs"])]; print("repo",r,len(qs),{M:round(float(np.mean([R[M][q["id"],"src","cos"] for q in qs])),3) for M in MS} if qs else "")
