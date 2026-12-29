"""Regression suite for a CodeRankEmbed-compatible model. EVALUATION ONLY: never train on these files.
usage: regress.py <model_dir> <out.json>"""
import sys,glob,gzip,hashlib,json,random,re,time,numpy as np,pyarrow.parquet as pq,torch
from transformers import AutoModel,AutoTokenizer
M,OUT=sys.argv[1:3]; PRE="Represent this query for searching relevant code: "; E="/work/evalset/"
tok=AutoTokenizer.from_pretrained(M); m=AutoModel.from_pretrained(M,trust_remote_code=True).cuda().eval()
@torch.inference_mode()
def enc(ts,L):
    o=sorted(range(len(ts)),key=lambda i:len(ts[i])); v=torch.empty(len(ts),768); k=0
    while k<len(o):
        n=64 if len(ts[o[min(k+63,len(o)-1)]])<1200 else 24; ix=o[k:k+n]; k+=n
        b=tok([ts[i] for i in ix],padding=True,truncation=True,max_length=L,return_tensors="pt").to("cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16): h=m(**b)[0][:,0]
        v[ix]=torch.nn.functional.normalize(h.float(),dim=1).cpu()
    assert torch.isfinite(v).all(); return v
PERM={"mit","apache-2.0","bsd-3-clause","bsd-2-clause","isc","unlicense","cc0-1.0"}
pqr=lambda f:pq.read_table(E+f).to_pylist()
hsh=lambda s:int(hashlib.sha256(s.encode()).hexdigest()[:8],16)
def pairs(rows): # rows of (query, doc, is_query); identical docs collapse to one id
    C={};Q={};rel={};seen={}
    for q,d,use in rows:
        if not d.strip(): continue
        k=seen.setdefault(d,str(len(seen))); C[k]=d
        if use and len(q.split())>=3: a=str(hsh(q)); Q[a]=q; rel.setdefault(a,{})[k]=1.0
    return C,Q,rel
def humaneval():
    for r in pqr("openai_humaneval/openai_humaneval/test-00000-of-00001.parquet"):
        m=re.search(r'("""|\'\'\')(.*?)\1',r["prompt"],re.S)
        if m: yield m[2].split(">>>")[0].strip(), r["prompt"].replace(m[0],"")+r["canonical_solution"], True
def mbpp():
    for s in("train","test","validation"):
        for r in pqr(f"mbpp/full/{s}-00000-of-00001.parquet"): yield r["text"],r["code"],s=="test"
def bcb():
    for f in glob.glob(E+"bigcodebench/data/*.parquet"):
        for r in pq.read_table(f).to_pylist():
            d=json.loads(r["doc_struct"]) if isinstance(r["doc_struct"],str) else r["doc_struct"]; yield " ".join(d["description"]), r["code_prompt"]+r["canonical_solution"], True
def sql():
    for s in("test","train"):
        for r in pqr(f"synthetic_text_to_sql/synthetic_text_to_sql_{s}.snappy.parquet"): yield r["sql_prompt"],r["sql"],s=="test"
def squad():
    for s in("validation","train"):
        for r in pqr(f"squad/plain_text/{s}-00000-of-00001.parquet"): yield r["question"],r["title"]+"\n"+r["context"],s=="validation"
def commits(l): # held out by repo: training must skip every repo with hsh(repo)%20==0
    for x in open(E+f"commitpackft/data/{l}/data.jsonl"):
        r=json.loads(x); repo=r["repos"].split(",")[0].lower()
        if r["license"] in PERM and hsh(repo)%20==0 and r["old_contents"].strip(): yield r["subject"], r["new_file"]+"\n"+r["old_contents"], True
def corn(l): # last shard is evaluation only
    n=0
    for x in gzip.open(glob.glob(E+f"cornstack-{l}-v1/*.gz")[0],"rt"):
        r=json.loads(x); n+=1; yield r["query"],r["document"],n<=1500
        if n<=1500:
            for d in r["negatives"]: yield "",d,False
        if n>=30000: break
def pooled(main,*others):
    yield from main()
    for o in others:
        for q,d,_ in o(): yield "",d,False
tasks=[("humaneval",lambda:pooled(humaneval,mbpp,bcb)),("mbpp",lambda:pooled(mbpp,humaneval,bcb)),("bigcodebench",lambda:pooled(bcb,humaneval,mbpp)),("text2sql",sql),("squad-prose",squad)]+[("commit-"+l,lambda l=l:commits(l)) for l in("python","javascript","go","rust","java","typescript")]+[("cornstack-"+l,lambda l=l:corn(l)) for l in("python","java","javascript","go","php","ruby")]
res={}
for name,fn in tasks:
    t=time.time(); rng=random.Random(0); C,Q,rel=pairs(fn())
    qs=sorted(rel); qs=rng.sample(qs,min(1000,len(qs))); gold={d for a in qs for d in rel[a]}
    rest=sorted(set(C)-gold); ids=sorted(gold)+rng.sample(rest,min(len(rest),max(0,50000-len(gold)))); pos={d:i for i,d in enumerate(ids)}
    D=enc([C[d] for d in ids],512).cuda(); row=dict(queries=len(qs),docs=len(ids))
    for L in(64,512):
        s=enc([PRE+Q[a] for a in qs],L).cuda()@D.T; top=s.topk(100,1).indices.cpu().numpy(); mrr=[];nd=[];rc=[]
        for a,tp in zip(qs,top):
            g={pos[d]:v for d,v in rel[a].items()}; h=[g.get(i,0) for i in tp]
            mrr.append(next((1/(i+1) for i,x in enumerate(h[:10]) if x),0)); idc=sum(x/np.log2(i+2) for i,x in enumerate(sorted(g.values(),reverse=True)[:10]))
            nd.append(sum(x/np.log2(i+2) for i,x in enumerate(h[:10]))/idc); rc.append(sum(x>0 for x in h)/len(g))
        row[f"q{L}"]=dict(ndcg10=round(float(np.mean(nd)),4),mrr10=round(float(np.mean(mrr)),4),r100=round(float(np.mean(rc)),4),per_query=[round(float(x),4) for x in nd])
    res[name]=row; print(f"{name:15s} q={row['queries']:5d} d={row['docs']:6d}",*(f"| {k}: "+" ".join(f"{a}={b}" for a,b in row[k].items() if a!='per_query') for k in("q64","q512")),f"| {time.time()-t:.0f}s",flush=True)
    json.dump(res,open(OUT,"w"))
for L in("q64","q512"): print("MEAN",L,round(float(np.mean([r[L]["ndcg10"] for r in res.values()])),4))