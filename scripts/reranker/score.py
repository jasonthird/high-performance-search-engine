"""usage: score_rr.py <pool.jsonl> <out.json> <model>...   scores every (query, candidate) pair; device cuda or mps"""
import os; os.environ.setdefault("USER","u"); os.environ.setdefault("LOGNAME","u")
import sys,json,time,string,numpy as np,torch
from safetensors.torch import load_file
from transformers import AutoTokenizer,AutoModel,AutoConfig,AutoModelForSequenceClassification
POOL,OUT=sys.argv[1:3]; ROOT=os.environ.get("MODELS","/work/models"); DEV="cuda" if torch.cuda.is_available() else "mps"; F=torch.nn.functional
rows=[json.loads(l) for l in open(POOL)]; res=json.load(open(OUT)) if os.path.exists(OUT) else {}
AT=torch.bfloat16 if DEV=="cuda" else torch.float16
def mbert(d,cls=AutoModel):
    c=AutoConfig.from_pretrained(d)
    j=json.load(open(d+"/config.json"))
    if "rope_parameters" in j: c.global_rope_theta=j["rope_parameters"]["full_attention"]["rope_theta"]; c.local_rope_theta=j["rope_parameters"]["sliding_attention"]["rope_theta"]
    c.reference_compile=False
    return cls.from_pretrained(d,config=c,attn_implementation="sdpa",torch_dtype=torch.float32).to(DEV).eval()
def batches(ids,budget):
    o=sorted(range(len(ids)),key=lambda i:-len(ids[i])); k=0
    while k<len(o): n=max(1,budget//len(ids[o[k]])); yield o[k:k+n]; k+=n
def pad(x,p):
    n=max(map(len,x)); a=torch.full((len(x),n),p); m=torch.zeros(len(x),n,dtype=torch.long)
    for i,s in enumerate(x): a[i,:len(s)]=torch.tensor(s); m[i,:len(s)]=1
    return a.to(DEV),m.to(DEV)
def ce(d,seq=False,L=512,Q=160,B=49152):
    t=AutoTokenizer.from_pretrained(d) if os.path.exists(d+"/special_tokens_map.json") else __import__("transformers").PreTrainedTokenizerFast(tokenizer_file=d+"/tokenizer.json")
    cl,se=50281,50282; pairs=[]; ix=[]
    for r in rows:
        q=t(r["query"],add_special_tokens=False)["input_ids"][:Q]
        for x in t(r["texts"],add_special_tokens=False)["input_ids"]: pairs.append([cl]+q+[se]+x[:L-3-len(q)]+[se])
    if seq: m=mbert(d,AutoModelForSequenceClassification); f=lambda a,k:m(input_ids=a,attention_mask=k).logits[:,0]
    else:
        m=mbert(d); w=[{k:v.to(DEV) for k,v in load_file(d+"/"+p+"/model.safetensors").items()} for p in("2_Dense","3_LayerNorm","4_Dense")]
        def f(a,k):
            h=m(input_ids=a,attention_mask=k)[0][:,0].float(); h=F.gelu(F.linear(h,w[0]["linear.weight"])); n=w[1]; pfx=[x for x in n if x.endswith("weight")][0]; b=[x for x in n if x.endswith("bias")]
            h=F.layer_norm(h,(h.shape[1],),n[pfx],n[b[0]] if b else None); return F.linear(h,w[2]["linear.weight"],w[2]["linear.bias"])[:,0]
    s=np.zeros(len(pairs))
    with torch.inference_mode(),torch.autocast(DEV,dtype=AT):
        for b in batches(pairs,B): s[b]=f(*pad([pairs[i] for i in b],50283)).float().cpu().numpy()
    return split(s)
def split(s):
    o={};k=0
    for r in rows: n=len(r["ids"]); o[r["id"]]=[round(float(x),5) for x in s[k:k+n]]; k+=n
    return o
def maxsim(qe,de): # q tokens x docs' tokens; mean over query tokens
    return np.array([float((qe@d.T).max(1).values.mean()) for d in de])
def late(d,lower=False,QL=256,DL=512,B=49152):
    t=AutoTokenizer.from_pretrained(d); m=mbert(d); W=[load_file(f"{d}/{p}/model.safetensors")["linear.weight"].to(DEV) for p in("1_Dense","2_Dense") if os.path.exists(f"{d}/{p}")]
    qp,dp=(t.convert_tokens_to_ids(x) for x in("[Q] ","[D] ")); assert qp!=t.unk_token_id and dp!=t.unk_token_id
    skip={t.convert_tokens_to_ids(c) for c in string.punctuation}; lo=(lambda s:s.lower()) if lower else (lambda s:s)
    def enc(ts,p,L):
        ids=[[x[0],p]+x[1:] for x in t([lo(s) for s in ts],truncation=True,max_length=L-1)["input_ids"]]; o=[None]*len(ids)
        with torch.inference_mode(),torch.autocast(DEV,dtype=AT):
            for b in batches(ids,B):
                a,k=pad([ids[i] for i in b],50283); h=m(input_ids=a,attention_mask=k)[0].float()
                for w in W: h=F.linear(h,w)
                h=F.normalize(h.float(),dim=-1)
                for j,i in enumerate(b): e=h[j,:len(ids[i])]; o[i]=e[torch.tensor([x not in skip for x in ids[i]],device=DEV)] if p==dp else e
        return o
    return run_late(enc,lambda q,d:maxsim(q,d),lambda s:(enc([s],qp,QL)[0]),lambda ts:enc(ts,dp,DL))
def run_late(enc,f,q,d):
    s=[]
    for r in rows: s+=list(f(q(r["query"]),d(r["texts"])))
    return split(s)
def cre(d,mode):
    t=AutoTokenizer.from_pretrained(ROOT+"/CodeRankEmbed"); m=AutoModel.from_pretrained(d,trust_remote_code=True).to(DEV).eval(); PRE="Represent this query for searching relevant code: "; np_=len(t(PRE.strip())["input_ids"])-1
    def enc(ts,L,q=False):
        ids=t(ts,truncation=True,max_length=L)["input_ids"]; o=[None]*len(ids)
        with torch.inference_mode(),torch.autocast(DEV,dtype=AT):
            for b in batches(ids,32768):
                a,k=pad([ids[i] for i in b],0); h=F.normalize(m(input_ids=a,attention_mask=k)[0].float(),dim=-1)
                for j,i in enumerate(b): e=h[j,:len(ids[i])]; o[i]=e[:1] if mode=="cls" else (e[np_:-1] if q else e[1:-1])
        return o
    return run_late(enc,maxsim,lambda s:enc([PRE+s],256,True)[0],lambda ts:enc(ts,512))
rr=ROOT+"/rr/"; A=os.environ.get("A500","/work/out/a/s500")
JOB={"ettin17":lambda:ce(rr+"ettin-reranker-17m-v1"),"ettin32":lambda:ce(rr+"ettin-reranker-32m-v1"),"gte":lambda:ce(rr+"gte-reranker-modernbert-base",True),
 "lateon-edge":lambda:late(rr+"LateOn-Code-edge",True),"lateon":lambda:late(rr+"LateOn-Code"),"cre-tok":lambda:cre(ROOT+"/CodeRankEmbed","tok"),"cre-cls":lambda:cre(ROOT+"/CodeRankEmbed","cls"),"a500-tok":lambda:cre(A,"tok"),"a500-cls":lambda:cre(A,"cls")}
for n in sys.argv[3:]:
    t=time.time(); res[n]=JOB[n]() if n in JOB else ce(n.split("=")[1],not os.path.exists(n.split("=")[1]+"/2_Dense"),int(os.environ.get("CEL",320)),int(os.environ.get("CEQ",96))) ; print(n,len(res[n]),f"{time.time()-t:.0f}s",flush=True); json.dump(res,open(OUT,"w"))
