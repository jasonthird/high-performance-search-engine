"""score mined positives and negatives with the trained 149M cross-encoder (teacher). usage: teach2.py <tag> <nneg>"""
import os; os.environ.setdefault("USER","u"); os.environ["TOKENIZERS_PARALLELISM"]="false"
import sys,glob,gzip,json,random,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,"/work/scripts"); from lib import split
TAG,NN=sys.argv[1],int(sys.argv[2]); CAP=60; T=None; TD="/work/out/rr/gte/best"
def one(f):
    global T
    if T is None:
        from transformers import PreTrainedTokenizerFast; T=PreTrainedTokenizerFast(tokenizer_file="/work/models/rr/ettin-reranker-17m-v1/tokenizer.json")
    j=json.load(open(f)); C=json.load(gzip.open("/work/data/pr/"+os.path.basename(f)[:-5]+".json.gz"))["chunks"]; rows=j["rows"][:]; random.Random(j["repo"]).shuffle(rows); rows=rows[:CAP]; use={}; P=[]; K=[]
    for x in rows:
        for w in("title","desc"):
            if len(x[w].split())<3: continue
            q=T(x[w],add_special_tokens=False)["input_ids"][:96]; ids=x["pos"][:12]+x["neg_"+w][:NN]; K.append((x["id"],w,ids)); P+=[(q,use.setdefault(i,len(use))) for i in ids]
    if not P: return None
    D=T([C[i][0]+"\n"+C[i][4][:6000] for i in use],add_special_tokens=False,truncation=True,max_length=320)["input_ids"]
    return f,K,[np.array([50281]+q+[50282]+D[i][:317-len(q)]+[50282],dtype=np.uint16) for q,i in P]
if __name__=="__main__":
    fs=[f for f in sorted(glob.glob(f"/work/data/neg{TAG}/*.json")) if not os.path.exists(f[:-5]+".t.pkl")]
    import pickle,torch
    from transformers import AutoConfig,AutoModelForSequenceClassification
    from collections import deque
    ex=ProcessPoolExecutor(10); pend=deque(); it=iter(fs)
    for _ in range(20):
        f=next(it,None); f and pend.append(ex.submit(one,f))
    c=AutoConfig.from_pretrained(TD); jj=json.load(open(TD+"/config.json"))
    if "rope_parameters" in jj: c.global_rope_theta=jj["rope_parameters"]["full_attention"]["rope_theta"]; c.local_rope_theta=jj["rope_parameters"]["sliding_attention"]["rope_theta"]
    c.reference_compile=False; m=AutoModelForSequenceClassification.from_pretrained(TD,config=c,attn_implementation="sdpa",torch_dtype=torch.bfloat16).cuda().eval(); t=time.time(); n=k=0
    while pend:
        x=pend.popleft().result(); f=next(it,None); f and pend.append(ex.submit(one,f))
        if not x: continue
        f,K,S=x; o=sorted(range(len(S)),key=lambda i:-len(S[i])); v=torch.empty(len(S)); i=0
        with torch.inference_mode():
            while i<len(o):
                L=(len(S[o[i]])+7)//8*8; g=o[i:i+max(1,98304//L)]; i+=len(g); a=torch.full((len(g),L),50283); kk=torch.zeros(len(g),L,dtype=torch.long)
                for b,y in enumerate(g): a[b,:len(S[y])]=torch.from_numpy(S[y].astype(np.int64)); kk[b,:len(S[y])]=1
                v[torch.tensor(g)]=m(input_ids=a.cuda(),attention_mask=kk.cuda()).logits[:,0].float().cpu()
        v=v.numpy(); out={}; p=0
        for a,w,ids in K: out[a,w]=dict(zip(ids,v[p:p+len(ids)].tolist())); p+=len(ids)
        pickle.dump(out,open(f[:-5]+".t.pkl","wb")); n+=1; k+=len(S)
        if n%50==0: print(n,len(fs),k,f"{k/(time.time()-t):.0f}/s",flush=True)
    print("DONE",n,k)
