"""fine-tune a cross-encoder on PR hard negatives (listwise softmax). usage: train_ce.py <base_dir> <out_dir> key=val..."""
import os; os.environ.setdefault("USER","u")
import sys,json,math,time,random,pickle,shutil,threading,queue,numpy as np,torch
from transformers import AutoConfig,AutoModel,AutoModelForSequenceClassification
from safetensors.torch import load_file,save_file
BASE,OUT=sys.argv[1:3]; A=dict(steps=3000,bq=32,neg=15,lr=5e-5,L=320,seed=0,micro=49152,ev=500)
for a in sys.argv[3:]: k,v=a.split("="); A[k]=type(A[k])(float(v))
print(BASE,A,flush=True); os.makedirs(OUT,exist_ok=True); torch.manual_seed(A["seed"]); rng=random.Random(A["seed"]); F=torch.nn.functional
R=pickle.load(open("/work/data/rr/ce.pkl","rb")); TR=[(r,q) for r in R if r[0]=="train" for q in r[2]]; DV=[(r,x) for r in R if r[0]=="dev" for q in r[2] for x in q]; print(len(TR),"train PRs",len(DV),"dev queries",flush=True)
j=json.load(open(BASE+"/config.json")); c=AutoConfig.from_pretrained(BASE); c.reference_compile=False
if "rope_parameters" in j: c.global_rope_theta=j["rope_parameters"]["full_attention"]["rope_theta"]; c.local_rope_theta=j["rope_parameters"]["sliding_attention"]["rope_theta"]
SEQ=not os.path.exists(BASE+"/2_Dense"); m=(AutoModelForSequenceClassification if SEQ else AutoModel).from_pretrained(BASE,config=c,attn_implementation="sdpa",torch_dtype=torch.float32).cuda(); m.eval(); P=list(m.parameters()); H={}
if not SEQ:
    for p in("2_Dense","3_LayerNorm","4_Dense"):
        H[p]={k:torch.nn.Parameter(v.cuda().float()) for k,v in load_file(f"{BASE}/{p}/model.safetensors").items()}; P+=list(H[p].values())
def head(h):
    if SEQ: return h
    n=H["3_LayerNorm"]; w=[k for k in n if k.endswith("weight")][0]; b=[k for k in n if k.endswith("bias")]; h=F.gelu(F.linear(h,H["2_Dense"]["linear.weight"])); h=F.layer_norm(h,(h.shape[1],),n[w],n[b[0]] if b else None); return F.linear(h,H["4_Dense"]["linear.weight"],H["4_Dense"]["linear.bias"])[:,0]
def score(S):
    n=(max(map(len,S))+7)//8*8; a=torch.full((len(S),n),50283); k=torch.zeros(len(S),n,dtype=torch.long)
    for i,s in enumerate(S): a[i,:len(s)]=torch.from_numpy(s); k[i,:len(s)]=1
    a,k=a.cuda(),k.cuda()
    with torch.autocast("cuda",dtype=torch.bfloat16): o=m(input_ids=a,attention_mask=k); o=o.logits[:,0] if SEQ else o[0][:,0]
    return head(o.float())
def pair(q,d,L,Q): q=np.asarray(q[:Q],dtype=np.int64); return np.concatenate([[50281],q,[50282],d[:L-3-len(q)].astype(np.int64),[50282]])
def groups(S,B):
    o=sorted(range(len(S)),key=lambda i:-len(S[i])); k=0
    while k<len(o): n=max(1,B//len(S[o[k]])); yield o[k:k+n]; k+=n
def dev():
    S=[];sp=[]
    for r,(w,q,p,n) in DV: sp.append(len(n)); S+=[pair(q,r[3][x],A["L"],96) for x in n]
    v=np.zeros(len(S))
    with torch.inference_mode():
        for g in groups(S,131072): v[g]=score([S[i] for i in g]).cpu().numpy()
    k=0;M={"title":[],"desc":[]};B={"title":[],"desc":[]}
    for (r,(w,q,p,n)),l in zip(DV,sp):
        s=v[k:k+l]; k+=l; p=set(p); rk=lambda L:next((1/(i+1) for i,x in enumerate(L) if x in p),0); M[w].append(rk([n[i] for i in np.argsort(-s,kind="stable")])); B[w].append(rk(n))
    return {w:(round(float(np.mean(B[w])),4),round(float(np.mean(M[w])),4)) for w in M}
Q=queue.Queue(8)
def feed():
    r=random.Random(A["seed"]+1); o=[]
    while True:
        S=[]
        for _ in range(A["bq"]):
            if not o: o=r.sample(range(len(TR)),len(TR))
            rec,qs=TR[o.pop()]; w,q,p,n=r.choice(qs); ds=[r.choice(p)]+(r.sample(n,A["neg"]) if len(n)>=A["neg"] else r.choices(n,k=A["neg"])); L=r.choice((A["L"],A["L"],160)); mq=r.choice((32,96,96)); S+=[pair(q,rec[3][x],L,mq) for x in ds]
        Q.put(S)
threading.Thread(target=feed,daemon=True).start()
def save(p):
    os.makedirs(p,exist_ok=True); 
    for f in os.listdir(BASE):
        s=BASE+"/"+f
        if os.path.isdir(s) and f!=".cache": shutil.copytree(s,p+"/"+f,dirs_exist_ok=True)
        elif os.path.isfile(s) and f!="model.safetensors": shutil.copy(s,p)
    save_file({k:v.float().cpu().contiguous().clone() for k,v in m.state_dict().items()},p+"/model.safetensors",metadata={"format":"pt"})
    for d in H: save_file({k:v.detach().cpu().contiguous() for k,v in H[d].items()},f"{p}/{d}/model.safetensors")
opt=torch.optim.AdamW([dict(params=[p for p in P if p.ndim>1],weight_decay=.01),dict(params=[p for p in P if p.ndim<2],weight_decay=0)],lr=A["lr"],fused=True); wu=max(1,int(.06*A["steps"]))
sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/wu)*(.5*(1+math.cos(math.pi*min(1,max(0,s-wu)/max(1,A["steps"]-wu))))*.95+.05))
print("0 dev (base order, reranked)",dev(),flush=True); t=time.time(); ls=[]; best=-1; n1=A["neg"]+1
for st in range(1,A["steps"]+1):
    S=Q.get(); G=list(groups(S,A["micro"])); v=torch.empty(len(S),device="cuda")
    if len(G)==1: v=score(S); y=v.view(-1,n1); loss=F.cross_entropy(y,torch.zeros(len(y),dtype=torch.long,device="cuda")); loss.backward()
    else:
        with torch.no_grad():
            for g in G: v[g]=score([S[i] for i in g])
        v.requires_grad_(); y=v.view(-1,n1); loss=F.cross_entropy(y,torch.zeros(len(y),dtype=torch.long,device="cuda")); ge,=torch.autograd.grad(loss,v)
        for g in G: (score([S[i] for i in g])*ge[g]).sum().backward()
    torch.nn.utils.clip_grad_norm_(P,1.); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); ls.append(loss.item()); assert math.isfinite(ls[-1])
    if st%100==0: print(st,f"loss {np.mean(ls[-100:]):.4f} {(time.time()-t)/st:.2f}s/step mem {torch.cuda.max_memory_allocated()>>20}MB",flush=True)
    if st%A["ev"]==0 or st==A["steps"]:
        d=dev(); a=np.mean([d[w][1] for w in d]); print(st,"dev",d,flush=True)
        if a>best: best=a; save(OUT+"/best")
print("TRAINED best",best)
