"""Fine-tune CodeRankEmbed (InfoNCE + hard negatives, GradCache). usage: train_clean.py <out_dir> <start checkpoint> x key=val..."""
import sys,os,glob,json,random,time,math,threading,queue,shutil,collections,numpy as np,torch
sys.path.insert(0,"/work/scripts"); from lib import *; sys.path.insert(0,"/work/scripts/fs"); from kw import kwq,STOP; import re
import pickle
OUT,INIT,TAG=sys.argv[1:4]; A=dict(kw=0.0,kd=0.0,kt=1.0,ce=1.0,steps=2000,bq=64,neg=7,lr=2e-5,temp=0.05,gen=0.34,kpr=20,distill=0.0,micro=16384,save=500,seed=0,wd=0.01,q64=0.6,cap=60,ag=0.0,negdir="neg3"); 
for a in sys.argv[4:]: k,v=a.split("="); A[k]=v if isinstance(A[k],str) else type(A[k])(float(v))
print(A,flush=True); os.makedirs(OUT,exist_ok=True); BASE="/work/models/CodeRankEmbed"; tok,m=load(INIT); BAD={"textualize/rich","willmcgugan/rich","tiangolo/fastapi","fastapi/fastapi","encode/httpx","psf/requests","kennethreitz/requests"}; torch.manual_seed(A["seed"]); rng=random.Random(A["seed"])
ID=[];OFF=[np.zeros(1,dtype=np.int64)];base=0;tb=0;PRS=[];GEN=collections.defaultdict(list); npr=nex=0
VER={}; TG={}
if os.path.exists("/work/out/fs/verified.jsonl"):
    for l in open("/work/out/fs/verified.jsonl"): x=json.loads(l); VER[x["id"]]=x["right"]; TG[x["id"]]=x["target"]
for f in sorted(glob.glob("/work/data/"+A["negdir"]+"/*.json")):
    J=json.load(open(f)); b=J["b"]; z=np.load(f"/work/data/neg/{b}.npz"); n=len(z["off"])-1; G=collections.defaultdict(list)
    for r in J["rows"]: G[r["id"].split("|")[0]].append(r)
    ex=[]
    for k,rs in G.items():
        v=[];av=[];mk=set()
        for r in rs:
            if r["w"] in("kw","q") and TG.get(k,2)!=2: continue
            bad=set(VER.get(k,[])) if r["w"] in("kw","q","agent") else set(); ng=[x+base for x in r["neg"] if x not in bad]; mk|={x+base for x in r["mask"]}|{x+base for x in bad}
            if len(ng)>=A["neg"]: (av if r["w"]=="agent" else v).append((r["text"],[p+base for p in r["pos"]],ng,{}))
        if v or av: ex.append((v,mk,None,av))
    PRS+=ex; npr+=bool(ex); ID.append(z["ids"]);OFF.append(z["off"][1:]+tb);tb+=int(z["off"][-1]);base+=n
for f in sorted(glob.glob("/work/data/neg_gen/*.json")):
    g="/work/data/neg_gen2/"+os.path.basename(f)
    if not os.path.exists(g): continue
    J=json.load(open(g))
    if J["split"]!="train" or J["repo"].lower() in BAD: continue
    z=np.load(f[:-5]+".npz"); n=len(z["off"])-1; ex=[]
    for r in J["rows"]:
        v=[]
        for w in("title","desc"):
            ps=[p+base for p,k in zip(r["pos"],r["r_"+w]) if k<=A["kpr"]]; ng=[x+base for x in r["neg_"+w][:40]]
            if ps and len(ng)>=3 and len(r[w].split())>=3: v.append((r[w],ps,ng,{}))
        if v: ex.append((v,{p+base for p in r["pos"]},None))
    GEN[J["repo"].split("-")[0]]+=ex; ID.append(z["ids"]);OFF.append(z["off"][1:]+tb);tb+=int(z["off"][-1]);base+=n
ID=np.concatenate(ID);OFF=np.concatenate(OFF); print("PR examples",len(PRS),"repos",npr,"general",{k:len(v) for k,v in GEN.items()},"docs",base,flush=True)
doc=lambda i:ID[OFF[i]:OFF[i+1]]
W={"cornstack":0.5,"commit":0.35,"sql":0.15}; ng=round(A["bq"]*A["gen"]); Q=queue.Queue(8)
def feed():
  try:
    r=random.Random(A["seed"]+1); its={}
    def nxt(k,L):
        if not its.get(k): its[k]=r.sample(range(len(L)),len(L))
        return L[its[k].pop()]
    ks=[k for k in W if GEN.get(k)]
    while True:
        b=[nxt("pr",PRS) for _ in range(A["bq"]-ng)]
        for _ in range(ng): k=r.choices(ks,[W[k] for k in ks])[0]; b.append(nxt(k,GEN[k]))
        q=[];P=[];N=[];al=[];T=[]
        for v,ap,tx,*av in b:
            t,ps,neg,te=r.choice(av[0] if av and av[0] and (not v or r.random()<A["ag"]) else v); neg=[x for x in neg if x in te] if te and sum(x in te for x in neg)>=A["neg"] else neg; P.append(r.choice(ps))
            if tx and r.random()<A["kw"]:
                ex=[]
                if r.random()<.35: ws=[x for x in re.findall(r"[a-z_]{4,}",tok.decode(doc(P[-1])[1:200].tolist())) if x not in STOP]; ex=r.sample(ws,min(len(ws),r.randint(1,3)))
                t=kwq(r,tx[0],tx[1],ex) or t
            q.append((PRE+t,64 if r.random()<A["q64"] else 256)); N+=r.sample(neg,A["neg"]) if len(neg)>=A["neg"] else r.choices(neg,k=A["neg"]); al.append(ap); T.append([te.get(x,float("nan")) for x in [P[-1]]+N[-A["neg"]:]])
        qi=[toks(tok,[t],L)[0] for t,L in q]; D=P+N; mask=torch.tensor([[ (d in a and j!=i) or (d==P[i] and j!=i) for j,d in enumerate(D)] for i,a in enumerate(al)])
        Q.put((qi,[doc(i) for i in D],mask,torch.tensor(T)))
  except Exception:
    import traceback; traceback.print_exc(); os._exit(1)
threading.Thread(target=feed,daemon=True).start()
base_m=None
if A["distill"]>0: _,base_m=load(BASE)
dec=[p for n,p in m.named_parameters() if p.ndim>1]; nod=[p for n,p in m.named_parameters() if p.ndim<=1]
opt=torch.optim.AdamW([dict(params=dec,weight_decay=A["wd"]),dict(params=nod,weight_decay=0)],lr=A["lr"],fused=True); wu=max(1,int(A["steps"]*0.06))
sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/wu)*(0.5*(1+math.cos(math.pi*min(1,max(0,s-wu)/max(1,A["steps"]-wu))))*0.95+0.05))
def groups(ids):
    o=sorted(range(len(ids)),key=lambda i:-len(ids[i])); k=0; g=[]
    while k<len(o): n=max(1,A["micro"]//((len(ids[o[k]])+7)//8*8)); g.append(o[k:k+n]); k+=n
    return g
def save(p):
    os.makedirs(p,exist_ok=True)
    for f in os.listdir(BASE):
        if os.path.isfile(BASE+"/"+f) and f!="model.safetensors": shutil.copy(BASE+"/"+f,p)
    from safetensors.torch import load_file,save_file
    ref=load_file(BASE+"/model.safetensors"); sd=m.state_dict(); assert set(ref)<=set(sd),set(ref)-set(sd)
    save_file({k:sd[k].float().cpu().contiguous().clone().view(ref[k].shape) for k in ref},p+"/model.safetensors",metadata={"format":"pt"})
kls=[]; t=time.time(); ls=[];ac=[];gn=[];ds=[]
for step in range(1,A["steps"]+1):
    qi,di,mask,T=Q.get(); al=qi+di; nq=len(qi); g=groups(al); E=torch.empty(len(al),768,device="cuda")
    with torch.no_grad():
        for ix in g: E[ix]=fwd(m,[al[i] for i in ix])
        B=None
        if base_m is not None:
            B=torch.empty_like(E)
            for ix in g: B[ix]=fwd(base_m,[al[i] for i in ix])
    E.requires_grad_(); S=E[:nq]@E[nq:].T/A["temp"]; S=S.masked_fill(mask.cuda(),-1e4); loss=torch.nn.functional.cross_entropy(S,torch.arange(nq,device="cuda")); tot=A["ce"]*loss
    if A["kd"]>0:
        T=T.cuda(); okk=~T.isnan().any(1); z=E[:nq]; dd=E[nq:]; own=torch.cat([torch.arange(nq)[:,None],nq+torch.arange(nq*A["neg"]).view(nq,-1)],1).cuda(); s=(z[:,None]*dd[own]).sum(-1)/A["temp"]
        if okk.any(): kl=torch.nn.functional.kl_div(torch.log_softmax(s[okk],1),torch.softmax(T[okk]/A["kt"],1),reduction="batchmean"); tot=tot+A["kd"]*kl*float(okk.float().mean()); kls.append(kl.item())
    if B is not None: dl=(1-(E*B).sum(1)).mean(); tot=loss+A["distill"]*dl; ds.append(dl.item())
    ge,=torch.autograd.grad(tot,E)
    for ix in g: (fwd(m,[al[i] for i in ix])*ge[ix]).sum().backward()
    gn.append(torch.nn.utils.clip_grad_norm_(m.parameters(),1.0).item()); assert math.isfinite(gn[-1]),"non-finite gradient"
    opt.step(); sch.step(); opt.zero_grad(set_to_none=True); ls.append(loss.item()); ac.append((S.argmax(1)==torch.arange(nq,device="cuda")).float().mean().item())
    if step%50==0 or step==5: print(f"{step} loss {np.mean(ls[-50:]):.4f} acc {np.mean(ac[-50:]):.3f} gn {np.mean(gn[-50:]):.2f}"+(f" drift {np.mean(ds[-50:]):.4f}" if ds else "")+(f" kl {np.mean(kls[-50:]):.4f}" if kls else "")+f" {(time.time()-t)/step:.2f}s/step mem {torch.cuda.max_memory_allocated()>>20}MB",flush=True)
    if step%A["save"]==0 or step==A["steps"]: save(f"{OUT}/s{step}")
print("TRAINED")