import json,glob,sys,os,random,numpy as np,torch
torch.set_grad_enabled(False); X=torch.as_tensor
def load(model,split):
    R=[]
    for f in sorted(glob.glob("/work/out/fs/lex/*.json")):
        j=json.load(open(f))
        if j["split"]!=split: continue
        b=os.path.basename(f)[:-5]; l=np.load(f[:-5]+".npz"); z=np.load(f"/work/out/fs/{model}/{b}.npz"); d=dict(j=j,B=X(l["B"].astype(np.float32)).cuda(),fid=X(l["fid"].astype(np.int64)).cuda(),cls=X(l["cls"]).cuda(),D=X(z["D"]).cuda().float(),nf=len(j["files"]))
        for L in(64,128,256): d[f"q{L}"]=X(z[f"q{L}"]).cuda().float()
        n=len(d["fid"]); Q=len(j["q"]); st=torch.zeros(Q,n,dtype=torch.bool); ps=torch.zeros(Q,n,dtype=torch.bool)
        for i,q in enumerate(j["q"]): st[i,q["stale"]]=True; ps[i,q["allpos"]]=True
        d["bad"]=(st&~ps).cuda(); d["ps"]=ps.cuda(); R.append(d)
    return R
def fmax(s,d): return torch.full((s.shape[0],d["nf"]),-9.,device="cuda").scatter_reduce(1,d["fid"].expand_as(s),s,"amax")
def metrics(fs,rel,ok): # file scores, relevant files, candidate files
    fs=fs.masked_fill(~ok,-9); o=fs.sort(dim=1,descending=True,stable=True).indices; h=rel.gather(1,o).float(); rk=(h[:,:20]*torch.arange(20,0,-1,device="cuda")).argmax(1); has=h[:,:20].sum(1)>0
    return torch.stack([has/(rk+1.),h[:,0],h[:,:10].sum(1)/rel.sum(1),h[:,:50].sum(1)/rel.sum(1)],1).cpu().numpy()
GR=dict(title="pr",desc="pr",kw="kw",where="nl",how="nl",task="nl")
def modes(R,g=True): return [np.array([GR[q["mode"]] if g else q["mode"] for q in d["j"]["q"]]) for d in R]
def sub(x,ms,k): return [a[m==k] for a,m in zip(x,ms)]
def run(R,fn,view="src"):
    out=[]
    for d in R:
        ok=~d["bad"]; ps=d["ps"]
        if view=="src": ok=ok&d["cls"]; ps=ps&d["cls"]
        s=fn(d,ok); fo=torch.zeros(s.shape[0],d["nf"],device="cuda").scatter_reduce(1,d["fid"].expand_as(ok),ok.float(),"amax")>0; fr=torch.zeros_like(fo,dtype=torch.float).scatter_reduce(1,d["fid"].expand_as(ps),ps.float(),"amax")>0
        out.append(metrics(s,fr,fo))
    return out
def ci(a,b,n=4000,seed=0):
    r=np.random.default_rng(seed); s=np.array([(x[:,0]-y[:,0]).sum() for x,y in zip(a,b)]); c=np.array([len(x) for x in a]); s=s[c>0]; c=c[c>0]; i=r.integers(0,len(c),(n,len(c))); t=s[i].sum(1)/c[i].sum(1); return s.sum()/c.sum(),*np.percentile(t,[2.5,97.5])
def show(n,a,b=None): m=np.concatenate(a).mean(0); print(f"{n:44s} MRR {m[0]:.4f} S1 {m[1]:.4f} R10 {m[2]:.4f} R50 {m[3]:.4f}"+("  %+.4f [%+.4f,%+.4f]"%ci(a,b) if b else ""),flush=True); return m[0]
def hyb(L=64,a=.25,l=0):
    def f(d,ok):
        s=(d[f"q{L}"]@d["D"].T); b=d["B"][l].masked_fill(~ok,0); return fmax(((1-a)*s+a*b/(b.amax(1,keepdim=True)+1e-9)).masked_fill(~ok,-9),d)
    return f
