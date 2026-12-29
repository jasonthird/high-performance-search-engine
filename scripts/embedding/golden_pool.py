import sys,gzip; sys.path.insert(0,"/work/scripts/fs"); from an import *
# blind judging pools: top 5 source files of old and new model + labelled files, 200 random dev queries
S={}
for M,a in(("base",.25),("k1s1000",.15),("c2s1000",.15)):
    for d in load(M,"test"):
        j=d["j"]; ok=~d["bad"]&d["cls"]; ps=d["ps"]&d["cls"]; b=d["B"][0].masked_fill(~ok,0); s=((1-a)*(d["q64"]@d["D"].T)+a*b/(b.amax(1,keepdim=True)+1e-9)).masked_fill(~ok,-9)
        f=d["fid"].cpu().numpy(); T=s.topk(min(300,s.shape[1]),1).indices.cpu().numpy(); V=s.cpu().numpy(); P=ps.cpu().numpy()
        for i,q in enumerate(j["q"]):
            if not P[i].any(): continue
            r=S.setdefault((j["repo"],i),dict(repo=j["repo"],qid=q["id"],mode=q["mode"],query=q["text"],rel=sorted({j["files"][x] for x in f[P[i]]}),top={},ch={}))
            seen=[]
            for c in T[i]:
                if V[i,c]>-5 and f[c] not in [x[0] for x in seen]: seen.append((int(f[c]),int(c)))
                if len(seen)==10: break
            r["top"][M]=[j["files"][x] for x,_ in seen]
            for x,c in seen[:5]: r["ch"].setdefault(j["files"][x],[]).append(c)
            pos=[c for c in np.argsort(-V[i]) if P[i,c]]; lf=[]
            for c in pos:
                if f[c] not in lf: lf.append(int(f[c])); r["ch"].setdefault(j["files"][f[c]],[]).append(int(c))
                if len(lf)==2: break
rng=random.Random(11); G=dict(nl=[],kw=[],pr=[])
for k,r in sorted(S.items()): G[GR[r["mode"]]].append(r)
out=[]
for g,n in(("nl",150),("kw",75),("pr",75)): out+=rng.sample(G[g],n)
rng.shuffle(out); cache={}
for n,r in enumerate(out):
    if r["repo"] not in cache: cache[r["repo"]]=json.load(gzip.open("/work/data/pr/"+r["repo"].replace("/","__")+".json.gz"))["chunks"]
    C=cache[r["repo"]]; r["n"]=n; fs=list(r["ch"]); rng.shuffle(fs)
    r["cands"]=[dict(path=p,text="\n...\n".join(C[c][4][:1800] for c in sorted(set(r["ch"][p]))[:2])) for p in fs]; del r["ch"]
json.dump(out,open("/work/out/fs/gold_pool_t.json","w")); print(len(out),{g:len(v) for g,v in G.items()},"cands",sum(len(r["cands"]) for r in out),"chars",sum(len(c["text"]) for r in out for c in r["cands"]),"repos",len(cache))
