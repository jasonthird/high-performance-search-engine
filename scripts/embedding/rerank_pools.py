import sys,gzip,random; sys.path.insert(0,"/work/scripts/fs"); from an import *
for SP in("dev","test"):
    out=open(f"/work/out/fs/k1_{SP}.jsonl","w"); n=0
    for d in load("k1s1000",SP):
        j=d["j"]; C=json.load(gzip.open("/work/data/pr/"+j["repo"].replace("/","__")+".json.gz"))["chunks"]
        for v in("src","all"):
            ok=~d["bad"]; ps=d["ps"]
            if v=="src": ok=ok&d["cls"]; ps=ps&d["cls"]
            s=d["q64"]@d["D"].T; b=d["B"][0].masked_fill(~ok,0); s=(.9*s+.1*b/(b.amax(1,keepdim=True)+1e-9)).masked_fill(~ok,-9); f=d["fid"].cpu().numpy(); top=s.topk(min(400,s.shape[1]),1); T=top.indices.cpu().numpy(); V=top.values.cpu().numpy(); P=ps.cpu().numpy()
            for i,q in enumerate(j["q"]):
                rel=sorted({j["files"][x] for x in f[P[i]]}); seen={}
                if not rel: continue
                for c,x in zip(T[i],V[i]):
                    if x>-5 and f[c] not in seen: seen[f[c]]=(int(c),float(x))
                    if len(seen)==20: break
                ix=list(seen.values()); out.write(json.dumps(dict(id=f"{j['repo']}|{q['id']}|{q['mode']}|{v}",repo=j["repo"],mode=q["mode"],view=v,query=q["text"],rel=rel,ids=[C[c][0] for c,_ in ix],scores=[x for _,x in ix],texts=[C[c][0]+"\n"+C[c][4][:4000] for c,_ in ix]))+"\n"); n+=1
    print(SP,n,flush=True)
