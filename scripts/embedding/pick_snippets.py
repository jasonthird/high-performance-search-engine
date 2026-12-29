import sys,glob,gzip,json,random,os,re,numpy as np
from collections import defaultdict
SPL=sys.argv[1].split(","); K=int(sys.argv[2]); out=[]
for f in sorted(glob.glob("/work/data/neg/*.json")):
    j=json.load(open(f))
    if j["split"] not in SPL: continue
    p=f[:-5]+".cls.npy"
    if not os.path.exists(p): continue
    c=np.load(p).astype(bool); C=json.load(gzip.open("/work/data/pr/"+os.path.basename(f)[:-5]+".json.gz"))["chunks"]
    if c.sum()<30 or len({C[i][0] for i in np.nonzero(c)[0]})<30 or len(C)>25000: continue
    r=random.Random(j["repo"]+"nl"); by=defaultdict(list)
    for i in np.nonzero(c)[0]:
        x=C[i]
        if 350<len(x[4])<6000 and "::" in x[3] and len(re.findall(r"[A-Za-z]{3,}",x[4]))>35 and not re.search(r"(^|/)(vendor|third_party|dist|generated|node_modules|examples?)/|\.min\.|_pb2|\.pb\.",x[0]): by[x[0]].append(int(i))
    fs=sorted(by); r.shuffle(fs)
    it=[dict(i=r.choice(by[a])) for a in fs[:K]]
    if len(it)<6: continue
    for t in it: x=C[t["i"]]; t.update(path=x[0],title=x[3],code=x[4][:2600])
    files=sorted({C[i][0] for i in np.nonzero(c)[0]}); r.shuffle(files)
    out.append(dict(repo=j["repo"],split=j["split"],license=j["license"],files=sorted(files[:60]),items=it))
json.dump(out,open("/work/out/fs/nl_src.json","w")); print(len(out),sum(len(x["items"]) for x in out),sorted({x["license"] for x in out}),{s:sum(x["split"]==s for x in out) for s in SPL})
