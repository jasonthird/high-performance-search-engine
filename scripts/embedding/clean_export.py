import json,glob,gzip,os,random,re,numpy as np
BADR={"textualize/rich","willmcgugan/rich","tiangolo/fastapi","fastapi/fastapi","encode/httpx","psf/requests","kennethreitz/requests"}
JUNK=re.compile(r"^\s*(merge\b|bump\b|release\b|v?\d+\.\d+|prepare release|update (deps|dependencies|changelog|version)|chore\(deps|build\(deps|version bump|\[?wip\b|revert\b)",re.I)
out=open("/work/out/fs/fix_in.jsonl","w"); n=drop=0; rp=set()
for f in sorted(glob.glob("/work/data/neg2/*.json")):
    j=json.load(open(f))
    if j["split"]!="train" or j["repo"].lower() in BADR: continue
    b=os.path.basename(f)[:-5]; C=None; rows=j["rows"][:]; r=random.Random("fix"+j["repo"]); r.shuffle(rows); k=0; c=np.load(f"/work/data/neg/{b}.cls.npy")
    for x in rows:
        if k==12: break
        if JUNK.search(x["title"]) or "[bot]" in x["desc"] or len(x["desc"].split())<4: drop+=1; continue
        ps=[p for _,p in sorted(zip(x["r_desc"],x["pos"])) if c[p]][:4]; ng=[]
        for a in [y for z in zip(x["neg_desc"],x["neg_title"]) for y in z]:
            if c[a] and a not in ng: ng.append(a)
            if len(ng)==4: break
        if not ps or len(ng)<3: continue
        if C is None: C=json.load(gzip.open(f"/work/data/pr/{b}.json.gz"))["chunks"]
        ids=ps+ng; r.shuffle(ids); k+=1; n+=1; rp.add(b)
        out.write(json.dumps(dict(id=x["id"],b=b,repo=j["repo"],lic=j["license"],query=x["desc"][:1500],title=x["title"],pos=ps,ids=ids,cands=[dict(path=C[i][0],text=C[i][4][:1200]) for i in ids]))+"\n")
print(n,"prs",len(rp),"repos dropped junk",drop)
