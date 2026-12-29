import sys,glob,gzip,json,random,os,re,collections
ns={"re":re}
for l in open("/work/scripts/mine_repos.py").read().split("\n"):
    if l.startswith("CODE=") or l.startswith("TEST="): exec(l,ns)
CODE=ns["CODE"]-{"css","scss"}; TEST=ns["TEST"]; D=json.load(open("/work/out/fs/dedup.json")); out=[]
SH=["plain keywords"]*46+["words + identifiers"]*37+["question"]*6+["mostly identifiers"]*4+["two words or one"]*7
for b,o in sorted(D.items()):
    if o["split"]!="unused" or o["share"]>.03: continue
    C=json.load(gzip.open(f"/work/data/pr/{b}.json.gz"))["chunks"]; c=[x[0].rsplit(".",1)[-1].lower() in CODE and not TEST.search(x[0]) for x in C]
    nf=len({x[0] for x,k in zip(C,c) if k})
    if sum(c)<40 or nf<12 or len(C)>25000: continue
    r=random.Random(b+"agent"); by=collections.defaultdict(list)
    for i,(x,k) in enumerate(zip(C,c)):
        if k and 350<len(x[4])<6000 and "::" in x[3] and len(re.findall(r"[A-Za-z]{3,}",x[4]))>35 and not re.search(r"(^|/)(vendor|third_party|dist|generated|node_modules|examples?)/|\.min\.|_pb2|\.pb\.",x[0]): by[x[0]].append(i)
    fs=sorted(by); r.shuffle(fs); fs=fs[:9]
    if len(fs)<4: continue
    for a in fs: i=r.choice(by[a]); x=C[i]; out.append(dict(b=b,repo=o["repo"],lic=o["lic"],i=i,path=x[0],title=x[3],code=x[4][:2400],shape=r.choice(SH)))
json.dump(out,open("/work/out/fs/fresh_src.json","w")); print(len(out),"repos",len({x["b"] for x in out}),collections.Counter(x["shape"] for x in out),collections.Counter(x["path"].rsplit(".",1)[-1] for x in out).most_common(12))
