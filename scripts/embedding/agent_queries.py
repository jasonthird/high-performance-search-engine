"""Agent-style training searches from the cleaned samples.
Real agents rarely ask questions (hips log, 2,856 searches: 46% plain keywords, 37% words plus code names,
6% questions, median 8 words). This turns the cleaned questions and keyword searches into that mix, using only
their own words and names from the answer's code. usage: agent_queries.py <cleaned-samples dir> <out.jsonl>"""
import collections,json,random,re,sys
D,OUT=sys.argv[1:3]
STOP=set("a an the of to in on for and or is are was were be been it its this that these those with as at by from into if then when while so not do does did has have had can could should would will may might must i we you he she they our your my me which who whom what where why how there here also just only than any all each other such via per code happen happens get gets handled handle place located".split())
ID=re.compile(r"\b(?:[a-z]+(?:[A-Z][a-z0-9]+)+|(?:[A-Z][a-z0-9]+){2,}|[a-z]+(?:_[a-z0-9]+)+|[A-Z]+(?:_[A-Z0-9]+)+)\b")
SHAPES=[("plain",50),("mixed",40),("question",6),("names",4)]
T={};K={};B={}
for l in open(D+"/fixed.jsonl"):
    r=json.loads(l); B[r["id"]]=r["b"]
    for q in r["qs"]:
        if q["w"]=="q": T[r["id"]]=(q["text"],q["pos"][0])
        if q["w"]=="kw": K[r["id"]]=q["text"]
OK={x["id"]:x for x in map(json.loads,open(D+"/verified.jsonl")) if x["target"]==2}
words=lambda s:[w for w in re.findall(r"[A-Za-z][A-Za-z0-9_.+-]*",s) if w.lower().strip(".") not in STOP]
n=collections.Counter(); L=[]; out=open(OUT,"w")
for l in open(D+"/ver_in.jsonl"):
    r=json.loads(l); k=r["id"]
    if k not in OK or k not in T: continue
    g=random.Random("agent"+k); q,pos=T[k]; code=r["cands"][r["ids"].index(pos)]["text"]; w=[x.strip(".") for x in words(q)]; kw=words(K.get(k,""))
    plain=[x for x in dict.fromkeys(w+[y for y in kw if not ID.fullmatch(y)]) if not ID.fullmatch(x)]
    c=collections.Counter(ID.findall(code)); first=ID.search(code.split("(")[0]); own=first.group(0) if first else ""
    ids=[i for i,_ in c.most_common(12) if i!=own and 4<len(i)<40]; sh=g.choices([s for s,_ in SHAPES],[p for _,p in SHAPES])[0]
    if sh=="mixed" and not ids: sh="plain"
    if sh=="names" and len(ids)<2: sh="plain"
    if sh=="question": s=q
    elif sh=="names": s=" ".join(g.sample(ids[:6],min(len(ids),g.randint(2,3))))
    else:
        m=plain[:g.randint(5,12)]
        if sh=="mixed":
            m=m[:g.randint(4,8)]
            for i in g.sample(ids[:8],min(len(ids),g.randint(1,3))): m.insert(g.randint(0,len(m)),i)
        s=" ".join(m)
    if len(s.split())<2: n["short"]+=1; continue
    n[sh]+=1; L.append(len(s.split())); out.write(json.dumps(dict(id=k,b=B[k],repo=r["repo"],w="agent",form=sh,text=s,pos=[pos],not_wrong=OK[k]["right"]))+"\n")
L.sort(); print(dict(n),"words p10/50/90",L[len(L)//10],L[len(L)//2],L[len(L)*9//10])
