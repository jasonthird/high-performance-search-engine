import re
STOP=set("a an the of to in on for and or is are was were be been being it its this that these those with as at by from into if then else when while so not no do does did done has have had can could should would will may might must we i you he she they them our your my me us which who whom what where why how there here also just only than too very more most some any all each other such via per about after before between during both either because since until up down out over under again once don t s re ll ve d m fix fixes fixed closes close closed resolves pr issue issues please see new use used using add adds added change changes changed update updates updated make makes now instead thanks want need like get got one two first pull request http https www com github org test tests".split())
W=re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
def kwq(r,title,desc,extra=()):
    "keyword-list query, the way coding agents search"
    t=re.sub(r"https?://\S+|\[[ x]\]|```.*?```|\S+@\S+"," ",title+"\n"+desc[:1500],flags=re.S); seen=set(); w=[]
    for x in W.findall(t):
        k=x.lower()
        if len(k)<3 or len(k)>40 or k in STOP or k in seen: continue
        seen.add(k); w.append(x)
    if len(w)<3: return None
    w=w[:40]; n=min(len(w),r.randint(3,11)); lead=w[:12]; a=set(r.sample(lead,min(len(lead),max(2,round(n*.7))))); rest=[x for x in w if x not in a]; r.shuffle(rest); a|=set(rest[:max(0,n-len(a))]); q=[x for x in w if x in a]
    q+=[x for x in extra if x.lower() not in {y.lower() for y in q}]
    if r.random()<.3: r.shuffle(q)
    if r.random()<.5: q=[x if ("_" in x or "." in x or re.search("[a-z][A-Z]",x)) else x.lower() for x in q]
    return " ".join(q)
