"""turn the cleaning grades into training queries. usage: clean_apply.py <dir with fix_in.jsonl and fix_ds.jsonl>"""
import json,collections,sys
F=sys.argv[1]+"/"; I={}
for l in open(F+"fix_in.jsonl"): r=json.loads(l); I[r["id"]]=r
def pj(s):
    try: return json.loads(s[s.index("{"):s.rindex("}")+1])
    except Exception: return None
st=collections.Counter(); o=open(F+"fixed.jsonl","w"); ex=[]
for l in open(F+"fix_ds.jsonl"):
    x=json.loads(l); r=I[x["id"]]; a=pj(x["out"]); st["all"]+=1
    if not a or not isinstance(a.get("g"),list) or len(a["g"])!=len(r["ids"]): st["bad"]+=1; continue
    g=a["g"]; right=[i for i,v in zip(r["ids"],g) if v==2]; pos=set(r["pos"]); st["lab"]+=len(pos); st["lab_right"]+=sum(i in pos for i in right); st["new_right"]+=sum(i not in pos for i in right); st["negs"]+=len(g)-len(pos)
    if not right: st["no_right"]+=1; continue
    st["vague"]+=bool(a.get("vague")); st["tvague"]+=bool(a.get("title_vague")); q=[]
    if not a.get("vague"):
        q.append(dict(w="desc",text=r["query"],pos=right))
        if not a.get("title_vague") and len(r["title"].split())>=3 and r["title"].strip()!=r["query"].strip(): q.append(dict(w="title",text=r["title"],pos=right))
    t=a.get("t") or 0
    if isinstance(t,int) and 0<t<=len(g) and g[t-1]==2:
        for w in("kw","q"):
            s=str(a.get(w) or "").strip()
            if len(s.split())>=(2 if w=="kw" else 4): q.append(dict(w=w,text=s,pos=[r["ids"][t-1]]))
    if not q: st["none"]+=1; continue
    for y in q: st["q_"+y["w"]]+=1
    st["kept"]+=1; o.write(json.dumps(dict(id=r["id"],b=r["b"],repo=r["repo"],right=right,qs=q))+"\n")
print(json.dumps(st))
