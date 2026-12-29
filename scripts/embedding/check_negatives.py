"""check mined negatives. usage: check_negatives.py prep|check <n examples> <dir>"""
import json,sys,collections,os
F=sys.argv[3]+"/"
def pj(s):
    try: return json.loads(s[s.index("{"):s.rindex("}")+1])["g"]
    except Exception: return None
if sys.argv[1]=="prep":
    H=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"check_prompt.txt")).read(); o=open(F+"ver_p.jsonl","w")
    for l in open(F+"ver_in.jsonl"):
        r=json.loads(l); o.write(json.dumps(dict(id=r["id"],max=40000,prompt=H+f"\n===== REPOSITORY {r['repo']} =====\nSearch: {r['query']}\n"+"".join(f"\n--- candidate {i+1}: {c['path']}\n{c['text']}\n" for i,c in enumerate(r["cands"]))))+"\n")
else:
    T={}
    for l in open(F+"fixed.jsonl"):
        r=json.loads(l); q=[x for x in r["qs"] if x["w"]=="q"]
        if q: T[r["id"]]=q[0]["pos"][0]
    O={}
    for l in open(F+"ver_ds.jsonl"): x=json.loads(l); O[x["id"]]=pj(x["out"])
    st=collections.Counter(); ex=[]; out=open(F+"verified.jsonl","w")
    for l in open(F+"ver_in.jsonl"):
        r=json.loads(l)
        if r["id"] not in O: continue
        g=O[r["id"]]; t=T[r["id"]]
        if not isinstance(g,list) or len(g)!=len(r["ids"]): st["bad"]+=1; continue
        st["n"]+=1; k=r["ids"].index(t); st["target2"]+=g[k]==2; st["neg"]+=len(g)-1; w=[i for i,v in enumerate(g) if v==2 and i!=k]; st["neg2"]+=len(w); st["q_with_neg2"]+=bool(w); st["target_not2_but_other2"]+=(g[k]!=2 and bool(w))
        out.write(json.dumps(dict(id=r["id"],target=g[k],right=[r["ids"][i] for i in w]))+"\n")
        if w: ex.append((r,k,w[0]))
    print(json.dumps(st))
    for r,k,i in ex[::max(1,len(ex)//int(sys.argv[2]))][:int(sys.argv[2])]: print("#######",r["query"],"\nTARGET",r["cands"][k]["path"],"\n"+r["cands"][k]["text"][:350],"\nALSO RIGHT",r["cands"][i]["path"],"\n"+r["cands"][i]["text"][:500])
