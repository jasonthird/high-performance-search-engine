"""run prompts on an open model through OpenRouter. usage: clean_run.py <model> <in.jsonl {id,prompt}> <out.jsonl> <max_usd> [reasoning effort|off] [threads]"""
import sys,json,os,time,threading,urllib.request,urllib.error
from concurrent.futures import ThreadPoolExecutor
M,IN,OUT,CAP=sys.argv[1:5]; CAP=float(CAP); RE=sys.argv[5] if len(sys.argv)>5 else "off"; TH=int(sys.argv[6]) if len(sys.argv)>6 else 24
H="Bearer "+os.environ["OPENROUTER_API_KEY"]
done=set()
if os.path.exists(OUT):
    for l in open(OUT): done.add(json.loads(l)["id"])
rows=[r for r in map(json.loads,open(IN)) if r["id"] not in done]; lk=threading.Lock(); st=dict(n=0,cost=0.,bad=0,stop=False); o=open(OUT,"a"); t0=time.time()
def one(r):
    if st["stop"]: return
    body=dict(model=M,messages=[dict(role="user",content=r["prompt"])],temperature=0,max_tokens=r.get("max",3000),reasoning=dict(enabled=False) if RE=="off" else dict(effort=RE),provider=dict(data_collection="deny"),usage=dict(include=True))
    for a in range(5):
        try:
            q=urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",json.dumps(body).encode(),{"Authorization":H,"Content-Type":"application/json"})
            j=json.load(urllib.request.urlopen(q,timeout=1200))
            if "error" in j: raise RuntimeError(str(j["error"])[:200])
            c=j["choices"][0]["message"].get("content")
            if not c: raise RuntimeError("empty")
            with lk:
                st["n"]+=1; st["cost"]+=j.get("usage",{}).get("cost") or 0; o.write(json.dumps(dict(id=r["id"],out=c))+"\n"); o.flush()
                if st["cost"]>=CAP: st["stop"]=True
                if st["n"]%250==0: print(st["n"],len(rows),"$%.3f"%st["cost"],"%.1f/s"%(st["n"]/(time.time()-t0)),flush=True)
            return
        except urllib.error.HTTPError as e:
            m=e.read()[:200].decode("utf8","replace"); 
            if e.code in(401,402,403): st["stop"]=True; print("STOP",e.code,m,flush=True); return
        except Exception as e: m=repr(e)[:200]
        time.sleep(2**a)
    with lk:
        st["bad"]+=1
        if st["bad"]<=5: print("bad",r["id"],m,flush=True)
with ThreadPoolExecutor(TH) as ex: list(ex.map(one,rows))
print("END",M,json.dumps(st),"%.0fs"%(time.time()-t0),flush=True)
