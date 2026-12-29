"""build cleaning prompts. usage: clean_prompts.py clean_prompt.txt <export.jsonl> <prompts.jsonl>"""
import json,sys
H=open(sys.argv[1]).read()
o=open(sys.argv[3],"w")
for l in open(sys.argv[2]):
    r=json.loads(l); o.write(json.dumps(dict(id=r["id"],max=40000,prompt=H+f"\n===== REPOSITORY {r['repo']} =====\n{r['query']}\n"+"".join(f"\n--- candidate {i+1}: {c['path']}\n{c['text']}\n" for i,c in enumerate(r["cands"]))))+"\n")
