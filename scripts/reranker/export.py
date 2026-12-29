"""merge a reranker checkpoint into one safetensors + real pairs with reference scores. usage: export.py <ckpt> <pool> <out_prefix>"""
import sys,json,random,numpy as np,torch
from safetensors.torch import load_file,save_file
from transformers import AutoModel,AutoConfig,PreTrainedTokenizerFast
d,pool,out=sys.argv[1:4]; F=torch.nn.functional
w={k:v.float().contiguous() for k,v in load_file(d+"/model.safetensors").items()}; a=load_file(d+"/2_Dense/model.safetensors"); b=load_file(d+"/3_LayerNorm/model.safetensors"); c=load_file(d+"/4_Dense/model.safetensors")
w["head.dense.weight"]=a["linear.weight"].float(); 
for k,v in b.items(): w["head.norm."+k.split(".")[-1]]=v.float()
w["head.out.weight"]=c["linear.weight"].float(); w["head.out.bias"]=c["linear.bias"].float(); w={k:v.clone().contiguous() for k,v in w.items()}; save_file(w,out+".safetensors")
j=json.load(open(d+"/config.json")); j["theta"]=j["rope_parameters"]["full_attention"]["rope_theta"] if "rope_parameters" in j else j["global_rope_theta"]
t=PreTrainedTokenizerFast(tokenizer_file=d+"/tokenizer.json"); cf=AutoConfig.from_pretrained(d); cf.reference_compile=False; m=AutoModel.from_pretrained(d,config=cf,attn_implementation="sdpa",torch_dtype=torch.float32).eval()
R=[json.loads(l) for l in open(pool)]; random.Random(0).shuffle(R); Q=[]
for i,r in enumerate(R[:85]):
    q=t(r["query"][:4000],add_special_tokens=False)["input_ids"][:64]; I=[[50281]+q+[50282]+x[:320-3-len(q)]+[50282] for x in t(r["texts"][:20],add_special_tokens=False)["input_ids"]]; e=[]
    if i<6:
        with torch.inference_mode():
            for x in I: h=m(input_ids=torch.tensor([x]))[0][:,0]; h=F.gelu(F.linear(h,w["head.dense.weight"])); h=F.layer_norm(h,(h.shape[1],),w["head.norm.weight"],w.get("head.norm.bias")); e.append(float(F.linear(h,w["head.out.weight"],w["head.out.bias"])))
    Q.append(dict(ids=I,expect=e))
json.dump(dict(config=j,queries=Q),open(out+".json","w")); print("tokens per pair",np.mean([len(x) for q in Q for x in q["ids"]]))
