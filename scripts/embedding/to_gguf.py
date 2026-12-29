"""Write a fine-tuned checkpoint into a copy of the shipped GGUF (same tensors, F16/F32 types kept). usage: to_gguf.py base.gguf ckpt_dir out.gguf"""
import sys,struct,numpy as np
from safetensors.numpy import load_file
b=bytearray(open(sys.argv[1],"rb").read()); sd=load_file(sys.argv[2]+"/model.safetensors"); o=0
def rd(f):
    global o; v=struct.unpack_from("<"+f,b,o)[0]; o+=struct.calcsize(f); return v
def st():
    global o; n=rd("Q"); s=bytes(b[o:o+n]).decode("utf8","replace"); o+=n; return s
F={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
def val(t):
    if t==8: return st()
    if t==9: e=rd("I"); n=rd("Q"); return [val(e) for _ in range(n)]
    return rd(F[t])
assert b[:4]==b"GGUF"; o=4; rd("I"); nt=rd("Q"); nk=rd("Q"); kv={}
for _ in range(nk): k=st(); kv[k]=val(rd("I"))
T=[]
for _ in range(nt): n=st(); d=[rd("Q") for _ in range(rd("I"))]; T.append((n,d,rd("I"),rd("Q")))
al=kv.get("general.alignment",32); base=(o+al-1)//al*al
M={"token_embd.weight":"embeddings.word_embeddings.weight","token_types.weight":"embeddings.token_type_embeddings.weight","token_embd_norm.weight":"emb_ln.weight","token_embd_norm.bias":"emb_ln.bias"}
for i in range(12):
    p=f"blk.{i}.";q=f"encoder.layers.{i}."
    for a,c in(("attn_qkv","attn.Wqkv"),("attn_output","attn.out_proj"),("ffn_up","mlp.fc1"),("ffn_down","mlp.fc2"),("ffn_gate","mlp.fc2x"),("attn_output_norm","norm1"),("layer_output_norm","norm2")):
        for w in("weight","bias"): M[p+a+"."+w]=q+c+"."+w
pre="" if "emb_ln.weight" in sd else next(k for k in sd if k.endswith("emb_ln.weight"))[:-len("emb_ln.weight")]
if "--list" in sys.argv: print([(t[0],t[1],t[2]) for t in T][:16]); print([k for k in sd][:16]); sys.exit()
G={"ffn_gate":"mlp.fc12","ffn_up":"mlp.fc11"}
used=set(); same=0; mx=0
for n,d,ty,of in T:
    k=pre+M[n]
    for a,c in(("mlp.fc1.","mlp.fc11."),("mlp.fc2x.","mlp.fc12.")):
        if k not in sd: k=k.replace(a,c)
    x=sd[k]; used.add(k); assert list(x.shape)[::-1]==d,(n,d,x.shape); x=x.astype({0:np.float32,1:np.float16}[ty]); r=x.tobytes(); s=base+of; same+=bytes(b[s:s+len(r)])==r; b[s:s+len(r)]=r
print("tensors",nt,"identical to base",same,"unused in checkpoint",sorted(set(sd)-used)); open(sys.argv[3],"wb").write(b)
