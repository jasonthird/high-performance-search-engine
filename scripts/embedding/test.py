import sys; sys.path.insert(0,"/work/scripts/fs"); from an import *
X={}
for M in("base","a500","k1s1000"):
    R=load(M,"test"); ms=modes(R); mf=modes(R,False)
    for v in("src","all"):
        for a in((.25,.1) if M!="k1s1000" else (.1,.15,.25)): X[M,v,a]=run(R,hyb(64,a),v)
    del R
print({g:int(sum((m==g).sum() for m in ms)) for g in("pr","kw","nl")},"repos",len(ms))
for v in("all","src"):
    for ms_,gs in((ms,("pr","kw","nl")),(mf,("where","how","task"))):
        for g in gs:
            b=sub(X["base",v,.25],ms_,g)
            for M,a in(("base",.25),("base",.1),("a500",.1),("k1s1000",.1),("k1s1000",.15),("k1s1000",.25)): show(f"{v} {g} {M} a{a}",sub(X[M,v,a],ms_,g),b)
            c=ci(sub(X["k1s1000",v,.1],ms_,g),sub(X["a500",v,.1],ms_,g)); print("     k1 over a500 %+.4f [%+.4f,%+.4f]"%c)
