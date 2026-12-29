import sys; sys.path.insert(0,"/work/scripts/fs"); from an import *
SP=sys.argv[1]; Ms=sys.argv[2:]; ref={}
for M in Ms:
    R=load(M,SP); ms=modes(R); mf=modes(R,False)
    for v in("src","all"):
        for a in(0,.05,.1,.15,.2,.25,.35,1):
            if a==1 and M!=Ms[0]: continue
            x=run(R,hyb(64,a),v)
            for g in("pr","kw","nl"): y=sub(x,ms,g); ref.setdefault((v,a,g),y); show(f"{SP} {v} {g} {M} a{a}",y,ref[v,a,g])
            if a==.15:
                for g in("where","how","task"): show(f"   {SP} {v} {g} {M} a{a}",sub(x,mf,g))
    del R
