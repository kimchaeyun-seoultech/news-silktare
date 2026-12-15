import json, os, numpy as np
H=os.path.dirname(os.path.abspath(__file__))
CATS=['ai','edu','eco','art','des','kc','cli','wld','spo','sci']
A=[];kw={};order=[]
for l in open(os.path.join(H,'articles.txt'),encoding='utf-8'):
    l=l.strip()
    if not l: continue
    d,s,t,u,c,k=l.split('|')
    ks=[]
    for x in k.split(','):
        x=x.strip()
        if x and x not in ks: ks.append(x)
    for x in ks:
        if x not in kw: kw[x]=len(order); order.append(x)
    A.append([d,s,t,u,CATS.index(c),[kw[x] for x in ks]])
n=len(order)
cc=np.zeros((n,len(CATS)))
E={}
for a in A:
    for i in a[5]: cc[i,a[4]]+=1
    ids=a[5]
    for x in range(len(ids)):
        for y in range(x+1,len(ids)):
            p,q=sorted((ids[x],ids[y])); E[(p,q)]=E.get((p,q),0)+1
cat=cc.argmax(1); cnt=cc.sum(1)
rng=np.random.default_rng(3)
# category anchors on a sphere (close, so clusters blend)
g=np.pi*(3-np.sqrt(5)); m=len(CATS)
anch=np.array([[np.cos(g*i)*np.sqrt(1-(1-2*(i+.5)/m)**2),1-2*(i+.5)/m,np.sin(g*i)*np.sqrt(1-(1-2*(i+.5)/m)**2)] for i in range(m)])
P=anch[cat]*0.6+rng.normal(0,.25,(n,3))
ea=np.array([k[0] for k in E]);eb=np.array([k[1] for k in E]);ew=np.array(list(E.values()),float)
deg=np.bincount(np.r_[ea,eb],minlength=n)
for it in range(500):
    cool=1-it/500
    D=P[:,None,:]-P[None,:,:]; d2=(D**2).sum(-1)+1e-3
    F=(D/d2[...,None]**1.0*0.0006).sum(1)
    V=P[eb]-P[ea]; dl=np.linalg.norm(V,axis=1)+1e-6
    s=(dl-0.05)*0.05*np.minimum(ew,3)/np.sqrt(np.maximum(1,np.minimum(deg[ea],deg[eb])))
    fe=V/dl[:,None]*s[:,None]
    np.add.at(F,ea,fe); np.add.at(F,eb,-fe)
    F+=(anch[cat]*0.5-P)*0.01
    F-=P*0.02
    mag=np.linalg.norm(F,axis=1,keepdims=True); lim=0.04*cool+0.003
    P+=F*np.minimum(1,lim/(mag+1e-9))
P-=P.mean(0); P/=np.percentile(np.linalg.norm(P,axis=1),98)
data={'A':A,'K':order,'P':np.round(P,3).tolist()}
html=open(os.path.join(H,'template.html'),encoding='utf-8').read().replace('/*DATA*/',json.dumps(data,ensure_ascii=False,separators=(',',':')))
open(os.path.join(H,'..','index.html'),'w',encoding='utf-8').write(html)
print('articles',len(A),'keywords',n,'edges',len(E))
