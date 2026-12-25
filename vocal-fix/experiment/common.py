import numpy as np, pickle, sys, warnings; sys.path.insert(0,'code'); import vocal_fix as V; warnings.filterwarnings('ignore')
MAJ=np.isin(np.arange(12),V.MAJOR)
TEST=('female2','female9','male3','male8'); VAL=('female5','male6','male10')
def load_vs():
    R=pickle.load(open('vs.pkl','rb')); out=[]; bad=0
    for r in R:
        m=r['m']; K=len(m); lab=np.full(K,np.nan); seg=np.full(K,-1); d=[]
        for i,(s,t,g,_) in enumerate(r['notes']):
            a,b=int(round(s*100)),min(K,int(round(t*100))+1); lab[a:b]=g; seg[a:b]=i; w=m[a:b]; w=w[np.isfinite(w)]
            if len(w)>4: d.append(np.median(w)-g)
        d=np.array(d); md=np.median(d) if len(d) else 99; sh=round(md)
        if len(d)<1 or (np.abs(d-md)>1).mean()>.1 or (abs(md)>1.5 and abs(abs(md)-12)>1): bad+=1; continue
        lab=lab+sh; g=np.array([x[2] for x in r['notes']])+sh; w=np.array([x[1]-x[0] for x in r['notes']])
        fit=[(MAJ[(g-k).astype(int)%12]*w).sum() for k in range(12)]; r['key']=int(np.argmax(np.array(fit)+1e-3*np.array([(g%12==k).sum() for k in range(12)]))); r['fit']=max(fit)/w.sum()
        r['lab']=lab; r['seg']=seg; out.append(r)
    print('VocalSet 사용',len(out),'제외',bad); return out
def detune(r,sd,rng):
    """음마다 어긋남 + 음 앞부분 미끄러짐 + 느린 처짐: 아마추어 음정 흉내 (특징값에서만, 소리는 안 만짐)"""
    m=r['m'].astype(float).copy(); K=len(m); n=r['seg'].max()+1; off=rng.normal(0,sd,n); sl=np.where(rng.random(n)<.4,-np.abs(rng.normal(0,2.2*sd,n)),0.); add=np.zeros(K)
    for i in range(n):
        ix=np.where(r['seg']==i)[0]
        if len(ix): add[ix]=off[i]+sl[i]*np.exp(-np.arange(len(ix))/rng.uniform(4,12))
    dr=np.cumsum(rng.normal(0,sd*.02,K)); add=V.gf(add,2)+np.clip(dr,-.6*(sd>0),.6*(sd>0))*(sd>0)
    return m+add
LAG=(2,4,8,16,32,64)
def features(m,e,per,tilt,bias,keys):
    K=len(m); fin=np.isfinite(m); x=np.arange(K); r=(np.interp(x,x[fin],m[fin]) if fin.any() else np.zeros(K))-bias
    base=np.round(V.median_filter(r,7)).astype(int); F=[np.clip(r-base,-3,3)]
    sc=lambda k: MAJ[(base+k-keys)%12] if keys is not None else np.ones(K,bool)
    F+=[sc(k).astype(float) for k in range(-3,4)]
    for L in LAG:
        for s in(-L,L):
            j=np.clip(x+s,0,K-1); F.append(np.clip(r[j]-r,-7,7)/3)
    F.append(fin.astype(float)); ref=np.median(e[fin]) if fin.any() else 0; en=np.clip((e-ref)/12,-4,2); F+=[en,np.clip(per,0,1),np.clip(tilt/15,-3,3)]
    F+=[np.clip(en[np.clip(x+2,0,K-1)]-en[np.clip(x-2,0,K-1)],-2,2)]
    return np.stack(F).astype('f4'),base
def merge(q,mn): # notes()의 짧은 음 합치기와 동일
    for _ in range(2000):
        R=V.note_runs(q); hit=False
        for k,(a,b) in enumerate(R):
            if b-a>=mn: continue
            L=k>0 and R[k-1][1]==a; Rr=k+1<len(R) and R[k+1][0]==b
            if not(L or Rr): continue
            c=(a+b)//2 if L and Rr else (b if L else a)
            if L: q[a:c]=q[a-1]
            if Rr: q[c:b]=q[b]
            hit=True;break
        if not hit: break
    return q
def decode(m,keys,bias,other,cfg,net=None):
    """net=None 이면 notes()와 같은 계산(폭 width만 조정 가능). net=(logp[K,7], pb[K], base)"""
    lo,hi=int(np.nanmin(m))-2,int(np.nanmax(m))+3; N=np.arange(lo,hi); K=len(m); fin=np.isfinite(m); C=np.zeros((K,len(N))); w=cfg.get('width',.75)
    ii=np.where(fin)[0]; C[ii]=np.minimum(((m[ii,None]-bias-N)/w)**2,cfg.get('cap',9.))
    for i in ii:
        for o in other[i]: C[i]+=.8*np.minimum(((o-bias-N)/.75)**2,6)
    deg=(N-np.asarray(keys)[:,None])%12; pen=np.where(np.isin(deg,V.MAJOR),0,30)+np.where(np.isin(deg,(5,11)),.35,0); C[ii]+=pen[ii]
    sw=np.full(K,float(cfg['switch_cost']))
    if net is not None:
        lp,pb,base=net; k=N[None]-base[:,None]; l=np.where(np.abs(k)<=3,np.take_along_axis(lp,np.clip(k+3,0,6),1),-9.); C[ii]=(1-cfg['mix'])*C[ii]+cfg['mix']*(cfg['lam']*np.minimum(-l[ii],9)+pen[ii])
        sw=np.clip(cfg['sw0']-cfg['swk']*np.log(np.clip(pb,1e-4,1-1e-4)/(1-np.clip(pb,1e-4,1-1e-4))),1.,60.)
    D=C[0].copy(); bp=np.zeros((K,len(N)),int); idx=np.arange(len(N))
    for i in range(1,K):
        j=D.argmin(); s=D[j]+(sw[i] if fin[i] and fin[i-1] else 1.); st=D<=s; bp[i]=np.where(st,idx,j); D=np.where(st,D,s)+C[i]
    s=np.zeros(K,int); s[-1]=D.argmin()
    for i in range(K-1,0,-1): s[i-1]=bp[i][s[i]]
    return merge(np.where(fin,N[s].astype(float),np.nan),cfg['min_note'])
