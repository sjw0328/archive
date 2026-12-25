import itertools,json,sys; from common import *; from multiprocessing import Pool
sg=lambda x:1/(1+np.exp(-np.clip(x,-50,50)))
def forward(W,F):
    def conv(x,w,b):
        p=np.pad(x,((0,0),(2,2))); return sum(w[:,:,k]@p[:,k:k+x.shape[1]] for k in range(5))+b[:,None]
    x=np.maximum(conv(F,W['c1.weight'],W['c1.bias']),0); x=np.maximum(conv(x,W['c2.weight'],W['c2.bias']),0).T; H=x.shape[1]; O=[]
    for sfx,d in(('',1),('_reverse',-1)):
        a=x[::d]@W['g.weight_ih_l0'+sfx].T+W['g.bias_ih_l0'+sfx]; U=W['g.weight_hh_l0'+sfx].T; bh=W['g.bias_hh_l0'+sfx]; h=np.zeros(H,'f4'); Y=np.zeros((len(x),H),'f4')
        for t in range(len(x)):
            g=h@U+bh; r=sg(a[t,:H]+g[:H]); z=sg(a[t,H:2*H]+g[H:2*H]); h=(1-z)*np.tanh(a[t,2*H:]+r*g[2*H:])+z*h; Y[t]=h
        O.append(Y[::d])
    o=np.hstack(O)@W['o.weight'].T+W['o.bias']; l=o[:,:7]; l=l-l.max(1,keepdims=True); return l-np.log(np.exp(l).sum(1,keepdims=True)),sg(o[:,7])
W=None
def getW():
    global W
    if W is None: W=dict(np.load('net.npz'))
    return W
def item(r,sd,f,seed):
    rng=np.random.default_rng(seed); m=detune(r,sd,rng); K=len(m); n=int(K*f); p=np.linspace(0,K-1,n); j=np.round(p).astype(int); fin=np.isfinite(m); mi=np.interp(p,np.where(fin)[0],m[fin]); mi[~fin[j]]=np.nan
    b=V.find_key(mi)[1]; keys=np.full(n,r['key']); F,base=features(mi,*[np.interp(p,np.arange(K),r[k]) for k in('e','per','tilt')],b,keys); lp,pb=forward(getW(),F)
    return dict(m=mi,keys=keys,b=b,lab=r['lab'][j],net=(lp,pb,base),oth=[[] for _ in range(n)],id=r['name'],singer=r['singer'])
def acc(q,lab):
    k=np.isfinite(q)&np.isfinite(lab); return max((q[k]+c==lab[k]).mean() for c in(-1,0,1)) if k.any() else np.nan
def run(a):
    it,cfg,net=a; return decode(it['m'],it['keys'],it['b'],it['oth'],cfg,it['net'] if net else None)
def score(a): return acc(run(a),a[0]['lab'])
RULE=dict(switch_cost=26.,min_note=11)
def mk(a): return item(*a)
if __name__=='__main__' and sys.argv[1]=='tune':
    S=[r for r in load_vs() if r['singer'] in VAL]; rng=np.random.default_rng(3); ix=rng.permutation(len(S))[:96]
    with Pool(2) as P:
        I=P.map(mk,[(S[i],(0,.25,.4)[k%3],(1.,.55)[k//3%2],100+k) for k,i in enumerate(ix)])
        for it in I[:12]: assert np.array_equal(run((it,RULE,0)),V.notes(it['m'],it['keys'],it['b'],it['oth'],{**V.CFG}),equal_nan=True)
        print('기존 notes()와 계산 일치 확인')
        ev=lambda c,n: float(np.mean(P.map(score,[(it,c,n) for it in I],chunksize=4)))
        print('rule',ev(RULE,0),flush=True)
        A=[(ev(c,0),c) for sc,w,cap,mn in itertools.product((14.,26.,45.),(.6,.75,1.),(4.,9.),(7,11)) for c in[dict(switch_cost=sc,width=w,cap=cap,min_note=mn)]]; A.sort(key=lambda t:-t[0]); print('tuned',A[:3],flush=True)
        B=[(ev(c,1),c) for mix,s0,sk,lam in itertools.product((.5,1.),(8.,16.,26.),(1.,3.,6.),(1.,2.)) for c in[dict(switch_cost=26.,min_note=11,mix=mix,sw0=s0,swk=sk,lam=lam)]]; B.sort(key=lambda t:-t[0]); print('model',B[:3])
    json.dump(dict(tuned=A[0][1],model=B[0][1],val=dict(rule=ev(RULE,0) if 0 else None,tuned=A[0][0],model=B[0][0])),open('chosen.json','w'))
