import json; from evalu import *
from multiprocessing import Pool
def f1(ref,est): # (시작, 음높이) 1대1 짝: 50ms, 50센트
    M=[[abs(a-s)<=.05 and abs(p-u)<=.5 for s,u in est] for a,p in ref]; mt=[-1]*len(est)
    def go(i,seen):
        for j in range(len(est)):
            if M[i][j] and j not in seen:
                seen.add(j)
                if mt[j]<0 or go(mt[j],seen): mt[j]=i; return True
        return False
    h=sum(go(i,set()) for i in range(len(ref))); return 2*h/max(1,len(ref)+len(est))
def vo(a):
    v,C=a; m=v['m'].astype(float); k,b,_=V.find_key(m); keys=np.full(len(m),k); oth,_=V.find_repeats(m); F,base=features(m,v['e'],v['per'],v['tilt'],b,keys); net=(*forward(getW(),F),base); it=dict(m=m,keys=keys,b=b,oth=oth,net=net); out={}
    for nm,(cfg,n) in C.items():
        q=run((it,cfg,n)); R=[]
        est=[(i/100,np.median(m[i:j])) for i,j in V.note_runs(q)]
        for N in v['notes']:
            p=69+12*np.log2(N[:,1]/440); tau=np.angle((N[:,2]*np.exp(2j*np.pi*p)).sum())/2/np.pi; lab=np.full(len(m),np.nan); raw=lab.copy()
            for (s,_,d),x in zip(N,p): i,j=int(s*100),int((s+d)*100)+1; lab[i:j]=np.round(x-tau); raw[i:j]=x-tau
            h=np.isfinite(q)&np.isfinite(lab); c=max((-1,0,1),key=lambda c:(q[h]+c==lab[h]).mean()); R.append((np.mean(q[h]+c==lab[h]),f1([(s,x) for s,x in zip(N[:,0],p)],est),np.mean(abs(q[h]+c-raw[h])>1)))
        out[nm]=np.mean(R,0)
    return out
if __name__=='__main__':
    ch=json.load(open('chosen.json')); C=dict(rule=(RULE,0),tuned=(ch['tuned'],0),model=(ch['model'],1)); S=[r for r in load_vs() if r['singer'] in TEST]
    with Pool(2) as P:
        O=P.map(vo,[(v,C) for v in pickle.load(open('vo.pkl','rb'))],chunksize=1)
        rng=np.random.default_rng(9); ix=rng.permutation(len(S))[:150]; T={}
        for sd in(0,.25,.4):
            I=P.map(mk,[(S[i],sd,1.,900+i) for i in ix]); T[sd]={n:float(np.mean(P.map(score,[(it,*c) for it in I]))) for n,c in C.items()}
    X={n:np.array([o[n] for o in O]) for n in C}; res=dict(vocadito={n:dict(zip(('target_acc','note_f1','off_by_1'),x.mean(0).round(4).tolist())) for n,x in X.items()},vocalset_test=T)
    B=np.random.default_rng(0).integers(0,40,(10000,40)); res['diff95']={n:np.percentile((X['model'][:,0]-X[n][:,0])[B].mean(1),[2.5,97.5]).round(4).tolist() for n in('rule','tuned')}; res['tuned_vs_rule95']=np.percentile((X['tuned'][:,0]-X['rule'][:,0])[B].mean(1),[2.5,97.5]).round(4).tolist()
    mv=lambda n:np.mean([T[s][n] for s in T]); r,m=X['rule'].mean(0),X['model'].mean(0)
    res['checks']=dict(primary=min(res['diff95']['rule'][0],res['diff95']['tuned'][0])>0,f1=bool(m[1]>=r[1]-.01),vocalset=bool(mv('model')>=mv('rule')-.01),off=bool(m[2]<=r[2])); res['win']=all(res['checks'].values()); res['chosen']=ch
    json.dump(res,open('pitch_scores.json','w'),ensure_ascii=False,indent=1); print(json.dumps(res,ensure_ascii=False,indent=1))
