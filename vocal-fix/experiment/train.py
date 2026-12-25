import torch,torch.nn as nn,time,json; from common import *; torch.manual_seed(1); torch.set_num_threads(2); rng=np.random.default_rng(1)
S=load_vs(); tr=[r for r in S if r['singer'] not in TEST+VAL]; va=[r for r in S if r['singer'] in VAL]; print('학습',len(tr),'검증',len(va),'시험',len(S)-len(tr)-len(va),'키 적합',np.mean([r['fit'] for r in S]))
class Net(nn.Module):
    def __init__(s,ni,h=48):
        super().__init__(); s.c1=nn.Conv1d(ni,h,5,padding=2); s.c2=nn.Conv1d(h,h,5,padding=2); s.g=nn.GRU(h,h,batch_first=True,bidirectional=True); s.o=nn.Linear(2*h,8)
    def forward(s,x):
        x=torch.relu(s.c1(x)); x=torch.relu(s.c2(x)); y,_=s.g(x.transpose(1,2)); return s.o(y)
def sample(r,T=1000):
    sd=rng.choice([0,.1,.2,.3,.4,.5]); m=detune(r,sd,rng); K=len(m); e,per,tl,lab,seg=[np.array(r[k],float) for k in('e','per','tilt','lab','seg')]
    f=np.exp(rng.uniform(np.log(.5),np.log(1.7))); n=max(120,int(K*f)); p=np.linspace(0,K-1,n); j=np.round(p).astype(int); fin=np.isfinite(m); mi=np.interp(p,np.where(fin)[0],m[fin]); mi[~fin[j]]=np.nan
    e,per,tl=[np.interp(p,np.arange(K),v) for v in(e,per,tl)]; lab,seg=lab[j],seg[j]; ch=np.where(np.diff(seg)!=0)[0]
    for c in ch:                                      # 가사가 있는 노래처럼 음 경계에 자음 끼우기
        if rng.random()<.35:
            L=rng.integers(2,14); a=max(0,c-L//2); b=min(n,a+L); mi[a:b]=np.nan; per[a:b]*=.3; e[a:b]-=rng.uniform(3,25); tl[a:b]+=rng.uniform(0,25)
    for _ in range(rng.poisson(n/250)):               # 음 중간 자음: 끊겨도 같은 음일 수 있음
        L=rng.integers(2,12); a=rng.integers(0,n-L); mi[a:a+L]=np.nan; per[a:a+L]*=.3; e[a:a+L]-=rng.uniform(3,25); tl[a:a+L]+=rng.uniform(0,25)
    if np.isfinite(mi).sum()<50: return sample(r,T)
    u=rng.uniform(-.35,.35); key=r['key']; q=rng.random(); keys=None if q<.15 else np.full(n,(key+(rng.choice([5,7]) if q<.25 else 0))%12)
    if keys is not None and r['fit']<.99 and rng.random()<.5: keys=None
    F,base=features(mi+u,e,per,tl,np.clip(u+rng.normal(-.05,.12),-.45,.25),keys)
    y=lab-base; ok=np.isfinite(lab)&np.isfinite(mi)&(np.abs(y)<=3); y=np.where(ok,y+3,-100)
    bd=np.zeros(n); lp=np.where(np.isfinite(lab),lab,-1); c=np.where((np.diff(lp)!=0)&(lp[1:]>0)&(lp[:-1]>0))[0]+1; bd[c]=1; bd=V.gf(bd,1.5); bd=bd/max(bd.max(),1e-6) if len(c) else bd
    a=rng.integers(0,max(1,n-T+1)); F,y,bd=F[:,a:a+T],y[a:a+T],bd[a:a+T]; pd=T-F.shape[1]
    return np.pad(F,((0,0),(0,pd))),np.pad(y,(0,pd),constant_values=-100),np.pad(bd,(0,pd)),np.r_[np.ones(T-pd),np.zeros(pd)]
def batch(P,B=24):
    w=np.array([len(r['notes']) for r in P])**.5; b=[sample(P[i]) for i in rng.choice(len(P),B,p=w/w.sum())]; return [torch.tensor(np.stack(z)) for z in zip(*b)]
def loss(o,y,b,k):
    l1=nn.functional.cross_entropy(o[...,:7].reshape(-1,7),y.long().reshape(-1),ignore_index=-100); l2=(nn.functional.binary_cross_entropy_with_logits(o[...,7],b.float(),reduction='none',pos_weight=torch.tensor(3.))*k).sum()/k.sum(); return l1+l2,l1,l2
vb=[batch(va) for _ in range(12)]; net=Net(vb[0][0].shape[1]); print('파라미터',sum(p.numel() for p in net.parameters()),flush=True)
opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3); STEPS=1500; sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=STEPS); best=9; t=time.time()
for i in range(1,STEPS+1):
    x,y,b,k=batch(tr); o=net(x); L=loss(o,y,b,k)[0]; opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
    if i%100==0:
        net.eval()
        with torch.no_grad():
            z=[loss(net(x),y,b,k)+(((net(x)[...,:7].argmax(-1)==y)&(y>=0)).sum()/(y>=0).sum(),((y==3).sum()/(y>=0).sum())) for x,y,b,k in vb]
        v=np.mean([[float(q) for q in r] for r in z],0); net.train(); s=''
        if v[0]<best: best=v[0]; np.savez('net.npz',**{k:p.detach().numpy() for k,p in net.state_dict().items()}); s='*'
        print(i,'학습 %.3f 검증 %.3f (음 %.3f 경계 %.3f) 정확도 %.3f / 반올림만 %.3f'%(float(L.detach()),*v),s,round(time.time()-t),flush=True)
