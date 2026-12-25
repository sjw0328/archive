import csv, re, os, glob, sys, pickle, warnings, collections, numpy as np, soundfile as sf, soxr, scipy.signal as ss
from multiprocessing import Pool
sys.path.insert(0,'code'); import vocal_fix as V; warnings.filterwarnings('ignore')
SKIP=('spoken','trill','trillo','lip_trill','vocal_fry','inhaled')
def num(s):
    try: return float(s)
    except: return 0.
def feats(x):
    x=ss.sosfiltfilt(ss.butter(2,70,'hp',fs=48000,output='sos'),x); m=V.track(x); K=len(m)
    e=10*np.log10((x[:K*480].reshape(-1,480)**2).mean(1)+1e-9)
    p=V.parselmouth.Sound(x,48000).to_pitch_ac(.01,75,pitch_ceiling=1000,voicing_threshold=.2,silence_threshold=.003,octave_cost=.01)
    per=np.interp(np.arange(K)*.01,p.xs(),p.selected_array['strength'])
    # 고역/저역 비율: 자음 경계 단서
    f,_,Z=ss.stft(x,48000,nperseg=1024,noverlap=1024-480); P=np.abs(Z[:,:K])**2; P=np.pad(P,((0,0),(0,max(0,K-P.shape[1]))))
    tilt=10*np.log10((P[(f>3500)&(f<11000)].sum(0)+1e-12)/(P[(f>200)&(f<3500)].sum(0)+1e-12))
    return m.astype('f4'),e.astype('f4'),per.astype('f4'),tilt.astype('f4')
def rd(p):
    x,sr=sf.read(p); x=x if x.ndim==1 else x.mean(1); return soxr.resample(x,sr,48000)
def one(a):
    w,c=a
    try:
        rows=[r for r in csv.DictReader(open(c),skipinitialspace=True)]
        N=[(num(r['Start time']),num(r['End time']),num(r['Ground Truth MIDI code']),num(r['Estimated MIDI code'])) for r in rows if (r['Type'] or '').strip()=='Sound']
        if not N or min(n[2] for n in N)<=0: return ('nogt',w)
        x=rd(w)
        if len(x)>48000*60: return ('long',w)
        m,e,per,tl=feats(x)
        if np.isfinite(m).sum()<100: return ('short',w)
        return dict(w=w,singer=re.search(r'/((?:fe)?male\d+)/',w)[1],name=os.path.basename(c)[:-4],notes=np.array(N),m=m,e=e,per=per,tilt=tl)
    except Exception as ex: return ('err',w+repr(ex)[:100])
norm=lambda s: re.sub(r'[^a-z0-9]','',os.path.basename(s).lower().replace('arepggios','arpeggios').replace('.wav','').replace('.csv','').replace('row','row'))
if __name__=='__main__':
    ws={norm(p):p for p in glob.glob('d/vs/**/*.wav',recursive=True) if 'MACOSX' not in p}
    cs=glob.glob('d/an/Annotated VocalSet/extended 4/without file header/**/*.csv',recursive=True)
    jobs=[];miss=[]
    for c in cs:
        t=os.path.basename(os.path.dirname(c))
        if t in SKIP: continue
        k=norm(c); (jobs.append((ws[k],c)) if k in ws else miss.append(c))
    print(len(cs),len(jobs),'miss',len(miss),miss[:5],flush=True)
    with Pool(2) as p: R=p.map(one,jobs,chunksize=8)
    bad=[r for r in R if isinstance(r,tuple)]; print(collections.Counter(b[0] for b in bad),bad[:4]); R=[r for r in R if isinstance(r,dict)]
    pickle.dump(R,open('vs.pkl','wb')); print(len(R),sum(len(r['m']) for r in R)/360000,'h')
    VO=[]
    for i in range(1,41):
        m,e,per,tl=feats(rd(f'd/vo/Audio/vocadito_{i}.wav'))
        N=[np.loadtxt(f'd/vo/Annotations/Notes/vocadito_{i}_notesA{k}.csv',delimiter=',',ndmin=2) for k in(1,2)]
        VO.append(dict(id=i,m=m,e=e,per=per,tilt=tl,notes=N))
    pickle.dump(VO,open('vo.pkl','wb'))
