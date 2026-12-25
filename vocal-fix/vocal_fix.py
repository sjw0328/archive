#!/usr/bin/env python3
"""vocal_fix.py - 무반주 노래 녹음을 자연스럽게 보정한다. (AI 음성 합성 없음)
사용: python vocal_fix.py 입력.mp4 출력.mp4 [--start 초] [--end 초] [--key D] [--mod 249.3:E] [--breath 0~1]
반주까지 섞기: python vocal_fix.py 보컬.mp4 완성본.mp3 --mr 반주.mp3 [--offset 초]
필요: ffmpeg, pip install numpy scipy soundfile soxr praat-parselmouth"""
import argparse, json, os, subprocess, tempfile
import numpy as np, scipy.signal as ss, soundfile as sf, soxr, parselmouth
from scipy.ndimage import gaussian_filter1d as gf, median_filter, uniform_filter

SR, HOP = 48000, 480                       # 분석 간격 10 ms
MAJOR = (0, 2, 4, 5, 7, 9, 11)
NAMES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
CFG = dict(strength=.92, deadzone=.06, max_shift=.95, drift_ease=.35, far_note=1.25,   # 음정(반음)
           switch_cost=26., min_note=11, nr_floor=.38, eq_max=13., air=2.0, comp_mix=.5,
           reverb_db=-14., lufs=-16., peak=.8,
           vocal_over=3.5, mix_lufs=-14.,            # 반주보다 보컬을 몇 dB 크게, 완성본 음량 (--mr 전용)
           breath=1.)                               # 숨소리 제거: 1 = 전부, .5 = 절반만 줄임, 0 = 끔

def ff(*a): return subprocess.run(['ffmpeg','-hide_banner','-y',*map(str,a)], capture_output=True, text=True, check=True).stderr
def runs(mask):
    d = np.diff(np.r_[0, np.asarray(mask).astype(int), 0]); return list(zip(np.where(d==1)[0], np.where(d==-1)[0]))
def note_runs(q):
    out = []
    for a, b in runs(np.isfinite(q)):
        cut = np.r_[a, a+1+np.where(np.diff(q[a:b]) != 0)[0], b]; out += list(zip(cut[:-1], cut[1:]))
    return out

# 1. 불러오기 ---------------------------------------------------------------
def load(path, start, end):
    t = tempfile.mktemp('.wav'); cut = ['-ss', start] + (['-to', end] if end else [])
    ff(*cut, '-i', path, '-vn', '-ac', 1, '-ar', SR, '-c:a', 'pcm_f32le', t); x, _ = sf.read(t); os.remove(t)
    return ss.sosfiltfilt(ss.butter(2, 70, 'hp', fs=SR, output='sos'), x)

# 2. 음정 추적 ---------------------------------------------------------------
def track(x):
    snd = parselmouth.Sound(x, SR); K = len(x)//HOP
    def pitch(lo, hi):
        p = snd.to_pitch_ac(time_step=.01, pitch_floor=lo, pitch_ceiling=hi, voicing_threshold=.4, octave_jump_cost=.6)
        F = p.selected_array['frequency']; i = np.round((np.arange(K)*.01 - p.xs()[0])/.01).astype(int)
        ok = (i >= 0) & (i < len(F)); f = np.zeros(K); f[ok] = F[i[ok]]; return f
    f = pitch(75, 600); v = f[f > 0]                                   # 1차로 음역 파악, 2차로 좁혀서 다시
    f = pitch(max(60, .7*np.percentile(v, 10)), min(1000, 1.7*np.percentile(v, 95)))
    m = np.where(f > 0, 69+12*np.log2(np.maximum(f, 1)/440), np.nan)
    med = np.nanmedian(m)
    loc = np.array([np.nanmedian(m[max(0,i-60):i+61]) if np.isfinite(m[max(0,i-60):i+61]).any() else med for i in range(K)])
    m = np.where(m < loc-9, m+12, m); m = np.where(m > loc+9, m-12, m)  # 옥타브 오인식
    jump = np.r_[False, np.abs(np.diff(m)) > 2]
    for a, b in runs(np.isfinite(m)):
        c = np.r_[a, a+np.where(jump[a:b])[0], b]
        for s, e in zip(c[:-1], c[1:]):
            if e-s < 5: m[s:e] = np.nan                                 # 50 ms 미만 조각 제거
    return m

# 3. 키, 전조, 평소 처지는 정도(bias) -------------------------------------------
def scale_cost(m, tonic, bias):
    n = np.array([k for k in range(24, 97) if (k-tonic) % 12 in MAJOR]); r = m-bias
    i = np.clip(np.searchsorted(n, r), 1, len(n)-1); return np.minimum(np.abs(r-n[i-1]), np.abs(r-n[i]))**2
def find_key(m):
    """음계에 맞는 정도 + 길게 끄는 음이 으뜸음(또는 5음, 3음)인 정도로 후보 순위를 매긴다. 확정이 아니라 추천."""
    st = np.abs(np.gradient(gf(np.nan_to_num(m, nan=0.), 2))); w = np.where(np.isfinite(m), np.exp(-(st/.05)**2), 0)
    x = np.nan_to_num(m, nan=60.); held = []
    for i, j in runs(np.isfinite(m)):                                   # 0.6초 이상 거의 일정한 음
        s = i
        for k in range(i+1, j+1):
            if k == j or abs(m[k]-np.median(m[s:k])) > .7:
                if k-s >= 60: held.append((np.median(m[s:k]), (k-s)/100))
                s = k
    T = []
    for b in np.arange(-.4, .11, .1):
        for k in range(12):
            fit = (scale_cost(x, k, b)*w).sum()/w.sum()/.083            # .083 = 음계와 무관할 때의 기대값 근처
            den = sum(L**2 for _, L in held)+1e-9; tri = 0
            for p, L in held:
                d = (p-b-k) % 12
                for deg, val in ((0, 1.), (7, .5), (4, .3)):
                    z = min(abs(d-deg), 12-abs(d-deg)); tri += val*np.exp(-(z/.5)**2)*L**2/den
            T.append((fit-.5*tri, k, float(b)))
    best = {}
    for t in sorted(T): best.setdefault(t[1], t)
    r = sorted(best.values()); return r[0][1], r[0][2], [NAMES[t[1]] for t in r[:3]]

# 4. 반복 구간 찾기 (1절/2절/후렴) --------------------------------------------
def find_repeats(m, win=1000, hop=250, err=.95):
    K = len(m); other = [[] for _ in range(K)]; found = []
    for s in range(0, K-win, hop):
        a = m[s:s+win]; va = np.isfinite(a)
        if va.sum() < .45*win: continue
        res = []
        for L in range(-s, K-win-s, 2):
            if abs(L) < 800: continue
            b = m[s+L:s+L+win]; vb = np.isfinite(b); k = va & vb
            if k.sum() < .75*va.sum(): continue
            d = b[k]-a[k]; t = np.round(np.median(d))
            if abs(t) > 4: continue
            res.append((np.mean(np.minimum(np.abs(d-np.median(d)), 3)) + (va != vb).mean(), L, t))
        res.sort(); used = []
        for e, L, t in res:
            if e > err or len(used) == 2: break
            if all(abs(L-u) > 300 for u in used): used.append(L); found.append((s, L, int(t), round(float(e), 2)))
    for s, L, t, _ in found:
        for i in range(s+win//2-hop//2, s+win//2+hop//2):               # 창 가운데만 신뢰
            w = m[max(0, i+L-9):i+L+10]; w = w[np.isfinite(w)]
            if len(w) > 4: other[i].append(np.median(w)-t)
    return other, found

# 5. 목표음 결정 (비터비) ------------------------------------------------------
def notes(m, keys, bias, other, cfg):
    lo, hi = int(np.nanmin(m))-2, int(np.nanmax(m))+3; N = np.arange(lo, hi); K = len(m); C = np.zeros((K, len(N)))
    for i in np.where(np.isfinite(m))[0]:
        C[i] = np.minimum(((m[i]-bias-N)/.75)**2, 9)
        for o in other[i]: C[i] += .8*np.minimum(((o-bias-N)/.75)**2, 6)
        deg = (N-keys[i]) % 12; C[i] += np.where(np.isin(deg, MAJOR), 0, 30) + np.where(np.isin(deg, (5, 11)), .35, 0)
    D = C[0].copy(); bp = np.zeros((K, len(N)), int); idx = np.arange(len(N)); fin = np.isfinite(m)
    for i in range(1, K):
        j = D.argmin(); sw = D[j] + (cfg['switch_cost'] if fin[i] and fin[i-1] else 1.); stay = D <= sw
        bp[i] = np.where(stay, idx, j); D = np.where(stay, D, sw) + C[i]
    s = np.zeros(K, int); s[-1] = D.argmin()
    for i in range(K-1, 0, -1): s[i-1] = bp[i][s[i]]
    q = np.where(fin, N[s].astype(float), np.nan)
    for _ in range(2000):                                               # 110 ms 미만 음은 이웃에 합침
        R = note_runs(q); hit = False
        for k, (a, b) in enumerate(R):
            if b-a >= cfg['min_note']: continue
            L = k > 0 and R[k-1][1] == a; Rr = k+1 < len(R) and R[k+1][0] == b
            if not (L or Rr): continue
            c = (a+b)//2 if L and Rr else (b if L else a)
            if L: q[a:c] = q[a-1]
            if Rr: q[c:b] = q[b]
            hit = True; break
        if not hit: break
    return q

# 6. 음마다 보정량 하나 --------------------------------------------------------
def correction(m, q, keys, cfg):
    bad = ~(np.isfinite(m) & np.isfinite(q)); bad |= np.nan_to_num(np.abs(m-q), nan=9) > 4
    m = np.where(bad, np.nan, m); q = np.where(bad, np.nan, q); K = len(m); c, w, dr = np.zeros(K), np.zeros(K), np.zeros(K); tgt = q.copy()
    for i, j in note_runs(q):
        L = j-i; a, b = (i+L//5, j-L//5) if L > 15 else (i, j); med = np.median(m[a:b]); d = med-q[i]
        if abs(d) > cfg['far_note']:                                    # 목표가 너무 멀면 실제로 부른 음 근처로
            k = min((k for k in range(24, 97) if (k-keys[i]) % 12 in MAJOR), key=lambda k: abs(med+.3-k)); d = med-k; tgt[i:j] = k
        if L >= 8: c[i:j] = -np.sign(d)*min(max(abs(d)-cfg['deadzone'], 0), cfg['max_shift'])*cfg['strength']; w[i:j] = 1
        if L >= 25:                                                     # 음 안에서 천천히 처지는 것만 조금 완화
            r = gf(m[i:j]-med, 10, mode='nearest'); e = np.arange(L); e = np.clip(np.minimum(e, e[::-1])/10, 0, 1)
            dr[i:j] = -cfg['drift_ease']*np.clip(r, -.7, .7)*e
    g = gf(w, 6); return gf(c*w, 6)/np.maximum(g, 1e-3)*np.clip(g*3, 0, 1)+gf(dr, 4), ~bad, tgt

# 7. 테이프식 가변 속도 (잘라 붙이지 않음) ----------------------------------------
def tape(x, c, voiced):
    K = len(c); E = 10*np.log10(gf((x[:K*HOP].reshape(-1, HOP)**2).mean(1), 1.5)+1e-12)
    quiet = (E < np.median(E[voiced])-26) & ~voiced; sp = np.ones(K); drift = 0.
    for i in range(K):                                                  # drift > 0: 원본보다 앞섬
        if voiced[i]: sp[i] = 2**(c[i]/12)
        else: sp[i] = 1-np.clip(drift/.08, -1, 1)*(.35 if quiet[i] else .06)   # 쉬는 곳에서 되돌림
        drift += .01*(1-1/sp[i])
    sp = gf(sp, 1.5); u = np.r_[0, np.cumsum(.01/sp)]; ti = np.arange(K+1)*.01; n = len(x)
    X = soxr.resample(x, SR, SR*4, 'VHQ'); p = np.clip(np.interp(np.arange(n)/SR, u, ti)*SR*4, 1, len(X)-3); i = p.astype(int); f = p-i
    a, b, d, e = X[i-1], X[i], X[i+1], X[i+2]
    return b+.5*f*(d-a+f*(2*a-5*b+4*d-e+f*(3*(b-d)+e-a))), u, ti

# 8. 약한 잡음 제거 + 톤 ---------------------------------------------------------
def tone(y, voiced, cfg):
    n = len(y); f, t, Z = ss.stft(y, SR, nperseg=2048, noverlap=1536); P = np.abs(Z)**2
    fr = np.clip((t*100).astype(int), 0, len(voiced)-1); von = voiced[fr]; far = gf(voiced.astype(float), 15)[fr] < .02
    e = P.sum(0); far &= e > 1e-14
    Nz = P[:, far & (e <= np.percentile(e[far], 60))].mean(1) if far.sum() > 20 else np.percentile(P, 5, axis=1)
    s = np.maximum(uniform_filter(P, (7, 7))/(Nz[:, None]+1e-20)-1, 0)
    G = gf(gf(np.maximum(np.sqrt(s/(s+1)), cfg['nr_floor']), 2, axis=0), 2, axis=1)
    c = np.array([100,150,220,320,450,650,900,1300,1900,2700,3600,4800,6500,9000]); V = P[:, von].mean(1)
    band = lambda S: np.array([S[(f >= k/1.2) & (f < k*1.2)].mean() for k in c]); L = 10*np.log10(band(V)+1e-20); snr = L-10*np.log10(band(Nz)+1e-20)
    want = np.array([-6,-2,0,0,-1,-4,-7,-10,-14,-18,-22,-27,-32,-38.]); ref = np.mean((L-want)[2:5])
    g = np.clip(.75*(want+ref-L), -4, cfg['eq_max'])*np.clip(snr/6, 0, 1)      # 잡음뿐인 대역은 올리지 않음
    g = gf(g, .7); eq = np.interp(np.log(f+1), np.log(c+1), g)
    _, y = ss.istft(Z*G*10**(eq/20)[:, None], SR, nperseg=2048, noverlap=1536); y = np.pad(y[:n], (0, max(0, n-len(y))))
    ok = c[snr > 6]; return y/np.abs(y).max()*.7, dict(zip(map(int, c), g.round(1).tolist())), int(ok.max()) if len(ok) else 0

# 9. 숨소리 제거 ---------------------------------------------------------------
def breaths(y, sung, amount):
    """노래 사이 빈틈에서 숨소리만 골라 바닥 소음 높이까지 내린다. 고역이 센 자음(ㅅ ㅆ ㅈ ㅊ)과 음의 앞뒤는 건드리지 않는다."""
    K = len(sung); g = np.zeros(K); found = []
    if amount <= 0 or not sung.any(): return np.ones(len(y)), found
    p = parselmouth.Sound(y, SR).to_pitch_ac(.01, 75, pitch_ceiling=1000, voicing_threshold=.2, silence_threshold=.003, octave_cost=.01)
    per = np.interp(np.arange(K)*.01, p.xs(), p.selected_array['strength'])      # 주기성: 숨은 거의 0, 목소리는 .6 이상
    sung = sung | (ss.medfilt((per > .45).astype(float), 5) > 0)                 # 음정 추적이 놓친 여린 소리도 노래로 보호
    f, _, Z = ss.stft(y, SR, nperseg=1024, noverlap=1024-HOP); P = np.abs(Z[:, :K])**2; P = np.pad(P, ((0, 0), (0, K-P.shape[1])))
    tot = P[(f >= 300) & (f < 10000)].sum(0); live = tot > 1e-13                # 완전 무음(편집된 곳)은 소음 추정에서 뺌
    if not live.any(): return np.ones(len(y)), found
    room = P[:, live & (tot <= np.percentile(tot[live], 5))].mean(1); S = np.maximum(P-room[:, None], 0)
    dB = lambda a, b, Q: 10*np.log10(gf(Q[(f >= a) & (f < b)].sum(0), 1.5)+1e-14)
    L = dB(300, 10000, P); tilt = dB(3500, 11000, S)-dB(400, 3500, S); md = np.median(L[sung]); base = 10*np.log10(room[(f >= 300) & (f < 10000)].sum()+1e-14)
    base = max(base, md-42); loud = L > base+4; hiss = loud & (tilt > 3); br = loud & ~hiss & (L < md-3)
    for a, b in runs(~sung):
        if b-a < 20: continue                                           # 200 ms 미만은 자음
        a += 7*(a > 0); b -= 5*(b < K)                                  # 앞 음의 여운, 다음 음의 시작은 남김
        k = br[a:b].copy()
        for i, j in runs(~k):
            if 0 < i and j < len(k) and j-i <= 4 and not hiss[a+i:a+j].any(): k[i:j] = True
        for i, j in runs(k):
            if j-i < 12: continue
            i, j = a+i, a+j; dep = np.percentile(L[i:j], 90)-base+6
            for _ in range(8):                                          # 숨의 시작과 끝 꼬리까지
                if i > a and not hiss[i-1] and L[i-1] < md-3: i -= 1
                if j < b and not hiss[j] and L[j] < md-3: j += 1
            g[i:j] = np.maximum(g[i:j], min(dep, 45)); found.append((round(i*HOP/SR, 2), round(j*HOP/SR, 2)))
    cut = 10**(-np.interp(np.arange(len(y)), np.arange(K)*HOP, gf(g, 1.5))/20); return 1-amount*(1-cut), found

# 10. 음량, 공기감, 컴프, 울림 ------------------------------------------------------
def polish(y, voiced, cfg):
    n = len(y); K = len(voiced); e = 10*np.log10(gf((y[:K*HOP].reshape(-1, HOP)**2).mean(1), 6)+1e-12); md = np.median(e[voiced])
    gate = gf(np.where(ss.medfilt((e > md-24).astype(float), 9) > 0, 0, -12.), 14)
    on = np.where(e > md-14)[0]; ride = gf(np.interp(np.arange(K), on, np.clip((md-e[on])*.35, -3.5, 4)), 35)
    y = y*10**(np.interp(np.arange(n), np.arange(K)*HOP, gate+ride)/20)
    b = soxr.resample(ss.sosfiltfilt(ss.butter(3, [1000, 3200], 'bp', fs=SR, output='sos'), y), SR, SR*2)
    en = np.sqrt(gf(b**2, .02*SR))+1e-4; a = soxr.resample(en*np.tanh(1.2*b/en+.35), SR*2, SR)[:n]; a = np.pad(a, (0, n-len(a)))
    a = ss.sosfilt(ss.butter(1, 8000, 'lp', fs=SR, output='sos'), ss.sosfiltfilt(ss.butter(3, 3300, 'hp', fs=SR, output='sos'), a))
    v = y+cfg['air']*a
    lv = 10*np.log10(gf(v**2, .03*SR)+1e-12); cp = v*10**(-np.maximum(lv+26, 0)*(1-1/2.2)/20)
    v = (1-cfg['comp_mix'])*v+cfg['comp_mix']*cp*10**(2/20)
    rng = np.random.default_rng(7); N = 2*SR; t = np.arange(N)/SR; ir = np.zeros((2, N))
    for lo, hi, rt in ((180,500,1.5),(500,1200,1.45),(1200,2600,1.25),(2600,5000,.95),(5000,9000,.6)):
        so = ss.butter(2, [lo, hi], 'bp', fs=SR, output='sos')
        for ch in (0, 1): ir[ch] += ss.sosfilt(so, rng.standard_normal(N))*10**(-3*t/rt)
    ir *= 1-np.exp(-t/.012); pd = int(.03*SR)
    wet = np.stack([np.r_[np.zeros(pd), ss.fftconvolve(v, ir[ch])[:n-pd]] for ch in (0, 1)]); r = lambda q: np.sqrt((q**2).mean())
    return np.stack([v, v])+wet*r(v)/r(wet)*10**(cfg['reverb_db']/20)

def master(X, path, cfg):
    t = tempfile.mktemp('.wav'); sf.write(t, X.T.astype('f4'), SR, subtype='FLOAT')
    I = float(ff('-i', t, '-af', 'ebur128', '-f', 'null', '-').split('Integrated loudness:')[1].split('I:')[1].split('LUFS')[0])
    ff('-i', t, '-af', f"volume={cfg['lufs']-I}dB,alimiter=limit={cfg['peak']}:attack=5:release=150:level=disabled", '-ar', SR, '-c:a', 'pcm_s24le', path); os.remove(t)

# 11. 반주(MR) 섞기 -------------------------------------------------------------
def load_mr(path):
    t = tempfile.mktemp('.wav'); ff('-i', path, '-vn', '-ac', 2, '-ar', SR, '-c:a', 'pcm_f32le', t); x, _ = sf.read(t); os.remove(t); return x.T

def mr_keys(B, step=.5, switch=8.):
    """반주의 음이름 분포와 베이스 근음으로 구간별 장조 으뜸음을 찾는다. 반환: [(시작 초, 으뜸음)], 후보, 조율 어긋남(반음)"""
    r = 12000; hop = int(r*step/5); full = bass = 0.; acc = 0j; mid = B.mean(0); side = (B[0]-B[1])/2
    use = [mid]+([side] if (side**2).mean() > 1e-3*(mid**2).mean() else [])                            # 옆 소리에는 보컬·드럼이 적어 화음이 또렷함
    for x in use:
        f, t, Z = ss.stft(soxr.resample(x, SR, r), r, nperseg=8192, noverlap=8192-hop); k = (f > 60) & (f < 1500); f = f[k]; P = np.abs(Z)[k]
        H, D = median_filter(P, (1, 9))**2, median_filter(P, (15, 1))**2; P = P*H/(H+D+1e-20)          # 드럼 줄이기
        pk = np.zeros_like(P); pk[1:-1] = np.where((P[1:-1] > P[:-2]) & (P[1:-1] > P[2:]), P[1:-1], 0)  # 봉우리만
        pc = 69+12*np.log2(f/440); hi = pc > 57; z = (pk[hi].sum(1)*np.exp(2j*np.pi*pc[hi])).sum(); acc += z; note = np.round(pc-np.angle(z)/2/np.pi).astype(int)
        def chroma(sel):
            C = np.stack([pk[sel & (note % 12 == i)].sum(0) for i in range(12)]); T = C.shape[1]//5; C = np.sqrt(C[:, :T*5].reshape(12, T, 5).mean(2))
            return C/(np.linalg.norm(C, axis=0)+1e-9)*(C.sum(0) > .02*np.median(C.sum(0)))
        full, bass = full+chroma(pc > 45)/len(use), bass+chroma(pc < 50)/len(use)
    tune = float(np.angle(acc)/2/np.pi)
    n = 3; full, bass = (gf(c, n/2, axis=1) for c in (full, bass)); T = full.shape[1]                   # 화음 하나쯤 되는 1.5초로 묶음
    tri = [[(i+a) % 12 for a in q] for q in ((0, 4, 7), (0, 3, 7)) for i in range(12)]                 # 장화음 12개, 단화음 12개
    S = np.stack([full[q].sum(0)/3 - full[[i for i in range(12) if i not in q]].mean(0) + .15*bass[q[0]] for q in tri])
    S = S/(S.std()+1e-9); Q = np.exp(3*(S-S.max(0))); Q /= Q.sum(0)
    pr = np.full(24, .004); pr[[0, 5, 7]] = .22, .2, .18; pr[[14, 16, 21]] = .1, .07, .17               # I IV V / ii iii vi
    E = np.stack([np.log(np.r_[np.roll(pr[:12], k), np.roll(pr[12:], k)] @ Q) for k in range(12)])/n*2*(full.sum(0) > 0)
    D = E[:, 0].copy(); bp = np.zeros((T, 12), int)
    for i in range(1, T):
        j = D.argmax(); stay = D >= D[j]-switch; bp[i] = np.where(stay, np.arange(12), j); D = np.where(stay, D, D[j]-switch)+E[:, i]
    s = np.zeros(T, int); s[-1] = D.argmax()
    for i in range(T-1, 0, -1): s[i-1] = bp[i, s[i]]
    cut = np.r_[0, np.where(np.diff(s))[0]+1]; first = E[:, s == s[0]].sum(1)
    return [(round(float(c*step), 1), int(s[c])) for c in cut], [NAMES[i] for i in np.argsort(-first)[:3]], tune

def kweight(X):                                                         # 귀로 듣는 크기에 가깝게 (ITU-R BS.1770, 48 kHz)
    X = ss.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585], X)
    return ss.lfilter([1, -2, 1], [1, -1.99004745483398, .99007225036621], X)

def fpow(X, K): return (np.atleast_2d(X)[:, :K*HOP].reshape(-1, K, HOP)**2).mean(2).sum(0)

def kick_gap(X, sung):
    """노래 구간의 킥(38~65 Hz) 타격 크기 - 간주의 킥 타격 크기 (dB). 킥이 쉬는 마디는 빼고 잰다. 잴 수 없으면 None"""
    K = len(sung); z = ss.sosfiltfilt(ss.butter(4, [38, 65], 'bp', fs=SR, output='sos'), X.mean(0)); e = 10*np.log10(gf(fpow(z, K), 2)+1e-12)
    pk, _ = ss.find_peaks(e, distance=15, prominence=4); pk = pk[e[pk] > np.percentile(e[pk], 90)-12] if len(pk) else pk
    near = gf(sung.astype(float), 50) > .02                             # 소절 사이 짧은 쉼은 간주로 치지 않음
    a, b = e[pk[sung[pk]]], e[pk[~near[pk]]]
    return round(float(np.median(a)-np.median(b)), 2) if min(len(a), len(b)) >= 8 else None

def mix_mr(V, sung, B, at, cfg):
    """V(보정한 보컬)를 반주의 at초 위치에 얹는다. 노래하는 순간끼리 비교해서 보컬이 vocal_over dB만 크게 맞춘다."""
    lead = max(0, -int(round(at*SR))); p = max(0, int(round(at*SR))); n = max(p+V.shape[1], lead+B.shape[1])
    n = -(-n//HOP)*HOP; v, b = np.zeros((2, n)), np.zeros((2, n)); v[:, p:p+V.shape[1]] = V; b[:, lead:lead+B.shape[1]] = B
    K = n//HOP; on = np.zeros(K, bool); o = p//HOP; s = sung[:K-o]; on[o:o+len(s)] = s
    pv, pb = fpow(kweight(v), K), fpow(kweight(b), K); use = on & (pb > 1e-7)
    if use.sum() < 100: raise SystemExit('노래와 반주가 겹치는 구간이 1초도 안 됩니다. --offset 을 확인하세요.')
    gap = lambda: 10*np.log10(pv[use].mean()/pb[use].mean()); g = 10**((cfg['vocal_over']-gap())/20); v *= g; pv *= g*g
    return v+b, on, p, dict(vocal_over_mr_db=round(float(gap()), 2)), b

def measure(x, y, u, ti, q, ok):
    g = np.arange(len(q))*.01; r = {}
    for nm, s, at in (('before', x, g), ('after', y, np.interp(g, ti, u))):
        p = parselmouth.Sound(s, SR).to_pitch_ac(.01, 75, pitch_ceiling=600); F = p.selected_array['frequency']
        f = F[np.clip(np.round((at-p.xs()[0])/.01).astype(int), 0, len(F)-1)]; k = ok & (f > 0); d = 69+12*np.log2(f[k]/440)
        mv = np.abs(np.diff(d))[np.diff(np.where(k)[0]) == 1]; r[nm] = (float(np.median(np.abs(d-q[k]))), float(np.minimum(mv, 1).mean()))
    return dict(pitch_error_before=round(r['before'][0], 3), pitch_error_after=round(r['after'][0], 3), movement_kept=round(r['after'][1]/r['before'][1], 3),
                max_drift_ms=round(float(np.abs(u-ti).max()*1000), 1))

def process(src, dst, start=0., end=None, key=None, mods=(), cfg=None, debug=None, mr=None, offset=0.):
    cfg = {**CFG, **(cfg or {})}; x = load(src, start, end); m = track(x); K = len(m)
    if np.isfinite(m).sum() < 300: raise SystemExit('노래로 볼 만한 소리가 3초도 안 됩니다.')
    k0, bias, cand = find_key(m); B = load_mr(mr) if mr else None; seg = []
    if mr:                                                              # 키와 전조는 반주에서. 직접 준 값이 있으면 그 값이 우선
        seg, cand, tune = mr_keys(B); k0 = seg[0][1]
        if not mods: mods = [(t-offset, NAMES[(k+(NAMES.index(key)-k0 if key else 0)) % 12]) for t, k in seg[1:]]
    k0 = NAMES.index(key) if key else k0
    keys = np.full(K, k0)
    for t, nm in mods: keys[max(0, int((t-start)*100)):] = NAMES.index(nm)
    other, rep = find_repeats(m); q = notes(m, keys, bias, other, cfg); c, ok, tgt = correction(m, q, keys, cfg)
    y, u, ti = tape(x, c, ok); vo = np.interp(np.arange(K)*.01, u, np.r_[ok, False].astype(float)) > .5
    sung = np.interp(np.arange(K)*.01, u, np.r_[np.isfinite(m), False].astype(float)) > .5; gb, br = breaths(y, sung, cfg['breath'])
    z, eq, bw = tone(y, vo, cfg); z = z*gb; out = polish(z, vo, cfg); n = len(x); fd = np.ones(n); k = min(SR//2, n//4); fd[:k//5] = np.linspace(0, 1, k//5); fd[-k:] = np.linspace(1, 0, k)
    wav = os.path.splitext(dst)[0]+'.wav'; V = out*fd
    if mr: V, on, pos, info, bed = mix_mr(V, sung, B, offset+start, cfg); cfg = {**cfg, 'lufs': cfg['mix_lufs']}
    master(V, wav, cfg)
    rpt = dict(key=NAMES[k0], key_candidates=cand, key_given=bool(key), usual_offset=round(bias, 2), repeats=len(rep), avg_shift=round(float(np.abs(c[ok]).mean()), 2),
               **measure(x, y, u, ti, tgt, ok), breaths_removed=len(br), breath_times=br, mic_bandwidth_hz=bw, eq=eq)
    warn = []
    if mr:
        fin = load_mr(wav)[:, :V.shape[1]]; kk, km = kick_gap(fin, on), kick_gap(bed, on)
        rpt.update(mr_key=[f'{t}초 {NAMES[k]}' for t, k in seg], used_key=[NAMES[k0]]+[f'{round(t+offset, 1)}초 {nm}' for t, nm in mods], mr_tuning_cents=round(tune*100), **info, kick_sung_minus_interlude_db=kk, kick_in_mr_itself_db=km)
        if kk is None: warn.append('간주나 노래 구간의 킥이 너무 적어 킥 크기를 비교하지 못함')
        elif kk < -2: warn.append(f'노래할 때 킥이 간주보다 {-kk} dB 작음 (' + ('반주 자체가 그렇게 만들어짐' if km is not None and km < -2 else '섞으면서 눌림: mix_lufs 낮추기') + ')')
        if abs(tune) > .2: warn.append(f'반주 조율이 표준보다 {round(tune*100)}센트 어긋남: 보컬과 음이 안 맞게 들릴 수 있음')
    if bw < 5000: warn.append(f'녹음에 {bw} Hz 위쪽 소리가 거의 없음: 마이크를 바꿔 다시 녹음 권장')
    if mr and not key: warn.append(f'키는 반주에서 추정함(후보 {cand}): 어색하면 --key, --mod 로 지정')
    elif not key: warn.append(f'키는 추정값임(후보 {cand}): 노래방 화면이나 악보로 확인해 --key 로 지정 권장')
    if rpt['movement_kept'] < .9: warn.append('음 움직임이 많이 줄어듦: strength, drift_ease 낮추기')
    if rpt['max_drift_ms'] > 120: warn.append('박자 밀림이 큼: max_shift 낮추기')
    rpt['warnings'] = warn
    if not dst.lower().endswith('.wav'):
        has_v = 'Video:' in subprocess.run(['ffmpeg','-hide_banner','-i',src], capture_output=True, text=True).stderr
        if has_v: ff('-ss', start, *(['-to', end] if end else []), '-i', src, *(['-ss', pos/SR] if mr else []), '-i', wav, '-map', '0:v:0', '-map', '1:a', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', 20, '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '320k', '-shortest', '-movflags', '+faststart', dst)
        else: ff('-i', wav, '-b:a', '320k', dst)
    if debug is not None: debug.update(m=m, q=tgt, c=c, ok=ok, rep=rep, y=z, gb=gb, u=u)
    return rpt

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('dst'); p.add_argument('--start', type=float, default=0.); p.add_argument('--end', type=float)
    p.add_argument('--key', choices=NAMES); p.add_argument('--mod', action='append', default=[], help='전조. 예: 249.3:E'); p.add_argument('--breath', type=float, help='숨소리 제거 정도. 1 = 전부(기본), 0.5 = 절반, 0 = 끔'); p.add_argument('--mr', help='반주 파일. 주면 보컬과 섞어 완성본을 만든다'); p.add_argument('--offset', type=float, default=0., help='보컬 녹음의 0초가 반주의 몇 초에 오는지. 보컬이 더 먼저 시작하면 음수'); p.add_argument('--set', action='append', default=[], help='설정 변경. 예: strength=0.8')
    a = p.parse_args(); mods = [(float(s.split(':')[0]), s.split(':')[1]) for s in a.mod]; cfg = {k: type(CFG[k])(float(v)) for k, v in (s.split('=') for s in a.set)}
    if a.breath is not None: cfg['breath'] = min(max(a.breath, 0.), 1.)
    print(json.dumps(process(a.src, a.dst, a.start, a.end, a.key, mods, cfg, mr=a.mr, offset=a.offset), ensure_ascii=False, indent=2))
