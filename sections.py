"""FOR-wood v2. Extract compact, per-tree vertical sections for local model comparison.
Only unlabelled returns enter the descriptors. The numeric tables omit point positions.
Usage: python sections.py forest.zip --workers 2
"""
from pathlib import Path
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[var]='1'
import argparse, hashlib, io, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter1d as filt, median_filter
import laspy
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'diam'))
from estimate import features as taper_features
from rings import scan, sectional_features, contextual

BIN=.02

def center_profile(P,s,tid):
    """Robust track of the trunk. Follow the centre of the dense component
    with a taper prior for sparse returns. Recover with a local scan at each slab."""
    z=s['z']; h=s['h']; air=tid.startswith('plot')
    table=s['second']
    P=P[np.argsort(P[:,2])]
    pts=P[:,:2]
    Z=P[:,2]
    def slab(t,w,maxpoints=1900):
        a,b=np.searchsorted(Z,[t-w,t+w])
        return pts[a:b:max(1,(b-a)//maxpoints)]
    delta=.50 if air else .18
    guess=table[:,:2]+s['origin']
    r0=np.clip(np.median(table[:10,2]),.055,.25)
    if air:r0=np.clip(.007*h-.022,.066,.24)
    taper=np.clip((1-(z-1.3)/max(2,h-1.3)),.02,1.13)**.73*r0
    weights=table[:,3]**2+.004
    a=slab(3.,2.7)
    loc=np.median(a,axis=0) if len(a) else np.median(pts,axis=0)
    if not air:loc=np.median(guess[:9],axis=0)
    out=[]
    oldv=loc*0
    for j,level in enumerate(z):
        radius=taper[j]
        p=slab(level,.95 if air else .4)
        base=loc+oldv
        if not air and np.linalg.norm(base-guess[j])<.19:
            base+=min(.8,.08+weights[j])*(guess[j]-base)
        q=base.copy()
        for bw in [1.45,1.04,.87]:
            d=((p-q)**2).sum(1)
            w=1/(1+(d/(max(radius*bw,.07)**2*2.9))**2)
            if w.sum()>=2.2:
                q+=np.clip((w@(p-q))/w.sum(),-.18,.18)*(.8 if air else .38)
        change=np.clip(q-base,-.07,.07)
        oldv=np.clip(.74*oldv+.16*change,-.035,.035)
        loc=base+.85*change
        out.append(loc.copy())
    xy=filt(np.array(out),1.05,axis=0,mode='nearest')
    if not air:
        q=weights*np.exp(-(np.linalg.norm(guess-xy,axis=1)/.105)**2)
        smooth_guess=filt(guess*q[:,None],1.,axis=0)/(1e-8+filt(q,1.)[:,None])
        xy+=np.clip(smooth_guess-xy,-.09,.09)*np.clip(filt(q,1.)*3.5,.05,1)[:,None]
    tilt=np.gradient(xy,.25,axis=0)
    tr=table[:,2]
    prior=taper if air else (filt(weights*tr,2.)+.02*taper)/(filt(weights,2.)+.02)
    stats=[];correct=[]
    for j,t in enumerate(z):
        a,b=np.searchsorted(Z,[t-delta,t+delta]);take=slice(a,b,max(1,(b-a)//2800))
        v=pts[take]-xy[j]-(Z[take]-t)[:,None]*tilt[j]
        r=prior[j]
        est=np.array([.0,.0,r])
        for scale in [.035,.018,.010,.007]:
            w=v-est[:2]
            rho=np.maximum(1e-6,np.linalg.norm(w,axis=1))
            rr=rho-est[2]
            width=max(scale,.017 if air else .005)
            keep=1/(1+(rr/width)**2)**1.5
            if keep.sum()<8:break
            J=np.column_stack([w/rho[:,None],np.ones(len(w))])
            base=np.diag([.014,.014,.022])*keep.sum()
            sol=np.linalg.solve((J.T*keep)@J+base,(J.T*keep)@rr-base@(est-np.array([0.,0.,r])))
            est+=np.clip(sol,-.021,.021)
            est[2]=max(.007,est[2])
        u=v-est[:2]
        radii=np.linalg.norm(u,axis=1)
        err=radii-est[2]
        threshold=.021 if air else .009
        ang=(np.arctan2(u[:,1],u[:,0])*16/np.pi+16).astype(int)%32
        clean=np.abs(err)<threshold
        cover=len(np.unique(ang[clean]))/32
        best=np.full(32,np.inf)
        np.minimum.at(best,ang,radii)
        band=np.isfinite(best)&(best<2*r+.055)
        pair=best[:16]+best[16:]
        diameters=pair[pair<2.9*r+.08]
        nr=(radii<max(.09,2*r))
        close=radii[nr]
        lift=2*est[2]
        q=[lift,cover,clean.sum(),len(close),len(err),np.mean(err< -threshold) if len(err) else 0,
           np.linalg.norm(tilt[j]),2*r,len(diameters),len(best[band])]
        q+=np.percentile(diameters if len(diameters)>2 else [lift],[15,30,50,75,90]).tolist()
        q+=(2*np.percentile(close if len(close)>2 else [est[2]],[5,15,25,35,45,50,60,75,85])).tolist()
        q+=(2*np.percentile(best[band] if band.sum()>2 else [est[2]],[5,15,25,40,50,70,80,90])).tolist()
        stats.append(q)
        correct.append(xy[j]+est[:2]*np.clip(cover*2.6,0,1))
    stats=np.array(stats)
    quality=np.maximum(.003,stats[:,1]**1.6*np.minimum(1,stats[:,2]/15))
    rr=(filt(stats[:,0]*quality,1.25)+.015*2*prior)/(filt(quality,1.25)+.015)
    return filt(np.array(correct),.7,axis=0), .5*median_filter(rr,3), stats

def profile(P,key,s):
    xy,r,statistics=center_profile(P,s,key)
    z=s['z'];h=s['h']
    n=int(np.ceil(h/BIN))+1
    Q=P[P[:,2]>=0]
    Z=Q[:,2]
    center=np.stack([np.interp(Z,z,x)for x in xy.T],axis=1)
    dx,dy=(Q[:,:2]-center).T
    rho=np.hypot(dx,dy)
    offset=rho-np.interp(Z,z,r)
    bins=np.minimum(np.rint(Z/BIN).astype(int),n-1)
    sectors=((np.arctan2(dy,dx)+np.pi)*24/np.pi).astype(int)%48
    def count(mask):
        return np.bincount(bins[mask],minlength=n)
    features=[np.bincount(bins,minlength=n)]
    for a,b in zip([-5,-.025,-.010,-.004,.004,.012,.02,.035,.055,.085,.12,.18,.27,.4,.60,.9,1.4],[-.025,-.010,-.004,.004,.012,.02,.035,.055,.085,.12,.18,.27,.4,.60,.9,1.4,99]):
        features.append(count((offset>=a)&(offset<b)))
    for bound in [.045,.08,.12,.17,.26,.35,.50,.7,.95,1.45]:
        features.append(count(rho<=bound))
    for a,b in [(-.014,.012),(.012,.055),(.055,.12),(.12,.25),(.25,.52),(.52,1.1),(.04,1.6)]:
        m=(offset>=a)&(offset<b)
        radial=np.bincount((bins[m]*48+sectors[m]),minlength=n*48).reshape(n,48)
        features.extend([(radial>0).sum(1),radial.max(1),np.sqrt(radial).sum(1)])
        if a>0 and a<.52:
            for slope in (-.55,-.25,.25,.55):
                height=np.rint((Z[m]-slope*offset[m])/BIN).astype(int)
                features.append(np.bincount(height[(height>=0)&(height<n)],minlength=n))
    signals=np.clip(np.rint(24*np.log1p(np.stack(features,axis=1))),0,255).astype(np.uint8)
    assert signals.shape[1]==69
    return signals,np.column_stack([statistics,s['bands'],s['raw'][:,2:],s['second'][:,2:]]).astype('f4')

def extract(args):
    archive,name,crc=args
    key=Path(name).stem
    with zipfile.ZipFile(archive) as f:
        a=laspy.read(io.BytesIO(f.read(name)),laz_backend=laspy.LazBackend.Lazrs)
        P=a.xyz
        del a
    cache=ROOT/'diam/cache'/f'{key}_{crc:08x}_v2.npz'
    if cache.exists():
        with np.load(cache)as f:s=dict(f)
    else:
        small=P
        if len(P)>600000:
            take=np.random.default_rng(113).choice(len(P),600000,replace=False)
            take[0]=P[:,2].argmax()
            small=P[take]
        s=scan(small)
        s.update(sectional_features(small,s,key))
    grid,a=taper_features(s,key)
    X=np.column_stack([grid,a,contextual(s,key,grid)])
    b,c=profile(P,key,s)
    assert (np.isfinite(X).all() and np.isfinite(c).all() and np.all(np.diff(grid)>0)
            and b.shape[0]>=100 and b.shape[1]==69 and c.shape[0]==len(s['z']))
    return key,b,c,X.astype('f4'),int('train' in Path(name).parts)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('dataset',type=Path)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--preview',action='store_true')
    args=p.parse_args()
    if not args.preview:
        with args.dataset.open('rb') as f:
            assert hashlib.file_digest(f,'md5').hexdigest()=='cb5f0fae16ed0824f964c35e7c91cd70'
    with zipfile.ZipFile(args.dataset)as f:
        seq=[(args.dataset,i.filename,i.CRC) for i in f.infolist() if i.filename.lower().endswith('.laz')]
    assert len(seq)==len(set(Path(v[1]).stem for v in seq))
    assert all(('train' in Path(n).parts)^('test' in Path(n).parts) for _,n,c in seq)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        out={}
        for idx,(k,b,c,x,flag) in enumerate(pool.map(extract,seq)):
            out[k+'_sig']=b
            out[k+'_section']=c
            out[k+'_context']=x
            out[k+'_training']=np.int8(flag)
            if idx%25==0:print(idx+1,'of',len(seq),'validated',flush=True)
    if not args.preview:
        assert sum(int(v) for k,v in out.items() if k.endswith('_training'))==189
        assert len(seq)==253
    np.savez_compressed(ROOT/'profiles.npz',**out)
    with np.load(ROOT/'profiles.npz',allow_pickle=False) as f:
        assert set(f)==set(out) and all(np.array_equal(f[k],v) for k,v in out.items())
    print('Section extraction and round-trip validation passed.',flush=True)

if __name__=='__main__':main()

