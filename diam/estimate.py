"""Reproducible FOR-wood v2 taper estimator. Run on the unmodified ZIP."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parent
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[k]='1'
import csv,io,zipfile,hashlib,argparse,json,collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter1d as gaussian,median_filter
import laspy
from rings import scan,sectional_features,contextual
BASE=73

def features(s,tid):
    z,h=s['z'],float(s['h'])
    ra,rb=s['raw'],s['second']
    t=np.r_[.6,1.3,np.arange(2,max(4,int(np.ceil(h))+3))]
    def at(a):return np.interp(t,z,a)
    fi=tid.isdigit();no=tid.startswith('plot')
    def smooth(v,w,sd):return gaussian(v*w,sd,mode='nearest')/gaussian(w,sd,mode='nearest')
    r=np.column_stack([ra[:,2],rb[:,2]])
    w=np.column_stack([ra[:,3],rb[:,3]])+.001
    rough=(r*w).sum(1)/w.sum(1)*2
    local=median_filter(rough,5,mode='nearest')
    w=w.mean(1)*np.exp(-((rough-local)/.025)**2)+.001
    dbh=np.interp(1.3,z,smooth(rough,w,1.3))
    # Robust regression of slowly varying taper with a separate butt swell.
    rz=np.clip((z-1.3)/max(h-1.3,1),-.1,1)
    basis=np.stack([np.ones(len(z)),rz,rz*rz,np.exp(-2.2*z)],axis=1)
    prior=dbh*np.array([1,-.50,-.47,.50])
    sw=w.copy()
    for _ in range(4):
        reg=np.diag([.3,2.0,4.0,1.0])
        params=np.linalg.solve((basis.T*sw)@basis+reg,(basis.T*sw)@rough+reg@prior)
        curve=basis@params
        sw=w/(1+((rough-curve)/(.015+dbh*.05))**2)
    fast=smooth(rough,sw,1.15)
    middle=smooth(rough,sw,2.5)
    weight=gaussian(sw,2)
    sm=np.clip((.8*fast+.2*middle),curve-.032,curve+.032)
    conf=np.clip(weight*4,0,1)
    curve=np.clip(curve,.001,.95)
    pred=at(sm*conf+curve*(1-conf))
    X=[pred,t,t/h,(h-t),at(rough),at(fast),at(middle),at(conf),at(curve),at(local),
       at(fast-curve),at(fast-local),at(np.gradient(middle)),at(sw),at(w),at(gaussian(sw,4)),
       at(smooth(rough,w,5)),at(smooth(rough,w,8)),at(rough-fast)]
    for b in (ra,rb):
        for j in range(2,10):X.extend([at(b[:,j]),at(gaussian(b[:,j],2))])
    for a in [h,dbh,s['count'],s['dense'],s['start'],float(fi),float(no),np.median(w),np.mean(w[:12]),*params]:
        X.append(np.full_like(t,a))
    for k in [-4,-2,2,4]:
        X.extend([np.interp(t+k/4,z,fast),np.interp(t+k/4,z,w)])
    # The diameter near the crown can be inflated by branch collars. A
    # conservative smooth correction is kept as a separate candidate for
    # cross-validation, never assumed to apply to every scanner.
    adjustment=.008*np.exp(-np.maximum(t-1.3,0)/2.)-pred*.12*np.minimum(1.15,t/(.7*h))**3
    X.append(pred+adjustment*float(fi))
    return t,np.nan_to_num(np.array(X).T)

def read_tree(args):
    fp,name,crc=args
    tree=Path(name).stem
    cache=ROOT/'cache'/f'{tree}_{crc:08x}_v2.npz'
    if not cache.exists():
        with zipfile.ZipFile(fp) as f:
            la=laspy.read(io.BytesIO(f.read(name)),laz_backend=laspy.LazBackend.Lazrs)
        xyz=la.xyz
        if len(xyz)>600000:
            take=np.random.default_rng(113).choice(len(xyz),600000,replace=False)
            take[0]=xyz[:,2].argmax()
            xyz=xyz[take]
        s=scan(xyz)
        s.update(sectional_features(xyz,s,tree))
        np.savez_compressed(cache,**s)
    else:
        with np.load(cache) as f:s=dict(f)
    grids,X=features(s,tree)
    assert X.shape[1]==BASE
    return tree,grids,np.column_stack([X,contextual(s,tree,grids)])

def metrics(true,pred,tree):
    from math import sqrt
    stats={}
    tree=np.asarray(tree)
    for k,mask in [('all',np.ones(len(tree),bool)),('FI',np.array([x.isdigit() for x in tree])),('NO',np.array([x.startswith('plot') for x in tree])),('SE',np.array([not x.startswith('plot') and not x.isdigit() for x in tree]))]:
        if not mask.any():continue
        e=pred[mask]-true[mask]
        stats[k]=dict(n=int(len(e)),trees=int(len(set(tree[mask]))),RMSE=sqrt(float(np.mean(e*e))),bias=float(e.mean()))
    return stats

def baseline(trainX,trainY,testX):
    from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
    r=trainY-trainX[:,0]
    E=ExtraTreesRegressor(n_estimators=160,max_features=.62,min_samples_leaf=4,n_jobs=2,random_state=405)
    H=HistGradientBoostingRegressor(max_iter=130,max_leaf_nodes=12,learning_rate=.046,min_samples_leaf=19,l2_regularization=.18,random_state=197)
    model=E.fit(trainX,r)
    rs=model.predict(testX)
    h=H.fit(trainX,r).predict(testX)
    absolute=ExtraTreesRegressor(n_estimators=130,max_features=.56,min_samples_leaf=3,n_jobs=2,random_state=312).fit(trainX,trainY).predict(testX)
    return np.column_stack([testX[:,0],testX[:,0]+rs,testX[:,0]+h,absolute,.47*(testX[:,0]+rs)+.27*(testX[:,0]+h)+.26*absolute,testX[:,-1]])
LABELS=['geometry','extra_residual','gradient_residual','absolute','blend','crown_correction',
        'tracked','radial_forest','radial_gradient','calibrated','shape','regularized','fusion','air_or_ground']

def regress(trainX,trainY,testX):
    from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    old=baseline(trainX[:,:BASE],trainY,testX[:,:BASE])
    # p is relative crown position. The raw expected profile is used as a
    # multiplicative offset to keep allometric models stable near the top.
    def prepare(a):
        shape=np.maximum(.24,a[:,BASE+3])
        geom=a[:,BASE]
        airborne=a[:,57]
        # Shrink unreliable ULS diameters towards height-only allometry.
        prior=np.where(airborne>0,.35*geom+.65*np.clip(.0160*a[:,51]-.115,.125,.55)*shape,geom)
        return np.column_stack([a,prior,a[:,0]-geom,a[:,0]-prior,
                                geom/shape,a[:,BASE+4]/shape,a[:,0]/shape]),shape,prior
    x,shape,trprior=prepare(trainX)
    xt,st,prior=prepare(testX)
    def forest(xx,y,xpred,seed):
        model=ExtraTreesRegressor(n_estimators=112,max_features=.34,min_samples_leaf=2,
                                  n_jobs=2,random_state=seed)
        return model.fit(xx,y).predict(xpred)
    def boost(xx,y,xpred,seed):
        model=HistGradientBoostingRegressor(max_iter=155,learning_rate=.061,
           max_leaf_nodes=15,min_samples_leaf=13,l2_regularization=1.2,
           max_bins=127,max_features=.6,early_stopping=False,random_state=seed)
        return model.fit(xx,1000*y).predict(xpred)/1000.
    direct=forest(x,trainY,xt,732)
    gradient=boost(x,trainY,xt,733)
    calibrated=prior+boost(x,trainY-trprior,xt,734)
    ratio=st*forest(x,trainY/shape,xt,735)
    # Linear interpolation between observed radial quantiles, with a
    # regularized fit to reduce the effect of occasional branch returns.
    def linear(xx,y,xt):
        sh=StandardScaler().fit(xx)
        a=sh.transform(xx).clip(-4,4)
        b=sh.transform(xt).clip(-4,4)
        m=Ridge(alpha=len(y)*.035)
        m.fit(a,y)
        w=np.minimum(1,.022/(1.e-6+np.abs(y-m.predict(a))))
        return m.fit(a,y,sample_weight=w).predict(b)
    reg=linear(x,trainY,xt)
    source=np.where(xt[:,57]>0,2,xt[:,56]).astype(int)
    trainsrc=np.where(x[:,57]>0,2,x[:,56]).astype(int)
    split=direct.copy()
    for k in set(source):
        rows=trainsrc==k
        if rows.sum()<45:continue
        pred=source==k
        bytree=forest(x[rows],trainY[rows],xt[pred],745+k)
        byshape=linear(x[rows],trainY[rows]/shape[rows],xt[pred])*st[pred]
        split[pred]=.48*bytree+.32*byshape+.20*ratio[pred]
    mix=.26*direct+.14*gradient+.16*calibrated+.19*ratio+.15*split+.10*old[:,3]
    return np.clip(np.column_stack([old,testX[:,BASE],direct,gradient,calibrated,ratio,reg,mix,split]),.001,.99)

def source_id(k):
    return 'FI' if k.isdigit() else 'NO' if k.startswith('plot') else 'SE'

def by_source(pred,names,selections):
    return np.array([r[selections[source_id(k)]] for r,k in zip(pred,names)])

def profile_smoothing(pred,names):
    # Smooth only consecutive predictions belonging to the same stem.
    out=pred.copy()
    names=np.asarray(names)
    for k in np.unique(names):
        g=names==k
        temp=pred[g]
        if len(temp)<5:continue
        b=gaussian(temp,.91,axis=0,mode='nearest')
        b[:2]=.15*b[:2]+.85*temp[:2]
        b[-1]=.25*b[-1]+.75*temp[-1]
        out[g]=b
    return out

def load_refs(f):
    ref=collections.defaultdict(list)
    fs=next(x for x in f.namelist() if x.endswith('/train/stem_references.csv')or x=='train/stem_references.csv')
    for row in csv.DictReader(io.StringIO(f.read(fs).decode('utf-8-sig'))):
        if row['D'].strip() and row['Z'].strip():
            ref[row['TreeID']].append([float(row['Z']),float(row['D'])])
    return {k:np.array(sorted(v)) for k,v in ref.items()}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('file',nargs='?',type=Path,default=ROOT.parent/'forest.zip')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--folds',type=int,default=4)
    p.add_argument('--sample',action='store_true')
    a=p.parse_args()
    archive=a.file.resolve()
    with zipfile.ZipFile(archive) as f:
        refs=load_refs(f)
        files=sorted([(archive,q.filename,q.CRC) for q in f.infolist() if q.filename.lower().endswith('.laz')],key=lambda x:x[1])
    (ROOT/'cache').mkdir(exist_ok=True)
    train=[];test=[];xs=[];ys=[];groups=[];qs=[]
    gen=map(read_tree,files) if a.workers==1 else ProcessPoolExecutor(a.workers).map(read_tree,files)
    for j,(name,g,b) in enumerate(gen):
        trainflag='train' in Path(files[j][1]).parts
        if trainflag:
            z,d=refs[name].T
            valid=(g>=z.min())&(g<=z.max())
            if z.max()>g[-1]:
                g=np.r_[g,np.arange(g[-1]+1,np.ceil(z.max())+1)]
                b=np.vstack([b,np.repeat(b[-1:],len(g)-len(b),axis=0)])
                valid=(g>=z.min())&(g<=z.max())
            vx=b[valid]; vy=np.interp(g[valid],z,d)
            xs.append(vx);ys.append(vy);groups.extend([name]*len(vy));train.append(name)
            qs.extend([[name,h,dy,by[0],by[8],by[7]] for h,dy,by in zip(g[valid],vy,vx)])
        else:
            assert 'test' in Path(files[j][1]).parts
            test.append((name,g,b))
        if j%10==0:print('scans',j+1,'/',len(files),name,flush=True)
    trainX=np.vstack(xs);trainY=np.hstack(ys)
    groups=np.array(groups)
    with open(ROOT/'diagnostics.csv','w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['TreeID','Z','reference','geometry','smooth','confidence']);w.writerows(qs)
    stats={'geometry':metrics(trainY,trainX[:,0],groups),'crown_correction':metrics(trainY,trainX[:,BASE-1],groups),'tracked':metrics(trainY,trainX[:,BASE],groups)}
    print(stats,flush=True)
    labels=LABELS
    selected={}
    chosen=5 if stats['crown_correction']['all']['RMSE']<stats['geometry']['all']['RMSE'] else 0
    if len(train)>=20 and a.folds>=2:
        from sklearn.model_selection import GroupKFold
        oof=np.zeros((len(trainX),len(labels)))
        for i,(tr,va) in enumerate(GroupKFold(a.folds,shuffle=True,random_state=15).split(trainX,trainY,groups)):
            oof[va]=regress(trainX[tr],trainY[tr],trainX[va])
            print('fold',i+1,flush=True)
        oof=np.column_stack([oof,profile_smoothing(oof,groups)])
        names=labels+[s+'_smooth' for s in labels]
        stats={k:metrics(trainY,oof[:,i],groups) for i,k in enumerate(names)}
        for source in ['FI','NO','SE']:
            if source in stats['absolute']:
                selected[source]=int(np.argmin([stats[k][source]['RMSE'] for k in names]))
        stats['selected_by_source']=metrics(trainY,by_source(oof,groups,selected),groups)
        print([(k,round(v['all']['RMSE'],7)) for k,v in stats.items()],flush=True)
        print('Best by scanner',[(k,names[v]) for k,v in selected.items()],flush=True)
    report=dict(trainingTrees=len(train),testTrees=len(test),scoredHeights=len(trainY),metrics=stats,selected='selected_by_source' if selected else labels[chosen],by_source={k:names[v] for k,v in selected.items()},grouped_cv=bool(selected),sample=a.sample)
    (ROOT/'evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    if a.sample:
        if len(train)>1:
            tr=groups!=train[0]
            mock=regress(trainX[tr],trainY[tr],trainX[~tr])
            assert mock.shape==(sum(~tr),len(labels)) and np.isfinite(mock).all()
            print('Held-tree smoke test',train[0],mock.shape,flush=True)
        return
    assert set(train)==set(refs) and len(train)==189 and len(test)>0
    assert len({a[0] for a in test})==len(test) and not(set(train)&{a[0]for a in test})
    with archive.open('rb') as f:
        assert hashlib.file_digest(f,'md5').hexdigest()=='cb5f0fae16ed0824f964c35e7c91cd70','Input must match Zenodo v2 exactly'
    predictions=regress(trainX,trainY,np.vstack([b for _,_,b in test]))
    testgroups=[name for name,t,_ in test for z in t]
    yh=by_source(np.column_stack([predictions,profile_smoothing(predictions,testgroups)]),testgroups,selected) if selected else predictions[:,chosen]
    rows=[];idx=0
    for name,z,b in test:
        d=np.clip(yh[idx:idx+len(z)],.001,.99);idx+=len(z)
        assert np.isfinite(d).all() and np.all(np.diff(z)>0) and list(z[:3])==[.6,1.3,2.]
        rows.extend((name,f'{t:.1f}',f'{v:.8f}') for t,v in zip(z,d))
    assert idx==len(yh)
    target=ROOT/'stem_references.csv'
    with target.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['TreeID','Z','D']);w.writerows(rows)
    with zipfile.ZipFile(ROOT/'stem.zip','w',compression=zipfile.ZIP_DEFLATED) as f:f.write(target,target.name)
    print('Complete',len(test),len(rows),target,flush=True)
if __name__=='__main__':main()

