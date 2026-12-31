"""FOR-wood v2. Whorl height estimator, Yihao WANG.
Training data: Lundberg et al., FOR-wood (2026) https://doi.org/10.5281/zenodo.24083541, CC BY-SA 4.0.
Run python whorl.py forest.zip from the output directory. No test labels required.
"""
import sys,os,io,re,zipfile,csv,collections,hashlib,time,json
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):
 os.environ[key]='1'
import numpy as np,laspy
from scipy.ndimage import gaussian_filter1d as smooth, gaussian_filter, median_filter, maximum_filter1d
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
BIN=.02
def origin(k):
 return 'FI' if k.isdecimal() else ('NO' if k.lower().startswith('plot') else 'SE')
def axis(x,y,z,h):
 # Follow the central cluster upwards at 25 cm intervals. Refine a robust
 # circle in overlapping slabs and downweight radial outliers.
 p=np.column_stack((x,y))
 slab=p[(z>.6)&(z<2.8)]
 if len(slab)<20:slab=p
 med=np.median(slab,axis=0)
 m=np.histogram2d(*(slab-med).T,bins=128,range=[[-3.2,3.2]]*2)[0]
 center=med+(.05*(np.array(np.unravel_index(gaussian_filter(m,3).argmax(),m.shape))-63.5))
 nodes=np.arange(.20,h+.30,.25)
 r=.13; track=[]
 sort=np.argsort(z);zs=z[sort];p=p[sort]
 for i,t in enumerate(nodes):
  lo,hi=np.searchsorted(zs,[t-.29,t+.29])
  pts=p[lo:hi:max(1,(hi-lo)//1500)]
  if i>=3:center=center+np.clip(.38*(center-np.array(track[-3][:2])),-.03,.03)
  prev=center.copy()
  for it in range(5):
   off=pts-center
   lengths=np.sqrt(np.sum(off*off,axis=1))
   allowed=(lengths<min(.53,max(.10,r*1.60+.04)))&(lengths>.002)
   if allowed.sum()<6:break
   length=lengths[allowed]
   if not i and not it:r=float(np.median(length))
   width=max(.013,(.50 if it==0 else .24)*r)
   w=1/(1+((length-r)/width)**2)**1.5
   mat=np.column_stack((off[allowed]/length[:,None],np.ones(len(length))))
   delta=np.linalg.solve((mat.T*w)@mat+np.diag([.04,.04,.06])*max(1,w.sum()),(mat.T*w)@(length-r))
   center=np.clip(center+delta[:2],prev-.06,prev+.06)
   r=np.clip(r+delta[2],.012,.37)
  track.append((*center,r))
  r=max(.012,r-.001)
 tr=np.asarray(track)
 tr[:,:2]=smooth(tr[:,:2],.62,axis=0)
 tr[:,2]=smooth(median_filter(tr[:,2],3),1.)
 return np.stack([np.interp(z,nodes,c) for c in tr.T],1),tr
def features(xyz,key):
 h=float(xyz[:,2].max())
 n=round(h/BIN)+1
 f=xyz[xyz[:,2]>0]
 if len(f)>480000:f=f[np.random.default_rng(82).choice(len(f),480000,replace=False)]
 x,y,z=f.T
 track,model=axis(x,y,z,h)
 dx=x-track[:,0];dy=y-track[:,1];rad=np.hypot(dx,dy); off=rad-track[:,2]
 bins=np.minimum(np.rint(z/BIN).astype(int),n-1)
 sector=(((np.arctan2(dy,dx)+np.pi)*16/np.pi).astype(int)%32)
 def levelcount(mask):
  return np.bincount(bins[mask],minlength=n)
 raw=[np.bincount(bins,minlength=n)]
 for low,high in [(-2,-.025),(-.025,-.01),(-.01,.01),(.01,.025),(.025,.05),(.05,.1),(.1,.18),(.18,.32),(.32,.6),(.6,1.2),(1.2,20)]:
  raw.append(levelcount((off>=low)&(off<high)))
 for d in [.03,.06,.10,.16,.28,.5]:
  raw.append(levelcount(rad<d))
 for low,high in [(-.015,.015),(.015,.06),(.06,.16),(.16,.35),(.35,.75)]:
  m=(off>=low)&(off<high)
  cnt=np.bincount((bins*32+sector)[m],minlength=n*32).reshape(n,32)
  raw.extend([(cnt>0).sum(1),cnt.max(1),np.sqrt(cnt).sum(1)])
 a=np.log1p(np.stack(raw,axis=1));b=smooth(a,1.1,axis=0);c=smooth(a,3.6,axis=0)
 sig=smooth(a,10,axis=0)
 features=[a,b,sig,b-c,b-sig,maximum_filter1d(b,9,axis=0)-b]
 for k in (-4,-2,2,4):features.append(np.roll(b,k,axis=0)-sig)
 zz=np.arange(n)*BIN
 extra=np.stack([zz/h,zz,h-zz,np.full(n,h),np.full(n,['FI','NO','SE'].index(origin(key))),np.interp(zz,np.arange(len(model))*.25+.2,model[:,2])],axis=1)
 return np.hstack(features+[extra]).astype(np.float32)
def truth(zf):
 name=next(n for n in zf.namelist() if n.lower().endswith('/train/branch_references.csv') or n.lower()=='train/branch_references.csv')
 t=collections.defaultdict(list)
 for row in csv.DictReader(io.StringIO(zf.read(name).decode('utf-8-sig'))):t[row['TreeID']].append(float(row['Z']))
 return {k:np.sort(v) for k,v in t.items()}
def loadall(path,cache,njobs):
 cache.mkdir(exist_ok=True)
 with zipfile.ZipFile(path) as zf:
  labels=truth(zf)
  items=[v for v in zf.infolist() if v.filename.lower().endswith('.laz') and '__macosx' not in v.filename.lower()]
  def read(i):
   start=time.time()
   k=Path(i.filename).stem
   train='/train/' in ('/'+i.filename.lower())
   if train and k not in labels:raise ValueError('Unknown training id: '+k)
   save=cache/f'{k}-{i.CRC:08x}.npy'
   if save.exists():featureset=np.load(save)
   else:
    a=laspy.read(io.BytesIO(zf.read(i)),laz_backend=laspy.LazBackend.Lazrs)
    xyz=np.column_stack([getattr(a,s) for s in ('X','Y','Z')])*a.header.scales+a.header.offsets
    del a
    featureset=features(xyz,k)
    np.save(save,featureset)
    print(k,len(xyz),xyz[:,2].min(),xyz[:,2].max(),round(time.time()-start,2),flush=True)
   return k,(featureset,labels[k] if train else None)
  with ThreadPoolExecutor(njobs) as jobs:data=dict(jobs.map(read,items))
  if len(data)!=len(items):raise ValueError('Repeated tree IDs')
  return data,labels

def score(y,pred):
 # Ordered greedy pairing maximises the number of matches under a common tolerance.
 p=np.sort(np.asarray(pred));p=p[p<=y[-1]+.0500001]
 a=b=tp=0
 while a<len(y) and b<len(p):
  if p[b]<y[a]-.0500001:b+=1
  elif y[a]<p[b]-.0500001:a+=1
  else:a+=1;b+=1;tp+=1
 return np.array([2*tp/(len(y)+len(p)),tp/max(len(p),1),tp/len(y)])
def fit(data,ids,seed=602):
 from sklearn.ensemble import HistGradientBoostingRegressor
 xx=[];yy=[];wt=[]
 counts=collections.Counter(map(origin,ids))
 for k in ids:
  f,y=data[k];z=np.arange(len(f))*BIN
  mask=(z<y[-1]+.05)&(z>=.3)
  dist=np.abs(z[mask,None]-y[None,:]).min(axis=1)
  # Smooth indicator of a successful match in the 5 cm window.
  target=1./(1.+np.exp(np.clip((dist-.044)/.010,-25,25)))
  xx.append(f[mask]);yy.append(target)
  wt.append(np.full(len(target),1./(len(target)*counts[origin(k)]**.55)))
 X=np.vstack(xx);y=np.concatenate(yy);w=np.concatenate(wt)
 reg=HistGradientBoostingRegressor(max_depth=5,max_iter=105,learning_rate=.097,max_leaf_nodes=23,min_samples_leaf=45,l2_regularization=2,early_stopping=False,random_state=seed,max_bins=95,max_features=.55)
 reg.fit(X,y,sample_weight=w/w.mean())
 return reg
def peaks(p,src):
 sig=smooth(p,.78)
 eligible=np.flatnonzero((sig==maximum_filter1d(sig,size=5))&(np.arange(len(sig))>=20))
 cand=[]
 for i in eligible[np.argsort(-sig[eligible])]:
  sl=np.arange(max(0,i-2),min(len(p),i+3))
  loc=np.average(sl,weights=np.maximum(.01,p[sl]-sig[i]+.15))
  cand.append((round(float(loc*BIN),4),float(sig[i])))
 return cand
def select(candidates,t,gap):
 chosen=[]
 for x,val in candidates:
  if val<t and chosen:break
  if all(abs(y-x)>=gap for y in chosen):chosen.append(x)
 return np.sort(chosen)
def calibrate(data,ids):
 groups=collections.defaultdict(list)
 for k in ids:groups[origin(k)].append(k)
 held=[]
 for group in groups.values():
  take=max(1,round(len(group)/5)) if len(group)>1 else 0
  held.extend(np.random.default_rng(2026).permutation(sorted(group))[:take])
 model=fit(data,sorted(set(ids)-set(held)))
 source_scores={};params={}
 for src,group in groups.items():
  validation=[k for k in held if k in group]
  candidates=[(data[k][1],peaks(model.predict(data[k][0]),src)) for k in validation]
  if not validation:params[src]=(.32,.12);continue
  # Learn a global confidence cutoff and exclusion distance per scanner.
  configs=[]
  for t in np.arange(.13,.54,.035):
   for gap in [.085,.11,.14,.17,.2]:
    values=np.mean([score(y,select(c,t,gap)) for y,c in candidates],axis=0)
    configs.append([float(values[0]),float(t),float(gap),values.tolist()])
  top=max(configs)
  params[src]=top[1:3]
  source_scores[src]=dict(trees=len(validation),f1_precision_recall=top[3],cutoff=top[1],gap=top[2])
  print('Tuning only',src,source_scores[src],flush=True)
 return params,source_scores

def assessment(data,ids):
 # Withhold disjoint whole trees before fitting either model or selecting thresholds.
 hold=[];train=[]
 for src in ['FI','NO','SE']:
  group=[k for k in ids if origin(k)==src]
  if len(group)<5:continue
  n=max(1,len(group)//5)
  hold.extend(group[-n:]);train.extend(group[:-n])
 if not hold:raise ValueError('Need at least five training trees from one source')
 params,_=calibrate(data,train)
 model=fit(data,train)
 results={}
 for src in ['FI','NO','SE']:
  present=[k for k in hold if origin(k)==src]
  if not present:continue
  evaluations={}
  for k in present:
   f,truth=data[k]
   p=select(peaks(model.predict(f),src),*params[src])
   evaluations[k]=score(truth,p).tolist()
  combined=np.mean(list(evaluations.values()),axis=0)
  results[src]=dict(train=[k for k in train if origin(k)==src],test=present,f1_precision_recall=combined.tolist(),by_tree=evaluations)
  print('Held-out trees',src,len(present),combined.tolist(),flush=True)
 return results

def main():
 import argparse
 parser=argparse.ArgumentParser()
 parser.add_argument('dataset',type=Path)
 parser.add_argument('--workers',type=int,default=2)
 parser.add_argument('--cache',type=Path,default=HERE/'cache')
 parser.add_argument('--preview',action='store_true',help='Train and tune only on the available training trees. No test predictions written.')
 parser.add_argument('--validate',action='store_true',help='Hold out entire trees from training only. Do not write predictions.')
 args=parser.parse_args()
 if not (args.preview or args.validate):
  with args.dataset.open('rb') as fp:
   if hashlib.file_digest(fp,'md5').hexdigest()!='cb5f0fae16ed0824f964c35e7c91cd70':raise ValueError('The full unchanged FOR-wood v2 ZIP is required.')
 data,labels=loadall(args.dataset,args.cache,args.workers)
 train=sorted(k for k,(f,y) in data.items() if y is not None)
 test=sorted(set(data)-set(train))
 print('Train/test',len(train),len(test),'training sources',collections.Counter(map(origin,train)),flush=True)
 if len(train)<2:raise ValueError('Need training trees')
 if args.validate:
  report=assessment(data,train)
  (HERE/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
  return
 params,tuning=calibrate(data,train)
 if args.preview:return
 if len(train)!=len(labels) or len(train)!=189 or not test:raise ValueError('Incomplete data')
 if any(origin(k) not in params for k in test):raise ValueError('Missing training source')
 model=fit(data,train)
 rows=[]
 for k in test:
  src=origin(k);prob=model.predict(data[k][0])
  p=select(peaks(prob,src),*params[src])
  if len(p)==0 or not np.isfinite(p).all() or min(p)<=0 or min(np.diff(p),default=1)<.06:raise ValueError(k)
  rows.extend((k,f'{z:.4f}',i) for i,z in enumerate(p,1))
 assert set(row[0] for row in rows)==set(test)
 dest=HERE/'branch_references.csv'
 with dest.open('w',encoding='utf8',newline='') as f:
  writer=csv.writer(f);writer.writerow(['TreeID','Z','whorl_number']);writer.writerows(rows)
 with zipfile.ZipFile(HERE/'whorl-predictions.zip','w',zipfile.ZIP_DEFLATED) as archive:archive.write(dest,arcname=dest.name)
 print('Rows',len(rows),'trees',len(test))
if __name__=='__main__':main()

