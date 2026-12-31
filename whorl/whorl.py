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
 for k in (-4,-2,2,4):features.append(b[np.clip(np.arange(n)-k,0,n-1)]-sig)
 # Terrain-normalised scans are dense in some sources, sparse in others.
 # Use a second set of branch height cues that tolerates a wandering axis:
 # annular density, sector occupancy, and oblique back-projections.
 proxy=[]
 for left,right in [(.025,.14),(.14,.35),(.35,.8),(.8,1.8)]:
  mask=(off>left)&(off<=right)
  angles=sector[mask]//2
  cloud=np.bincount((bins[mask]*16+angles),minlength=n*16).reshape(n,16)
  blur=smooth(cloud.astype(float),2.25,axis=0)
  proxy.append(np.log1p(blur.sum(axis=1)))
  proxy.append(np.sqrt(blur).sum(axis=1)/(1+np.sqrt(blur.sum(axis=1))))
  proxy.append((1-np.exp(-blur*2)).sum(axis=1))
  if left<.8:
   for slope in (-.45,.25,.65):
    heights=np.rint((z[mask]-slope*off[mask])/BIN).astype(int)
    hist=np.bincount(heights[(heights>=0)&(heights<n)],minlength=n)
    proxy.append(np.log1p(smooth(hist.astype(float),1.1)))
 # Wider annuli about a smooth central location, less sensitive to losing
 # the stem in the upper canopy. Use only scan coordinates, never label X/Y.
 if len(x)>30:
  x0,y0=np.median(x),np.median(y)
  dist=np.hypot(x-x0,y-y0)
  core=dist<=np.quantile(dist,.40)
  w=smooth(levelcount(core).astype(float),28)
  ctr=[smooth(np.bincount(bins[core],weights=coords[core]-center,minlength=n),28)/(w+1)+center for coords,center in ((x,x0),(y,y0))]
  delta=np.hypot(x-ctr[0][bins],y-ctr[1][bins])
 else:delta=rad
 for bound in (.16,.35,.65,1.1):
  proxy.append(np.log1p(levelcount(delta<=bound)))
 proj=np.stack(proxy,axis=1)
 broad=smooth(proj,10,axis=0)
 local=smooth(proj,1.35,axis=0)
 residual=local-broad
 std=np.sqrt(.01+smooth(residual**2,22,axis=0))
 f2=[local,broad,residual/std,(smooth(proj,4,axis=0)-broad)/std]
 for shift in (-6,6):
  f2.append((local[np.clip(np.arange(n)+shift,0,n-1)]-broad)/std)

 zz=np.arange(n)*BIN
 extra=np.stack([zz/h,zz,h-zz,np.full(n,h),np.full(n,['FI','NO','SE'].index(origin(key))),np.interp(zz,np.arange(len(model))*.25+.2,model[:,2])],axis=1)
 return np.hstack(features+[extra]+f2).astype(np.float32)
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
   save=cache/f'v2-{k}-{i.CRC:08x}.npy'
   if save.exists():featureset=np.load(save,allow_pickle=False)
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

def fit(data,ids,source=None,seed=602):
 from sklearn.ensemble import HistGradientBoostingRegressor
 xx=[];yy=[];wt=[]
 counts=collections.Counter(map(origin,ids))
 for k in ids:
  if source and origin(k)!=source:continue
  f,y=data[k];z=np.arange(len(f))*BIN
  mask=(z<=y[-1]+.05)&(z>=.3)
  dist=np.abs(z[mask,None]-y[None,:]).min(axis=1)
  target=1/(1+np.exp(np.clip((dist-.045)/.011,-25,25)))
  # 33 channels x 10 scales and offsets, then six structural features.
  # A pooled predictor for shared stem structure. Local models also
  # see wider, oblique windows and coarse angular occupancy features.
  xx.append(f[mask,:336] if not source else f[mask])
  yy.append(target)
  wt.append(np.full(len(target),1./(len(target)*counts[origin(k)]**.55)))
 X=np.vstack(xx);y=np.concatenate(yy);w=np.concatenate(wt)
 sparse=source=='NO'
 reg=HistGradientBoostingRegressor(max_depth=4 if sparse else 5,
  max_iter=64 if sparse else (95 if len(ids)>16 else 52),
  learning_rate=.075 if sparse else .097,max_leaf_nodes=12 if sparse else 23,
  min_samples_leaf=105 if sparse else 45,l2_regularization=6 if sparse else 2,
  early_stopping=False,random_state=seed,max_bins=80,max_features=.55)
 reg.fit(X,y,sample_weight=w/w.mean())
 return reg

def infer(data,train,query):
 assert not set(train)&set(query)
 common=fit(data,train)
 estimates={}
 for src in sorted(set(map(origin,query))):
  members=[k for k in query if origin(k)==src]
  expert=fit(data,train,src) if src in ('NO','SE') and sum(origin(k)==src for k in train)>=8 else None
  for k in members:
   f=data[k][0];pool=common.predict(f[:,:336])
   out=expert.predict(f) if expert else pool
   estimates[k]=(pool,out)
 return estimates

def folds(ids):
 # Group Norwegian trees belonging to one plot. No height bins from the
 # same tree can occur on opposite sides of a split.
 grouped=collections.defaultdict(list)
 for k in sorted(ids):grouped[origin(k)].append(k)
 n=min(3,len(ids));fold=[[] for _ in range(n)]
 for src,group in grouped.items():
  sites=collections.defaultdict(list)
  for k in group:sites[k.split('_tree')[0] if src=='NO' else k].append(k)
  order=list(sites);np.random.default_rng(2026).shuffle(order)
  total=[0]*n
  for g in sorted(order,key=lambda t:-len(sites[t])):
   i=min(range(n),key=lambda ii:(total[ii],len(fold[ii]),ii))
   fold[i]+=sites[g];total[i]+=len(sites[g])
 return [x for x in fold if x]

def calibrator(data,ids,raw,w):
 # Cross-fitted probability calibration. Bin peaks and non-peaks alike.
 # Shrink conditional match frequencies towards uncalibrated predictions.
 from sklearn.isotonic import IsotonicRegression
 cnt=np.zeros(101);hit=np.zeros(101);brier=[]
 for k in ids:
  a,b=raw[k];p=np.clip((1-w)*a+w*b,0,1)
  y=data[k][1]
  z=np.arange(len(p))*BIN
  m=(z>=.4)&(z<=y[-1]+.05)
  good=np.abs(z[m,None]-y[None,:]).min(1)<=.0500001
  idx=np.rint(p[m]*100).astype(int)
  bw=1000/max(1,len(idx))
  cnt+=np.bincount(idx,minlength=101)*bw
  hit+=np.bincount(idx,weights=good,minlength=101)*bw
  brier.append(np.mean((p[m]-good)**2))
 grid=np.arange(101)*.01
 prob=IsotonicRegression().fit_transform(grid,(hit+5*grid)/(cnt+5),sample_weight=cnt+5)
 return float(np.mean(brier)),prob

def candidates(raw,spec):
 a,b=raw;w=spec['expert']
 p=np.clip((1-w)*a+w*b,0,1)
 signal=smooth(.7*np.interp(p,np.arange(101)/100,spec['calibration'])+.3*p,.63)
 signal[:20]=0.
 # Centres are ordered by confidence. Adjacent predictions use
 # non-maximum suppression with minimum spacing chosen by source.
 ix=np.flatnonzero((signal==maximum_filter1d(signal,5))&(signal>0))
 if not len(ix):ix=np.array([np.argmax(signal[20:])+20])
 rows=np.clip(ix[:,None]+np.arange(-2,3),0,len(p)-1)
 wt=np.maximum(.006,signal[rows]-signal[ix,None]+.14)
 loc=(rows*wt).sum(1)/wt.sum(1)*BIN
 return np.asarray(loc),signal[ix]

def selected(c,t,gap):
 x,weight=c
 # Peaks are sorted by score. Locate conflicts using a 1 mm grid
 # without modifying the original floating-point peak locations.
 order=np.argsort(-weight,kind='stable')
 chosen=[];blocked=np.zeros(int(1000*x.max())+2,dtype=bool)
 width=round(gap*1000)
 for i in order:
  if weight[i]<t and chosen:break
  j=round(x[i]*1000)
  if not blocked[j]:
   chosen.append(x[i])
   blocked[max(0,j-width+1):j+width]=True
 return np.sort(chosen)

def spacing_search(data,ids):
 # Greedy ordered matching vectorised over candidate spacings. Two
 # reference labels can never be assigned to the same slot.
 starts=np.arange(.05,12.01,.1)
 intervals=np.arange(.085,.61,.005)
 starts,intervals=np.meshgrid(starts,intervals)
 starts=starts.ravel();intervals=intervals.ravel()
 scores=[]
 for k in ids:
  f,y=data[k];top=min(y[-1]+.0500001,(len(f)-1)*BIN)
  slots=np.maximum(0,np.floor((top-starts)/intervals+1.0+1.e-8))
  available=np.zeros(len(starts))
  matches=np.zeros(len(starts))
  for target in y:
   j=np.maximum(available,np.ceil((target-.0500001-starts)/intervals))
   ok=(j<slots)&(starts+intervals*j<=target+.0500001)
   available=np.where(ok,j+1,available)
   matches+=ok
  scores.append(2*matches/(len(y)+slots))
 best=int(np.argmax(np.mean(scores,axis=0)))
 return float(starts[best]),round(float(intervals[best]),4)
def comb(n,start,spacing):
 p=np.arange(start,(n-1)*BIN+.000001,spacing)
 return p if len(p) else np.array([(n-1)*BIN*.5])

def decode(raw,spec):
 if spec['use_comb']:return comb(len(raw[0]),*spec['comb'])
 return selected(candidates(raw,spec),spec['cutoff'],spec['gap'])

def calibrate(data,ids):
 raw={}
 for test in folds(ids):
  fit_ids=sorted(set(ids)-set(test))
  if not fit_ids:raise ValueError('Insufficient independent training trees')
  raw.update(infer(data,fit_ids,test))
 assert set(raw)==set(ids)
 params={};details={}
 for src in sorted(set(map(origin,ids))):
  members=[k for k in ids if origin(k)==src]
  options=[0.,.25,.50,.75,1.] if src!='FI' else [0.]
  blends=[]
  for weight in options:
   loss,prob=calibrator(data,members,raw,weight)
   blends.append((loss,weight,prob))
  loss,w,prob=min(blends,key=lambda candidate:candidate[0])
  spec=dict(expert=w,calibration=prob.tolist())
  events={k:candidates(raw[k],spec) for k in members}
  configs=[]
  for gap in [.09,.11,.14,.17,.20,.24]:
   for t in [.07,.105,.14,.17,.20,.23,.26,.29,.32,.35,.38,.41,.44,.47,.5]:
    results=[score(data[k][1],selected(events[k],t,gap)) for k in members]
    f1,prec,rec=np.mean(results,axis=0)
    configs.append((float(f1),float(prec),float(rec),t,gap))
  best=max(m[0] for m in configs)
  # Prefer a stable threshold if neighbouring choices are indistinguishable.
  f1,prec,rec,t,gap=min((m for m in configs if m[0]>=best-.002),key=lambda m:abs(m[3]-.5*best)+abs(m[4]-.14)*.10)
  comb_params=spacing_search(data,members)
  base=float(np.mean([score(data[k][1],comb(len(data[k][0]),*comb_params))[0] for k in members]))
  use_comb=(base>f1+.005)
  spec.update(cutoff=t,gap=gap,comb=comb_params,use_comb=use_comb)
  params[src]=spec
  details[src]=dict(trees=len(members),expert_weight=w,cutoff=t,min_spacing=gap,inner_f1=f1,comb_fit_f1=base,comb=comb_params,use_comb=use_comb)
  print('Inner calibration only',src,details[src],flush=True)
 return params,details


def assessment(data,ids):
 # Withhold disjoint whole trees before fitting either model or selecting thresholds.
 hold=[];train=[]
 for src in ['FI','NO','SE']:
  group=[k for k in ids if origin(k)==src]
  if len(group)<5:continue
  n=max(1,len(group)//5)
  hold.extend(group[-n:]);train.extend(group[:-n])
 if not hold:raise ValueError('Need at least five training trees from one source')
 params,details=calibrate(data,train)
 raw=infer(data,train,hold)
 results={}
 for src in ['FI','NO','SE']:
  present=[k for k in hold if origin(k)==src]
  if not present:continue
  evaluations={}
  for k in present:
   f,truth=data[k]
   p=decode(raw[k],params[src])
   evaluations[k]=score(truth,p).tolist()
  combined=np.mean(list(evaluations.values()),axis=0)
  results[src]=dict(train=[k for k in train if origin(k)==src],test=present,f1_precision_recall=combined.tolist(),by_tree=evaluations,inner=details[src])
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
 raw=infer(data,train,test)
 rows=[]
 for k in test:
  src=origin(k)
  p=decode(raw[k],params[src])
  if len(p)==0 or not np.isfinite(p).all() or min(p)<=0 or min(np.diff(p),default=1)<.06:raise ValueError(k)
  rows.extend((k,f'{z:.4f}',i) for i,z in enumerate(p,1))
 assert set(row[0] for row in rows)==set(test)
 dest=HERE/'branch_references.csv'
 with dest.open('w',encoding='utf8',newline='') as f:
  writer=csv.writer(f);writer.writerow(['TreeID','Z','whorl_number']);writer.writerows(rows)
 with zipfile.ZipFile(HERE/'whorl-predictions.zip','w',zipfile.ZIP_DEFLATED) as archive:archive.write(dest,arcname=dest.name)
 print('Rows',len(rows),'trees',len(test))
if __name__=='__main__':main()



