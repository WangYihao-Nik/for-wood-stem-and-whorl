"""Robust stem reconstruction. Input N × 3, ground-normalised, metres."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, gaussian_filter
def estimate_base(points):
    p=points[(points[:,2]>.4)&(points[:,2]<3.0),:2]
    if len(p)<5:p=points[:max(15,len(points)//12),:2]
    m=np.median(p,axis=0)
    h,*_=np.histogram2d(*np.clip((p-m).T,-4,4),bins=160,range=[[-4,4]]*2)
    mode=(np.array(np.unravel_index(gaussian_filter(h,3).argmax(),h.shape))-79.5)*.05+m
    return mode
def fit(xy, prior, r0, noise, rng, init=False):
    # Random three-point hypotheses. Require angular coverage to reject branch arcs.
    x,y=xy.T
    d=np.hypot(x-prior[0],y-prior[1])
    good=d<(.65 if init else max(.14,r0*1.9+.075))
    p=xy[good];cnt=len(p)
    if cnt<7:return np.array([*prior,r0,0,0,noise*3,cnt,0,r0,r0])
    if cnt>280:p=p[rng.choice(cnt,size=280,replace=False)]
    a,b,c=p[rng.integers(len(p),size=(3,215 if init else 77))]
    u,v=(b-a).T; w,t=(c-a).T
    z=2*(u*t-w*v)
    z[np.abs(z)<1.e-8]=np.inf
    dx=((u*u+v*v)*t-(w*w+t*t)*v)/z
    dy=((w*w+t*t)*u-(u*u+v*v)*w)/z
    r=np.hypot(dx,dy)
    x=a[:,0]+dx;y=a[:,1]+dy
    valid=(r>.008)&(r<.42)&(np.hypot(x-prior[0],y-prior[1])<(.38 if init else .105))
    if not init:valid&=np.abs(r-r0)<max(.034,.42*r0)
    x=np.r_[x[valid],prior[0]];y=np.r_[y[valid],prior[1]];r=np.r_[r[valid],r0]
    dif=np.abs(np.sqrt((x[:,None]-p[:,0])**2+(y[:,None]-p[:,1])**2)-r[:,None])
    soft=1/(1+(dif/noise)**2)
    support=soft.mean(1)
    penalty=np.exp(-.5*((x-prior[0])**2+(y-prior[1])**2)/(.23 if init else .045)**2)
    if not init:penalty*=np.exp(-.5*((r-r0)/max(noise*2.3,.20*r0))**2)
    i=np.argmax(support*penalty)
    q=np.array([x[i],y[i],r[i]])
    anchor=q.copy()
    for k in range(3):
        u,v=p.T-q[:2,None]
        radius=np.maximum(np.hypot(u,v),1e-8)
        err=radius-q[2]
        s=1/(1+(err/(noise*1.6))**2)
        jac=np.array([u/radius,v/radius,np.ones_like(v)])
        ridge=(s.sum()*(.006 if init else .024)+.1)*np.eye(3)
        change=np.linalg.solve((jac*s)@jac.T+ridge,jac@(s*err)+ridge@(anchor-q))
        q+=np.clip(change,-.012,.012)
    u,v=p.T-q[:2,None]
    radii=np.hypot(u,v); mask=np.abs(radii-q[2])<noise*2
    ang=np.unique(np.floor((np.arctan2(v[mask],u[mask])+np.pi)*1.91)).size/12
    err=np.abs(radii-q[2])
    inside=np.count_nonzero(radii<q[2]-noise*2)/len(p)
    qual=ang*min(1,mask.sum()/24)*np.exp(-4*inside)
    if mask.sum()<3:qual=0.
    lo,hi=np.percentile(radii[mask],[15,85]) if mask.sum()>2 else [q[2],q[2]]
    return np.array([*q,qual,ang,np.median(err),cnt,inside,lo,hi])
def scan(points,seed=42):
    rng=np.random.default_rng(seed)
    P=np.asarray(points,dtype='float64')
    P=P[np.isfinite(P).all(1)]
    P=P[np.argsort(P[:,2])]
    origin=estimate_base(P)
    P[:,:2]-=origin
    h=P[-1,2]
    z=P[:,2].copy()
    bottom=P[(z>.4)&(z<3)]
    dense=len(bottom)>2000
    noise=.009 if dense else .021
    def layer(height,w):
        a,b=np.searchsorted(z,[height-w,height+w])
        return P[a:b,:2]
    starts=np.array([fit(layer(s,.18 if dense else .40),np.zeros(2),.135,noise,rng,True) for s in [.65,1.0,1.3,1.7,2.1]])
    m=np.median(starts[:,:3],axis=0);m[2]=np.clip(m[2],.035,.32)
    levels=np.arange(.3,h+.65,.25)
    rings=[]
    pos=m[:2].copy();r=m[2];slope=np.zeros(2)
    for j,t in enumerate(levels):
        pred=pos+slope
        ref=m[2]*np.maximum(.025,1-(t-1.3)/max(h-1.3,1))**.72
        if t>2:r=.9*r+.10*ref
        q=fit(layer(t,.145 if dense else .32),pred,r,noise,rng)
        w=min(1,q[3]*2.6)
        shift=np.clip(q[:2]-pred,-.045,.045)*w
        slope=.8*slope+.2*shift
        pos=pred+.8*shift
        r=np.clip(r+(q[2]-r)*w*.6-.00065,.006,.4)
        rings.append(q)
    rings=np.array(rings)
    # Fit a smooth centre line, then re-measure radii using a wider annulus.
    base=rings[:,2]
    weight=rings[:,3]**2+.0001
    def gs(x,sd):return gaussian_filter1d(x,sd,mode='nearest')
    track=np.array([gs(weight*x,1.5)/gs(weight,1.5) for x in rings[:,:2].T]).T
    trackr=gs(weight*base,1.6)/gs(weight,1.6)
    second=[]
    for i,t in enumerate(levels):
        q=fit(layer(t,.22 if dense else .43),track[i],trackr[i],noise,rng)
        second.append(q)
    return dict(z=levels,raw=rings,second=np.array(second),h=h,dense=int(dense),count=len(P),start=m[2],origin=origin)

