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

def sectional_features(xyz,s,tid):
    """Independent low-frequency taper prior and tilt-corrected radial bands."""
    P=xyz[np.argsort(xyz[:,2])]
    z=P[:,2]
    x=P[:,:2]
    fi,no=tid.isdigit(),tid.startswith('plot')
    h=float(s['h'])
    levels=s['z']
    # Find the dense core across several metres. The height-dependent
    # median is safer on airborne returns than a single thin cross-section.
    def slab(a,b):
        i,j=np.searchsorted(z,[a,b])
        return x[i:j],z[i:j]
    low,_=slab(.55,min(8,h*.45))
    if len(low)<8:low=x
    base=np.median(low,axis=0)
    raw=s['second']
    default=raw[:,:2]+s['origin']
    centers=[]; radii=[]; quality=[]; width=[]
    Dnom=np.clip(.0135*h-.042,.12,.53)
    prior=Dnom*np.maximum(.025,1-((levels-1.3)/h)*.54-((levels-1.3)/h)**2*.43)
    start=np.median(default[:10],axis=0) if not no else base.copy()
    pos=start.copy();velocity=pos*0
    for j,t in enumerate(levels):
        points,_=slab(t-(.80 if no else .32),t+(.80 if no else .32))
        if len(points)>2500:points=points[::int(np.ceil(len(points)/2500))]
        r=.5*prior[j]
        center=pos+velocity
        if not no:
            mix=np.clip(.20+raw[j,3]*.62,.2,.82)
            if np.linalg.norm(center-default[j])<.22:
                center=mix*default[j]+(1-mix)*center
        if j==0 and no and len(points)>4:
            center=np.median(points,axis=0)
        initial=center.copy()
        # Smoothly downweight outer branches before estimating the center.
        for it in range(4):
            u=points-center
            d2=(u*u).sum(1)
            bw=max(.075,r*(1.08 if it>0 else 1.68))
            weights=1/(1+(d2/(2.3*bw*bw))**2.5)
            if weights.sum()<3:break
            shift=weights@u/weights.sum()
            center+=np.clip(shift,-.12,.12)*(.75 if no else .30)
        if no and j<5:
            pos=center.copy()
        else:
            delta=np.clip(center-pos-velocity,-.045,.045)
            velocity=np.clip(.78*velocity+.17*delta,-.026,.026)
            pos=pos+velocity+.72*delta
        centers.append(pos.copy())
    centers=gaussian_filter1d(centers,1.5,axis=0,mode='nearest')
    tilt=np.gradient(centers,.25,axis=0)
    measurements=[]
    for j,t in enumerate(levels):
        # Undo centre-line drift across the slab before fitting a circle.
        win=.61 if no else .125
        points,Z=slab(t-win,t+win)
        if len(Z)>2300:
            step=int(np.ceil(len(Z)/2300))
            points=points[::step];Z=Z[::step]
        stem=points-(Z-t)[:,None]*tilt[j]
        ref=prior[j]*.5
        # Soft weights prefer well supported stem to branches in the crown.
        if not no:
            ref=.20*ref+.80*np.clip(raw[j,2],.022,.37)
        o=centers[j].copy();r=ref
        v=np.hypot(*(stem-o).T)
        band=np.clip(1.55*ref+.068,.12,.52)
        inrange=v<band
        p=stem[inrange]
        if len(p)>=7:
            if no:
                r=np.clip(np.percentile(v[inrange],42),.53*ref,1.47*ref)
            for step in range(5):
                u=p-o;d=np.maximum(1.e-7,np.hypot(*u.T));delta=d-r
                # Robust fit. An inner bark observation receives a higher
                # weight than a similarly distant point on a branch.
                scale=(.046 if no else .019)*(.72 if step>1 else 1.4)
                w=1/(1+(delta/scale)**2)**1.35
                w*=np.where(delta<0,1.22,1.)
                mat=np.column_stack([u/d[:,None],np.ones(len(d))])
                ridge=max(.1,w.sum())*np.diag([.015,.015,.01])
                change=np.linalg.solve((mat.T*w)@mat+ridge,(mat.T*w)@delta)
                o+=np.clip(change[:2],-.016,.016)
                r=np.clip(r+change[2],.006,.38)
        u=stem-o;d=np.hypot(*u.T)
        if len(d)==0:d=np.array([ref]);u=np.array([[ref,0]])
        a=(np.floor((np.arctan2(u[:,1],u[:,0])+np.pi)*(16/np.pi)).astype(int)%32)
        small=np.full(32,np.inf)
        np.minimum.at(small,a,d)
        clean=small[np.isfinite(small)&(small<band)]
        close=d[d<band]
        radial=np.percentile(close if len(close) else [ref],[5,20,35,50,70,85])
        interior=np.percentile(clean if len(clean) else [ref],[20,40,60,80])
        # Robust diameters from opposite visible sectors; centre errors
        # cancel to first order for pairs of antipodal samples.
        pair=small[:16]+small[16:]
        pair=pair[(pair<band*2)&np.isfinite(pair)]
        medpair=np.median(pair) if len(pair)>2 else 2*interior[2]
        sig=.028 if no else .012
        regular=np.abs(d-r)<sig
        circ=len(np.unique(a[regular]))/32
        count=np.sum(regular)
        conf=circ*min(1,count/18)*np.exp(-4*np.mean((d<r-2*sig)[np.ones(len(d),dtype=bool)]))
        tiltCorrect=np.clip(1.-.25*np.sum(tilt[j]**2),.96,1)
        q=[2*r*tiltCorrect,conf,2*ref,len(close),len(d),circ,len(clean),len(pair),medpair,*list(2*radial),*list(2*interior),np.percentile(d,80),np.mean(d<.4),np.mean(d<.25),np.linalg.norm(tilt[j])]
        measurements.append(q)
    A=np.asarray(measurements)
    # Tree-level crown dimensions provide an independent fallback for ULS.
    summary=[]
    for a,b in [(0,.23),(.23,.5),(.5,.75),(.75,1.01)]:
        pts,_=slab(a*h,b*h)
        if len(pts)>15000:pts=pts[::int(np.ceil(len(pts)/15000))]
        if not len(pts):pts=np.zeros((1,2))
        v=pts-np.median(pts,axis=0)
        summary.extend(np.percentile(np.hypot(*v.T),[10,30,50,75,90]))
    return dict(bands=A,canopy=np.array(summary))

def contextual(s,tid,t):
    z=s['z'];h=float(s['h'])
    B=s['bands']
    def gs(x,w):return gaussian_filter1d(x,w,axis=0,mode='nearest')
    def sample(a):return np.interp(t,z,a)
    def mean(x,w,d):return gs(x*w,d)/gs(w,d)
    no=tid.startswith('plot');fi=tid.isdigit()
    r=B[:,0]
    sharp=r-median_filter(r,size=5)
    conf=B[:,1]*np.exp(-(sharp/.023)**2)+.0002
    narrow=mean(r,conf,1.15)
    wide=mean(r,conf,3)
    # Derive a shape-constrained taper from trustworthy low stem sections.
    u=np.clip((z-1.3)/max(h-1.3,1),-.07,.999)
    shape=np.clip(1-.44*u-.55*u**2+.32*np.exp(-2.2*z),.03,1.15)
    mask=(z>=1)&(z<min(.41*h,9.))
    if not mask.any(): mask=np.ones(len(z),bool)
    scaled=np.clip(wide[mask]/shape[mask],.05,.7)
    dbh=np.median(scaled)
    if no:
        dbh=np.clip(dbh,.006*h,.018*h)
    prior=shape*dbh
    robust=conf*np.exp(-((wide-prior)/max(.035,.14*dbh))**2)+.00002
    basis=np.asarray([shape,u*(1-u),u**2*(1-u),np.exp(-1.4*z)]).T
    reg=np.diag([1.3,1.6,1.1,.15])
    target=np.array([dbh,0,0,dbh*.05])
    for _ in range(3):
        coef=np.linalg.solve((basis.T*robust)@basis+reg,(basis.T*robust)@r+reg@target)
        curve=np.maximum(.001,basis@coef)
        robust=conf/(1+((r-curve)/max(.017,.065*dbh))**2)+.00002
    tr=mean(r,robust,1.9)
    alpha=np.clip(gs(robust,2)*2.5,0,1)
    corrected=curve+alpha*np.clip(tr-curve,-.033,.033)
    taper=np.minimum.accumulate(median_filter(corrected,3,mode='nearest'))
    data=[sample(corrected),sample(taper),sample(prior),sample(shape),sample(curve),sample(narrow),sample(wide),sample(alpha),sample(conf),sample(tr-curve),sample(r-curve),sample(sharp),sample(gs(conf,4)),sample(np.gradient(wide)),sample(np.gradient(curve))]
    for j in range(B.shape[1]):
        data.extend((sample(B[:,j]),sample(gs(B[:,j],2.6))))
    for j in [0,8,9,10,11,12,15,16,17]:
        data.extend([sample(gs(B[:,j],6)),sample(gs(B[:,j],6)-curve)])
    for v in [dbh,scaled.std(),np.median(conf),*coef,*s['canopy']]:
        data.append(np.full_like(t,v))
    for j in [0,8,9,10,12,15,16,17]:
        local=B[mask,j]/shape[mask]
        for v in np.percentile(local,[20,50,80]):
            data.extend([np.full_like(t,v),sample(shape)*v])
    return np.nan_to_num(np.column_stack(data))


