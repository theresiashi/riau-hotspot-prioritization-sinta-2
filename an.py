import full,json,pickle,numpy as np,pandas as pd,time
from multiprocessing import Pool
from sklearn.neighbors import BallTree
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import haversine_distances
from scipy.stats import wilcoxon
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix,vstack as spv
O={}
raw=pd.read_csv('/tmp/zipx/NASAFIRMS/results_STDBSCAN_AdaptiveNSGAII/ST_DBSCAN_HOTSPOTS_WITH_LABELS.csv');raw['acq_datetime']=pd.to_datetime(raw.acq_datetime,utc=True)
O['dup_no_source']=int(raw.duplicated(['latitude','longitude','acq_datetime']).sum())
O['n_type2'],O['n_type3']=int((raw.type==2).sum()),int((raw.type==3).sum())
h=raw[~raw.type.isin([2,3])].reset_index(drop=True);O['n']=len(h);O['n_nrt']=int(h.type.isna().sum());O['conf']=h.confidence.value_counts().to_dict()
n=full.setup('filtered');db=n['st_dbscan'];R=6371.0088
xy=np.radians(h[['latitude','longitude']].values);th=h.acq_datetime.dt.as_unit('ns').astype('int64').values/3.6e12
idx=np.sort(np.random.default_rng(42).choice(len(h),1500,replace=False))
rows=[];ref=None
def sil(l,D=None,ix=None):
    m=np.flatnonzero(l>=0);o=m[np.argsort(l[m],kind='stable')];c=l[o];st=np.flatnonzero(np.r_[True,c[1:]!=c[:-1]]);sz=np.diff(np.r_[st,len(c)]);k=np.repeat(np.arange(len(st)),sz);out=np.zeros(len(o))
    X=xy[o].astype(np.float32);T=th[o]
    for q in range(0,len(o),1000):
        d=np.maximum(haversine_distances(xy[o[q:q+1000]],xy[o])*R/1.0,np.abs(T[q:q+1000,None]-T[None,:])/36).astype(np.float32)
        su=np.add.reduceat(d,st,axis=1);r=np.arange(len(su));kk=k[q:q+1000];ai=su[r,kk]/np.maximum(sz[kk]-1,1);mm=su/sz;mm[r,kk]=np.inf;bi=mm.min(1);out[q:q+1000]=np.where(sz[kk]>1,(bi-ai)/np.maximum(np.maximum(ai,bi),1e-12),0)
    return out.mean(),len(o)
D=None
allix=np.arange(len(h))
for e1,e2,mp in [(a,b,5) for a in(.5,1.0,1.5) for b in(24,36,48)]+[(1.0,36,3),(1.0,36,8)]:
    l=db(h,e1,e2,mp);m=l>=0;sz=pd.Series(l[m]).value_counts();g=h[m].groupby(l[m]).acq_datetime.agg(lambda s:(s.max()-s.min()).total_seconds()/86400)
    s,_=sil(l,D,allix)
    rows.append(dict(e1=e1,e2=e2,mp=mp,N=len(sz),clustered=int(m.sum()),noise=int((~m).sum()),noisep=100*(~m).mean(),maxsize=int(sz.max()),medspan=g.median(),maxspan=g.max(),frp=100*h.frp[m].sum()/h.frp.sum(),sil=s))
pd.DataFrame(rows).to_csv('sens.csv',index=False);print(pd.DataFrame(rows).round(3).to_string())
# distance to 5th nearest neighbour (incl. self -> 4th other) within 36h
kd=np.empty(len(h))
for q in range(0,len(h),1000):
    dd=haversine_distances(xy[q:q+1000],xy)*R;dd[np.abs(th[q:q+1000,None]-th[None,:])>36]=np.inf;kd[q:q+1000]=np.partition(dd,4,axis=1)[:,4]
np.save('kd.npy',kd)
print('kd quantiles',np.quantile(kd[np.isfinite(kd)],[.25,.5,.6,.75]),'inf',np.isinf(kd).sum(),'<=1km',(kd<=1).mean())
# consecutive overpass gaps
lab=db(h,1.0,36,5);h['cluster_id']=lab;h.to_pickle('h.pkl')
cf=n['cluster_features'].copy();g=h[lab>=0].groupby('cluster_id')
cf['lat']=g.latitude.mean().values;cf['lon']=g.longitude.mean().values;cf['start']=g.acq_datetime.min().values;cf['end']=g.acq_datetime.max().values;cf['units']=cf.spatiotemporal_cells.map(len)
O['corr_s']=cf[['jumlah_hotspot','total_frp','units']].corr(method='spearman').values.tolist();O['corr_p']=cf[['jumlah_hotspot','total_frp','units']].corr().values.tolist()
N,K=n['N'],n['K'];H=n['hotspot_counts'];F=n['frp_values'];Th,Tf,Tu=H.sum(),F.sum(),n['TOTAL_ST_UNITS']
O.update(N=N,K=K,clustered=int(Th),noise=int((lab<0).sum()),Tf=float(Tf),Tu=Tu)
def job(a):
    s,ad=a
    if 'n' not in full.G: full.G['n']=full.setup('filtered')
    return s,ad,full.G['n']['run_nsga2'](s,ad)
if __name__=='__main__':
    seeds=[11*i for i in range(1,31)]
    with Pool(2) as p: res=p.map(job,[(s,a) for s in seeds for a in(False,True)],chunksize=5)
    S=np.array([r['hypervolume'] for s,a,r in res if not a]);A=np.array([r['hypervolume'] for s,a,r in res if a])
    d=A-S;w=wilcoxon(A,S);r_=pd.Series(np.abs(d)).rank();rb=float((r_[d>0].sum()-r_[d<0].sum())/r_.sum())
    a12=float(np.mean([(a>s)+.5*(a==s) for a in A for s in S]));rng=np.random.default_rng(42);bs=rng.choice(d,(10000,30)).mean(1)
    f=lambda v:dict(mean=v.mean(),sd=v.std(ddof=1),median=np.median(v),q1=np.quantile(v,.25),q3=np.quantile(v,.75),iqr=np.quantile(v,.75)-np.quantile(v,.25))
    O['S']=f(S);O['A']=f(A);O['d']=dict(mean=d.mean(),median=np.median(d),ci=np.quantile(bs,[.025,.975]).tolist(),p=w.pvalue,W=w.statistic,rb=rb,a12=a12,stdwins=int((d<0).sum()),adwins=int((d>0).sum()),ties=int((d==0).sum()),rel=100*d.mean()/S.mean())
    hist=pd.concat([r['history'] for _,_,r in res]);hist.to_pickle('hist.pkl')
    hv=hist.pivot_table(index='generation',columns='algorithm',values='best_hypervolume');O['conv']={str(k):hv.loc[k].tolist() for k in(1,25,50,75,90,100)}
    # pooled standard pareto + TOPSIS
    X=[];Y=[];prov=[]
    for s,a,r in res:
        if a: continue
        for i,(x,y) in enumerate(zip(r['pareto_population'],r['pareto_objectives'])): X.append(x);Y.append(y);prov.append((s,i+1))
    X=np.array(X);Y=np.array(Y);_,u=np.unique(X,axis=0,return_index=True);u=np.sort(u);X,Y=X[u],Y[u];prov=[prov[i] for i in u];O['unique']=len(u)
    nd=np.array([not np.any(np.all(Y>=y,1)&np.any(Y>y,1)) for y in Y]);X,Y=X[nd],Y[nd];prov=[p for p,q in zip(prov,nd) if q];O['nd']=len(Y);np.save('pf.npy',Y)
    AP=np.vstack([r['pareto_objectives'] for s,a,r in res if a]);np.save('ap.npy',AP)
    def topsis(Y,w):
        V=Y/np.sqrt((Y**2).sum(0))*w;dp=np.linalg.norm(V-V.max(0),axis=1);dm=np.linalg.norm(V-V.min(0),axis=1);return dm/(dp+dm)
    O['weights']={};base=None
    for nm,w in dict(Balanced=(1/3,)*3,Hotspot=(.5,.25,.25),FRP=(.25,.5,.25),ST=(.25,.25,.5)).items():
        c=topsis(Y,np.array(w));b=int(np.argmax(c));base=X[b] if base is None else base
        O['weights'][nm]=dict(seed=prov[b][0],idx=prov[b][1],C=c[b],f=Y[b].tolist(),overlap=int((X[b]&base).sum()))
    np.save('sel.npy',base);sel=np.flatnonzero(base);fs=n['evaluate_solution'](base);O['sel']=dict(f=fs.tolist(),hot=int(H[sel].sum()),mean_size=float(H[sel].mean()),mean_all=float(H.mean()))
    # baselines
    def ob(v): x=np.zeros(N,np.int8);x[np.argsort(-v,kind='stable')[:K]]=1;return x
    ulist=sorted(set().union(*cf.spatiotemporal_cells));ui={q:i for i,q in enumerate(ulist)};U=len(ulist)
    r,c=zip(*[(ui[q],i) for i,s in enumerate(cf.spatiotemporal_cells) for q in s])
    C=coo_matrix((np.ones(len(r)),(r,c)),shape=(U,N)).tocsr();from scipy.sparse import identity,hstack,csr_matrix
    cov=LinearConstraint(hstack([-C,identity(U)]).tocsr(),-np.inf,0);card=LinearConstraint(csr_matrix(np.r_[np.ones(N),np.zeros(U)]),K,K)
    ho=np.r_[H/Th,np.zeros(U)];fo=np.r_[F/Tf,np.zeros(U)];so=np.r_[np.zeros(N),np.ones(U)/U]
    def ilp(w,extra=[]):
        t=time.time();q=milp(-(w[0]*ho+w[1]*fo+w[2]*so),constraints=[cov,card]+extra,integrality=np.r_[np.ones(N),np.zeros(U)],bounds=Bounds(0,1),options=dict(time_limit=60,mip_rel_gap=1e-6))
        x=np.round(q.x[:N]).astype(np.int8);return x,q.status,time.time()-t
    B={}
    def rec(nm,x,t=None):
        y=n['evaluate_solution'](x);B[nm]=dict(f=y.tolist(),sum=float(y.mean()),overlap=int((x&base).sum()),dominates=int((np.all(y>=Y-1e-12,1)&np.any(y>Y+1e-12,1)).sum()),domsel=bool(np.all(y>=fs-1e-12)&np.any(y>fs+1e-12)),t=t)
    rec('TOPSIS',base);rec('topH',ob(H));rec('topF',ob(F))
    def gr(w):
        s=[];cv=0
        for _ in range(K):
            b=max((i for i in range(N) if i not in s),key=lambda i:w[0]*H[i]/Th+w[1]*F[i]/Tf+w[2]*((cv|n['ST_MASKS'][i]).bit_count()-cv.bit_count())/Tu);s.append(b);cv|=n['ST_MASKS'][b]
        x=np.zeros(N,np.int8);x[s]=1;return x
    rec('greedy',gr((1/3,)*3))
    x,st,t=ilp((1/3,)*3);rec('ILP',x,t);O['ilp_status']=st
    ex=[LinearConstraint(csr_matrix(ho),fs[0]-1e-9,np.inf),LinearConstraint(csr_matrix(fo),fs[1]-1e-9,np.inf)]
    x,st,t=ilp((1e-3,1e-3,1),ex);rec('ILP_eps',x,t)
    W=[(i/6,j/6,(6-i-j)/6) for i in range(7) for j in range(7-i)];t0=time.time();xs=[ilp(w)[0] for w in W];O['ilp_n']=len(W);O['ilp_time']=time.time()-t0
    ys=np.array([n['evaluate_solution'](x) for x in xs]);np.save('ilp.npy',ys);O['ilp_hv']=float(n['hypervolume_3d_max'](ys,np.zeros(3)))
    gy=np.array([n['evaluate_solution'](gr(w)) for w in W]);np.save('gr.npy',gy);O['greedy_hv']=float(n['hypervolume_3d_max'](gy,np.zeros(3)));O['pool_hv']=float(n['hypervolume_3d_max'](Y,np.zeros(3)));O['maxS']=float(S.max())
    O['B']=B
    cf['sel']=base;cf.drop(columns='spatiotemporal_cells').to_pickle('cf.pkl');np.save('hv.npy',np.c_[seeds,S,A])
    div=hist[hist.algorithm.str.startswith('Ad')];O['ctrl']=div[['crossover_probability','mutation_probability','mutation_swaps','normalized_diversity_before']].agg(['mean','min','max']).to_dict()
    # static proximity for NRT
    t2=np.radians(raw[raw.type==2][['latitude','longitude']].values);tr=BallTree(t2,metric='haversine');near=tr.query_radius(xy,r=1/R,count_only=True)
    nr=h.type.isna().values;O['nrt_near_static']=int(((near>=5)&nr).sum())
    cs=pd.Series((near>=5)&nr).groupby(lab).mean();O['sel_static_like']=int((cs.loc[cf.cluster_id[base==1]]>.5).sum())
    json.dump(O,open('O.json','w'),indent=1,default=float);print(json.dumps(O,indent=1,default=float))
