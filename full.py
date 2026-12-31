import re,time,sys,pandas as pd,numpy as np
from collections import deque
from multiprocessing import Pool
from pyproj import CRS,Transformer
from sklearn.neighbors import BallTree
nb=open('/tmp/nb.txt').read()
cfg=re.search(r'LOCAL_CRS = CRS.*?HV_REFERENCE = [^\n]*',nb,re.S).group(0)
ns=dict(np=np,pd=pd,BallTree=BallTree,deque=deque,CRS=CRS,time=time,display=lambda *a:None,print=lambda *a,**k:None,GRID_RESOLUTION_KM=1.0)
from pathlib import Path
import tempfile
def setup(mode):
    n=dict(ns);n['OUTPUT_DIR']=Path(tempfile.mkdtemp());exec(cfg,n)
    exec(open('cell11.py').read().replace('dt.astype("int64")','dt.dt.as_unit("ns").astype("int64")'),n)
    h=pd.read_csv('/tmp/zipx/NASAFIRMS/results_STDBSCAN_AdaptiveNSGAII/ST_DBSCAN_HOTSPOTS_WITH_LABELS.csv');h['acq_datetime']=pd.to_datetime(h.acq_datetime,utc=True)
    if mode=='filtered': h=h[~h.type.isin([2,3])].reset_index(drop=True)
    l=n['st_dbscan'](h,1.0,36000 if mode=='original' else 36,5)
    d=h[l>=0].copy();d['cluster_id']=l[l>=0]
    x,y=Transformer.from_crs('EPSG:4326',n['LOCAL_CRS'],always_xy=True).transform(d.longitude.values,d.latitude.values)
    d['g']=list(zip(np.floor(x/1000).astype(int),np.floor(y/1000).astype(int)));d['m']=d.acq_datetime.dt.strftime('%Y-%m')
    n['cluster_features']=pd.DataFrame([dict(cluster_id=c,jumlah_hotspot=len(g),total_frp=g.frp.sum(),spatiotemporal_cells=frozenset(zip(g.g,g.m))) for c,g in d.groupby('cluster_id')])
    exec(open('cell17.py').read(),n)
    for k in(19,21): exec(open(f'cell{k}.py').read(),n)
    exec(open('cell23.py').read().split('# Short smoke test')[0],n)
    return n
G={}
def job(a):
    mode,s,ad=a
    if mode not in G: G[mode]=setup(mode)
    r=G[mode]['run_nsga2'](s,ad);return mode,s,ad,r['hypervolume'],r['pareto_objectives']
def greedy(n,w):
    N,K=n['N'],n['K'];sel=[];cov=0;H=n['hotspot_counts']/n['TOTAL_HOTSPOTS_CLUSTERED'];F=n['frp_values']/n['TOTAL_FRP_CLUSTERED']
    for _ in range(K):
        b=max((i for i in range(N) if i not in sel),key=lambda i:w[0]*H[i]+w[1]*F[i]+w[2]*((cov|n['ST_MASKS'][i]).bit_count()-cov.bit_count())/n['TOTAL_ST_UNITS'])
        sel.append(b);cov|=n['ST_MASKS'][b]
    x=np.zeros(N,np.int8);x[sel]=1;return n['evaluate_solution'](x)
if __name__=='__main__':
    from scipy.stats import wilcoxon
    modes=['original','fixed','filtered'];seeds=[11*i for i in range(1,31)]
    t=time.time();res=[]
    with Pool(2) as p: res=p.map(job,[(m,s,a) for m in modes for s in seeds for a in(False,True)],chunksize=5)
    import pickle;pickle.dump(res,open('res.pkl','wb'))
    for m in modes:
        n=setup(m);S=np.array([r[3] for r in res if r[0]==m and not r[2]]);A=np.array([r[3] for r in res if r[0]==m and r[2]])
        print(f"\n[{m}] N={n['N']} K={n['K']} units={n['TOTAL_ST_UNITS']} HV std {S.mean():.4f}±{S.std(ddof=1):.4f} adp {A.mean():.4f}±{A.std(ddof=1):.4f} wins std {(S>A).sum()} p={wilcoxon(A,S).pvalue:.2g}")
        P=np.vstack([r[4] for r in res if r[0]==m])
        for nm,v in(('topK hotspot',n['hotspot_counts']),('topK FRP',n['frp_values'])):
            x=np.zeros(n['N'],np.int8);x[np.argsort(-v,kind='stable')[:n['K']]]=1;f=n['evaluate_solution'](x)
            print(nm,f.round(4),'HV box %.4f'%f.prod(),'NSGA solutions dominated:',(np.all(f>=P,1)&np.any(f>P,1)).sum(),'/',len(P),'dominated by NSGA:',(np.all(P>=f,1)&np.any(P>f,1)).any())
        f=greedy(n,(1/3,)*3);print('greedy equal',f.round(4),'HV box %.4f'%f.prod(),'NSGA solutions dominated:',(np.all(f>=P,1)&np.any(f>P,1)).sum(),'/',len(P))
        gs=[greedy(n,w) for w in [(1/3,)*3,(1,0,0),(0,1,0),(0,0,1),(.5,.25,.25),(.25,.5,.25),(.25,.25,.5)]]
        print('HV of 7 greedy points %.4f'%n['hypervolume_3d_max'](np.array(gs),np.zeros(3)))
    print('sec',time.time()-t)
