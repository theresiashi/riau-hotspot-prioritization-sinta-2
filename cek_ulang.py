# independent check from raw files: own haversine, own graph-based DBSCAN, own objective evaluation
import pandas as pd,numpy as np,geopandas as gpd,json
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
Z='/tmp/zipx/NASAFIRMS/'
d=pd.concat([pd.read_csv(Z+f'fire_{k}_SV-C2_832525.csv') for k in('archive','nrt')],ignore_index=True);print('raw',len(d))
g=gpd.GeoDataFrame(d,geometry=gpd.points_from_xy(d.longitude,d.latitude),crs=4326);b=gpd.read_file(Z+'RIAU_BOUNDARY.gpkg').to_crs(4326)
d=d[g.within(b.union_all()).values];print('Riau',len(d));d=d[~d['type'].isin([2,3])].reset_index(drop=True);print('analysed',len(d))
t=(pd.to_datetime(d.acq_date)+pd.to_timedelta(d.acq_time//100,unit='h')+pd.to_timedelta(d.acq_time%100,unit='m'));hr=((t-pd.Timestamp('2021-01-01'))/pd.Timedelta(hours=1)).values
la,lo=np.radians(d.latitude.values),np.radians(d.longitude.values);R=6371.0088
X=R*np.c_[np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)]
p=cKDTree(X).query_pairs(2*R*np.sin(1.0/(2*R)),output_type='ndarray');p=p[np.abs(hr[p[:,0]]-hr[p[:,1]])<=36]
n=len(d);deg=np.bincount(p.ravel(),minlength=n)+1;core=deg>=5
q=p[core[p[:,0]]&core[p[:,1]]];nc,l=connected_components(coo_matrix((np.ones(len(q)),(q[:,0],q[:,1])),shape=(n,n)),directed=False)
K=np.unique(l[core]);border=np.zeros(n,bool);border[p[core[p[:,0]],1]]=1;border[p[core[p[:,1]],0]]=1;cl=core|border
print('clusters',len(K),'clustered',cl.sum(),'noise',(~cl).sum(),round(100*(~cl).mean(),1))
h=pd.read_pickle('h.pkl');c=pd.read_pickle('cf.pkl');s=h[h.cluster_id.isin(c[c.sel==1].cluster_id)];k=h[h.cluster_id>=0]
print('same clustered set',(np.sort(k.latitude.values*1e3+k.longitude.values)==np.sort(d.latitude[cl].values*1e3+d.longitude[cl].values)).all())
print('priority n',s.cluster_id.nunique(),'hot',len(s),round(100*len(s)/len(k),1),'FRP',round(100*s.frp.sum()/k.frp.sum(),1))
from pyproj import Transformer
import full,re
T=Transformer.from_crs(4326,'+proj=aeqd +lat_0=0.9 +lon_0=101.9 +datum=WGS84 +units=m',always_xy=True)
def u(x): a,b_=T.transform(x.longitude.values,x.latitude.values);return set(zip(np.floor(a/1000),np.floor(b_/1000),x.acq_datetime.dt.strftime('%Y%m')))
print('gridmonth',round(100*len(u(s))/len(u(k)),1))
v=np.load('hv.npy');from scipy.stats import wilcoxon;print('HV',v[:,1].mean().round(4),v[:,2].mean().round(4),'p',wilcoxon(v[:,1],v[:,2]).pvalue,(v[:,1]>v[:,2]).sum())
