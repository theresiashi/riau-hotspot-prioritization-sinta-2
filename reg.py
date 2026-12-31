import geopandas as gpd,pandas as pd,numpy as np,pyogrio
G='/tmp/zipx/NASAFIRMS/gadm41_IDN.gpkg';print(pyogrio.list_layers(G))
r=gpd.read_file(G,layer='ADM_ADM_2',where="NAME_1='Riau'")[['NAME_2','TYPE_2','geometry']];r.to_pickle('kab.pkl')
gpd.read_file(G,layer='ADM_ADM_1')[['NAME_1','geometry']].assign(geometry=lambda d:d.geometry.simplify(.02)).to_pickle('prov.pkl')
h=pd.read_pickle('h.pkl');c=pd.read_pickle('cf.pkl')
j=lambda d,x,y:gpd.sjoin_nearest(gpd.GeoDataFrame(d,geometry=gpd.points_from_xy(d[x],d[y]),crs=4326),r,how='left').drop_duplicates(subset=d.columns[0] if False else None).NAME_2.values
hh=h[['longitude','latitude']].reset_index();gg=gpd.sjoin_nearest(gpd.GeoDataFrame(hh,geometry=gpd.points_from_xy(hh.longitude,hh.latitude),crs=4326),r).drop_duplicates('index').sort_values('index');h['kab']=gg.NAME_2.values
sel=c[c.sel==1].cluster_id;s=h[h.cluster_id.isin(sel)]
maj=h[h.cluster_id>=0].groupby('cluster_id').kab.agg(lambda x:x.mode()[0]);c['kab']=c.cluster_id.map(maj)
t=pd.DataFrame(dict(allhot=h.kab.value_counts(),clusters=c.kab.value_counts(),pri=c[c.sel==1].kab.value_counts(),prihot=c[c.sel==1].groupby('kab').jumlah_hotspot.sum(),prifrp=c[c.sel==1].groupby('kab').total_frp.sum())).fillna(0);print(t.sort_values('prihot',ascending=False))
c['year']=c.start.dt.year;c['month']=c.start.dt.month
p=c[c.sel==1];print(p.groupby('year').agg(n=('sel','size'),hot=('jumlah_hotspot','sum')).T);print(p.groupby('month').size().to_dict());print(h.groupby(h.acq_datetime.dt.year).size().to_dict(),h.groupby(h.acq_datetime.dt.month).size().to_dict())
print(p.sort_values('jumlah_hotspot',ascending=False).head(10)[['cluster_id','jumlah_hotspot','total_frp','units','lat','lon','start','end','kab']].to_string());print('span',((p.end-p.start).dt.total_seconds()/86400).describe())
print('NRT share of priority hotspots',s.type.isna().mean(),(p.start>='2026-08-01').sum())
c.to_pickle('cf.pkl');h.to_pickle('h.pkl')
