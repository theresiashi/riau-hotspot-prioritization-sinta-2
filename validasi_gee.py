"""Uji silang klaster dengan MCD64A1 (area terbakar) dan Global Peatland Map 2.0.
Pakai: python validasi_gee.py <tif> <hotspot berlabel csv> <klaster prioritas csv> <RIAU_BOUNDARY.gpkg> <folder keluaran>"""
import sys, numpy as np, pandas as pd, rasterio, geopandas as gpd, json
from rasterio.features import geometry_mask
from scipy.spatial import cKDTree
from scipy.stats import fisher_exact, spearmanr, mannwhitneyu
tif, hcsv, pcsv, bnd, out = sys.argv[1:6]
r = rasterio.open(tif); A = r.read(); names = r.descriptions
n = (r.count-1)//2; burn, qa, peat = A[:n], A[n:2*n], A[2*n]
def xy(lon, lat):  # km, sama untuk semua titik (Riau di khatulistiwa)
    return np.c_[np.asarray(lon)*111.195*np.cos(np.radians(.9)), np.asarray(lat)*111.195]
B = []
for i in range(n):
    y = int(names[i][:4]); row, col = np.where(burn[i] > 0)
    lon, lat = r.xy(row, col); t = pd.Timestamp(y, 1, 1)+pd.to_timedelta(burn[i][row, col]-1, 'D')
    B.append(pd.DataFrame(dict(lon=np.array(lon, float), lat=np.array(lat, float), t=t)))
B = pd.concat(B, ignore_index=True); BT = cKDTree(xy(B.lon, B.lat)); bt = (B.t-pd.Timestamp('2020-01-01')).dt.days.to_numpy()
h = pd.read_csv(hcsv); h['t'] = pd.to_datetime(h.acq_datetime, format='mixed').dt.tz_localize(None)
h['d'] = (h.t-pd.Timestamp('2020-01-01')).dt.total_seconds()/86400
row = np.floor((r.bounds.top-h.latitude.to_numpy())/r.res[1]).astype(int); col = np.floor((h.longitude.to_numpy()-r.bounds.left)/r.res[0]).astype(int); h['peat'] = peat[row, col]
mi = {names[i][:7]: i for i in range(n)}; m = h.t.dt.strftime('%Y_%m').map(mi); h['valid'] = (qa[m.to_numpy().astype(int), row, col] & 2) > 0
sel = set(pd.read_csv(pcsv).cluster_id); H = xy(h.longitude, h.latitude)
def match(km, dy, shift=0):
    nb = BT.query_ball_point(H, km); d = h.d.to_numpy()+shift
    return np.array([len(k) > 0 and (np.abs(bt[k]-e) <= dy).any() for k, e in zip(nb, d)])
c = h[h.cluster_id >= 0]; g = c.groupby('cluster_id')
C = pd.DataFrame(dict(n=g.size(), frp=g.frp.sum(), start=g.t.min(), end=g.t.max(), valid=g.valid.mean(), peat=g.peat.agg(lambda s: s.mode().iloc[0])))
C['sel'] = C.index.isin(sel); assert C.sel.sum() == 60 and len(C) == 597
R = {}
for km, dy in ((1, 15), (.5, 15), (1, 7), (1, 30), (2, 15)):
    hh = pd.Series(match(km, dy), index=h.index); k = f'{km}km_{dy}d'; C[k] = hh[c.index].groupby(c.cluster_id).any()
    a, b = C[C.sel][k], C[~C.sel][k]
    R[k] = dict(prioritas=[int(a.sum()), len(a)], lain=[int(b.sum()), len(b)], fisher_p=fisher_exact([[a.sum(), (~a).sum()], [b.sum(), (~b).sum()]])[1],
        hotspot_prioritas=round(hh[h.cluster_id.isin(sel)].mean()*100, 1), hotspot_klaster_lain=round(hh[(h.cluster_id >= 0) & ~h.cluster_id.isin(sel)].mean()*100, 1), hotspot_noise=round(hh[h.cluster_id < 0].mean()*100, 1))
P = []
for yr in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5):  # plasebo: lokasi & musim sama, tahun lain
    s = round(yr*365.25); hh = pd.Series(match(1, 15, s), index=h.index)[c.index].groupby(c.cluster_id).any()
    e = (C.start-pd.Timestamp('2020-01-01')).dt.days+s; ok = (e >= 366+15) & (e <= 2495-15)
    P.append((int((hh & C.sel & ok).sum()), int((C.sel & ok).sum()), int((hh & ~C.sel & ok).sum()), int((~C.sel & ok).sum())))
P = np.array(P).sum(0); R['plasebo'] = dict(prioritas=round(P[0]/P[1]*100, 1), lain=round(P[2]/P[3]*100, 1))
k = '1km_15d'; bins = [4, 9, 19, 49, 99, 1000]
R['menurut_ukuran'] = C.groupby(pd.cut(C.n, bins), observed=True)[k].agg(['sum', 'size']).astype(int).rename(index=str).to_dict('index')
x = C[C.n.between(50, 1000)]; R['ukuran>=50'] = {str(s): [int(v[k].sum()), len(v)] for s, v in x.groupby('sel')}
R['valid<0.5'] = {str(s): int((v.valid < .5).sum()) for s, v in C.groupby('sel')}
R['tak_cocok'] = C[C.sel & ~C[k]][['n', 'start', 'peat', 'valid']].astype(str).to_dict('index')
g_ = gpd.read_file(bnd).to_crs(4326); mask = geometry_mask(g_.geometry, r.shape, r.transform, invert=True)
R['gambut_riau_%'] = {i: round(float((peat[mask] == i).mean()*100), 1) for i in (0, 1, 2)}
R['gambut_klaster'] = {s: C[v].peat.value_counts().sort_index().to_dict() for s, v in (('prioritas', C.sel), ('lain', ~C.sel))}
R['gambut_hotspot_%'] = {s: round(float((h[v].peat == 1).mean()*100), 1) for s, v in (('prioritas', h.cluster_id.isin(sel)), ('klaster_lain', (h.cluster_id >= 0) & ~h.cluster_id.isin(sel)), ('noise', h.cluster_id < 0))}
t = [[((C.peat == 1) & C.sel).sum(), ((C.peat != 1) & C.sel).sum()], [((C.peat == 1) & ~C.sel).sum(), ((C.peat != 1) & ~C.sel).sum()]]; R['gambut_fisher_p'] = fisher_exact(t)[1]
R['cocok_gambut'] = {str(i): [int(v[k].sum()), len(v)] for i, v in C[C.sel].groupby('peat')}
json.dump(R, open(out+'/validasi.json', 'w'), indent=1, default=lambda o: float(o)); C.to_csv(out+'/validasi_klaster.csv'); print(json.dumps(R, indent=1, default=float))
