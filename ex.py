import full,numpy as np,pandas as pd,json
from multiprocessing import Pool
from scipy.stats import wilcoxon
def job(a):
    s,ad=a
    if 'n' not in full.G: full.G['n']=full.setup('filtered')
    r=full.G['n']['run_nsga2'](s,ad,500);h=r['history'];return s,ad,r['hypervolume'],h.best_hypervolume.values
if __name__=='__main__':
    with Pool(2) as p: res=p.map(job,[(11*i,a) for i in range(1,31) for a in(False,True)],chunksize=5)
    S=np.array([r[2] for r in res if not r[1]]);A=np.array([r[2] for r in res if r[1]])
    np.savez('long.npz',S=S,A=A,hs=np.array([r[3] for r in res if not r[1]]),ha=np.array([r[3] for r in res if r[1]]))
    hs=np.array([r[3] for r in res if not r[1]]).mean(0);ha=np.array([r[3] for r in res if r[1]]).mean(0)
    print('500 gen S %.4f sd %.4f A %.4f sd %.4f stdwins %d p %.3g'%(S.mean(),S.std(ddof=1),A.mean(),A.std(ddof=1),(S>A).sum(),wilcoxon(A,S).pvalue));print([(g,round(hs[g-1],4),round(ha[g-1],4)) for g in(100,150,200,300,400,450,500)])
