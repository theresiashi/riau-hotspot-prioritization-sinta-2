import json,numpy as np,pandas as pd,geopandas as gpd,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.6,'savefig.dpi':300,'xtick.major.width':.5,'ytick.major.width':.5})
O=json.load(open('O.json'));h=pd.read_pickle('h.pkl');c=pd.read_pickle('cf.pkl');kab=pd.read_pickle('kab.pkl');pr=pd.read_pickle('prov.pkl')
B,OR,G='#1f4e79','#d1602b','#8a8f98'
def base(ax,lab=False,fc='#f4f1ea'):
    pr.plot(ax=ax,fc='#ececec',ec='#bdbdbd',lw=.3);kab.plot(ax=ax,fc=fc,ec='#777',lw=.4)
    ax.set_xlim(99.9,104.0);ax.set_ylim(-1.25,3.0);ax.set_aspect('equal');ax.set_xlabel('');ax.set_ylabel('');ax.set_facecolor('#e3edf4')
    ax.set_xticks([100,101,102,103,104]);ax.set_yticks([-1,0,1,2]);ax.set_xticklabels([f'{x}°E' for x in(100,101,102,103,104)]);ax.set_yticklabels(['1°S','0°','1°N','2°N']);ax.grid(lw=.3,color='#666',alpha=.4,ls=':')
    x0,y0=100.05,-1.1;k=1/111.32;
    for i in range(2): ax.fill_between([x0+i*50*k,x0+(i+1)*50*k],y0,y0+.035,color='k' if i==0 else 'w',ec='k',lw=.5,zorder=6)
    for v in(0,50,100): ax.text(x0+v*k,y0+.06,f'{v}'+(' km' if v==100 else ''),fontsize=6,ha='center',zorder=6)
    ax.annotate('N',xy=(103.8,2.85),xytext=(103.8,2.45),ha='center',fontsize=8,arrowprops=dict(arrowstyle='->',lw=1),zorder=6)
    if lab:
        for _,r in kab.iterrows():
            p=r.geometry.representative_point();ax.text(p.x,p.y,r.NAME_2.replace(' ','\n') if len(r.NAME_2)>9 else r.NAME_2,fontsize=6,ha='center',va='center',zorder=5)
# fig1 workflow
st=["VIIRS active fire\ndata (FIRMS,\n2021–2026)","Preprocessing: Riau\nboundary, static heat\nsources removed","ST-DBSCAN\nclustering and\nsensitivity analysis","Capacity-constrained\ncluster-selection model","Standard and\nAdaptive NSGA-II\n(30 paired seeds)","Baselines: top-K,\ngreedy, integer\nprogramming","Pareto filtering and\nTOPSIS selection","GIS mapping of\npriority clusters"]
f,ax=plt.subplots(figsize=(6.2,2.6));ax.set_xlim(0,40);ax.set_ylim(0,16);ax.axis('off')
pos=[(i*10.1+.2,10) for i in range(4)]+[(i*10.1+.2,2) for i in(3,2,1,0)]
for (x,y),s in zip(pos,st): ax.add_patch(FancyBboxPatch((x,y),9.0,4.2,boxstyle='round,pad=0,rounding_size=.5',fc='#e8eef6',ec=B,lw=.9));ax.text(x+4.5,y+2.1,s,ha='center',va='center',fontsize=6.3)
for a,b in zip(pos,pos[1:]):
    if a[1]==b[1]: s=1 if b[0]>a[0] else -1;ax.annotate('',xy=(b[0]+(0 if s>0 else 9),b[1]+2.1),xytext=(a[0]+(9 if s>0 else 0),a[1]+2.1),arrowprops=dict(arrowstyle='->',color=B,lw=1))
    else: ax.annotate('',xy=(b[0]+4.5,b[1]+4.2),xytext=(a[0]+4.5,a[1]),arrowprops=dict(arrowstyle='->',color=B,lw=1))
f.savefig('f1.png',bbox_inches='tight');plt.close()
# fig2
f,ax=plt.subplots(figsize=(4.8,5));base(ax,True,'#dfe9d8');ax.set_ylim(-1.25,3.65);i=ax.inset_axes([.60,.745,.39,.17]) if False else ax.inset_axes([.02,.80,.44,.19])
pr.plot(ax=i,fc='#ddd',ec='#aaa',lw=.15);pr[pr.NAME_1=='Riau'].plot(ax=i,fc=OR,ec=OR,lw=.3);i.set_xlim(94.5,141.5);i.set_ylim(-11.5,7);i.set_xticks([]);i.set_yticks([]);i.set_xlabel('');i.set_ylabel('');i.set_facecolor('#e3edf4');i.text(.98,.9,'Indonesia',transform=i.transAxes,fontsize=6,ha='right',va='top')
f.savefig('f2.png',bbox_inches='tight');plt.close()
# fig3: density + clusters
f,a=plt.subplots(1,2,figsize=(6.8,3.7),sharey=True);base(a[0]);q=a[0].hexbin(h.longitude,h.latitude,gridsize=(45,45),extent=(99.9,104,-1.25,3),mincnt=1,bins='log',cmap='YlOrRd',lw=0,zorder=3);cb=f.colorbar(q,cax=a[0].inset_axes([.36,.95,.45,.025]),orientation='horizontal');cb.set_label('Detections per cell (log scale)',fontsize=5.5,labelpad=1);cb.ax.tick_params(labelsize=5.5,pad=1);a[0].set_title('(a)',fontsize=8,loc='left')
base(a[1]);m=h.cluster_id>=0;a[1].scatter(h.longitude[~m],h.latitude[~m],s=1,c='#444',lw=0,zorder=3,alpha=.6);cm=plt.get_cmap('tab20')((h.cluster_id[m]*7%20).astype(int));a[1].scatter(h.longitude[m],h.latitude[m],s=2,c=cm,lw=0,zorder=4);a[1].set_title('(b)',fontsize=8,loc='left')
a[1].legend(handles=[Line2D([],[],marker='o',ls='',ms=4,c='#1f77b4',label='Clustered (color varies by cluster)'),Line2D([],[],marker='o',ls='',ms=3,c='#444',label='Noise')],fontsize=5.5,loc='upper center',bbox_to_anchor=(.58,1.0),framealpha=.9)
for x in a: x.tick_params(labelsize=6)
f.tight_layout();f.savefig('f3.png');plt.close()
# fig4 convergence
H=pd.read_pickle('hist.pkl');L=np.load('long.npz');f,a=plt.subplots(1,3,figsize=(6.8,2.3))
for k,cc,n in(('hs',B,'Standard'),('ha',OR,'Adaptive')):
    v=L[k];x=np.arange(1,501);a[0].plot(x,v.mean(0),c=cc,lw=1.2,label=n);a[0].fill_between(x,v.mean(0)-v.std(0),v.mean(0)+v.std(0),color=cc,alpha=.2,lw=0)
a[0].axhline(O['ilp_hv'],c='k',ls='--',lw=.8);a[0].text(500,O['ilp_hv']+.001,'Integer programming',fontsize=6,ha='right');a[0].axvline(100,c=G,lw=.7,ls=':');a[0].set_ylim(0,.105);a[0].set_xlabel('Generation');a[0].set_ylabel('Best hypervolume');a[0].legend(fontsize=6,loc='lower right',frameon=False);a[0].set_title('(a)',loc='left',fontsize=8)
for n,cc in(('Standard NSGA-II',B),('Adaptive NSGA-II',OR)): a[1].plot(H[H.algorithm==n].groupby('generation').normalized_diversity_before.mean(),c=cc,lw=1.2,label=n.split()[0])
A=H[H.algorithm=='Adaptive NSGA-II'].groupby('generation');a[1].plot(A.target_diversity.mean(),c=G,ls='--',lw=1,label='Target');a[1].set_xlabel('Generation');a[1].set_ylabel('Normalized diversity');a[1].legend(fontsize=6,frameon=False);a[1].set_title('(b)',loc='left',fontsize=8)
a[2].plot(A.crossover_probability.mean(),c=B,lw=1.2);a[2].plot(A.mutation_probability.mean(),c=OR,lw=1.2);a[2].text(98,.80,'Crossover',color=B,fontsize=6.5,ha='right');a[2].text(98,.36,'Mutation',color=OR,fontsize=6.5,ha='right');a[2].set_ylim(0,1);a[2].set_xlabel('Generation');a[2].set_ylabel('Adaptive probability');a[2].set_title('(c)',loc='left',fontsize=8)
f.tight_layout();f.savefig('f4.png');plt.close()
# fig5 HV
v=np.load('hv.npy');f,a=plt.subplots(1,2,figsize=(6.4,2.5),width_ratios=[1,1.7]);bp=a[0].boxplot([v[:,1],v[:,2]],widths=.5,patch_artist=True,medianprops=dict(color='k'),flierprops=dict(ms=3))
for p,cc in zip(bp['boxes'],(B,OR)): p.set_facecolor(cc);p.set_alpha(.55)
a[0].set_xticks([1,2],['Standard','Adaptive']);a[0].set_ylabel('Hypervolume');a[0].set_title('(a)',loc='left',fontsize=8);d=v[:,2]-v[:,1];o=np.argsort(d);a[1].bar(range(30),d[o],color=np.where(d[o]<0,B,OR));a[1].axhline(0,c='k',lw=.6);a[1].axhline(d.mean(),c='k',ls='--',lw=.8);a[1].set_xticks(range(30),v[o,0].astype(int),rotation=90,fontsize=5.5);a[1].set_xlabel('Random seed');a[1].set_ylabel('Adaptive − Standard');a[1].set_title('(b)',loc='left',fontsize=8)
f.tight_layout();f.savefig('f5.png');plt.close()
# fig6 pareto
P,I=np.load('pf.npy')*100,np.load('ilp.npy')*100;n=['Hotspot coverage (%)','FRP coverage (%)','Spatiotemporal coverage (%)'];f,a=plt.subplots(1,3,figsize=(6.8,2.7))
for x,(i,j) in zip(a,((0,1),(0,2),(1,2))):
    x.scatter(P[:,i],P[:,j],s=6,c=G,lw=0,label='NSGA-II non-dominated');x.scatter(I[:,i],I[:,j],s=14,fc='none',ec=B,lw=.8,label='Integer programming')
    for k,mk,cc,lb in(('topH','^','#3a8f5c','Top-K hotspots'),('topF','v','#7a4fa3','Top-K FRP'),('TOPSIS','*',OR,'TOPSIS solution')): y=np.array(O['B'][k]['f'])*100;x.scatter(y[i],y[j],s=70 if mk=='*' else 26,marker=mk,c=cc,ec='k',lw=.4,label=lb,zorder=5)
    x.set_xlabel(n[i],fontsize=7);x.set_ylabel(n[j],fontsize=7);x.tick_params(labelsize=6)
f.tight_layout(rect=(0,.1,1,1));hd,lb=a[0].get_legend_handles_labels();f.legend(hd,lb,ncol=5,fontsize=6,loc='lower center',frameon=False);f.savefig('f6.png');plt.close()
# fig7 priority map
f,ax=plt.subplots(figsize=(5.2,5.3));base(ax,True);s=c[c.sel==1].sort_values('jumlah_hotspot',ascending=False);q=ax.scatter(s.lon,s.lat,s=s.jumlah_hotspot*.6+6,c=s.total_frp/1000,cmap='YlOrRd',ec='k',lw=.5,alpha=.85,zorder=4)
import matplotlib.patheffects as pe
for r,(x,y,z) in enumerate(zip(s.lon[:10],s.lat[:10],s.jumlah_hotspot[:10]),1): R=(z*.6+6)**.5/2;up={8:-1,4:-1,10:-1}.get(r,1);ax.annotate(str(r),(x,y),xytext=(R*.75+2,up*(R*.75+3)),textcoords='offset points',fontsize=7,weight='bold',ha='left',va='center',zorder=7,path_effects=[pe.withStroke(linewidth=2,foreground='w')])
cb=f.colorbar(q,ax=ax,shrink=.55,pad=.02);cb.set_label('Accumulated FRP (GW)',fontsize=7);cb.ax.tick_params(labelsize=6)
ax.legend(handles=[ax.scatter([],[],s=k*.6+6,fc='#ddd',ec='k',lw=.5,label=str(k)) for k in(50,150,400)],title='Hotspots',title_fontsize=6.5,fontsize=6.5,loc='upper center',bbox_to_anchor=(.62,1.0),ncol=3,columnspacing=1.6,borderpad=.9,framealpha=.9)
f.savefig('f7.png',bbox_inches='tight');plt.close()
