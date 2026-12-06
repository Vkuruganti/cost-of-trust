from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
P=Path(__file__).resolve().parent
x=pd.read_csv(P/'distributed_runs.csv'); a=pd.read_csv(P/'distributed_attacks.csv'); k=['rate','burst','workers','policy']; g=x.groupby(k).mean(numeric_only=True).reset_index().merge(a,on=k);g.to_csv(P/'distributed_summary.csv',index=False)
z=pd.read_csv(P/'distributed_ledger_sensitivity.csv');w=pd.read_csv(P/'local_workers.csv')
fig,ax=plt.subplots(2,2,figsize=(8.3,5.8),layout='constrained')
styles={'RoundRobin':('o','--'),'LeastWork':('s',':'),'DPADS':('^','-.'),'FeedbackPack':('D','-'),'Pooled':('v','-'),'RiskFlush':('x',':')}
for p,(marker,ls) in styles.items():
 q=g[(g.rate==24000)&(~g.burst)&(g.policy==p)];ax[0,0].plot(q.workers,q.on_time_s/1000,label=p,marker=marker,linestyle=ls,ms=4)
 q=g[(g.rate==8000)&g.burst&(g.policy==p)];ax[0,1].plot(q.workers,q.commit_s,label=p,marker=marker,linestyle=ls,ms=4)
for p in ['DPADS','FeedbackPack','Pooled','RoundRobin']:
 q=z[(z.rate==24000)&(z.policy==p)].groupby('ledger_ms').miss_u.mean();ax[1,0].plot(1e3/q.index,q.values,label=p,marker=styles[p][0],linestyle=styles[p][1],ms=4)
for f,l in [('prep_records_s','Preparation + IPC'),('serial_pipeline_records_s','Preparation + local sink')]:
 q=w.groupby('workers')[f];m=q.mean();ci=q.std()*t.ppf(.975,4)/np.sqrt(5);ax[1,1].errorbar(m.index,m/1000,yerr=ci/1000,label=l,marker='o',capsize=3)
ax[0,0].set(title='(a) Stationary 24,000 events/s',xlabel='Simulated publishers',ylabel='On-time events/s (thousands)',xticks=[1,4,8,16]);ax[0,1].set(title='(b) Bursty 8,000 events/s',xlabel='Simulated publishers',ylabel='Commitments/s',xticks=[1,4,8,16]);ax[1,0].set(title='(c) Bursty 24,000 events/s',xlabel='Modeled ledger capacity (commitments/s)',ylabel='Urgent deadline misses (%)',xscale='log',xticks=[200,500,1000,2000]);ax[1,0].set_xticklabels(['200','500','1,000','2,000']);ax[1,1].set(title='(d) Measured single-host pipeline',xlabel='Worker processes',ylabel='Records/s (thousands)',xticks=[1,2,4]);
for e in ax.flat:e.grid(alpha=.2);e.tick_params(labelsize=8);e.title.set_fontsize(10);e.xaxis.label.set_size(9);e.yaxis.label.set_size(9)
ax[0,0].legend(fontsize=6.6,ncol=2,loc='lower right');ax[1,0].legend(fontsize=7,loc='lower left');ax[1,1].legend(fontsize=7,loc='upper left');fig.savefig(P/'distributed_figure.pdf');plt.close(fig)
# compact main table with generated cells
with open(P/'distributed_table.tex','w') as f:
 f.write(r'\begin{tabular}{lrrrrrrrr}\toprule'+'\n'+r'&\multicolumn{4}{c}{Bursty 8,000/s}&\multicolumn{4}{c}{Stationary 24,000/s}\\\cmidrule(lr){2-5}\cmidrule(lr){6-9}'+'\n'+r'Policy&$K$&P99&Miss&AUC&$K$&P99&Miss&AUC\\\midrule'+'\n')
 for p in styles:
  vals=[]
  for rate,burst in [(8000,True),(24000,False)]:
   r=g[(g.rate==rate)&(g.burst==burst)&(g.workers==8)&(g.policy==p)].iloc[0];vals.extend([f'{r.commit_s:.1f}',f'{r.p99_ms:.1f}',f'{r.miss_u:.2f}',f'{r.auc:.3f}'])
  f.write(p+' & '+' & '.join(vals)+r' \\'+'\n')
 f.write(r'\bottomrule\end{tabular}'+'\n')
# supplement tables: full summaries as CSV, concise uncertainty intervals for selected results
with open(P/'distributed_supp_tables.tex','w') as f:
 f.write(r'\begin{longtable}{llrrrrr}\toprule Rate/regime & Policy & $M$ & $K$ & P99 & Miss (\%) & AUC\\\midrule\endhead'+'\n')
 for _,r in g.iterrows():f.write(f'{int(r.rate)}/'+('burst' if r.burst else 'stat')+f' & {r.policy} & {int(r.workers)} & {r.commit_s:.1f} & {r.p99_ms:.1f} & {r.miss_u:.2f} & {r.auc:.3f}'+r'\\'+'\n')
 f.write(r'\bottomrule\end{longtable}'+'\n')
 f.write(r'\begin{center}\begin{tabular}{lrrrr}\toprule Workers & Prep mean & Prep range & Sink pipeline mean & Pipeline range\\\midrule'+'\n')
 for n,q in w.groupby('workers'):
  v=q.prep_records_s/1000;u=q.serial_pipeline_records_s/1000;f.write(f'{n} & {v.mean():.1f} & {v.min():.1f}--{v.max():.1f} & {u.mean():.1f} & {u.min():.1f}--{u.max():.1f}'+r'\\'+'\n')
 f.write(r'\bottomrule\end{tabular}\end{center}'+'\n')
