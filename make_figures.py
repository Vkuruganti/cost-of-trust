from experiment import *
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'pdf.fonttype':42})
S=pd.read_csv(P/'summary.csv');R=pd.read_csv(P/'runs.csv');E=pd.read_csv(P/'extra.csv');N=pd.read_csv(P/'noise.csv');U=pd.read_csv(P/'people.csv');T=pd.read_csv(P/'theory.csv')
COL={'Immediate':'#A63D40','Slack-20':'#176F77','RandSlack':'#7860A5','Blind-20':'#335B96','Clock-20':'#B77A20','Fast-10':'#5F7789','Slow-100':'#777777','Clock-10':'#D6A44A'}
fig,axs=plt.subplots(1,2,figsize=(8.0,3.0),layout='constrained');q=np.linspace(0,1,501)
for p in [.01,.05,.2]:axs[0].plot(q,h(p+(1-p)*q)-(1-p)*h(q),label=f'p={p:g}')
axs[0].set(xlabel='Ordinary timing cover $q_0$',ylabel='Window leakage (bits)',title='(a) Exact leakage law');axs[0].legend(frameon=False)
for pol in ['Fast-10','Slow-100','Blind-20','Immediate','Slack-20']:
 x=T[T.policy==pol];axs[1].plot(x.rate,x.closed,color=COL[pol],label=pol);axs[1].scatter(x.rate,x.sim,facecolor='white',edgecolor=COL[pol],s=24,zorder=5)
axs[1].set(xlabel='Events/s',ylabel='Commitments/s',title='(b) Theory (line) / simulation (circle)');axs[1].legend(frameon=False,fontsize=7,ncol=2)
for ax in axs:ax.grid(alpha=.2)
fig.savefig(P/'theory_figure.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,3),layout='constrained')
for pol in ['Immediate','Slack-20','RandSlack','Blind-20']:
 x=N[N.policy==pol].sort_values('noise_ms');ix=np.arange(len(x));axs[0].plot(ix,x.auc,marker='o',label=pol,color=COL[pol]);axs[1].plot(ix,100*x.tpr1,marker='o',color=COL[pol])
for ax in axs:ax.set_xticks(ix,['0','10 µs','100 µs','1 ms','5 ms','10 ms'],rotation=25,ha='right');ax.set_xlabel('Timestamp noise SD');ax.grid(alpha=.2)
axs[0].axhline(.5,ls=':',color='gray');axs[1].axhline(1,ls=':',color='gray');axs[0].set(ylabel='Held-out AUC',title='(a) Discrimination');axs[1].set(ylabel='TPR at FPR ≤ 1% (%)',title='(b) High-confidence inference');axs[0].legend(frameon=False,fontsize=8)
fig.savefig(P/'noise_figure.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,3),layout='constrained')
for pol in ['Immediate','Slack-20','RandSlack','Blind-20','Clock-20']:
 x=U.query('rate==1000 and corr==0 and link==1 and policy==@pol');axs[0].plot(x.n,100*x.tpr,marker='o',label=pol,color=COL[pol])
for c,l,lab in [(0,1,'Independent, linked'),(0,.8,'Independent, 80% linked'),(.6,1,'Correlated, linked'),(.6,.8,'Correlated, 80% linked')]:
 x=U.query('rate==1000 and policy=="Slack-20" and corr==@c and link==@l');axs[1].plot(x.n,100*x.tpr,marker='o',label=lab)
for ax in axs:ax.axhline(5,ls=':',color='gray');ax.set(xscale='log',xlabel='Observed actions/person',ylabel='Group-H TPR at 5% FPR (%)',ylim=(0,102));ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=7)
axs[0].set_title('(a) Independent marks');axs[1].set_title('(b) Linkage / correlation sensitivity')
fig.savefig(P/'people_figure.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,3),layout='constrained')
for pol in ['Immediate','Slack-20','RandSlack','Blind-20','Clock-20','Slow-100']:
 x=S.query('burst==True and policy==@pol');axs[0].plot(x.rate,100*x.miss_u,marker='o',label=pol,color=COL[pol])
axs[0].set(xlabel='Mean events/s',ylabel='Urgent deadline misses (%)',title='(a) Bursty workloads');axs[0].legend(frameon=False,fontsize=7,ncol=2)
for rate,burst,lab in [(1000,False,'Stationary, 1,000/s'),(2000,True,'Bursty, 2,000/s')]:
 x=E[(E.rate==rate)&(E.burst==burst)&E.policy.str.startswith('(')].groupby('policy').mean(numeric_only=True);x=x.sort_values('tx');axs[1].plot(x.tx,x.mi_window,marker='o',label=lab)
axs[1].set(xlabel='Commitments/s',ylabel='Window MI (bits/event)',title='(b) Achievable policy-family trade-off');axs[1].legend(frameon=False,fontsize=7)
for ax in axs:ax.grid(alpha=.2)
fig.savefig(P/'tradeoff_figure.pdf');plt.close(fig)
# Table source; unrounded values retained in CSV
order=['Fast-10','Slow-100','Immediate','Slack-20','RandSlack','Blind-20','Clock-10','Clock-20']
def fmt(x):return r'$\infty$' if np.isinf(x) else f'{x:.1f}'
with open(P/'results_table.tex','w') as f:
 for pol in order:
  x=S.query('rate==1000 and burst==False and policy==@pol').iloc[0];y=S.query('rate==2000 and burst==True and policy==@pol').iloc[0];f.write(f'{pol} & {x.tx:.2f} & {fmt(x.p95*1000)} & {100*x.miss_u:.2f} & {x.auc:.3f} & {100*x.tpr1:.1f} & {y.tx:.2f} & {100*y.miss_u:.2f} & {y.auc:.3f} '+r'\\'+'\n')
