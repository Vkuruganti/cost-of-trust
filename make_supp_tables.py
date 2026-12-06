"""Regenerate all supplemental numerical tables from the archived CSVs."""
from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent
s=pd.read_csv(P/'summary.csv');e=pd.read_csv(P/'extra.csv');n=pd.read_csv(P/'noise.csv');u=pd.read_csv(P/'people.csv');th=pd.read_csv(P/'theory.csv')
def f(x,fmt='.3f'):return '$\\infty$' if np.isinf(x) else format(x,fmt)
with open(P/'supp_tables.tex','w') as o:
 def tab(title,headers,rows):
  o.write(r'\subsection{'+title+'}\n'+r'\begin{center}\small\begin{longtable}{'+'l'+'r'*(len(headers)-1)+'}\\toprule\n'+' & '.join(headers)+r'\\\midrule\endhead'+'\n')
  for row in rows:o.write(' & '.join(map(str,row))+r'\\'+'\n')
  o.write(r'\bottomrule\end{longtable}\end{center}'+'\n')
 tab('Full primary grid',['Rate / regime','Policy','Commit/s','Urgent miss (\\%)','Ordinary miss (\\%)','AUC'],[(f'{r.rate} / '+('burst' if r.burst else 'stationary'),r.policy,f(r.tx,'.2f'),f(100*r.miss_u,'.2f'),f(100*r.miss_o,'.2f'),f(r.auc)) for _,r in s.iterrows()])
 tab('Deterministic rate validation',['Rate','Policy','Closed form','Simulation'],[(r.rate,r.policy,f(r.closed),f(r.sim)) for _,r in th.iterrows()])
 tab('Observer noise sensitivity',['Policy','Noise (ms)','AUC','TPR (\\%)','Fine-bin MI'],[(r.policy,f(r.noise_ms,'.2f'),f(r.auc),f(100*r.tpr1,'.1f'),f(r.mi1_noise,'.5f')) for _,r in n.iterrows()])
 tab('Person-level sensitivity at 50 observations',['Policy / rate','Corr.','Link','TPR (\\%)','AUC','PPV 10\\%','PPV 1\\%'],[(r.policy+' / '+str(r.rate),f(r['corr'],'.1f'),f(r.link,'.1f'),f(100*r.tpr,'.1f'),f(r.auc),f(100*r.ppv10,'.1f'),f(100*r.ppv01,'.1f')) for _,r in u[u.n==50].iterrows()])
 x=e[~e.policy.str.startswith('(')].groupby(['rate','scale','cv','cluster','policy']).mean(numeric_only=True).reset_index()
 tab('Service, clustered marks and finality',['Policy / rate','Scale','CV','Cluster','Commit/s','Urgent miss (\\%)','P99 (s)'],[(r.policy+' / '+str(r.rate),r.scale,r.cv,'yes' if r.cluster else 'no',f(r.tx,'.2f'),f(100*r.miss_u,'.3f'),f(r.p99)) for _,r in x.iterrows()])
