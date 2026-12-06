from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parent
U=pd.read_csv(P/'uncertainty.csv');V=pd.read_csv(P/'person_uncertainty.csv');G=pd.read_csv(P/'group_information.csv');R=pd.read_csv(P/'trace_intervals.csv');M=pd.read_csv(P/'mi_diagnostics.csv')
with open(P/'uncertainty_tables.tex','w') as f:
 def table(name,headers,rows):
  f.write('\\subsection{'+name+'}\n\\begin{center}\\small\\begin{longtable}{l'+'r'*(len(headers)-1)+'}\\toprule\n'+' & '.join(headers)+r'\\\midrule\endhead'+'\n')
  for row in rows:f.write(' & '.join(map(str,row))+r'\\'+'\n')
  f.write('\\bottomrule\\end{longtable}\\end{center}\n')
 f.write('\\section{Additional statistical diagnostics}\nWhole-trace resampling retains within-trace dependence. These percentile intervals are conditional on the fitted classifier and synthetic scenario; six test clusters limit coverage accuracy. Resampling persons retains within-person dependence, conditional on the calibrated channel; it does not propagate channel-estimation uncertainty.\n')
 table('Held-out event-observer uncertainty',['Policy','Noise (ms)','AUC','95\\% interval','TPR (\\%)','95\\% interval'],[(r.policy,f'{r.noise_ms:g}',f'{r.auc:.3f}',f'{r.auc_lo:.3f}--{r.auc_hi:.3f}',f'{100*r.tpr:.2f}',f'{100*r.tpr_lo:.2f}--{100*r.tpr_hi:.2f}') for _,r in U.iterrows()])
 table('Person-level bootstrap at 50 actions',['Policy','Correlation','Linkage','TPR (\\%)','95\\% interval'],[(r.policy,f'{r["corr"]:.1f}',f'{r.link:.1f}',f'{100*r.tpr:.2f}',f'{100*r.lo:.2f}--{100*r.hi:.2f}') for _,r in V.iterrows()])
 table('Conditional channel with different group priors',['Policy','Prior','MI (bits)'],[(r.policy,f'{r.prior:.4f}',f'{r.mi:.5f}') for _,r in G.iterrows()])
 S=R[(R.rate==1000)&(~R.burst)&(R.policy.isin(['Immediate','Slack-20','RandSlack','Blind-20']))&(R.metric.isin(['mi4','mi1','mi_window','mi_exact']))]
 table('MI estimates and trace-level Monte Carlo uncertainty',['Policy','Feature','Mean (bits)','95\\% half-width'],[(r.policy,r.metric.replace('_',r'\_'),f'{r["mean"]:.6f}',f'{r.halfwidth:.6f}') for _,r in S.iterrows()])
 M=M.groupby('policy').mean(numeric_only=True).reset_index()
 table('Bias correction and iid permutation diagnostic',['Policy','MI-MM','Mean null','Mean null P95','Urgent atom (\\%)'],[(r.policy,f'{r.mm:.6f}',f'{r.null_mean:.6f}',f'{r.null95:.6f}',f'{100*r.atom_urgent:.3f}') for _,r in M.iterrows()])
 f.write('The null is calculated only under stationary independent marks; it is not an exchangeability argument for clustered urgency. Fine-bin estimates in the primary table and archived CSV remain uncorrected; the correction above is a sensitivity analysis.\n')
