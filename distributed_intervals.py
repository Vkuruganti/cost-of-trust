"""Paired descriptive Student-t intervals across six synthetic seeds."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
P=Path(__file__).resolve().parent
x=pd.read_csv(P/'distributed_runs.csv');rows=[]
for rate,burst,metric,a,b in [(8000,True,'commit_s','RoundRobin','FeedbackPack'),(8000,True,'commit_s','LeastWork','FeedbackPack'),(24000,False,'miss_u','DPADS','FeedbackPack'),(24000,False,'p99_ms','FeedbackPack','Pooled')]:
    q=x[(x.rate==rate)&(x.burst==burst)&(x.workers==8)].pivot(index='seed',columns='policy',values=metric);d=q[a]-q[b];mean=d.mean();hw=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d));rows.append(dict(rate=rate,burst=burst,metric=metric,a=a,b=b,n=len(d),mean=mean,lower=mean-hw,upper=mean+hw))
pd.DataFrame(rows).to_csv(P/'distributed_intervals.csv',index=False)
