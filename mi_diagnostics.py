from experiment import *
from scipy.stats import t
rng=np.random.default_rng(314159);rows=[]
for pol in ['Immediate','Slack-20','RandSlack','Blind-20']:
 for seed in SEEDS:
  _,(a,g,y,z)=one(1000,False,seed,pol);d=z[:,0];b=np.minimum(200,np.floor(np.maximum(d,0)*1000+1e-8).astype(int));k=int(b.max())+1
  def mm(y):
   c=np.bincount(y.astype(int)*k+b,minlength=2*k).reshape(2,k);p=c/c.sum();q=p.sum(1)[:,None]*p.sum(0)[None,:];nz=p>0;I=np.sum(p[nz]*np.log2(p[nz]/q[nz]));return I+(np.count_nonzero(c.sum(0))+np.count_nonzero(c.sum(1))-np.count_nonzero(c)-1)/(2*len(y)*np.log(2))
  val=mm(y);null=[mm(rng.permutation(y)) for _ in range(100)];rows.append(dict(policy=pol,seed=seed,mm=val,null_mean=np.mean(null),null95=np.quantile(null,.95),atom_urgent=np.mean(np.abs(d[y]-.02)<1e-7),atom_ordinary=np.mean(np.abs(d[~y]-.02)<1e-7)))
pd.DataFrame(rows).to_csv(P/'mi_diagnostics.csv',index=False)
print(pd.DataFrame(rows).groupby('policy').mean(numeric_only=True).to_string())
