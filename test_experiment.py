"""Structural invariants and numerical identity checks; run python test_experiment.py."""
from experiment import *
from evidence import leaf,tree,proof,verify
from scipy.stats import norm

def run():
 rng=np.random.default_rng(123)
 for _ in range(100):
  a=np.cumsum(rng.exponential(.01,50));m=rng.random(50)<.2;B=5;th=.02
  # Dynamic-programming optimum over all feasible consecutive partitions, against greedy
  dp=np.zeros(len(a)+1,dtype=int)
  for i in range(len(a)-1,-1,-1):
   j=min(len(a),i+B,np.searchsorted(a,a[i]+th,side='right'))
   dp[i]=1+min(dp[i+1:j+1])
  assert len(issue(a,m,(th,th),42,B))==dp[0]
  for name in POL:
   if name.startswith('Clock'):continue
   batches=issue(a,m,name,42,B);k=0
   for d,i,j in batches:
    assert i==k and 0<j-i<=B and d>=a[j-1]-1e-12
    if name in ['Immediate','Slack-20','RandSlack','Blind-20']:
     assert np.all(d-a[i:j][m[i:j]] <= (.0 if name=='Immediate' else .02)+1e-12)
    k=j
   assert k==len(a)
 for rate in [100,1000,2000]:
  v=closed(rate,.02,.02);expected=rate/(1+sum(poisson.sf(k-1,rate*.02) for k in range(1,32)))
  assert abs(v-expected)<1e-6
 r=pd.read_csv(P/'runs.csv');q=r[(r.q1==1)&r.policy.isin(['Immediate','Slack-20','RandSlack'])];v=h(q.p+(1-q.p)*q.q0)-(1-q.p)*h(q.q0)
 assert np.max(np.abs(v-q.mi_window))<1e-10
 assert len(r)==576 and len(pd.read_csv(P/'extra.csv'))==744
 data=[f'x{i}'.encode() for i in range(32)];nonces=[bytes([i])*32 for i in range(32)];levels=tree([leaf(d,n) for d,n in zip(data,nonces)])
 for i in range(32):assert verify(data[i],nonces[i],i,proof(levels,i),levels[-1][0]);assert not verify(data[i]+b'!',nonces[i],i,proof(levels,i),levels[-1][0])
 print('PASS: 100 greedy vs exhaustive DP checks, batch conservation, deadline formation, rate reduction, binary information identity, counts, all Merkle leaves and altered-receipt rejection.')
if __name__=='__main__':run()
