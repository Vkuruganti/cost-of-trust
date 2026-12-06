"""Fresh synthetic reconstruction. No deployed ledger or human subjects."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import poisson
from scipy.special import gammainc, gammaln, xlogy
from numpy.polynomial.legendre import leggauss
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
P=Path(__file__).resolve().parent
SEEDS=range(100,112); POL={'Fast-10':(.010,.010),'Slow-100':(.1,.1),'Immediate':(.0,.1),'Slack-20':(.02,.1),'RandSlack':(-1,.1),'Blind-20':(.02,.02),'Clock-10':(.01,-1),'Clock-20':(.02,-1)}
def trace(rate,burst,seed,cluster=False):
 r=np.random.default_rng(seed); a=np.concatenate([j*.5+np.sort(r.uniform(0,.5,r.poisson(rate*(1 if not burst else (.25 if j%2==0 else 1.75))*.5))) for j in range(60)])
 u=r.random(len(a)); m=u<.05
 if cluster:
  for i in range(1,len(a)):m[i]=u[i]<(.75 if m[i-1] else .05*.25/.95)
 return a,m

def issue(a,m,policy,seed,B=32,scale=1):
 th,to=POL[policy] if isinstance(policy,str) else policy;n=len(a);out=[];i=0
 if to<0:
  for k in range(1,int(32/(th*scale))+1):
   d=k*th*scale;j=min(i+B,np.searchsorted(a,d,side='right'));out.append((d,i,j));i=j
  return out
 r=np.random.default_rng(seed+82000)
 while i<n:
  d=a[i]+to*scale;j=i
  while j<n and j<i+B and a[j]<=d+1e-12:
   if m[j]:d=min(d,a[j]+(r.uniform(.01,.02) if th<0 else th)*scale)
   j+=1
  if j==i+B:d=min(d,a[j-1])
  out.append((d,i,j));i=j
 return out

def mi(y,b):
 _,b=np.unique(b,return_inverse=True);c=np.zeros((2,b.max()+1));np.add.at(c,(y.astype(int),b),1);p=c/c.sum();q=p.sum(1)[:,None]*p.sum(0)[None,:];nz=p>0
 return (p[nz]*np.log2(p[nz]/q[nz])).sum()
def h(p):return -(xlogy(p,p)+xlogy(1-p,1-p))/np.log(2)
def features(a,g,noise,seed,scale=1):
 r=np.random.default_rng(seed+31000);aa=a+r.normal(0,noise,len(a));gg=np.sort(g+r.normal(0,noise,len(g)));j=np.searchsorted(gg,aa-1e-12);ext=np.r_[gg,33.,34.,35.];d=np.column_stack([ext[j+k]-aa for k in range(3)]);d[np.abs(d)<1e-10]=0
 prev=aa-np.r_[-1,gg][j];return np.column_stack([d,prev]+[np.log10(np.abs(d[:,0]-c*scale)+1e-12) for c in [0,.01,.02,.1]])

def one(rate,burst,seed,pol,cv=.5,scale=1,cluster=False):
 a,m=trace(rate,burst,seed,cluster);B=32 if scale==1 else 256;batches=issue(a,m,pol,seed,B,scale);g=np.array([v[0] for v in batches]);r=np.random.default_rng(seed+10000);svc=r.gamma(1/cv**2,cv**2*.005,len(g));done=np.full(len(a),np.inf);last=0
 for (d,i,j),s in zip(batches,svc):last=max(d,last)+s;done[i:j]=last+(.01 if scale==1 else 1)
 mask=(a>=2)&(a<28);y=m[mask];a=a[mask];delay=done[mask]-a;z=features(a,g,0,seed,scale);d=z[:,0];th=.02*scale
 q0=np.mean(d[~y]<=th+1e-10);q1=np.mean(d[y]<=th+1e-10)
 row=dict(rate=rate,burst=burst,seed=seed,policy=pol if isinstance(pol,str) else str(pol),cv=cv,scale=scale,cluster=cluster,tx=np.sum((g>=2)&(g<28))/26,miss_u=np.mean(delay[y]>(.05 if scale==1 else 1.5)),miss_o=np.mean(delay[~y]>(.2 if scale==1 else 3)),p95=np.quantile(delay[y],.95,method='higher'),p99=np.quantile(delay,.99,method='higher'),mi4=mi(y,np.searchsorted([.002,.01,.02],np.round(d,10),side='left')),mi1=mi(y,np.minimum(200,np.floor(np.maximum(d,0)*1000+1e-8).astype(int))),mi_exact=mi(y,np.abs(d-th)<1e-7),q0=q0,q1=q1,mi_window=mi(y,d<=th+1e-10),p=y.mean(),n=len(y),urgent=y.sum())
 return row,(a,g,y,z)

def fit_eval(ds,noise=0,scale=1):
 x=[];y=[];idx=[]
 for s,(a,g,m,z) in zip(SEEDS,ds):
  x.append(z if noise==0 else features(a,g,noise,s,scale));y.append(m);idx.append(np.full(len(m),s))
 X=np.concatenate(x);Y=np.concatenate(y);I=np.concatenate(idx);tr=np.flatnonzero(I<=103);rng=np.random.default_rng(2026);tr=rng.choice(tr,min(50000,len(tr)),replace=False)
 clf=HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=15,l2_regularization=1,random_state=1).fit(X[tr],Y[tr]);ca=(I>=104)&(I<=105);te=I>=106
 pc=clf.predict_proba(X[ca])[:,1];pt=clf.predict_proba(X[te])[:,1];yt=Y[te];fpr,tpr,_=roc_curve(yt,pt);tpr1=tpr[np.flatnonzero(fpr<=.01)[-1]]
 cuts=np.unique(np.quantile(pc,np.linspace(0,1,65)));edges=(cuts[1:]+cuts[:-1])/2;bins=np.searchsorted(edges,pc);bt=np.searchsorted(edges,pt);dist=np.stack([np.bincount(bins[Y[ca]==j],minlength=len(edges)+1)+.5 for j in [0,1]]);dist/=dist.sum(1,keepdims=True)
 return dict(auc=roc_auc_score(yt,pt),tpr1=tpr1,mi1_noise=mi(yt,np.minimum(200,np.floor(np.maximum(X[te,0],0)*1000+1e-8).astype(int)))),(dist,bt,yt)

def closed(rate,theta,tau,B=32,p=.05):
 # dimensionless quadrature; Erlang shape zero is a point mass
 def F(k,x):return gammainc(k,np.maximum(x,0)) if k else np.asarray(x>=0,dtype=float)
 nodes,w=leggauss(64);y=(nodes+1)*rate*theta/2;w=w*rate*theta/2;e=0.
 for s in range(1,B+1):
  term=(1-p)**(s-1)*F(s-1,rate*tau)
  for g in range(1,s):
   k=s-g;v=np.sum(w*np.exp((k-1)*np.log(y)-y-gammaln(k))*F(g-1,rate*tau-y)) if theta else 0
   term+=(1-p)**(g-1)*p*v
  e+=term
 return rate/e

def population(dist,bt,yt,seed,pol,rate,burst):
 r=np.random.default_rng(seed);nmax=200;N=4000;obs=[];pools=[bt[yt==j] for j in [0,1]];loglr=np.log((.2*dist[1]+.8*dist[0])/((1/30)*dist[1]+(29/30)*dist[0]))
 for corr in [0,.6]:
  for link in [1.,.8]:
   vals=[]
   for p in [1/30,.2]:
    marks=np.empty((N,nmax),bool);marks[:,0]=r.random(N)<p
    for k in range(1,nmax):marks[:,k]=r.random(N)<np.where(marks[:,k-1],p+corr*(1-p),p*(1-corr))
    mask=r.random(marks.shape)>link;marks[mask]=r.random(mask.sum())<.05;b=np.empty(marks.shape,int)
    for j in [0,1]:b[marks==j]=r.choice(pools[j],size=(marks==j).sum())
    vals.append(np.cumsum(loglr[b],axis=1))
   for n in [1,10,50,100,200]:
    lo,hi=vals[0][:,n-1],vals[1][:,n-1];cutoff=np.quantile(lo,.95);f=np.mean(lo>cutoff);tie=np.mean(lo==cutoff);alpha=np.clip((.05-f)/tie,0,1) if tie else 0;tp=np.mean(hi>cutoff)+alpha*np.mean(hi==cutoff)
    obs.append(dict(policy=pol,rate=rate,burst=burst,corr=corr,link=link,n=n,tpr=tp,auc=roc_auc_score(np.r_[np.zeros(N),np.ones(N)],np.r_[lo,hi]),ppv10=.1*tp/(.1*tp+.9*.05),ppv01=.01*tp/(.01*tp+.99*.05)))
 return obs

def main():
 rows=[];attacks=[];noises=[];people=[]
 for rate,burst in [(100,False),(1000,False),(2000,False),(100,True),(1000,True),(2000,True)]:
  for pol in POL:
   ds=[]
   for seed in SEEDS:
    row,d=one(rate,burst,seed,pol);rows.append(row);ds.append(d)
   at,cal=fit_eval(ds);attacks.append(dict(rate=rate,burst=burst,policy=pol,**at))
   if (rate,burst) in [(1000,False),(2000,True)] and pol in ['Immediate','Slack-20','RandSlack','Blind-20','Clock-20']:people+=population(*cal,2026,pol,rate,burst)
   if (rate,burst)==(1000,False) and pol in ['Immediate','Slack-20','RandSlack','Blind-20']:
    for ns in [0,1e-5,1e-4,.001,.005,.01]:
     v,_=fit_eval(ds,ns);noises.append(dict(policy=pol,noise_ms=ns*1000,**v))
  print('main',rate,burst,flush=True)
  pd.DataFrame(rows).to_csv(P/'runs.csv',index=False);pd.DataFrame(attacks).to_csv(P/'attacks.csv',index=False);pd.DataFrame(noises).to_csv(P/'noise.csv',index=False);pd.DataFrame(people).to_csv(P/'people.csv',index=False)
 extra=[]
 for rate,burst in [(1000,False),(2000,True)]:
  for pol in POL:
   for scale,cv,cl in [(10,.5,False),(1,1.,False),(1,.5,True)]:
    for seed in SEEDS:extra.append(one(rate,burst,seed,pol,cv,scale,cl)[0])
 for rate,burst in [(1000,False),(2000,True)]:
  for tau in [.02,.025,.03,.04,.05,.075,.1]:
   for seed in SEEDS:extra.append(one(rate,burst,seed,(.02,tau))[0])
 pd.DataFrame(extra).to_csv(P/'extra.csv',index=False)
 summary=pd.DataFrame(rows).groupby(['rate','burst','policy']).mean(numeric_only=True).reset_index().merge(pd.DataFrame(attacks),on=['rate','burst','policy']);summary.to_csv(P/'summary.csv',index=False)
 theory=[]
 for rate in [100,1000,2000]:
  for pol in ['Fast-10','Slow-100','Blind-20','Immediate','Slack-20']:
   v=closed(rate,*POL[pol]);theory.append(dict(rate=rate,policy=pol,closed=v,sim=summary.query('rate==@rate and burst==False and policy==@pol').tx.iloc[0]))
 pd.DataFrame(theory).to_csv(P/'theory.csv',index=False);print('done',len(rows),len(extra),flush=True)
if __name__=='__main__':main()
