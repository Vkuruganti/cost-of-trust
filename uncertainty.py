"""Confidence intervals conditional on the fitted classifier and synthetic channel."""
from experiment import *
from scipy.stats import t
rng=np.random.default_rng(12026);rows=[];people=[];groups=[]
for pol in ['Immediate','Slack-20','RandSlack','Blind-20']:
 ds=[one(1000,False,s,pol)[1] for s in SEEDS]
 for noise in [0,.001]:
  X=np.concatenate([d[3] if noise==0 else features(d[0],d[1],noise,s) for s,d in zip(SEEDS,ds)]);Y=np.concatenate([d[2] for d in ds]);I=np.concatenate([np.full(len(d[2]),s) for s,d in zip(SEEDS,ds)])
  tr=np.flatnonzero(I<=103);tr=np.random.default_rng(2026).choice(tr,min(50000,len(tr)),replace=False);clf=HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=15,l2_regularization=1,random_state=1).fit(X[tr],Y[tr]);ca=(I>=104)&(I<=105);te=I>=106;pc=clf.predict_proba(X[ca])[:,1];pt=clf.predict_proba(X[te])[:,1];yt=Y[te];it=I[te]
  _,inv=np.unique(pt,return_inverse=True);n=inv.max()+1;pos=np.zeros((6,n));neg=pos.copy();np.add.at(pos,(it[yt]-106,inv[yt]),1);np.add.at(neg,(it[~yt]-106,inv[~yt]),1)
  def stat(w):
   tp=np.cumsum((w@pos)[::-1]);fp=np.cumsum((w@neg)[::-1]);tp=np.r_[0,tp/tp[-1]];fp=np.r_[0,fp/fp[-1]];return np.trapezoid(tp,fp),tp[fp<=.01+1e-12].max()
  v=stat(np.ones(6));b=np.array([stat(w) for w in rng.multinomial(6,np.ones(6)/6,size=1000)]);l,hq=np.quantile(b,[.025,.975],axis=0);rows.append(dict(policy=pol,noise_ms=noise*1000,auc=v[0],auc_lo=l[0],auc_hi=hq[0],tpr=v[1],tpr_lo=l[1],tpr_hi=hq[1]));print(rows[-1],flush=True)
  if noise==0:
   d=X[:,0];b=np.minimum(200,np.floor(np.maximum(d,0)*1000+1e-8).astype(int))*2+(np.abs(d-.02)<1e-7);c=np.stack([np.bincount(b[Y==j],minlength=402) for j in [0,1]]).astype(float);c/=c.sum(1,keepdims=True)
   for prior in [1/30,.2]:
    joint=c*np.array([[1-prior],[prior]]);expected=joint.sum(1)[:,None]*joint.sum(0)[None,:];nz=joint>0;groups.append(dict(policy=pol,prior=prior,mi=np.sum(joint[nz]*np.log2(joint[nz]/expected[nz]))))
   if pol=='Slack-20':
    cuts=np.unique(np.quantile(pc,np.linspace(0,1,65)));edges=(cuts[1:]+cuts[:-1])/2;bc=np.searchsorted(edges,pc);bt=np.searchsorted(edges,pt);dist=np.stack([np.bincount(bc[Y[ca]==j],minlength=len(edges)+1)+.5 for j in [0,1]]);dist/=dist.sum(1,keepdims=True);pools=[bt[yt==j] for j in [0,1]];loglr=np.log((.2*dist[1]+.8*dist[0])/((1/30)*dist[1]+(29/30)*dist[0]));r=np.random.default_rng(2026);N=4000;nmax=200
    def person_tpr(lo,hi):
     cutoff=np.quantile(lo,.95);f=np.mean(lo>cutoff);tie=np.mean(lo==cutoff);alpha=np.clip((.05-f)/tie,0,1) if tie else 0;return np.mean(hi>cutoff)+alpha*np.mean(hi==cutoff)
    for corr in [0,.6]:
     for link in [1.,.8]:
      vals=[]
      for prior in [1/30,.2]:
       marks=np.empty((N,nmax),bool);marks[:,0]=r.random(N)<prior
       for k in range(1,nmax):marks[:,k]=r.random(N)<np.where(marks[:,k-1],prior+corr*(1-prior),prior*(1-corr))
       mask=r.random(marks.shape)>link;marks[mask]=r.random(mask.sum())<.05;b=np.empty(marks.shape,int)
       for j in [0,1]:b[marks==j]=r.choice(pools[j],size=(marks==j).sum())
       vals.append(np.cumsum(loglr[b],axis=1)[:,49])
      lo,hi=vals;v=person_tpr(lo,hi);bs=[person_tpr(rng.choice(lo,N),rng.choice(hi,N)) for _ in range(500)];l,hq=np.quantile(bs,[.025,.975]);people.append(dict(policy=pol,corr=corr,link=link,tpr=v,lo=l,hi=hq))
pd.DataFrame(rows).to_csv(P/'uncertainty.csv',index=False);pd.DataFrame(people).to_csv(P/'person_uncertainty.csv',index=False);pd.DataFrame(groups).to_csv(P/'group_information.csv',index=False)
r=pd.read_csv(P/'runs.csv');o=[]
for (rate,burst,pol),g in r.groupby(['rate','burst','policy']):
 for col in ['mi4','mi1','mi_window','mi_exact','tx','miss_u']:
  x=g[col].to_numpy();d=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));o.append(dict(rate=rate,burst=burst,policy=pol,metric=col,mean=x.mean(),halfwidth=d))
pd.DataFrame(o).to_csv(P/'trace_intervals.csv',index=False)
