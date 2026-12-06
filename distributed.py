"""Synthetic multi-publisher queue network; no measured consensus or network data."""
from pathlib import Path
import numpy as np, pandas as pd
from numba import njit
from sklearn.metrics import roc_auc_score,roc_curve
P=Path(__file__).resolve().parent
POL=['RoundRobin','LeastWork','DPADS','Pooled','RiskFlush','FeedbackPack']
@njit
def simulate(a,m,nw,policy,slow,net,draw,ledger_draw,B=32,theta=.020,ledger_mean=.001):
    n=len(a); buf=np.empty((nw,B),np.int64); count=np.zeros(nw,np.int64); due=np.full(nw,np.inf)
    ready=np.zeros(nw); pred=np.zeros(nw); owner=np.empty(n,np.int64); form=np.empty(n); bid=np.empty(n,np.int64)
    nextjob=np.full(n,-1,np.int64); head=np.full(nw,-1,np.int64); tail=np.full(nw,-1,np.int64); completed_at=np.empty(n); nominal=np.empty(n); outstanding=np.zeros(nw);
    sends=np.empty(n); sizes=np.empty(n,np.int64); lanes=np.empty(n,np.int64); work=np.zeros(nw); k=0
    for i in range(n+1):
        t=a[i] if i<n else np.inf
        while True:
            j=np.argmin(due)
            if count[j]==0 or due[j]>t:break
            f=due[j]; c=count[j]; w=j
            if policy==3:w=np.argmin(np.maximum(pred,f)+slow*(.0005+.00004*c)+net)
            svc=slow[w]*(.0005+.00004*c); start=max(f,ready[w]); ready[w]=start+svc*draw[k];pred[w]=max(f,pred[w])+svc
            if policy==5:
                if tail[w]>=0:nextjob[tail[w]]=k
                else:head[w]=k
                tail[w]=k;completed_at[k]=ready[w];nominal[k]=svc;outstanding[w]+=svc
            sends[k]=ready[w]+net[w]; sizes[k]=c;lanes[k]=w;work[w]+=svc*draw[k]
            for q in range(c):
                z=buf[j,q];owner[z]=w;form[z]=f;bid[z]=k
            k+=1;count[j]=0;due[j]=np.inf
        if i==n:break
        if policy==5:
            for w in range(nw):
                while head[w]>=0 and completed_at[head[w]]<=t:
                    outstanding[w]-=nominal[head[w]];head[w]=nextjob[head[w]]
                if head[w]<0:tail[w]=-1;outstanding[w]=0.
                pred[w]=t+max(0.,outstanding[w])
        if policy==0:j=i%nw
        elif policy==3:j=0
        else:
            j=0;best=1e99;bestfill=-1;feasible=False
            cap=t+.030
            if policy==5:
                low=1e99
                for w in range(nw):
                    c=count[w]; f=due[w] if c else t+theta
                    if c==B-1:f=t
                    low=min(low,max(f,pred[w])+slow[w]*(.0005+.00004*B)+net[w])
                cap=min(cap,low+.001)
            for w in range(nw):
                c=count[w]; f=due[w] if c else t+theta
                if c==B-1:f=t
                finish=max(f,pred[w])+slow[w]*(.0005+.00004*B)+net[w]
                if policy==1:
                    score=max(0.,pred[w]-t)+slow[w]*(.0005+.00004*(c+1))+net[w]
                    if score<best:best=score;j=w
                else:
                    ok=finish<=cap
                    if (ok and not feasible) or (ok and feasible and (c>bestfill or (c==bestfill and finish<best))) or (not ok and not feasible and finish<best):
                        j=w;best=finish;bestfill=c;feasible=ok
        if count[j]==0:due[j]=t+theta
        buf[j,count[j]]=i;count[j]+=1
        if policy==4 and m[i]:due[j]=t
        if count[j]==B:due[j]=t
    done=np.empty(k);prev=0.
    for h in np.argsort(sends[:k]):
        prev=max(prev,sends[h])+ledger_mean*ledger_draw[h];done[h]=prev+.010
    return owner,form,bid,sends[:k],lanes[:k],sizes[:k],done[bid],work

def generate(rate,burst,seed):
    r=np.random.default_rng(seed);a=np.concatenate([j*.25+np.sort(r.uniform(0,.25,r.poisson(rate*(1 if not burst else (.25 if j%2==0 else 1.75))*.25))) for j in range(16)])
    m=r.random(len(a))<.05
    return a,m,r.gamma(4,.25,len(a)),r.gamma(4,.25,len(a))
def run_one(rate,burst,nw,pol,seed,ledger=.001):
    a,m,dr,ld=generate(rate,burst,seed);slow=np.array([1.,2.,4.,1.5]*((nw+3)//4))[:nw];net=np.array([.0003,.0008,.002,.0012]*((nw+3)//4))[:nw]
    o,f,b,g,l,s,done,work=simulate(a,m,nw,pol,slow,net,dr,ld,ledger_mean=ledger)
    assert s.sum()==len(a) and s.max()<=32 and np.all(f>=a-1e-10) and np.max(f-a)<=.020000001
    mask=(a>=.5)&(a<3.5);delay=done[mask]-a[mask]; y=m[mask]; on=(delay<=.05)
    row=dict(rate=rate,burst=burst,workers=nw,policy=POL[pol],seed=seed,ledger_ms=ledger*1e3,events=int(mask.sum()),commit_s=np.sum((g>=.5)&(g<3.5))/3,mean_fill=len(a)/len(g),p99_ms=np.quantile(delay,.99)*1000,miss_u=100*np.mean(~on[y]),universal_miss=100*np.mean(~on),on_time_s=np.sum(on)/3,worker_demand_max=work.max()/4,finish_s=done.max())
    # Gateway observer knows actual routed lane and associated formation time; classify via 1-ms bins plus exact zero/timer atoms.
    d=np.maximum(f[mask]-a[mask],0.); bins=np.minimum(19,np.floor(d*1000+1e-8).astype(int))+1;bins[d<1e-9]=0;bins[np.abs(d-.02)<1e-9]=21
    x=o[mask]*22+bins
    return row,x,y

def main():
    rows=[]; attacks=[]
    for rate in (1000,8000,24000):
     for burst in (False,True):
      for nw in (1,4,8,16):
        for pol in range(len(POL)):
            xs=[];ys=[]
            for seed in range(200,206):
                row,x,y=run_one(rate,burst,nw,pol,seed);rows.append(row);xs.append(x);ys.append(y)
            X=np.concatenate(xs[:3]);Y=np.concatenate(ys[:3]);counts=np.stack([np.bincount(X[Y==r],minlength=nw*22)+.5 for r in (0,1)]);dist=counts/counts.sum(1,keepdims=True);score=np.log(dist[1]/dist[0]);tx=np.concatenate(xs[3:]);ty=np.concatenate(ys[3:]);pr=score[tx];fp,tp,_=roc_curve(ty,pr)
            attacks.append(dict(rate=rate,burst=burst,workers=nw,policy=POL[pol],auc=roc_auc_score(ty,pr),tpr1=tp[np.where(fp<=.01)[0][-1]]))
        print('done',rate,burst,nw,flush=True)
    pd.DataFrame(rows).to_csv(P/'distributed_runs.csv',index=False);pd.DataFrame(attacks).to_csv(P/'distributed_attacks.csv',index=False)
    out=[]
    for rate in (8000,24000):
      for pol in range(len(POL)):
       for ledger in (.0005,.001,.002,.005):
        for seed in range(200,206):out.append(run_one(rate,True,8,pol,seed,ledger)[0])
    pd.DataFrame(out).to_csv(P/'distributed_ledger_sensitivity.csv',index=False)
    print('simulation complete',len(rows),len(out),flush=True)
if __name__=='__main__':main()
