"""Invariance and conservation tests for the multi-publisher model."""
import numpy as np
from distributed import simulate,generate,POL
for seed in (11,12,13):
    a,m,d,l=generate(8000,True,seed)
    for w in (1,4,8):
        slow=np.resize([1.,2.,4.,1.5],w);net=np.resize([.0003,.0008,.002,.0012],w)
        for p in range(len(POL)):
            result=simulate(a,m,w,p,slow,net,d,l)
            own,form,bid,g,lanes,sizes,done,work=result
            assert sizes.sum()==len(a) and sizes.max()<=32
            assert np.array_equal(np.bincount(bid),sizes)
            assert np.all(own==lanes[bid]) and np.all(done>=form) and np.all(form>=a-1e-10)
            assert np.max(form-a)<=.020000001
            flipped=simulate(a,~m,w,p,slow,net,d,l)
            if p!=4:assert all(np.array_equal(x,y) for x,y in zip(result,flipped)),(seed,w,p)
            else:assert not np.array_equal(form,flipped[1])
print('54 routing/formation conservation cases and 45 exact mark-flip invariance checks passed')
