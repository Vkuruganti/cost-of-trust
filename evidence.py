"""Local evidence-component prototype, NOT blockchain consensus or network benchmark.
Compare one signed checkpoint with three sequential witness signatures (all local).
"""
import hashlib, json, secrets, time, csv, platform
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.exceptions import InvalidSignature
P=Path(__file__).resolve().parent
H=lambda x:hashlib.sha256(x).digest()
def leaf(data,nonce):return H(b'\x00'+nonce+data)
def tree(leaves):
 assert len(leaves)>0 and len(leaves)&(len(leaves)-1)==0
 levels=[leaves]
 while len(levels[-1])>1:
  x=levels[-1];levels.append([H(b'\x01'+x[i]+x[i+1]) for i in range(0,len(x),2)])
 return levels
def proof(levels,i):
 return [x[(i>>k)^1] for k,x in enumerate(levels[:-1])]
def verify(data,nonce,i,path,root):
 v=leaf(data,nonce)
 for k,s in enumerate(path):v=H(b'\x01'+(s+v if (i>>k)&1 else v+s))
 return v==root

def main():
 keys=[Ed25519PrivateKey.generate() for _ in range(3)];pub=[k.public_key() for k in keys];rows=[]
 for B in [32,256]:
  for n in [1,3]:
   prev=bytes(32)
   for j in range(250):
    data=[json.dumps(dict(id=j*B+i,policy=1,allowed=True),sort_keys=True,separators=(',',':')).encode() for i in range(B)];nonce=[secrets.token_bytes(32) for _ in data]
    st=time.perf_counter_ns();levels=tree([leaf(d,r) for d,r in zip(data,nonce)]);root=levels[-1][0];path=proof(levels,0);t1=time.perf_counter_ns();msg=b'anchor-v1'+j.to_bytes(8,'big')+prev+root;sigs=[k.sign(msg) for k in keys[:n]];t2=time.perf_counter_ns()
    assert verify(data[0],nonce[0],0,path,root);assert not verify(data[0]+b'!',nonce[0],0,path,root)
    for k,s in zip(pub[:n],sigs):k.verify(s,msg)
    t3=time.perf_counter_ns();prev=H(msg)
    rows.append(dict(batch=B,signers=n,iteration=j,tree_us=(t1-st)/1000,sign_us=(t2-t1)/1000,verify_and_negative_us=(t3-t2)/1000,checkpoint_bytes=len(msg)+sum(map(len,sigs)),proof_bytes=sum(map(len,path))))
 try:pub[0].verify(sigs[0],msg+b'!');raise AssertionError('bad signature accepted')
 except InvalidSignature:pass
 with open(P/'evidence.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('local component test passed',len(rows),platform.platform())
if __name__=='__main__':main()
