"""Actual single-host multiprocess evidence preparation; no consensus or physical-network test."""
import os,sys,time,sqlite3,hashlib,csv,platform,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.exceptions import InvalidSignature
from evidence import leaf,tree,proof,verify,H
P=Path(__file__).resolve().parent
B=32
# Reproducible synthetic fixture keys and openings; never use in production.
KEY=Ed25519PrivateKey.from_private_bytes(H(b'benchmark-only key'))
PUB=KEY.public_key()
def prepare(j):
    st=time.process_time_ns()
    data=[json.dumps({'id':j*B+i,'policy':1,'allowed':True},sort_keys=True,separators=(',',':')).encode() for i in range(B)]
    nonce=[H(b'benchmark opening'+(j*B+i).to_bytes(8,'big')) for i in range(B)]
    levels=tree([leaf(d,r) for d,r in zip(data,nonce)]);root=levels[-1][0];path=proof(levels,0)
    assert verify(data[0],nonce[0],0,path,root)
    msg=b'local-batch-v1'+j.to_bytes(8,'big')+root
    return j,root,KEY.sign(msg),(time.process_time_ns()-st)/1e9,os.getpid()
def accept(db,j,root,sig):
    PUB.verify(sig,b'local-batch-v1'+j.to_bytes(8,'big')+root)
    old=db.execute('SELECT root FROM roots WHERE batch=?',(j,)).fetchone()
    if old is not None:
        if old[0]!=root:raise ValueError('conflicting root')
        return False
    db.execute('INSERT INTO roots VALUES (?,?)',(j,root));return True

def crash(j):
    prepare(j)
    os._exit(17)
def check_recovery():
    from concurrent.futures.process import BrokenProcessPool
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'witness.db'; db=sqlite3.connect(path);db.execute('CREATE TABLE roots(batch INTEGER PRIMARY KEY,root BLOB NOT NULL)')
        j,r,s,_,_=prepare(0);assert accept(db,j,r,s);db.commit()
        # Kill worker before it returns; retry the same deterministic fixture on a new process.
        try:
            with ProcessPoolExecutor(max_workers=1) as p:p.submit(crash,1).result()
            raise AssertionError('worker did not crash')
        except BrokenProcessPool:pass
        with ProcessPoolExecutor(max_workers=1) as p:j1,r1,s1,_,_=p.submit(prepare,1).result()
        assert accept(db,j1,r1,s1);db.commit();db.close()
        db=sqlite3.connect(path);assert not accept(db,j,r,s);assert not accept(db,j1,r1,s1)
        bad=H(b'conflict');bs=KEY.sign(b'local-batch-v1'+j.to_bytes(8,'big')+bad)
        try:accept(db,j,bad,bs);raise AssertionError('conflict accepted')
        except ValueError:pass
        try:accept(db,j,bad,s);raise AssertionError('invalid signature accepted')
        except InvalidSignature:pass
        assert db.execute('SELECT COUNT(*) FROM roots').fetchone()[0]==2
        assert [r[0] for r in db.execute('SELECT batch FROM roots ORDER BY batch')]==[0,1]
        db.close()
    print('worker-crash retry, durable reopen, duplicate, conflict and signature tests passed',flush=True)

def main():
    import tempfile
    rows=[];N=4096
    for rep in range(5):
      for n in (1,2,4):
        with ProcessPoolExecutor(max_workers=n) as p:
            # Warm workers and IPC; measure preparation and result transfer only.
            list(p.map(prepare,range(64),chunksize=4)); st=time.perf_counter()
            out=list(p.map(prepare,range(N),chunksize=16));elapsed=time.perf_counter()-st
        with tempfile.TemporaryDirectory() as tmp:
            db=sqlite3.connect(Path(tmp)/'roots.db');db.execute('CREATE TABLE roots(batch INTEGER PRIMARY KEY,root BLOB NOT NULL)');db.commit();st=time.perf_counter()
            for j,r,s,_,_ in out:assert accept(db,j,r,s)
            db.commit();wit=time.perf_counter()-st;assert db.execute('SELECT COUNT(*) FROM roots').fetchone()[0]==N;db.close()
        rows.append(dict(rep=rep,workers=n,batches=N,records=N*B,prep_s=elapsed,witness_s=wit,prep_records_s=N*B/elapsed,serial_pipeline_records_s=N*B/(elapsed+wit),worker_cpu_s=sum(x[3] for x in out),actual_processes=len(set(x[4] for x in out))))
        print(rows[-1],flush=True)
    with open(P/'local_workers.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    check_recovery()
    (P/'local_environment.txt').write_text(platform.platform()+'\n'+sys.version+'\n'+Path('/sys/fs/cgroup/cpu.max').read_text()+'\n'+next((s for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown')+'\n')
if __name__=='__main__':main()
