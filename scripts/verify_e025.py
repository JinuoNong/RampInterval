import os
import json, math,statistics,sys
from pathlib import Path
def validate(path,n,ops):
 x=[json.loads(l) for l in Path(path).read_text().splitlines()]
 if len(x)!=24:raise ValueError("length")
 for i in range(0,24,3):
    a,b,c=x[i:i+3]
    if c['arm']!='Dynamic_AugMap_Reserved' or c['node_pool_growths']!=0:raise ValueError("growth")
    if len({tuple(r[k] for k in ('dataset','query','write_frac','total_agg','updates','queries')) for r in (a,b,c)})!=1:raise ValueError("parity")
    for r in (a,b,c):
        if r['n0']!=n or r['updates']+r['queries']!=ops or len(r['times_ms'])!=3:raise ValueError("shape")
        if abs(r['ms']-statistics.median(r['times_ms']))>0.00501: raise ValueError("median")
        if not all(math.isfinite(f) for f in list(r['times_ms'])+[v for v in r.values() if isinstance(v,float)]):raise ValueError("NaN")
        if not 0<=r['upd_p50_us']<=r['upd_p99_us']<=r['upd_max_us']:raise ValueError("latency")
 print("PASS",n,sum(r['queries'] for r in x[::3]),sum(r['node_pool_growths'] for r in x[1::3]))
 return x
if __name__ == "__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "results/e025")
    ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    if args.smoke:
        x=validate(args.root/'smoke/dyn.log',50000,4000)
    else:
        x=validate(args.root/'dyn.log',2000000,20000)
    seen=set()
    for i in range(0,len(x),3):
        a,b,c=x[i:i+3]
        if [v['arm'] for v in (a,b,c)]!=['Dynamic_BlockFenwick','Dynamic_AugMap_WBT','Dynamic_AugMap_Reserved']:
            raise ValueError('arm order')
        seen.add((a['dataset'],a['query'],a['write_frac']))
        print(a['dataset'],a['query'],a['write_frac'],[(v['ms'],v['dyn_mb'],v['upd_p99_us'],v['upd_max_us'],v['node_pool_growths']) for v in (a,b,c)])
    if seen!={(d,q,w) for d in ['Balanced_Dense64','SinglePart_P1'] for q in ['Q1','Q4'] for w in [0.1,0.5]}:
        raise ValueError('incomplete workload grid')
