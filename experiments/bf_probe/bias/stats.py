import sys, numpy as np
sys.path.insert(0, r"C:/Users/oskwe/Desktop/Looped Transformers")
from sssp_data import generate_examples
from antibf import generate_antibf, sample_antibf
from sssp_data.labels import make_example
def st(name, ex):
    d=[e["hop_depth"] for e in ex]; reach=[e["reachable"].float().mean().item() for e in ex]
    sub=[];dis=[];
    for e in ex:
        bp=e["bf_pred"].numpy(); p=e["pred"].numpy(); r=e["reachable"].numpy()
        k=bp.shape[0]
        # cells (k,v) with reached-but-wrong pred
        reached=np.isfinite(e["bf_dist"].numpy())
        sub.append(((bp!=p[None])&reached&r[None]).sum()/max(1,r.sum()))
        h=e["hops"].numpy(); o=e["dijkstra_order"].numpy(); idx=np.flatnonzero(r)
        a,b=np.meshgrid(idx,idx); m=a<b
        dh=np.sign(h[a]-h[b])[m]; do=np.sign(o[a]-o[b])[m]
        dis.append(np.mean(dh*do<0) if m.sum() else 0)
    print(f"{name:28s} depth mean {np.mean(d):.1f} p90 {np.percentile(d,90):.0f} max {max(d)} | reach {np.mean(reach):.2f} | BF-wrong rounds/vertex {np.mean(sub):.2f} | hop-vs-Dijkstra disagreeing pairs {np.mean(dis):.2f}")
st("ER train n8-24", generate_examples(400,8,24,[0.1,0.2,0.3],seed=1))
st("ER sparse n20-32 p.1", generate_examples(300,20,32,[0.1],seed=1))
st("antiBF n8-24", generate_antibf(600,8,24,seed=1))
for k in ["chain","grid","tree"]:
    rng=np.random.default_rng(5); ex=[]
    for _ in range(200):
        n=int(rng.integers(8,25)); a,w,s=sample_antibf(n,rng,k); ex.append(make_example(a,w,s))
    st("  antiBF "+k, ex)
st("antiBF n20-32", generate_antibf(300,20,32,seed=2))
