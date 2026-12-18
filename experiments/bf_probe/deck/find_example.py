import sys, json, numpy as np, torch, networkx as nx
REPO=sys.argv[1]; sys.path.insert(0,REPO)
from sssp_data import generate_examples, collate_padded
from sssp_model import FPRMConfig, GraphFPRM
ck=torch.load(REPO+"/models/fprm_sssp/best.pt",map_location="cpu",weights_only=True)
m=GraphFPRM(FPRMConfig(**ck["config"])); m.load_state_dict(ck["model"]); m.eval()
best=None
for seed in [49]:
    r=generate_examples(1,9,11,[0.18],seed=seed)[0]
    b=collate_padded([r])
    with torch.no_grad(): out=m(b,max_steps=8,return_trace=True,early_stop=False)
    P=np.array([t["logits"].argmax(-1)[0].numpy() for t in out["trace"]])
    bfp=r["bf_pred"].numpy(); pred=r["pred"].numpy(); n=r["n"]
    if not ((P[-1]==pred)|~r["reachable"].numpy()).all(): continue
    K=bfp.shape[0]
    for v in range(n):
        if K<4: continue
        seq=[bfp[k,v] for k in range(1,K)]
        # want rounds 2,3 suboptimal distinct, round 4 true; model iter1=bf2, iter2=bf3, iter3+=true
        if bfp[1,v]!=v and bfp[1,v]!=pred[v] and bfp[2,v]!=pred[v] and bfp[2,v] not in (v,bfp[1,v]) and bfp[3,v]==pred[v] \
           and P[0,v]==bfp[2,v] and (P[1:,v]==pred[v]).all():
            best=(seed,v); break
    if best: break
print(best, file=sys.stderr)
seed,v=best
r=generate_examples(1,9,11,[0.18],seed=seed)[0]; b=collate_padded([r])
with torch.no_grad(): out=m(b,max_steps=8,return_trace=True,early_stop=False)
P=np.array([t["logits"].argmax(-1)[0].numpy() for t in out["trace"]])
adj=r["adj"].numpy(); w=r["weight"].numpy(); n=r["n"]
G=nx.DiGraph(); G.add_nodes_from(range(n))
for i in range(n):
    for j in range(n):
        if adj[i,j]: G.add_edge(i,j)
pos=nx.spring_layout(G.to_undirected(),seed=3)
json.dump(dict(n=n,source=r["source"],focus=int(v),pos={i:[float(x),float(y)] for i,(x,y) in pos.items()},
  edges=[[int(i),int(j),round(float(w[i,j]),2)] for i,j in zip(*np.nonzero(adj))],
  model_pred=P.tolist(), bf_pred=r["bf_pred"].numpy().tolist(), bf_dist=np.where(np.isfinite(r["bf_dist"].numpy()),r["bf_dist"].numpy(),-1).round(2).tolist(),
  pred=r["pred"].numpy().tolist(), dist=np.where(np.isfinite(r["dist"].numpy()),r["dist"].numpy(),-1).round(2).tolist(), hops=r["hops"].numpy().tolist()),open("example.json","w"),indent=0)
