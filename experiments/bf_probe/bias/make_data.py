import json, sys, torch
sys.path.insert(0, r"C:/Users/oskwe/Desktop/Looped Transformers")
from antibf import generate_antibf
out = r"C:/Users/oskwe/Desktop/Looped Transformers Claude/bf_probe/bias/data_antibf"
import os; os.makedirs(out, exist_ok=True)
torch.save(generate_antibf(64, 8, 24, seed=900), out + "/train.pt")  # placeholder; --fresh-train draws new graphs
torch.save(generate_antibf(500, 8, 24, seed=901), out + "/val.pt")
torch.save(generate_antibf(500, 28, 32, seed=902), out + "/test_ood.pt")
json.dump({"num": 64, "num_eval": 500, "n_min": 8, "n_max": 24, "p": [0.1, 0.2, 0.3], "undirected": False,
           "family": "er", "note": "actually anti-BF graphs (bf_probe/bias/antibf.py); family field kept 'er' so train_fprm accepts --fresh-train"},
          open(out + "/config.json", "w"), indent=1)
