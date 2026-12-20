"""Recompute metrics from saved predictions and finite-difference check gradients."""
import csv
import json
import numpy as np
from train import OUT, MODELS, initialize, step

rng = np.random.default_rng(12)
x = rng.normal(size=(8, 7, 6))
extra = rng.normal(size=(8, 2))
y = np.arange(8)%5
params = [p.astype(float) for p in initialize(x, extra, rng)]
_, grad = step(params, x, extra, y)
for par, g in zip(params, grad):
    d = rng.normal(size=par.shape)
    orig = par.copy()
    par[:] = orig+1e-6*d
    hi = step(params,x,extra,y)[0]
    par[:] = orig-1e-6*d
    lo = step(params,x,extra,y)[0]
    par[:] = orig
    np.testing.assert_allclose((hi-lo)/2e-6, (g*d).sum(), atol=1e-6)

scores = json.loads((OUT/"metrics.json").read_text())
with open(OUT/"predictions.csv") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 60000
for model in MODELS:
    data = [r for r in rows if r["model"]==model]
    for seed in ("7","17","27"):
        part = [r for r in data if r["seed"]==seed]
        assert len(set((r["file"],r["true"]) for r in part)) == len(part) == 5000
        cm = np.zeros((5,5),int)
        for r in part:
            cm[int(r["true"]),int(r["pred"])] += 1
        s = scores[model+"_"+seed]
        assert cm.tolist() == s["cm"] and cm.trace()/5000 == s["accuracy"]
        assert np.isclose((2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean(), s["macro_f1"])
    print(model)
    for key in ("accuracy","macro_f1","val"):
        v = np.array([s[key] for k,s in scores.items() if k.startswith(model)])*100
        print(key, v.mean().round(3), v.std().round(3))
    for field in ("speaker","level"):
        for k in sorted(set(r[field] for r in data)):
            b = [r["true"]==r["pred"] for r in data if r[field]==k and r["true"]!="0"]
            print(k,len(b), round(np.mean(b)*100,2))
print("Gradient and prediction checks passed.")

rotation = json.loads((OUT/"rotation.json").read_text())
for model in ("mel_cnn","mel_time_cnn"):
    folds = [s for k,s in rotation.items() if k.endswith("_"+model)]
    assert len(folds)==6
    for s in folds:
        cm = np.array(s["cm"])
        assert cm.sum()==2500 and cm.trace()/2500==s["accuracy"]
    print(model, "rotation", np.mean([s["accuracy"] for s in folds]))
if __import__("pathlib").Path("data.npz").exists():
    data = np.load("data.npz")
    for speaker in sorted(set(data["rows"][:,1])):
        mask = (data["rows"][:,1]==speaker)&(data["rows"][:,4]=="0")
        print(speaker, "upper five bands (dB)", np.median(data["mel"][mask,0,-5:].mean(1)))
