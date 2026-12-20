"""Post-hoc robustness check. Each speaker is held out exactly once."""
import json
import numpy as np
from train import OUT, fit

data = dict(np.load("data.npz"))
rows = data["rows"]
names = sorted(set(rows[:,1]))
y = rows[:,4].astype(int)
record = {}
for i, speaker in enumerate(names):
    other = names[(i+1)%len(names)]
    test = np.where(rows[:,1]==speaker)[0]
    val = np.where(rows[:,1]==other)[0]
    train = np.where(~np.isin(rows[:,1], [speaker, other]))[0]
    for model in ("mel_cnn", "mel_time_cnn"):
        pred, info = fit(data, model, 7, train, val, test, y)
        record[f"{speaker}_{model}"] = dict(info, validation_speaker=str(other))
        print(speaker, model, info["accuracy"], flush=True)
OUT.mkdir(exist_ok=True)
(OUT/"rotation.json").write_text(json.dumps(record, indent=2))
