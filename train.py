"""Train a small frequency-axis CNN with explicit NumPy backpropagation."""
import copy
import csv
import json
from pathlib import Path
import numpy as np

OUT = Path("results")
MODELS = ["mel_linear", "mel_cnn", "fft_cnn", "mel_time_cnn"]


def prepare(data, model, train):
    def standard(x):
        return (x-x[train].mean(0))/np.maximum(x[train].std(0), 1e-6)
    x = standard(data[model.split("_")[0]])
    if model == "mel_linear":
        return x.reshape(len(x), -1), None
    # Valid 1D convolution by im2col. Time statistics bypass the convolution.
    patches = np.lib.stride_tricks.sliding_window_view(x, 3, axis=2)
    patches = patches.transpose(0, 2, 1, 3).reshape(len(x), -1, 6)
    extra = standard(data["time"]) if "time" in model else np.empty((len(x), 0), "f")
    return np.ascontiguousarray(patches), extra


def initialize(x, extra, rng):
    def w(n, m):
        return (rng.standard_normal((n, m))*np.sqrt(2/n)).astype("f")
    if extra is None:
        return [w(x.shape[1], 5), np.zeros(5, "f")]
    return [w(6, 12), np.zeros(12, "f"), w((x.shape[1]//2)*12+extra.shape[1], 5), np.zeros(5, "f")]


def step(params, x, extra, y=None):
    n = len(x)
    if extra is None:
        h = x
    else:
        flat = x.reshape(-1, 6)
        a = np.maximum(flat @ params[0]+params[1], 0).reshape(n, -1, 12)
        pairs = a.shape[1]//2
        pooled = (a[:, :2*pairs:2]+a[:, 1:2*pairs:2])*.5
        h = np.concatenate((pooled.reshape(n, -1), extra), axis=1)
    z = h @ params[-2]+params[-1]
    if y is None:
        return z.argmax(1)
    p = np.exp(z-z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(n), y]+1e-30).mean()
    p[np.arange(n), y] -= 1
    p /= n
    grads = [h.T @ p, p.sum(0)]
    if extra is not None:
        g = (p @ params[-2].T)[:, :pairs*12].reshape(n, pairs, 12)*.5
        da = np.zeros_like(a)
        da[:, :2*pairs:2] = da[:, 1:2*pairs:2] = g
        da = (da*(a>0)).reshape(-1, 12)
        grads = [flat.T @ da, da.sum(0)] + grads
    return loss, grads


def fit(data, model, seed, train, val, test, y):
    x, extra = prepare(data, model, train)
    rng = np.random.default_rng(seed)
    params = initialize(x, extra, rng)
    m, v = [list(map(np.zeros_like, params)) for _ in range(2)]
    def run(idx, update=False):
        return step(params, x[idx], None if extra is None else extra[idx], y[idx] if update else None)
    best, t, history = -1, 0, []
    for epoch in range(1, 26):
        order = rng.permutation(train)
        total = 0
        for pos in range(0, len(order), 128):
            idx = order[pos:pos+128]
            loss, grads = run(idx, True)
            total += float(loss)*len(idx)
            t += 1
            for j, g in enumerate(grads):
                m[j] = .9*m[j]+.1*g
                v[j] = .999*v[j]+.001*g*g
                params[j] -= .003*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        score = float(np.mean(run(val)==y[val]))
        history.append([epoch, total/len(train), score])
        if score > best:
            best, saved, chosen = score, copy.deepcopy(params), epoch
    params = saved
    pred = run(test)
    cm = np.bincount(5*y[test]+pred, minlength=25).reshape(5,5)
    f1 = 2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
    return pred, dict(epoch=chosen, val=best, accuracy=float(cm.trace()/cm.sum()),
                      macro_f1=float(f1.mean()), cm=cm.tolist(), history=history)


def main():
    OUT.mkdir(exist_ok=True)
    data = dict(np.load("data.npz"))
    rows = data["rows"]
    train, val, test = [np.where(rows[:,2]==s)[0] for s in ("train","val","test")]
    assert list(map(len, (train,val,test))) == [7500,2500,5000]
    assert len(set(rows[:,0])) == 3000
    y = rows[:,4].astype(int)
    summary = {}
    with open(OUT/"predictions.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file","speaker","level","true","model","seed","pred"])
        for model in MODELS:
            for seed in [7, 17, 27]:
                pred, info = fit(data, model, seed, train, val, test, y)
                summary[f"{model}_{seed}"] = info
                print(model, seed, info["epoch"], info["val"], info["accuracy"], info["macro_f1"], flush=True)
                writer.writerows((r[0],r[1],r[3],r[4],model,seed,p) for r,p in zip(rows[test],pred))
    (OUT/"metrics.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
