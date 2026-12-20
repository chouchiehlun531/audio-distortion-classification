"""Generate paired distortions and extract frame statistics from FSDD."""
import io
import sys
import wave
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

REV = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
LABELS = ["original", "clip", "white", "hum", "lowpass"]
SPLIT = dict(george="train", jackson="train", lucas="train", nicolas="val",
             theo="test", yweweler="test")
SR = 8000
FREQ = np.fft.rfftfreq(256, 1/SR)
edges = 700 * (np.geomspace(1, 1 + 4000/700, 34) - 1)
a, b, c = (v[:, None] for v in (edges[:-2], edges[1:-1], edges[2:]))
MEL = np.maximum(0, np.minimum((FREQ-a)/(b-a), (c-FREQ)/(c-b)))
MEL /= MEL.sum(axis=1, keepdims=True)


def variants(x, level, rng):
    x = x / np.max(np.abs(x))
    rms = np.sqrt(np.mean(x*x))
    limit = [.65, .45, .25][level]
    noise = rng.normal(size=len(x))
    hum = np.sin(2*np.pi*50*np.arange(len(x))/SR + rng.uniform(0, 2*np.pi))
    def mix(z):
        return x + z/np.sqrt(np.mean(z*z))*rms*10**(-[25, 15, 5][level]/20)
    # Eighth-order magnitude response, circular zero-phase filtering.
    f = np.fft.rfftfreq(len(x), 1/SR)
    low = np.fft.irfft(np.fft.rfft(x)/np.sqrt(1+(f/[2800, 2000, 1200][level])**16), n=len(x))
    batch = np.stack([x, x.clip(-limit, limit), mix(noise), mix(hum), low])
    return batch / np.max(abs(batch), axis=1, keepdims=True)


def extract(batch):
    frames = np.lib.stride_tricks.sliding_window_view(batch, 256, axis=1)[:, ::128]
    power = abs(np.fft.rfft(frames*np.hanning(256)))**2
    def stats(p):
        db = 10*np.log10(p+1e-10)
        return np.stack([db.mean(1), db.std(1)], axis=1)
    peak = np.mean(abs(batch) > .999, axis=1)
    crest = 1/np.sqrt(np.mean(batch**2, axis=1))
    return stats(power), stats(power @ MEL.T), np.stack([np.log(peak), crest], axis=1)


def main():
    path = Path(sys.argv[1] if len(sys.argv)>1 else "fsdd.zip")
    if not path.exists():
        urlretrieve("https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/"+REV, path)
    rng = np.random.default_rng(2026)
    rows, fft, mel, time = [], [], [], []
    with zipfile.ZipFile(path) as z:
        assert z.comment.decode() == REV
        for name in sorted(z.namelist()):
            if "/recordings/" not in name or not name.endswith(".wav"):
                continue
            base = Path(name).name
            _, speaker, index = base[:-4].split("_")
            with wave.open(io.BytesIO(z.read(name))) as w:
                assert (w.getframerate(), w.getsampwidth(), w.getnchannels()) == (SR, 2, 1)
                x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float)
            level = int(index) % 3
            batch = variants(x, level, rng)
            p, m, t = extract(batch)
            fft.append(p); mel.append(m); time.append(t)
            rows.extend((base, speaker, SPLIT[speaker], level, i) for i in range(5))
    assert len(rows) == 15000
    np.savez("data.npz", rows=rows, **{k: np.concatenate(v).astype("f")
             for k, v in zip(("fft","mel","time"), (fft,mel,time))})


if __name__ == "__main__":
    main()
