"""Score URLs or HDFS event sequences with the saved detectors.

python predict.py input.csv output.csv          (input has a column url or events)
python predict.py --url "http://made-up.example/login"
"""
import argparse, json, os, re
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, 'models')


class CharCNN(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size=5)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(128, 1)

    def forward(self, x):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.out(self.drop(h.max(dim=2).values)).squeeze(1)


class LogRNN(nn.Module):
    def __init__(self, E, cell):
        super().__init__()
        self.emb = nn.Embedding(E, 16, padding_idx=0)
        self.rnn = getattr(nn, cell)(16, 64, batch_first=True)
        self.out = nn.Linear(64, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if isinstance(h, tuple):
            h = h[0]
        return self.out(h[-1]).squeeze(1)


def threshold(file, name):
    with open(os.path.join(MODELS, file)) as f:
        return json.load(f)[name]


def encode(rows, stoi, L):
    X = np.zeros((len(rows), L), dtype=np.int64)
    n = np.ones(len(rows), dtype=np.int64)
    for r, s in enumerate(rows):
        ids = [stoi.get(t, 1) for t in s[:L]]
        X[r, :len(ids)] = ids
        n[r] = max(len(ids), 1)
    return torch.from_numpy(X), torch.from_numpy(n)


def score_urls(urls):
    ck = torch.load(os.path.join(MODELS, 'cnn.pt'), map_location='cpu')
    model = CharCNN(len(ck['stoi']) + 2)
    model.load_state_dict(ck['state'])
    model.eval()
    X, _ = encode([list(u) for u in urls], ck['stoi'], ck['L'])
    with torch.no_grad():
        p = torch.cat([torch.sigmoid(model(X[i:i + 1024])) for i in range(0, len(X), 1024)])
    return p.numpy(), threshold('url_thresholds.json', 'cnn')


def score_events(sequences):
    ck = torch.load(os.path.join(MODELS, 'rnn.pt'), map_location='cpu')
    model = LogRNN(len(ck['stoi']) + 2, ck['cell'])
    model.load_state_dict(ck['state'])
    model.eval()
    X, n = encode([re.findall(r'E\d+', str(s)) for s in sequences], ck['stoi'], ck['L'])
    with torch.no_grad():
        p = torch.cat([torch.sigmoid(model(X[i:i + 1024], n[i:i + 1024])) for i in range(0, len(X), 1024)])
    return p.numpy(), threshold('log_thresholds.json', 'rnn')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input', nargs='?')
    ap.add_argument('output', nargs='?')
    ap.add_argument('--url', help='score one URL given as text')
    a = ap.parse_args()
    if a.url:
        p, t = score_urls([a.url])
        print(f'score={p[0]:.4f} threshold={t:.4f} alert={int(p[0] >= t)}')
        return
    if not a.input or not a.output:
        ap.error('give input.csv and output.csv, or --url')
    df = pd.read_csv(a.input)
    if 'url' in df.columns:
        p, t = score_urls(df['url'].astype(str).tolist())
    elif 'events' in df.columns:
        p, t = score_events(df['events'].tolist())
    else:
        raise SystemExit('the CSV needs a column named url or events')
    df['score'] = p.round(6)
    df['alert'] = (p >= t).astype(int)
    df.to_csv(a.output, index=False)
    print(f'{len(df)} rows, {int(df.alert.sum())} alerts, threshold {t:.4f} -> {a.output}')
    print(df.head(10).to_string(max_colwidth=60))


if __name__ == '__main__':
    main()
