"""
Organ location for capsule videos: stomach -> small intestine -> colon.

Step 1 (no training): BiomedCLIP text prompts ("an endoscopy image of the stomach", ...).
Step 2 (a few minutes): a small linear head on frozen BiomedCLIP image features, trained on labelled Galar videos.
Both are cleaned up with a one-way HMM (the capsule never goes back), which gives two landmarks:
  pylorus         = first small-intestine frame
  ileocecal valve = first colon frame
and lets the report give each finding as "% of small-bowel transit".

Usage (capsule env, from the app folder):
  python organ_location.py "../sample videos/galar_61.mp4" "../sample videos/galar_61_labels.csv" \
                           "../sample videos/galar_64.mp4" "../sample videos/galar_64_labels.csv"
Each video is scored zero-shot; with 2+ videos a head is also trained leave-one-video-out and saved to
organ_head.json (used by the app later).
"""
import json, os, sys, time
import numpy as np, pandas as pd

ORGANS = ['stomach', 'small_intestine', 'colon']
PROMPTS = {
    'stomach': ['a capsule endoscopy image of the stomach', 'gastric mucosa with rugal folds seen by capsule endoscopy'],
    'small_intestine': ['a capsule endoscopy image of the small intestine', 'small bowel mucosa with villi seen by capsule endoscopy'],
    'colon': ['a capsule endoscopy image of the colon', 'colonic mucosa with stool and haustral folds seen by capsule endoscopy'],
}
STEP = 25          # analyse every 25th video frame
HERE = os.path.dirname(os.path.abspath(__file__))


def load_clip():
    import torch
    from open_clip import create_model_from_pretrained, get_tokenizer
    name = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    model, preprocess = create_model_from_pretrained(name)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(dev).eval()
    tok = get_tokenizer(name)
    with torch.no_grad():
        T = []
        for o in ORGANS:
            t = model.encode_text(tok(PROMPTS[o]).to(dev)).float()
            t = t / t.norm(dim=-1, keepdim=True); t = t.mean(0); T.append(t / t.norm())
        T = torch.stack(T)
    return model, preprocess, T, dev


def embed_video(path, model, preprocess, dev):
    import cv2, torch
    from PIL import Image
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); idx, feats, batch = [], [], []
    t0 = time.time(); i = 0
    while True:
        ok = cap.grab()
        if not ok: break
        if i % STEP == 0:
            ok, fr = cap.retrieve()
            if ok:
                batch.append(preprocess(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))); idx.append(i)
            if len(batch) == 128:
                feats.append(_enc(batch, model, dev)); batch = []
                print(f'\r  {os.path.basename(path)}: {i / max(n, 1):.0%}', end='', flush=True)
        i += 1
    if batch: feats.append(_enc(batch, model, dev))
    print(f'\r  {os.path.basename(path)}: {len(idx)} frames embedded in {time.time() - t0:.0f}s')
    return np.array(idx), np.concatenate(feats), max(n, i)


def _enc(batch, model, dev):
    import torch
    with torch.no_grad(), torch.autocast('cuda', enabled=dev == 'cuda'):
        f = model.encode_image(torch.stack(batch).to(dev)).float()
    return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()


def truth_for(csv_path, vid_idx, n_vid):
    d = pd.read_csv(csv_path)
    if 'frame' in d: d = d.sort_values('frame', kind='stable').reset_index(drop=True)
    cols = {'stomach': 'stomach', 'small_intestine': 'small intestine', 'colon': 'colon'}
    lab = np.full(len(d), -1)
    for k, o in enumerate(ORGANS):
        if cols[o] in d: lab[d[cols[o]].fillna(0).astype(float).values > 0] = k
    li = np.minimum((vid_idx * len(d) / n_vid).astype(int), len(d) - 1)   # video frame -> label frame
    return lab[li]


def galar_training_set(root, label_dir, model, preprocess, dev, max_per_video=600):
    """Frames in galar_256/<class>/g<vv>_<frame>.jpg + Galar label CSVs -> (features, organ index)."""
    import glob, re
    from PIL import Image
    csvs = {int(os.path.basename(p)[:-4]): p for p in glob.glob(os.path.join(label_dir, '**', '*.csv'), recursive=True)
            if re.fullmatch(r'\d+', os.path.basename(p)[:-4])}
    organ_of = {}
    for v, p in csvs.items():
        d = pd.read_csv(p); fr = d['frame'] if 'frame' in d else d.index
        lab = np.full(len(d), -1)
        for k, (o, col) in enumerate([('stomach', 'stomach'), ('small_intestine', 'small intestine'), ('colon', 'colon')]):
            if col in d: lab[d[col].fillna(0).astype(float).values > 0] = k
        organ_of[v] = dict(zip(pd.to_numeric(fr, errors='coerce').fillna(-1).astype(int), lab))
    items = []
    for f in glob.glob(os.path.join(root, '*', 'g*_*.jpg')):
        m = re.match(r'g(\d+)_(\d+)\.jpg$', os.path.basename(f))
        if m and int(m[1]) in organ_of:
            y = organ_of[int(m[1])].get(int(m[2]), -1)
            if y >= 0: items.append((int(m[1]), f, y))
    rng = np.random.default_rng(0); rng.shuffle(items); keep, per = [], {}
    for v, f, y in items:                                  # cap frames per video so no video dominates
        if per.get((v, y), 0) < max_per_video // 3: keep.append((f, y)); per[(v, y)] = per.get((v, y), 0) + 1
    print(f'  Galar training frames: {len(keep)} from {len({v for v, _ in per})} videos, per organ',
          np.bincount([y for _, y in keep], minlength=3).tolist())
    feats = []
    for i in range(0, len(keep), 128):
        feats.append(_enc([preprocess(Image.open(f).convert('RGB')) for f, _ in keep[i:i + 128]], model, dev))
        print(f'\r  embedding {i / max(len(keep), 1):.0%}', end='', flush=True)
    print()
    return np.concatenate(feats), np.array([y for _, y in keep])


def one_way_hmm(P, p_move=1e-3):
    """Viterbi with states in fixed order: stay, or step to the next organ."""
    L = np.log(np.clip(P, 1e-9, 1)); T, K = L.shape
    stay, move = np.log(1 - p_move), np.log(p_move)
    D = np.full((T, K), -np.inf); B = np.zeros((T, K), int); D[0] = L[0] + np.log([0.98, 0.015, 0.005])
    for t in range(1, T):
        for k in range(K):
            a = D[t - 1, k] + stay; b = D[t - 1, k - 1] + move if k else -np.inf
            D[t, k], B[t, k] = (a, k) if a >= b else (b, k - 1)
            D[t, k] += L[t, k]
    s = np.zeros(T, int); s[-1] = D[-1].argmax()
    for t in range(T - 1, 0, -1): s[t - 1] = B[t, s[t]]
    return s


def boundaries(states):
    return {name: (int(np.argmax(states >= k)) if (states >= k).any() else None) for k, name in [(1, 'pylorus'), (2, 'ileocecal_valve')]}


def report(name, P, y, vid_idx, n_vid):
    m = y >= 0
    raw = P.argmax(1); hmm = one_way_hmm(P)
    bt, bp = boundaries(np.maximum.accumulate(np.where(m, y, 0))), boundaries(hmm)
    print(f'  {name}: frame accuracy raw {np.mean(raw[m] == y[m]):.1%}, after one-way HMM {np.mean(hmm[m] == y[m]):.1%}')
    for k in ['pylorus', 'ileocecal_valve']:
        if bt[k] is None or bp[k] is None:
            f = lambda x: 'none' if x is None else f'{vid_idx[x] / n_vid:.1%} of video'
            print(f'    {k:16s} true {f(bt[k])}  predicted {f(bp[k])}'); continue
        err = (vid_idx[bp[k]] - vid_idx[bt[k]]) / n_vid
        print(f'    {k:16s} true at {vid_idx[bt[k]] / n_vid:6.1%} of video, predicted {vid_idx[bp[k]] / n_vid:6.1%}  (error {err:+.1%} of video)')
    return float(np.mean(hmm[m] == y[m]))


def train_head(X, y, epochs=300, lr=0.5, wd=1e-4):
    W = np.zeros((X.shape[1], len(ORGANS))); b = np.zeros(len(ORGANS))
    cnt = np.bincount(y, minlength=len(ORGANS)).astype(float); w = (cnt.sum() / np.maximum(cnt, 1))[y]; w /= w.mean()
    Y = np.eye(len(ORGANS))[y]
    for _ in range(epochs):
        Z = X @ W * 10 + b; Z -= Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True)
        G = (P - Y) * w[:, None] / len(X)
        W -= lr * (10 * X.T @ G + wd * W); b -= lr * G.sum(0)
    return W, b


def head_probs(X, W, b):
    Z = X @ W * 10 + b; Z -= Z.max(1, keepdims=True); P = np.exp(Z); return P / P.sum(1, keepdims=True)


def main():
    args = sys.argv[1:]
    galar = None
    if args[:1] == ['--galar']:
        galar, args = (args[1], args[2]), args[3:]
    if len(args) < 2 or len(args) % 2:
        print(__doc__); return 1
    pairs = list(zip(args[::2], args[1::2]))
    print('loading BiomedCLIP ...')
    model, preprocess, T, dev = load_clip()
    T = T.cpu().numpy(); vids = []
    for v, c in pairs:
        idx, X, n = embed_video(v, model, preprocess, dev)
        vids.append((os.path.basename(v), idx, X, n, truth_for(c, idx, n)))

    print('\n=== Step 1: zero-shot text prompts (no training) ===')
    zs = []
    for name, idx, X, n, y in vids:
        S = X @ T.T * 100; S -= S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True)
        zs.append(report(name, P, y, idx, n))

    if galar:
        print('\n=== Step 2: head trained on Galar frames from OTHER videos (galar_256), tested on these videos ===')
        Xg, yg = galar_training_set(galar[0], galar[1], model, preprocess, dev)
        W, b = train_head(Xg, yg)
        hd = [report(name, head_probs(X, W, b), y, idx, n) for name, idx, X, n, y in vids]
        out = os.path.join(HERE, 'organ_head.json')
        json.dump({'organs': ORGANS, 'W': W.tolist(), 'b': b.tolist(), 'scale': 10, 'trained_on': 'galar_256',
                   'zero_shot_acc': zs, 'head_acc_on_test_videos': hd}, open(out, 'w'))
        print(f'\nsaved {out}')
        print(f'mean accuracy after HMM: zero-shot {np.mean(zs):.1%}  vs  head {np.mean(hd):.1%}')
    elif len(vids) >= 2:
        print('\n=== Step 2: small head on frozen features, trained on the OTHER video(s) ===')
        hd = []
        for i, (name, idx, X, n, y) in enumerate(vids):
            tr = [(v[2], v[4]) for j, v in enumerate(vids) if j != i]
            Xt = np.concatenate([a[b >= 0] for a, b in tr]); yt = np.concatenate([b[b >= 0] for a, b in tr])
            W, b = train_head(Xt, yt)
            hd.append(report(name, head_probs(X, W, b), y, idx, n))
        Xa = np.concatenate([v[2][v[4] >= 0] for v in vids]); ya = np.concatenate([v[4][v[4] >= 0] for v in vids])
        W, b = train_head(Xa, ya)
        out = os.path.join(HERE, 'organ_head.json')
        json.dump({'organs': ORGANS, 'W': W.tolist(), 'b': b.tolist(), 'scale': 10,
                   'trained_on': [v[0] for v in vids], 'zero_shot_acc': zs, 'head_acc_leave_one_out': hd}, open(out, 'w'))
        print(f'\nsaved {out} (head trained on all {len(vids)} videos)')
        print(f'mean accuracy after HMM: zero-shot {np.mean(zs):.1%}  vs  head {np.mean(hd):.1%}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
