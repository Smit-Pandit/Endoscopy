# ===== Cell 1 =====
%pip install -q open_clip_torch==2.23.0 transformers==4.35.2 scikit-learn pandas matplotlib openpyxl einops gdown

# ===== Cell 2 =====
import os, sys
try:
    from google.colab import drive; drive.mount('/content/drive'); IN_COLAB = True
except ImportError:
    IN_COLAB = False

# ---------------- CONFIG ----------------
BACKBONE = 'endofm'   # 'biomedclip' or 'endofm' (Endo-FM, pretrained on endoscopy video)
if IN_COLAB:
    BASE    = '/content/drive/MyDrive/capsule'
    LOCAL   = '/content/cv2024'                               # unzipped here (fast local disk)
    OUT_DIR = f'{BASE}/runs/cv2024_galar_{BACKBONE}'
else:                                                         # running on your own PC
    PROJECT = r'C:\AI\ULCER CLAUDE'
    BASE    = os.path.join(PROJECT, 'data')                   # put galar_256 (and optionally cv2024_raw zips) here
    LOCAL   = os.path.join(BASE, 'cv2024')
    OUT_DIR = os.path.join(PROJECT, f'cv2024_galar_{BACKBONE}')  # the app can point model_dir here
    APP_DIR = os.path.join(PROJECT, 'app')                    # holds the endofm/ model code
CACHE = os.path.join(BASE, 'cv2024_raw')
ENDOFM_WEIGHTS = os.path.join(BASE, 'endo_fm.pth')            # downloaded automatically if missing (~1 GB)                      # Capsule Vision zips, downloaded once

# Galar frames prepared by optional/00_prepare_galar.ipynb (skipped if the folder doesn't exist)
USE_GALAR  = True
GALAR_ROOT = os.path.join(BASE, 'galar_256')
GALAR_SKIP = ['ulcer', 'erosion', 'bleeding', 'angiectasia']   # Galar labels whole segments: these classes added false alarms on real videos
GALAR_TEST_FRAC = 0.2     # share of Galar VIDEOS held out for testing (the rest: 85% train, 15% val)

# Model classes (keep 'normal' first)
USE_LYMPHANGIECTASIA = False
CLASSES = ['normal', 'polyp', 'ulcer', 'erosion', 'bleeding', 'angiectasia'] + (['lymphangiectasia'] if USE_LYMPHANGIECTASIA else [])

# Dataset class folder -> model class. Folders not listed (worms, erythema, ...) are ignored.
LABEL_MAP = {'normal': 'normal', 'polyp': 'polyp', 'ulcer': 'ulcer', 'erosion': 'erosion', 'bleeding': 'bleeding',
             'angioectasia': 'angiectasia', 'angiectasia': 'angiectasia'}
if USE_LYMPHANGIECTASIA: LABEL_MAP['lymphangiectasia'] = 'lymphangiectasia'
MERGE_EROSION_INTO_ULCER = True    # True = one 'ulcer' class covering ulcers and erosions

MAX_NORMAL_TRAIN = 20000  # cap 'normal' in training only (it has ~28k); val/test stay untouched
BATCH_SIZE      = 64
NUM_WORKERS     = 2 if IN_COLAB else 0   # 0 on Windows: notebook workers can't start there
PROBE_EPOCHS    = 5
FINETUNE_EPOCHS = 10
UNFREEZE_BLOCKS = 4       # last N ViT blocks trained in stage 2
SEED            = 42
SKIP_TRAINING   = False   # True = load the saved best.pt instead of training again
# ----------------------------------------
if MERGE_EROSION_INTO_ULCER:
    LABEL_MAP['erosion'] = 'ulcer'; CLASSES = [c for c in CLASSES if c != 'erosion']
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
import torch
if not torch.cuda.is_available():
    raise SystemExit('No GPU found by PyTorch. Install the CUDA build: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124')
print('GPU:', torch.cuda.get_device_name(0), f'({torch.cuda.get_device_properties(0).total_memory/1e9:.0f} GB)')

# ===== Cell 3 =====
# ---- Download Capsule Vision 2024 (figshare) ----
import subprocess, zipfile
FILES = {
    'trainval.zip': 'https://ndownloader.figshare.com/files/48018562',   # Dataset.zip (training + validation)
    'test.zip':     'https://ndownloader.figshare.com/files/50650962',   # test set, one folder per class
}
for name, url in FILES.items():
    dst = f'{CACHE}/{name}'
    if not os.path.exists(dst) or os.path.getsize(dst) < 1_000_000:
        print('downloading', name)
        import urllib.request, time
        t0 = [time.time()]
        def hook(n, bs, total):
            if time.time() - t0[0] > 10 or n * bs >= total:
                t0[0] = time.time(); print(f'   {n * bs / 1e9:.2f} / {total / 1e9:.2f} GB', flush=True)
        op = urllib.request.build_opener(); op.addheaders = [('User-Agent', 'Mozilla/5.0')]; urllib.request.install_opener(op)
        urllib.request.urlretrieve(url, dst + '.part', hook)
        os.replace(dst + '.part', dst)
    out = f'{LOCAL}/{name[:-4]}'
    if not os.path.isdir(out):
        print('unzipping', name); zipfile.ZipFile(dst).extractall(out)
print('done')

# ===== Cell 4 =====
# ---- Index images: class and split come from the folder names ----
import re, random, numpy as np, pandas as pd
random.seed(SEED); np.random.seed(SEED)
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')
norm = lambda s: re.sub(r'[\s_\-]+', ' ', s.strip().lower()).strip()
lmap = {norm(k): v for k, v in LABEL_MAP.items()}
SOURCES = {'kvasir', 'see ai', 'kid', 'aiims'}

rows, unmatched = [], {}
for top in ['trainval', 'test']:
    for root, _, files in os.walk(f'{LOCAL}/{top}'):
        imgs = [f for f in files if f.lower().endswith(IMG_EXT)]
        if not imgs: continue
        parts = [norm(p) for p in os.path.relpath(root, LOCAL).split(os.sep)]
        cls = next((lmap[p] for p in parts if p in lmap), None)
        if cls is None:
            unmatched[root] = len(imgs); continue
        if top == 'test': split = 'test'
        elif any('valid' in p for p in parts): split = 'val'
        elif any('train' in p for p in parts): split = 'train'
        else: unmatched[root] = len(imgs); continue
        src = next((p for p in parts if p in SOURCES), 'unknown')
        rows += [{'path': os.path.join(root, f), 'label': cls, 'split': split, 'source': src, 'video': None} for f in imgs]

df = pd.DataFrame(rows)
assert len(df), 'No images matched. Folders seen: ' + str(list(unmatched)[:10])

# ---- Galar: class folders, files named g<video>_<frame>.jpg; split by VIDEO ----
if USE_GALAR and not os.path.isdir(GALAR_ROOT):
    print(f'WARNING: Galar folder not found at {GALAR_ROOT}. Training WITHOUT Galar. Stop now if you want it.')
if USE_GALAR and os.path.isdir(GALAR_ROOT):
    g_rows = []
    for folder in sorted(os.listdir(GALAR_ROOT)):
        cls = lmap.get(norm(folder))
        p = os.path.join(GALAR_ROOT, folder)
        if cls is None or not os.path.isdir(p) or norm(folder) in GALAR_SKIP: continue
        for f in os.listdir(p):
            if f.lower().endswith(IMG_EXT):
                g_rows.append({'path': os.path.join(p, f), 'label': cls, 'source': 'galar', 'video': f.split('_')[0]})
    g = pd.DataFrame(g_rows)
    if len(g):
        vids = g.groupby('video').label.agg(lambda s: s[s != 'normal'].mode().iat[0] if (s != 'normal').any() else 'normal')
        rng = np.random.default_rng(SEED); split_of = {}
        for lab, vs in vids.groupby(vids):           # spread each lesion's videos over test / val / train
            vs = list(vs.index); rng.shuffle(vs)
            n_te = max(1, round(len(vs) * GALAR_TEST_FRAC)) if len(vs) >= 3 else 0
            n_va = max(1, round(len(vs) * 0.15)) if len(vs) >= 4 else 0
            for i, v in enumerate(vs): split_of[v] = 'test' if i < n_te else 'val' if i < n_te + n_va else 'train'
        g['split'] = g.video.map(split_of)
        df = pd.concat([df, g], ignore_index=True)
        print(f'Galar: {len(g)} frames from {g.video.nunique()} videos;',
              'test videos:', sorted(v for v, s in split_of.items() if s == 'test'))
else:
    print('Galar not used (folder not found or USE_GALAR = False)')
print('ignored folders (not in LABEL_MAP):', sorted({os.path.basename(r) for r in unmatched})[:20])

# cap 'normal' in training
tr_norm = df[(df.split == 'train') & (df.label == 'normal')]   # cap normal in training
if len(tr_norm) > MAX_NORMAL_TRAIN:
    df = df.drop(tr_norm.sample(len(tr_norm) - MAX_NORMAL_TRAIN, random_state=SEED).index).reset_index(drop=True)

CLASSES = [c for c in CLASSES if c in set(df.label)]
df['y'] = df.label.map({c: i for i, c in enumerate(CLASSES)})
print('Classes used:', CLASSES)
print(pd.crosstab(df.label, df.split))
print('\ntraining frames by source:'); print(pd.crosstab(df[df.split == 'train'].label, df[df.split == 'train'].source))
print('\ntest frames by source:'); print(pd.crosstab(df[df.split == 'test'].label, df[df.split == 'test'].source))
missing = [(c, s) for c in CLASSES for s in ['train', 'val', 'test'] if ((df.label == c) & (df.split == s)).sum() == 0]
if missing: print('WARNING: class missing from a split:', missing)
df.to_csv(f'{OUT_DIR}/split.csv', index=False)

# ===== Cell 5 =====
import json, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
from PIL import Image
from open_clip import create_model_from_pretrained, get_tokenizer

device = 'cuda' if torch.cuda.is_available() else 'cpu'
HF_ID = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
if BACKBONE == 'endofm':
    sys.path.insert(0, APP_DIR if not IN_COLAB else '/content/app')
    from endofm import EndoFMImage, download_weights, IMAGENET_MEAN, IMAGENET_STD
    backbone = EndoFMImage(download_weights(ENDOFM_WEIGHTS)).to(device)
    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
else:
    clip_model, preprocess = create_model_from_pretrained(HF_ID)
    tokenizer = get_tokenizer(HF_ID)
    clip_model = clip_model.to(device)
    normalize = [t for t in preprocess.transforms if isinstance(t, T.Normalize)][0]

# Capsule frames have no fixed orientation, so rotations and flips are safe.
train_tf = T.Compose([
    T.RandomResizedCrop(224, scale=(0.7, 1.0)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(90),
    T.ColorJitter(0.15, 0.15, 0.1, 0.02),
    T.ToTensor(), normalize])
eval_tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), normalize])

class Frames(Dataset):
    def __init__(self, d, tf): self.d, self.tf = d.reset_index(drop=True), tf
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        r = self.d.iloc[i]
        return self.tf(Image.open(r.path).convert('RGB')), int(r.y)

tr_df, va_df, te_df = (df[df.split == s] for s in ['train', 'val', 'test'])
counts = np.bincount(tr_df.y, minlength=len(CLASSES)).astype(float)
sample_w = (1.0 / np.sqrt(np.maximum(counts, 1)))[tr_df.y.values]   # soft balancing
sampler = WeightedRandomSampler(torch.tensor(sample_w, dtype=torch.double), len(tr_df), replacement=True)

dl_kw = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
train_dl = DataLoader(Frames(tr_df, train_tf), sampler=sampler, drop_last=True, **dl_kw)
val_dl   = DataLoader(Frames(va_df, eval_tf), shuffle=False, **dl_kw)
test_dl  = DataLoader(Frames(te_df, eval_tf), shuffle=False, **dl_kw)
print(len(tr_df), len(va_df), len(te_df))

# ===== Cell 6 =====
# Class prompts: used to initialise the head from BiomedCLIP's text space (a zero-shot starting point).
PROMPTS = {
    'normal':   'a capsule endoscopy image of normal clean small bowel mucosa',
    'polyp':    'a capsule endoscopy image of a polyp',
    'ulcer':    'a capsule endoscopy image of an ulcer with fibrin',
    'colitis':  'a capsule endoscopy image of colitis with inflamed mucosa',
    'bleeding': 'a capsule endoscopy image of fresh blood in the bowel',
    'erosion':  'a capsule endoscopy image of a mucosal erosion',
    'esophagitis':    'a capsule endoscopy image of esophagitis',
    'gastric_cancer': 'a capsule endoscopy image of gastric cancer',
    'angiectasia':    'a capsule endoscopy image of angiectasia, a small red vascular lesion',
    'lymphangiectasia': 'a capsule endoscopy image of lymphangiectasia with white spots on the villi',
}

class BiomedCLIPClassifier(nn.Module):
    def __init__(self, clip, classes):
        super().__init__()
        self.visual = clip.visual
        with torch.no_grad():
            tok = tokenizer([PROMPTS.get(c, f'a capsule endoscopy image of {c}') for c in classes],
                            context_length=256).to(device)
            txt = F.normalize(clip.encode_text(tok), dim=-1)
        self.head = nn.Linear(txt.shape[1], len(classes))
        with torch.no_grad():
            self.head.weight.copy_(txt * clip.logit_scale.exp().clamp(max=100) / 10)
            self.head.bias.zero_()
    def forward(self, x):
        return self.head(F.normalize(self.visual(x), dim=-1) * 10)

class EndoFMClassifier(nn.Module):
    # same shape as the BiomedCLIP classifier (normalised feature x10 -> linear head); no text, so a plain head init
    def __init__(self, visual, classes):
        super().__init__(); self.visual = visual; self.head = nn.Linear(768, len(classes))
    def forward(self, x):
        return self.head(F.normalize(self.visual(x), dim=-1) * 10)

if BACKBONE == 'endofm':
    model = EndoFMClassifier(backbone, CLASSES).to(device)
else:
    model = BiomedCLIPClassifier(clip_model, CLASSES).to(device)
    if hasattr(clip_model, 'text'): del clip_model.text  # text tower no longer needed, frees memory

def set_stage(stage):
    for p in model.visual.parameters(): p.requires_grad = False
    if stage == 'finetune':
        trunk = getattr(model.visual, 'trunk', None)
        if trunk is not None and hasattr(trunk, 'blocks'):
            for b in trunk.blocks[-UNFREEZE_BLOCKS:]:
                for p in b.parameters(): p.requires_grad = True
            for name in ['norm', 'fc_norm']:
                m = getattr(trunk, name, None)
                if isinstance(m, nn.Module):
                    for p in m.parameters(): p.requires_grad = True
            if hasattr(model.visual, 'head'):
                for p in model.visual.head.parameters(): p.requires_grad = True
        else:
            for p in model.visual.parameters(): p.requires_grad = True
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'{stage}: {n/1e6:.2f}M trainable params')

# ===== Cell 7 =====
from sklearn.metrics import f1_score, classification_report, confusion_matrix

@torch.no_grad()
def evaluate(dl):
    model.eval(); P, Y = [], []
    for x, y in dl:
        with torch.autocast('cuda', dtype=torch.float16, enabled=device=='cuda'):
            P.append(model(x.to(device, non_blocking=True)).float().softmax(-1).cpu())
        Y.append(y)
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    return P, Y, f1_score(Y, P.argmax(1), average='macro')

def train_stage(stage, epochs, lr_head, lr_backbone):
    set_stage(stage)
    groups = [{'params': model.head.parameters(), 'lr': lr_head}]
    bb = [p for p in model.visual.parameters() if p.requires_grad]
    if bb: groups.append({'params': bb, 'lr': lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g['lr'] for g in groups],
                                                total_steps=epochs*len(train_dl), pct_start=0.1)
    scaler = torch.amp.GradScaler('cuda', enabled=device=='cuda')
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    best = -1
    for ep in range(epochs):
        model.train(); tot = 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast('cuda', dtype=torch.float16, enabled=device=='cuda'):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        _, _, f1 = evaluate(val_dl)
        print(f'[{stage}] epoch {ep+1}/{epochs}  loss {tot/len(train_dl):.4f}  val macro-F1 {f1:.4f}')
        if f1 > best:
            best = f1
            torch.save({'state_dict': model.state_dict(), 'classes': CLASSES, 'backbone': BACKBONE}, f'{OUT_DIR}/best.pt')
    print(f'best val macro-F1 ({stage}): {best:.4f}')
    model.load_state_dict(torch.load(f'{OUT_DIR}/best.pt')['state_dict'])

# ===== Cell 8 =====
if SKIP_TRAINING and os.path.exists(f'{OUT_DIR}/best.pt'):
    ck = torch.load(f'{OUT_DIR}/best.pt', map_location=device)
    assert ck['classes'] == CLASSES, f"saved model classes {ck['classes']} != {CLASSES}"
    model.load_state_dict(ck['state_dict']); print('loaded saved model, training skipped')
else:
    P, Y, f1 = evaluate(val_dl)
    print(f'Zero-shot-initialised head, val macro-F1: {f1:.4f}')
    train_stage('probe',    PROBE_EPOCHS,    lr_head=1e-3, lr_backbone=0)
    train_stage('finetune', FINETUNE_EPOCHS, lr_head=1e-4, lr_backbone=2e-5)

# ===== Cell 9 =====
import matplotlib.pyplot as plt
P, Y, f1 = evaluate(test_dl)
print(f'TEST macro-F1: {f1:.4f}\n')
print(classification_report(Y, P.argmax(1), labels=range(len(CLASSES)), target_names=CLASSES, digits=3, zero_division=0))
src = te_df.source.values
for sname in (sorted(set(src)) if len(set(src)) > 1 else []):
    m = src == sname
    if m.sum():
        print(f'--- test frames from {sname} only ({m.sum()}) ---')
        print(classification_report(Y[m], P[m].argmax(1), labels=range(len(CLASSES)), target_names=CLASSES, digits=3, zero_division=0))

cm = confusion_matrix(Y, P.argmax(1), labels=range(len(CLASSES)), normalize='true')
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha='right'); ax.set_yticks(range(len(CLASSES)), CLASSES)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, f'{cm[i,j]:.2f}', ha='center', va='center', color='white' if cm[i,j] > .5 else 'black', fontsize=8)
ax.set_xlabel('predicted'); ax.set_ylabel('true'); plt.colorbar(im); plt.tight_layout()
plt.savefig(f'{OUT_DIR}/confusion_test.png', dpi=150); plt.show()

# per-frame probabilities: input for the HMM step
out = te_df.reset_index(drop=True)[['path', 'video', 'label']].copy()
for i, c in enumerate(CLASSES): out[f'p_{c}'] = P[:, i]
out.to_csv(f'{OUT_DIR}/test_frame_probs.csv', index=False)
print('saved to', OUT_DIR)

# ===== Cell 10 =====
from sklearn.metrics import roc_auc_score
Pv, Yv, _ = evaluate(val_dl)
Pt, Yt, _ = evaluate(test_dl)
print('test AUC per class:', {c: round(roc_auc_score(Yt == i, Pt[:, i]), 3) for i, c in enumerate(CLASSES) if 0 < (Yt == i).sum() < len(Yt)})

logit = lambda P: np.log(np.clip(P, 1e-8, 1))
mf1 = lambda P, Y, b: f1_score(Y, (logit(P) + b).argmax(1), average='macro')
bias, grid = np.zeros(len(CLASSES)), np.linspace(-5, 5, 41)
for _ in range(3):                                   # coordinate search, 'normal' stays at 0
    for k in range(1, len(CLASSES)):
        bias[k] = max(grid, key=lambda g: mf1(Pv, Yv, np.r_[bias[:k], g, bias[k+1:]]))
print('class offsets:', {c: round(float(b), 2) for c, b in zip(CLASSES, bias)})
print(f'val  macro-F1: raw {mf1(Pv, Yv, 0):.4f} -> calibrated {mf1(Pv, Yv, bias):.4f}')
print(f'TEST macro-F1: raw {mf1(Pt, Yt, 0):.4f} -> calibrated {mf1(Pt, Yt, bias):.4f}\n')
print(classification_report(Yt, (logit(Pt) + bias).argmax(1), labels=range(len(CLASSES)), target_names=CLASSES, digits=3, zero_division=0))
print(pd.DataFrame(confusion_matrix(Yt, (logit(Pt) + bias).argmax(1), labels=range(len(CLASSES))),
                   index=[f'true {c}' for c in CLASSES], columns=[f'pred {c}' for c in CLASSES]))

json.dump({'classes': CLASSES, 'bias': bias.tolist()}, open(f'{OUT_DIR}/calibration.json', 'w'))
Pc = torch.tensor(logit(Pt) + bias).softmax(-1).numpy()
out = te_df.reset_index(drop=True)[['path', 'video', 'label']].copy()
for i, c in enumerate(CLASSES): out[f'p_{c}'] = Pc[:, i]
out.to_csv(f'{OUT_DIR}/test_frame_probs_calibrated.csv', index=False)

# ===== Cell 11 =====
TARGET_RECALL = 0.90
MAX_NORMAL_FLAG = 0.02   # tested on full Galar videos: looser thresholds flood the review with false alarms
from sklearn.model_selection import train_test_split
ic, ih = train_test_split(np.arange(len(Yt)), test_size=0.7, stratify=Yt, random_state=0)   # same split as site calibration
thr = {}
for k, c in enumerate(CLASSES):
    if c == 'normal' or (Yt[ic] == k).sum() == 0: continue
    thr[c] = float(np.quantile(Pt[ic][Yt[ic] == k, k], 1 - TARGET_RECALL))
    # cap false alarms on real video: never let a lesion threshold pass more than MAX_NORMAL_FLAG of normal frames
    thr[c] = max(thr[c], float(np.quantile(Pt[ic][Yt[ic] == 0, k], 1 - MAX_NORMAL_FLAG)))
print('thresholds:', {c: round(v, 3) for c, v in thr.items()})

Ph, Yh = Pt[ih], Yt[ih]
ki = [CLASSES.index(c) for c in thr]
flag = (Ph[:, ki] >= np.array(list(thr.values()))).any(1)
les = Yh != CLASSES.index('normal')
print(f'\nOn the held-out 70% of AIIMS test frames:')
for k, c in zip(ki, thr):
    m = Yh == k
    print(f'  {c:9s} recall {(Ph[m, k] >= thr[c]).mean():.1%}   ({m.sum()} frames)')
print(f'  any lesion caught (flagged as any lesion type): {flag[les].mean():.1%}')
print(f'  normal frames flagged (false alarms):          {flag[~les].mean():.1%}')
print(f'  frames a reviewer would look at:               {flag.mean():.1%} of all frames')
json.dump({'target_recall': TARGET_RECALL, 'thresholds': thr}, open(f'{OUT_DIR}/thresholds.json', 'w'))

# ===== Cell 12 =====
@torch.no_grad()
def predict_frames(paths, batch=128):
    model.eval(); res = []
    for i in range(0, len(paths), batch):
        x = torch.stack([eval_tf(Image.open(p).convert('RGB')) for p in paths[i:i+batch]]).to(device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=device=='cuda'):
            res.append(model(x).float().softmax(-1).cpu())
    probs = torch.cat(res).numpy()
    cal = f'{OUT_DIR}/calibration.json'
    if os.path.exists(cal):   # apply the class offsets learned above
        probs = torch.tensor(np.log(np.clip(probs, 1e-8, 1)) + np.array(json.load(open(cal))['bias'])).softmax(-1).numpy()
    return pd.DataFrame(probs, columns=[f'p_{c}' for c in CLASSES]).assign(path=paths)

# example:
# frames = sorted(glob.glob('/content/drive/MyDrive/capsule/video_frames/VID01/*.jpg'))
# predict_frames(frames).to_csv(f'{OUT_DIR}/VID01_probs.csv', index=False)