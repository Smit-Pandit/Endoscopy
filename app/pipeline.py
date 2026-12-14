"""Capsule video -> candidate lesion regions.

Steps: sample frames (OpenCV) -> BiomedCLIP classifier -> calibration -> HMM smoothing -> candidate regions.
Set CAPSULE_DUMMY_MODEL=1 to run without torch/BiomedCLIP (random probabilities, for testing the app).
"""
import base64, io, json, os, sys, time
import numpy as np
import cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, 'config.json')))

INFO = {
    'ulcer': ('Ulcer / erosion', 'A break in the inner lining of the bowel. Shallow ones are called erosions, deeper ones ulcers. '
              "Common causes include anti-inflammatory painkillers (NSAIDs), Crohn's disease and infections."),
    'erosion': ('Erosion', 'A shallow break in the inner lining of the bowel, smaller and more superficial than an ulcer.'),
    'polyp': ('Polyp', 'A growth arising from the bowel lining. Most are harmless, but some types can change over time, '
              'so polyps are usually assessed further.'),
    'bleeding': ('Blood / bleeding', 'Visible blood in the bowel. It can come from many sources, such as ulcers or abnormal '
                 'blood vessels, and the source is not always visible in the same frames.'),
    'angiectasia': ('Angiectasia (vascular malformation)', 'Small, abnormal, dilated blood vessels in the bowel lining that look like red spots or spider-like patches. '
                    'They are a common cause of hidden bleeding and anaemia, and can often be treated with endoscopic therapy.'),
    'lymphangiectasia': ('Lymphangiectasia', 'Dilated lymph vessels that appear as white spots or patches in the lining. Usually harmless, '
                         'but widespread ones can cause protein loss and should be reviewed in clinical context.'),
    'colitis': ('Colitis / IBD', 'Inflammation of the bowel lining (redness, swelling, loss of the normal vessel pattern, ulceration). '
                "Causes include inflammatory bowel disease (Crohn's disease, ulcerative colitis), infection and medicines. "
                'Added by the reviewer; the model does not detect this directly.'),
    'other': ('Other finding', "A finding outside the model's categories, described in the reviewer note."),
}


def hms(s):
    return f'{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}'


# ----------------------------------------------------------------------------- model
class Model:
    def __init__(self):
        self.dummy = os.environ.get('CAPSULE_DUMMY_MODEL') == '1'
        run_dir = os.path.join(HERE, CFG['model_dir'])
        cal = os.path.join(run_dir, 'calibration.json')
        thr = os.path.join(run_dir, 'thresholds.json')
        if self.dummy:
            self.classes = ['normal', 'polyp', 'ulcer', 'bleeding']
        else:
            import torch, torch.nn as nn, torch.nn.functional as F
            import torchvision.transforms as T
            from open_clip import create_model_from_pretrained
            self.torch = torch
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            ck = torch.load(os.path.join(run_dir, 'best.pt'), map_location='cpu')
            self.classes = ck['classes']
            self.backbone = ck.get('backbone', 'biomedclip')
            if self.backbone == 'endofm':                      # Endo-FM: weights come from best.pt itself
                sys.path.insert(0, HERE)
                from endofm import EndoFMImage, IMAGENET_MEAN, IMAGENET_STD
                visual = EndoFMImage()
            else:
                clip, preprocess = create_model_from_pretrained(
                    'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
                visual = clip.visual

            class Classifier(nn.Module):
                def __init__(s, visual, k, dim):
                    super().__init__(); s.visual = visual; s.head = nn.Linear(dim, k)
                def forward(s, x):
                    f = F.normalize(s.visual(x), dim=-1)
                    return s.head(f * 10), f

            m = Classifier(visual, len(self.classes), ck['state_dict']['head.weight'].shape[1])
            m.load_state_dict(ck['state_dict'])
            self.model = m.to(self.device).eval()
            if self.device == 'cuda':
                self.model = self.model.half()
            if self.backbone == 'endofm':
                self.mean, self.std = np.array(IMAGENET_MEAN, np.float32), np.array(IMAGENET_STD, np.float32)
            else:
                norm = [t for t in preprocess.transforms if isinstance(t, T.Normalize)][0]
                self.mean = np.array(norm.mean, dtype=np.float32)
                self.std = np.array(norm.std, dtype=np.float32)
        K = len(self.classes)
        self.bias = np.zeros(K)
        if os.path.exists(cal):
            self.bias = np.array(json.load(open(cal))['bias'])
        else:
            d = CFG.get('default_calibration', {})
            self.bias = np.array([d.get(c, 0.0) for c in self.classes])
        t = json.load(open(thr))['thresholds'] if os.path.exists(thr) else {}
        self.thr = {c: float(t.get(c, CFG['default_thresholds'].get(c, 0.3))) for c in self.classes if c != 'normal'}
        print(f"model ready: classes={self.classes} device={'dummy' if self.dummy else self.device} "
              f"calibration={'file' if os.path.exists(cal) else 'config default'} "
              f"thresholds={'file' if os.path.exists(thr) else 'config default'} {self.thr}")

    def predict(self, batch_rgb224):
        """batch of uint8 HxWx3 (224x224) -> (raw softmax probs (N, K), unit image embeddings (N, D))"""
        if self.dummy:
            rng = np.random.default_rng(len(batch_rgb224))
            L = rng.normal(0, 1, (len(batch_rgb224), len(self.classes)))
            red = np.array([b[..., 0].mean() - b[..., 1].mean() for b in batch_rgb224]) / 40
            L[:, 2] += red; L[:, 0] += 1.5
            P = np.exp(L)
            E = np.stack([cv2.resize(b, (8, 8)).astype(np.float32).ravel() for b in batch_rgb224])
            E -= E.mean(1, keepdims=True); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
            return P / P.sum(1, keepdims=True), E
        torch = self.torch
        x = (np.stack(batch_rgb224).astype(np.float32) / 255 - self.mean) / self.std
        x = torch.from_numpy(x.transpose(0, 3, 1, 2)).to(self.device)
        if self.device == 'cuda':
            x = x.half()
        with torch.no_grad():
            logits, feats = self.model(x)
            return logits.float().softmax(-1).cpu().numpy(), feats.float().cpu().numpy()


# ----------------------------------------------------------------------------- frames
def center_crop_224(rgb):
    h, w = rgb.shape[:2]; s = 224 / min(h, w)
    im = cv2.resize(rgb, (max(224, round(w * s)), max(224, round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]; y, x = (h - 224) // 2, (w - 224) // 2
    return im[y:y + 224, x:x + 224]


def thumb_b64(rgb, size=300):
    im = Image.fromarray(rgb); im.thumbnail((size, size))
    buf = io.BytesIO(); im.save(buf, 'JPEG', quality=85)
    return base64.b64encode(buf.getvalue()).decode()


# ----------------------------------------------------------------------------- HMM
def hmm_smooth(P, classes):
    from scipy.special import logsumexp
    K = len(classes); n0 = classes.index('normal')
    A = np.zeros((K, K))
    for i in range(K):
        stay = 1 - 1 / (CFG['hmm_mean_run_normal'] if i == n0 else CFG['hmm_mean_run_lesion'])
        others = [j for j in range(K) if j != i]
        if i == n0:
            A[i, others] = (1 - stay) * CFG['hmm_lesion_rate'] / len(others); A[i, i] = 1 - A[i, others].sum()
        else:
            A[i, i] = stay
            w = np.array([5.0 if j == n0 else 1.0 for j in others]); A[i, others] = (1 - stay) * w / w.sum()
    logA, logpi, logB = np.log(A), np.log(np.full(K, 1 / K)), np.log(np.clip(P, 1e-8, 1))
    T = len(logB); D = np.zeros((T, K)); bp = np.zeros((T, K), int); D[0] = logpi + logB[0]
    for t in range(1, T):
        s = D[t - 1][:, None] + logA; bp[t] = s.argmax(0); D[t] = s.max(0) + logB[t]
    path = np.zeros(T, int); path[-1] = D[-1].argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    a = np.zeros((T, K)); b = np.zeros((T, K)); a[0] = logpi + logB[0]
    for t in range(1, T):
        a[t] = logsumexp(a[t - 1][:, None] + logA, axis=0) + logB[t]
    for t in range(T - 2, -1, -1):
        b[t] = logsumexp(logA + logB[t + 1] + b[t + 1], axis=1)
    post = np.exp(a + b - logsumexp(a + b, axis=1, keepdims=True))
    return path, post


# ----------------------------------------------------------------------------- main
def analyse(video_path, model, title, progress=lambda frac, msg: None, every_n=None):
    every_n = every_n or CFG['every_n']
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError('Could not open the video file (unsupported format?)')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    classes = model.classes; K = len(classes); n0 = classes.index('normal')
    lesions = [c for c in classes if c != 'normal']; li = [classes.index(c) for c in lesions]

    probs, embs, frame_no, small, batch, batch_idx = [], [], [], [], [], []
    i = 0; t0 = time.time()
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % every_n == 0:
            ok, bgr = cap.retrieve()
            if ok:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                batch.append(center_crop_224(rgb)); batch_idx.append(i)
                small.append(cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA))
                if len(batch) == CFG['batch_size']:
                    p, e = model.predict(batch); probs.append(p); embs.append(e.astype(np.float16))
                    frame_no += batch_idx; batch, batch_idx = [], []
                    if n_total:
                        el = time.time() - t0; frac = i / n_total
                        eta = el / max(frac, 1e-6) * (1 - frac)
                        progress(0.9 * frac, f'Analysing frames: {i:,} of {n_total:,} ({frac:.0%}), about {eta / 60:.0f} min left')
        i += 1
    if batch:
        p, e = model.predict(batch); probs.append(p); embs.append(e.astype(np.float16)); frame_no += batch_idx
    cap.release()
    if not probs:
        raise RuntimeError('No frames could be read from the video')
    n_total = max(n_total, i)

    progress(0.92, 'Smoothing the timeline (HMM)')
    Praw = np.concatenate(probs); E = np.concatenate(embs).astype(np.float32)
    P = np.exp(np.log(np.clip(Praw, 1e-8, 1)) + model.bias); P /= P.sum(1, keepdims=True)
    hmm, post = hmm_smooth(P, classes)

    progress(0.96, 'Grouping candidate regions')
    sec = np.array(frame_no) / fps
    thr_vec = np.array([model.thr[c] for c in lesions])
    win = CFG['smooth_win']
    kernel = np.ones(win) / win
    S = np.stack([np.convolve(np.pad(Praw[:, k], win // 2, mode='edge'), kernel, 'valid')[:len(Praw)] for k in li], 1)
    flag = (S >= thr_vec).any(1)
    if CFG.get('hmm_can_flag', True):          # also flag regions the HMM calls lesion even below threshold
        flag |= (hmm != n0)
    groups = []
    for t in np.where(flag)[0]:
        if groups and t - groups[-1][-1] <= CFG['gap_frames']:
            groups[-1].append(t)
        else:
            groups.append([t])
    groups = [np.array(g) for g in groups if len(g) >= CFG['min_event_frames']]
    mx = CFG['max_event_frames']
    groups = [g[j:j + mx] for g in groups for j in range(0, len(g), mx)]

    def make_event(segs):
        """segs: list of frame-index arrays belonging to one (possibly merged) candidate"""
        g = np.concatenate(segs)
        span = np.concatenate([np.arange(x[0], x[-1] + 1) for x in segs])
        score = P[np.ix_(g, li)].sum(0) + post[np.ix_(span, li)].sum(0)
        k = li[int(score.argmax())]; c = classes[k]
        second = sorted(((P[g, j].mean(), classes[j]) for j in li if j != k), reverse=True)
        picked = []                                   # best frames, skipping near-identical views
        for t in g[np.argsort(-P[g, k])]:
            if all(float(E[t] @ E[u]) < CFG['thumb_diversity_sim'] for u in picked):
                picked.append(t)
            if len(picked) == CFG['thumbs_per_event']:
                break
        picked = np.sort(picked)
        top = g[np.argsort(-P[g, k])[:5]]
        emb = E[top].mean(0); emb /= np.linalg.norm(emb) + 1e-8
        return {'type': c, 'k': k, 'emb': emb, 'segs': segs,
                'start': hms(sec[g.min()]), 'end': hms(sec[g.max()]),
                'start_sec': float(sec[g.min()]), 'end_sec': float(sec[g.max()]),
                'video_frames': f'{frame_no[g.min()]}-{frame_no[g.max()]}', 'n_frames': int(len(g)),
                'peak': round(float(P[g, k].max()), 3), 'mean': round(float(post[span, k].mean()), 3),
                'other': (f'also possible: {second[0][1]} ({second[0][0]:.0%})' if second and second[0][0] >= 0.2 else ''),
                'segments': [f'{hms(sec[x[0]])}-{hms(sec[x[-1]])}' for x in segs],
                'segment_frames': [[int(frame_no[x[0]]), int(frame_no[x[-1]])] for x in segs],
                'thumbs': [{'img': thumb_b64(small[t]), 't': hms(sec[t]), 'p': round(float(P[t, k]), 3)} for t in picked]}

    events = [make_event([g]) for g in groups]
    n_before = len(events)

    # ---- de-duplicate: same suggested lesion + similar appearance + close in time -> one candidate
    if CFG.get('dedup', True) and len(events) > 1:
        # Greedy, no chaining: the strongest candidate seeds a cluster; a weaker one joins it only if it
        # looks like the SEED, is within dedup_max_gap_sec of the cluster and keeps the cluster short.
        clusters = []
        for i in sorted(range(len(events)), key=lambda i: -events[i]['peak']):
            e = events[i]; home = None
            for c in clusters:
                seed = events[c['seed']]
                if CFG['dedup_same_type_only'] and seed['type'] != e['type']:
                    continue
                lo, hi = min(c['lo'], e['start_sec']), max(c['hi'], e['end_sec'])
                gap = max(e['start_sec'] - c['hi'], c['lo'] - e['end_sec'], 0)
                if (gap <= CFG['dedup_max_gap_sec'] and hi - lo <= CFG['dedup_max_span_sec']
                        and float(seed['emb'] @ e['emb']) >= CFG['dedup_similarity']):
                    home = c; break
            if home is None:
                clusters.append({'seed': i, 'members': [i], 'lo': e['start_sec'], 'hi': e['end_sec']})
            else:
                home['members'].append(i); home['lo'] = min(home['lo'], e['start_sec']); home['hi'] = max(home['hi'], e['end_sec'])
        events = [events[c['seed']] if len(c['members']) == 1 else
                  make_event(sorted([x for i in c['members'] for x in events[i]['segs']], key=lambda x: x[0]))
                  for c in clusters]
    for e in events:
        for x in ('k', 'emb', 'segs'):
            e.pop(x, None)
    events = sorted(events, key=lambda e: -e['peak'])[:CFG['max_events']]
    for n, e in enumerate(sorted(events, key=lambda e: e['start_sec']), 1):
        e['id'] = n
    covered = sum(e['n_frames'] for e in events)
    shown = sum(len(e['thumbs']) for e in events)
    stats = {'frames_analysed': len(frame_no), 'video_frames': n_total, 'fps': round(fps, 2),
             'seconds': round(time.time() - t0, 1), 'thumbnails_to_review': shown,
             'raw_switches': int((np.diff(P.argmax(1)) != 0).sum()), 'hmm_switches': int((np.diff(hmm) != 0).sum()),
             'candidates_before_dedup': n_before, 'candidates_after_dedup': len(events)}
    data = {'video_id': title, 'title': title, 'duration': hms(n_total / fps), 'n_frames_analysed': len(frame_no),
            'flag_share': f'{covered / len(frame_no):.1%}', 'thresholds': model.thr, 'lesions': lesions, 'review_labels': lesions + [c for c in ('erosion', 'angiectasia', 'lymphangiectasia', 'colitis') if c not in lesions] + ['other'],
            'info': INFO, 'events': events, 'stats': stats}
    progress(1.0, f'Done: {len(events)} candidate regions ({n_before} before removing duplicates), {shown} thumbnails to review')
    return data
