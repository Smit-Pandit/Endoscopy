"""Fine-tuned DINOv3 + TCN engine for the review app (model file made by notebook 08_final_model_kaggle.ipynb).

video -> every n-th frame -> DINOv3 features -> TCN over the whole video -> abnormality score per frame
      -> the most suspicious `review_share` of the video -> clips -> images for the reviewer.

The clips are NOT given a diagnosis. In the 5-fold test on Galar, the first suggested type was right in fewer than half of the clips,
so each clip starts as "Abnormal area" and the likely types are only shown as a hint.
"""
import os, time
import numpy as np
import cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
# report label <- model outputs (highest wins)
TYPES = {'bleeding': ['active_bleeding', 'blood', 'hematin'], 'ulcer': ['ulcer'], 'polyp': ['polyp'], 'erosion': ['erosion'],
         'erythema': ['erythema'], 'angiectasia': ['angiectasia'], 'lymphangiectasia': ['lymphangioectasis'], 'colitis': ['ibd'],
         'cancer': ['cancer'], 'foreign_body': ['foreign_body']}


def model_file(cfg):
    return os.path.normpath(os.path.join(HERE, cfg.get('dinov3_model', '../dinov3_final/final_model.pt')))


def crop224(rgb, size=224):
    """Same geometry and filter as the training frames (notebook 07a)."""
    im = Image.fromarray(rgb); w, h = im.size; s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR); w, h = im.size
    a, b = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((a, b, a + size, b + size)))


class DinoTCN:
    temporal = True
    dummy = False

    def __init__(self, path):
        import torch, torch.nn as nn, torch.nn.functional as F
        try:
            import timm
            ck = torch.load(path, map_location='cpu', weights_only=False)     # our own file, made by notebook 08
            self.bb = timm.create_model(ck['backbone'], pretrained=False, num_classes=0)
        except (ImportError, RuntimeError) as ex:
            raise RuntimeError(f'The new model needs a recent timm. In Anaconda Prompt run:  conda activate capsule  then  pip install "timm>=1.0.20"   ({ex})')
        if ck.get('smoke_test'):
            raise RuntimeError('final_model.pt comes from a smoke test: run notebook 08 again with SMOKE_TEST = False')

        class TCN(nn.Module):                                                   # identical to notebooks 06-08
            def __init__(s, D, K, ch=128, layers=10):
                super().__init__(); s.n = nn.LayerNorm(D); s.inp = nn.Conv1d(D, ch, 1)
                s.dil = nn.ModuleList([nn.Conv1d(ch, ch, 3, padding=2 ** i, dilation=2 ** i) for i in range(layers)])
                s.pw = nn.ModuleList([nn.Conv1d(ch, ch, 1) for _ in range(layers)]); s.out = nn.Conv1d(ch, K, 1)
            def forward(s, x):
                h = s.inp(s.n(x).transpose(1, 2))
                for d, p in zip(s.dil, s.pw):
                    h = h + p(F.relu(d(h)))
                return s.out(h).transpose(1, 2)

        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.img, self.outputs, self.organs, self.step = ck['img'], ck['outputs'], ck['organs'], ck.get('frame_step', 5)
        self.bb.load_state_dict(ck['state']); self.bb = self.bb.float().to(self.device).eval()
        self.tcn = TCN(ck['D'], len(self.outputs) + len(self.organs)); self.tcn.load_state_dict(ck['tcn']); self.tcn = self.tcn.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.classes = ['normal'] + list(TYPES)
        self.thr = {}
        # self-check: this computer must reproduce what the training machine computed
        c = ck['check']; f = self.features(list(c['images'].transpose(0, 2, 3, 1))).astype(np.float32); r = c['features'].astype(np.float32)
        cos = (f * r).sum(1) / np.linalg.norm(f, axis=1) / np.linalg.norm(r, axis=1)
        gap = float(np.abs(self.temporal_scores(c['seq'], raw=True) - c['tcn_out']).max())
        if cos.min() < 0.99 or gap > 0.05:
            raise RuntimeError(f'Model self-check failed (features {cos.min():.3f}, temporal {gap:.3f}): download final_model.pt again or update timm')
        print(f"model ready (DINOv3 + LoRA + TCN, trained on {len(ck['train_videos'])} Galar videos): device={self.device}, self-check passed")

    def features(self, frames):
        """list of uint8 HxWx3 RGB frames, already cropped -> (N, D) float16"""
        torch = self.torch
        x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).to(self.device).float() / 255
        with torch.no_grad(), torch.autocast('cuda', torch.float16, enabled=self.device == 'cuda'):
            t = self.bb.forward_features((x - self.mean) / self.std)
        t = t.float()
        return torch.cat([t[:, 0], t[:, self.bb.num_prefix_tokens:].mean(1)], 1).cpu().numpy().astype(np.float16)

    def temporal_scores(self, feats, raw=False):
        torch = self.torch
        with torch.no_grad():
            out = self.tcn(torch.from_numpy(np.asarray(feats)).to(self.device).float()[None])[0]
        if raw:
            return out.cpu().numpy()
        n = len(self.outputs)
        return torch.sigmoid(out[:, :n]).cpu().numpy(), out[:, n:].softmax(-1).cpu().numpy()


def pick_clips(score, share, gap, max_len):
    """Exactly the top `share` of the frames; flagged runs closer than `gap` samples become one clip. Returns (flag mask, [(start, end)])."""
    s = np.convolve(score, np.ones(3) / 3, 'same'); m = np.zeros(len(s), bool)
    m[np.argsort(-s, kind='stable')[:max(1, round(share * len(s)))]] = True
    clips = []
    for i in np.flatnonzero(m):
        if clips and i - clips[-1][1] <= gap + 1 and i - clips[-1][0] < max_len:
            clips[-1][1] = int(i)
        else:
            clips.append([int(i), int(i)])
    return s, m, clips


def analyse(video_path, model, title, progress, every_n, cfg, hms, thumb_b64, info):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError('Could not open the video file (unsupported format?)')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    feats, frame_no, small, batch = [], [], [], []; bs = cfg.get('dinov3_batch_size', 64); i = 0; t0 = time.time()
    while cap.grab():
        if i % every_n == 0:
            ok, bgr = cap.retrieve()
            if ok:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); batch.append(crop224(rgb, model.img)); frame_no.append(i)
                im = Image.fromarray(rgb); im.thumbnail((300, 300)); small.append(cv2.imencode('.jpg', np.asarray(im)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
                if len(batch) == bs:
                    feats.append(model.features(batch)); batch = []
                    if n_total:
                        frac = min(i / n_total, 1); eta = (time.time() - t0) / max(frac, 1e-6) * (1 - frac)
                        progress(0.9 * frac, f'Analysing frames: {i:,} of {n_total:,} ({frac:.0%}), about {eta / 60:.0f} min left')
        i += 1
    cap.release()
    if batch:
        feats.append(model.features(batch))
    if not feats:
        raise RuntimeError('No frames could be read from the video')
    n_total = max(n_total, i); E = np.concatenate(feats); sec = np.array(frame_no) / fps
    progress(0.93, 'Reading the whole video in order (temporal model)')
    P, organ = model.temporal_scores(E); col = {c: j for j, c in enumerate(model.outputs)}
    T = np.stack([P[:, [col[f] for f in fs]].max(1) for fs in TYPES.values()], 1); names = list(TYPES)
    score = P[:, col['any_lesion']]
    s, flag, clips = pick_clips(score, cfg.get('review_share', 0.10), cfg.get('clip_gap', 30), cfg.get('clip_max_len', 400))
    progress(0.97, 'Preparing the images to review')
    watched = 0; events = []; at = lambda t: thumb_b64(cv2.imdecode(small[t], cv2.IMREAD_COLOR)[:, :, ::-1])
    for a, b in clips:
        f = np.flatnonzero(flag[a:b + 1]) + a; watched += b - a + 1
        parts = np.array_split(f, min(cfg.get('thumbs_per_clip', 12), len(f)))
        pics = [int(q[np.argmax(s[q])]) for q in parts]                          # best frame of each part, so the whole clip is represented
        peak = T[f].max(0); top = np.argsort(-peak)[:3]
        where = organ[a:b + 1].mean(0); hint = ', '.join(f'{info[names[k]][0].lower()} ({peak[k]:.0%})' for k in top if peak[k] >= 0.3)
        events.append({'type': 'review', 'start': hms(sec[a]), 'end': hms(sec[b]), 'start_sec': float(sec[a]), 'end_sec': float(sec[b]),
                       'video_frames': f'{frame_no[a]}-{frame_no[b]}', 'n_frames': int(len(f)), 'peak': round(float(score[f].max()), 3),
                       'mean': round(float(score[f].mean()), 3), 'hints': {names[k]: round(float(peak[k]), 3) for k in top},
                       'other': f"probably {model.organs[int(where.argmax())].replace('_', ' ')}" + (f' · could be: {hint} (hint only, often wrong)' if hint else ''),
                       'segments': [f'{hms(sec[a])}-{hms(sec[b])}'], 'segment_frames': [[int(frame_no[a]), int(frame_no[b])]],
                       'thumbs': [{'img': at(t), 't': hms(sec[t]), 'p': round(float(score[t]), 3)} for t in pics]})
    for n, e in enumerate(events, 1):
        e['id'] = n
    events.sort(key=lambda e: -e['peak'])
    n = len(frame_no); shown = sum(len(e['thumbs']) for e in events)
    progress(1.0, f'Done: {len(events)} clips, {shown} images to review')
    share = cfg.get('review_share', 0.10)
    return {'video_id': title, 'title': title, 'duration': hms(n_total / fps), 'n_frames_analysed': n, 'flag_share': f'{watched / n:.1%}',
            'thresholds': {}, 'rule': f'the most suspicious {share:.0%} of the video, joined into clips',
            'method': 'DINOv3 fine-tuned on Galar capsule videos, with a temporal convolution network', 'lesions': names,
            'review_labels': ['review'] + names + ['other'], 'info': info, 'events': events,
            'stats': {'frames_analysed': n, 'video_frames': n_total, 'fps': round(fps, 2), 'seconds': round(time.time() - t0, 1),
                      'thumbnails_to_review': shown, 'candidates_before_dedup': len(events), 'candidates_after_dedup': len(events)}}
