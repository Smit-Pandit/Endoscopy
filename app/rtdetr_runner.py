r"""
Run a Hugging Face RT-DETR capsule lesion detector (goodcasper/kvasir_rtdetrv2_epoch500, trained on
Kvasir-Capsule boxes) on one video and write candidates in the app's format, for evaluate_video.py.

Needs its own conda env (newer transformers than the app):
  conda create -n rtdetr python=3.11 -y && conda activate rtdetr
  pip install torch --index-url https://download.pytorch.org/whl/cu128
  pip install "transformers>=4.53" opencv-python safetensors pandas scipy

  python rtdetr_runner.py "..\sample videos\galar_61.mp4" [--model ..\data\rtdetr] [--every-n 5] [--score 0.3]
"""
import argparse, json, os, time
import numpy as np, cv2, torch

# detector class -> app lesion type (others are ignored)
MAP = {'Polyp': 'polyp', 'Ulcer': 'ulcer', 'Erosion': 'ulcer', 'Blood - fresh': 'bleeding',
       'Blood - hematin': 'bleeding', 'Angiectasia': 'angiectasia', 'Lymphangiectasia': 'lymphangiectasia'}


def hms(s):
    return f'{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}'


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('--model', default=os.path.join(here, '..', 'data', 'rtdetr'))
    ap.add_argument('--every-n', type=int, default=5, help='analyse every n-th video frame (app default 5)')
    ap.add_argument('--score', type=float, default=0.3, help='box confidence needed to flag a frame')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--gap', type=int, default=2, help='join flagged sampled frames this close')
    ap.add_argument('--min-frames', type=int, default=2)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    proc = AutoImageProcessor.from_pretrained(a.model)
    model = AutoModelForObjectDetection.from_pretrained(a.model).to(dev).eval()
    id2label = model.config.id2label
    types = sorted(set(MAP.values()))
    cls_to_t = {int(i): types.index(MAP[n]) for i, n in id2label.items() if n in MAP}
    print('device', dev, '| using classes:', {id2label[i]: types[t] for i, t in cls_to_t.items()})

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frame_no, scores, boxes, buf, bidx = [], [], [], [], []
    t0 = time.time()

    def run(buf, bidx):
        inp = proc(images=buf, return_tensors='pt').to(dev)
        with torch.no_grad():
            out = model(**inp)
        sizes = torch.tensor([im.shape[:2] for im in buf], device=dev)
        res = proc.post_process_object_detection(out, threshold=0.05, target_sizes=sizes)
        for r, i in zip(res, bidx):
            s = np.zeros(len(types), np.float32); best = {}
            for sc, lb, bx in zip(r['scores'].tolist(), r['labels'].tolist(), r['boxes'].tolist()):
                t = cls_to_t.get(lb)
                if t is not None and sc > s[t]:
                    s[t] = sc; best[types[t]] = [round(v) for v in bx]
            frame_no.append(i); scores.append(s); boxes.append(best)

    i = 0
    while True:
        if not cap.grab():
            break
        if i % a.every_n == 0:
            ok, bgr = cap.retrieve()
            if ok:
                buf.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); bidx.append(i)
                if len(buf) == a.batch:
                    run(buf, bidx); buf, bidx = [], []
                    if n_total:
                        print(f'\r  {i:,}/{n_total:,} frames ({i / n_total:.0%})', end='', flush=True)
        i += 1
    if buf:
        run(buf, bidx)
    cap.release(); print()
    n_total = max(n_total, i)
    S = np.stack(scores); F = np.array(frame_no); sec = F / fps

    events = []
    for t, name in enumerate(types):
        groups = []
        for j in np.where(S[:, t] >= a.score)[0]:
            if groups and j - groups[-1][-1] <= a.gap:
                groups[-1].append(j)
            else:
                groups.append([j])
        for g in groups:
            if len(g) < a.min_frames:
                continue
            g = np.array(g); best = g[S[g, t].argmax()]
            events.append({'type': name, 'start': hms(sec[g[0]]), 'end': hms(sec[g[-1]]),
                           'start_sec': float(sec[g[0]]), 'end_sec': float(sec[g[-1]]),
                           'video_frames': f'{F[g[0]]}-{F[g[-1]]}', 'segment_frames': [[int(F[g[0]]), int(F[g[-1]])]],
                           'n_frames': int(len(g)), 'peak': round(float(S[best, t]), 3),
                           'best_frame': int(F[best]), 'box': boxes[best].get(name)})
    events.sort(key=lambda e: e['start_sec'])
    for n, e in enumerate(events, 1):
        e['id'] = n
    name = os.path.splitext(os.path.basename(a.video))[0]
    out = a.out or os.path.join(here, 'reviews', name + '_rtdetr_candidates.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    stats = {'fps': fps, 'video_frames': n_total, 'frames_analysed': len(F), 'model': os.path.basename(os.path.normpath(a.model)),
             'score_threshold': a.score, 'seconds': round(time.time() - t0, 1)}
    json.dump({'video': os.path.basename(a.video), 'stats': stats, 'events': events}, open(out, 'w', encoding='utf-8'), indent=1)
    np.savez_compressed(out.replace('_candidates.json', '_scores.npz'), frames=F, scores=S, types=np.array(types))
    from collections import Counter
    print(f'{len(events)} candidates {dict(Counter(e["type"] for e in events))} -> {out} ({stats["seconds"]:.0f}s)')


if __name__ == '__main__':
    main()
