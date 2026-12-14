"""
Video-level evaluation of the app's candidates against Galar frame labels.

Usage (in the capsule env, from the app folder):
    python evaluate_video.py reviews/galar_62_candidates.json galar_62_labels.csv
    python evaluate_video.py reviews/galar_62_candidates.json galar_62_labels.csv --decisions galar_62_decisions.json

Inputs
  candidates.json  written by the app next to each review page (reviews/<name>_candidates.json)
  labels.csv       the Galar label file for that video (one row per frame, 0/1 pathology columns)
  --decisions      optional: the reviewer's "Export decisions" file, to score the confirmed findings too

The mp4 made by the Galar conversion cell has one video frame per Galar frame, in frame order,
so mp4 frame i <-> i-th labelled frame. Use --fps if you converted with a different FPS (default 4).

Metrics (per lesion type the model knows)
  lesions       ground-truth lesion episodes: runs of positive frames, gaps <= --merge-gap frames joined
  sensitivity   share of episodes hit by at least one candidate of the same type (per-lesion sensitivity)
  any-type sens share of episodes hit by any candidate (the reviewer would still see it)
  FP/min        candidates of that type that touch no episode of that type, per minute of video
  TTFD          time-to-first-detection: seconds from episode start to the first candidate frame on it
"""
import argparse, json, re, sys
import numpy as np, pandas as pd

# Galar column keywords -> app lesion type (same grouping as the training notebooks)
RULES = [('polyp', ['polyp']),
         ('ulcer', ['ulcer', 'erosion']),
         ('bleeding', ['active_bleeding', 'blood', 'hematin']),
         ('angiectasia', ['angiectasia', 'angioectasia']),
         ('lymphangiectasia', ['lymphangiectasi', 'lymphangioectasi'])]


def ncol(c):
    return re.sub(r'[\s\-]+', '_', str(c).strip().lower())


def load_truth(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [ncol(c) for c in df.columns]
    if 'frame' in df:
        df = df.assign(_f=pd.to_numeric(df['frame'], errors='coerce')).sort_values('_f', kind='stable').drop(columns='_f')
    df = df.reset_index(drop=True)
    truth = {}
    for lesion, keys in RULES:
        cols = [c for c in df.columns if any(k in c for k in keys)]
        if cols:
            truth[lesion] = df[cols].apply(pd.to_numeric, errors='coerce').fillna(0).gt(0).any(axis=1).values
    return truth, len(df)


def episodes(mask, merge_gap, min_len):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > merge_gap + 1:
            runs.append((start, prev)); start = i
        prev = i
    runs.append((start, prev))
    return [r for r in runs if r[1] - r[0] + 1 >= min_len]


SCALE = [1.0]


def cand_ranges(ev):
    rs = [tuple(r) for r in ev['segment_frames']] if ev.get('segment_frames') else [tuple(map(int, ev['video_frames'].split('-')))]
    return [(int(a * SCALE[0]), int(np.ceil(b * SCALE[0]))) for a, b in rs]


def overlaps(ranges, ep, tol):
    s, e = ep
    return [max(a, s - tol) for a, b in ranges if a <= e + tol and b >= s - tol]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('candidates'); ap.add_argument('labels')
    ap.add_argument('--decisions', help="reviewer's exported decisions JSON (optional)")
    ap.add_argument('--fps', type=float, default=None, help='mp4 frame rate (default: read from candidates, else 4)')
    ap.add_argument('--merge-gap', type=int, default=10, help='join positive frames closer than this (frames)')
    ap.add_argument('--min-len', type=int, default=1, help='ignore episodes shorter than this (frames)')
    ap.add_argument('--tol', type=int, default=5, help='a candidate this many frames away still counts as a hit')
    a = ap.parse_args()

    data = json.load(open(a.candidates, encoding='utf-8'))
    events = data['events']
    fps = a.fps or (data.get('stats') or {}).get('fps') or 4.0
    truth, n_lab = load_truth(a.labels)
    n_vid = (data.get('stats') or {}).get('video_frames') or n_lab
    scale = 1.0
    if abs(n_vid - n_lab) > max(5, 0.01 * n_lab):
        scale = n_lab / n_vid   # e.g. the mp4 was written at 25 fps, repeating each Galar frame 6.25 times
        print(f'note: video has {n_vid} frames, labels have {n_lab}: mapping video frame -> label frame x{scale:.4f}')
    minutes = n_vid / fps / 60
    SCALE[0] = scale

    decided = None
    if a.decisions:
        d = json.load(open(a.decisions, encoding='utf-8'))
        items = d.get('decisions', d) if isinstance(d, dict) else d
        if isinstance(items, dict):
            items = [dict(v, id=k) for k, v in items.items()]
        decided = {str(x.get('id')): x for x in items}

    def evaluate(evs, name):
        rows = []
        for lesion, mask in truth.items():
            eps = episodes(mask, a.merge_gap, a.min_len)
            same = [cand_ranges(e) for e in evs if e['type'] == lesion]
            anyt = [r for e in evs for r in cand_ranges(e)]
            hit, hit_any, ttfd = 0, 0, []
            for ep in eps:
                firsts = [f for rs in same for f in overlaps(rs, ep, a.tol)]
                if firsts:
                    hit += 1; ttfd.append(max(0, min(firsts) - ep[0]) / scale / fps)
                if overlaps(anyt, ep, a.tol):
                    hit_any += 1
            fp = sum(1 for rs in same if not any(overlaps(rs, ep, a.tol) for ep in eps))
            if not eps and not same:
                continue
            rows.append({'lesion': lesion, 'episodes': len(eps), 'positive_frames': int(mask.sum()),
                         'candidates': len(same), 'hit': hit,
                         'sensitivity': round(hit / len(eps), 3) if eps else None,
                         'any_type_sens': round(hit_any / len(eps), 3) if eps else None,
                         'false_pos': fp, 'FP_per_min': round(fp / minutes, 3),
                         'median_TTFD_s': round(float(np.median(ttfd)), 1) if ttfd else None})
        print(f'\n===== {name}: {len(evs)} candidates, {minutes:.1f} min of video =====')
        print(pd.DataFrame(rows).set_index('lesion').to_string() if rows else 'no lesions in labels and no candidates')
        return rows

    evaluate(events, 'model candidates (before review)')
    if decided is not None:
        conf = []
        for e in events:
            x = decided.get(str(e.get('id')))
            if x and str(x.get('status', x.get('decision', ''))).lower().startswith('confirm'):
                conf.append(dict(e, type=x.get('label') or e['type']))
        n_dec = sum(1 for x in decided.values() if x.get('status'))
        if n_dec == 0:
            print('\nThe decisions file has no Confirm/Reject choices yet: review the candidates first, then export again.')
        else:
            print(f'\nreviewer decided {n_dec} of {len(events)} candidates')
            evaluate(conf, 'reviewer-confirmed findings')
    print('\nNotes: an episode is a run of labelled frames (gaps <= %d frames joined); a hit is any overlap '
          'within %d frames. Galar labels whole segments, so short episodes may be hard to see on screen.'
          % (a.merge_gap, a.tol))


if __name__ == '__main__':
    sys.exit(main())
