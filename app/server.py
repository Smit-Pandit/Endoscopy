"""Local capsule review app. Run:  python server.py   then open http://localhost:8765
Everything stays on this computer: the video is analysed locally and nothing is uploaded anywhere.
"""
import json, os, re, sys, threading, time, traceback, uuid, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pipeline

CFG = pipeline.CFG
UPLOADS = os.path.join(HERE, 'uploads'); os.makedirs(UPLOADS, exist_ok=True)
REPORTS = os.path.join(HERE, 'reviews'); os.makedirs(REPORTS, exist_ok=True)
TEMPLATE = open(os.path.join(HERE, 'review_template.html'), encoding='utf-8').read()
UPLOAD_PAGE = open(os.path.join(HERE, 'upload.html'), encoding='utf-8').read()

JOBS = {}
MODEL = {'m': None, 'err': None}
MODEL_READY = threading.Event()
GPU_LOCK = threading.Lock()


def load_model():
    try:
        MODEL['m'] = pipeline.Model()
    except Exception as ex:
        MODEL['err'] = f'{type(ex).__name__}: {ex}'; traceback.print_exc()
    MODEL_READY.set()


def run_job(job_id):
    job = JOBS[job_id]
    def progress(frac, msg):
        job.update(frac=round(frac, 3), msg=msg)
    try:
        progress(0, 'Loading the model (first run downloads BiomedCLIP, about 800 MB)')
        MODEL_READY.wait()
        if MODEL['err']:
            raise RuntimeError('Model failed to load: ' + MODEL['err'])
        progress(0, 'Waiting for the GPU' if GPU_LOCK.locked() else 'Starting')
        with GPU_LOCK:
            data = pipeline.analyse(job['path'], MODEL['m'], job['title'], progress, job['every_n'])
        page = TEMPLATE.replace('__TITLE__', job['title']).replace('__DATA__', json.dumps(data).replace('</', '<\\/'))
        out = os.path.join(REPORTS, f"{job['safe']}_review.html")
        with open(out, 'w', encoding='utf-8') as f:
            f.write(page)
        slim = dict(data, events=[{k: v for k, v in e.items() if k != 'thumbs'} for e in data['events']])
        with open(os.path.join(REPORTS, f"{job['safe']}_candidates.json"), 'w', encoding='utf-8') as f:
            json.dump(slim, f, indent=1)
        job.update(page=page, review_file=out, done=True)
        print(f"[{job_id}] done -> {out}")
    except Exception as ex:
        traceback.print_exc()
        job.update(error=f'{type(ex).__name__}: {ex}', done=True)
    finally:
        if not CFG.get('keep_uploads', False):
            try: os.remove(job['path'])
            except OSError: pass


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        if '/status' not in (a[0] if a else ''):
            sys.stderr.write('%s\n' % (fmt % a))

    def send(self, code, body, ctype='text/html; charset=utf-8'):
        b = body.encode('utf-8') if isinstance(body, str) else body
        self.send_response(code); self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(b))); self.send_header('Cache-Control', 'no-store'); self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query); job = JOBS.get(q.get('job', [''])[0])
        if u.path == '/':
            return self.send(200, UPLOAD_PAGE)
        if u.path == '/status':
            if not job: return self.send(404, '{"error":"unknown job"}', 'application/json')
            s = {k: job.get(k) for k in ('frac', 'msg', 'done', 'error', 'review_file')}
            return self.send(200, json.dumps(s), 'application/json')
        if u.path == '/review':
            if not job or not job.get('page'): return self.send(404, 'Review not ready')
            return self.send(200, job['page'])
        if u.path == '/health':
            return self.send(200, json.dumps({'model_ready': MODEL_READY.is_set(), 'model_error': MODEL['err'], 'lesions': [c for c in (MODEL['m'].classes if MODEL['m'] else []) if c != 'normal']}), 'application/json')
        self.send(404, 'Not found')

    def do_POST(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path != '/upload':
            return self.send(404, 'Not found')
        name = os.path.basename(q.get('name', ['video.mp4'])[0])
        title = q.get('title', [''])[0].strip() or os.path.splitext(name)[0]
        every_n = max(1, min(30, int(q.get('every_n', [CFG['every_n']])[0])))
        length = int(self.headers.get('Content-Length', 0))
        if length <= 0:
            return self.send(400, '{"error":"empty upload"}', 'application/json')
        job_id = uuid.uuid4().hex[:10]
        safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', os.path.splitext(name)[0])[:60] or 'video'
        path = os.path.join(UPLOADS, f'{job_id}_{safe}{os.path.splitext(name)[1] or ".mp4"}')
        with open(path, 'wb') as f:
            left = length
            while left > 0:
                chunk = self.rfile.read(min(8 << 20, left))
                if not chunk: break
                f.write(chunk); left -= len(chunk)
        JOBS[job_id] = {'path': path, 'title': title, 'safe': f'{safe}_{time.strftime("%Y%m%d_%H%M")}', 'every_n': every_n,
                        'frac': 0, 'msg': 'Queued', 'done': False, 'error': None}
        threading.Thread(target=run_job, args=(job_id,), daemon=True).start()
        self.send(200, json.dumps({'job': job_id}), 'application/json')


if __name__ == '__main__':
    threading.Thread(target=load_model, daemon=True).start()
    port = int(os.environ.get('CAPSULE_PORT', CFG['port']))
    srv = ThreadingHTTPServer(('127.0.0.1', port), H)
    url = f'http://localhost:{port}'
    print(f'Capsule review app running at {url}  (Ctrl+C to stop)')
    if os.environ.get('CAPSULE_NO_BROWSER') != '1':
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
