# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "huggingface_hub",
#     "faster-whisper==1.2.1",
# ]
# ///
# MR Academy: speech to text, a small batch done while the teacher watches (molab, one sitting of at most 2 hours).
# Nothing secret is in this file: the storage name and its token come from the notebook's Secrets panel.
# Made from OS/tools/molab_templates/transcribe.py by "molab_bridge.py notebooks": change it there, not here.

import marimo

__generated_with = "0.19.7"
app = marimo.App(width="medium", app_title="MR Academy - speech to text")


@app.cell
def _():
    import os
    import time

    import marimo as mo

    return mo, os, time


@app.cell
def _(mo):
    mo.md(
        """
        # MR Academy: speech to text

        This notebook writes down the sound files that wait in my private storage, one file at a time, on the
        graphics card. I start it myself and stay here while it works.

        - **Pause** stops after the file in work. The stop button of the notebook stops at once (only that file
          is done again next time).
        - Each finished file goes back to storage straight away, so nothing is lost if the session ends.
        - No words of the recordings are shown here: only numbers.
        - When it says **Done, you can close this tab**, close it.
        """
    )
    return


@app.cell
def _():
    import importlib
    import pathlib
    import sys

    ENGINE_SOURCE = r'''"""MR Academy molab bridge: the part that does the jobs. The same file runs inside the molab notebook (it is written
into the notebook by molab_bridge.py notebooks) and on the laptop (molab_bridge.py local), so a job gives the same
result in both places. Standard library only at import; no secret, account name or path of Mike's is in this file.

A store holds two folders:
  inbox/<job-id>/manifest.json + the input files      (put there by the laptop)
  outbox/<job-id>/<outputs> + DONE.json               (put there by this file, all in one step, DONE.json last)
A job is finished when outbox/<job-id>/DONE.json exists. A session that is killed loses only the file it was working
on: the next run takes the same job again. Nothing here loops on a timer or waits for new work: jobs() lists what
waits now, run_one() does one job, and the notebook calls it once per job while Mike watches.

manifest.json (schema mr.molab.job.v1): id, type, created, params, units (minutes of input), inputs [{name, bytes,
sha256}], expect [output file names]. No student name, no folder of the laptop.
DONE.json: id, ok, error, outputs [{name, bytes, sha256}], seconds, where ('molab' / 'laptop'), device, finished.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCHEMA = 'mr.molab.job.v1'
ENGINE_VERSION = 3     # one up with every change: a newer engine in the store replaces the notebook's own copy
WHISPER_PACKAGES = ['faster-whisper==1.2.1', 'ctranslate2==4.7.2', 'av==17.0.1', 'onnxruntime==1.26.0',
                    'tokenizers==0.22.2', 'nvidia-cublas-cu12', 'nvidia-cudnn-cu12==9.*', 'huggingface_hub']


def utc():
    return time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def file_row(path):
    path = Path(path)
    return {'name': path.name, 'bytes': path.stat().st_size, 'sha256': sha256(path)}


# ---------------------------------------------------------------- stores
class DirStore:
    """A plain folder as the store: the laptop's own MR-Academy/molab folder, the tests, a synced folder."""

    def __init__(self, root):
        self.root = Path(root)

    def list(self, prefix=''):
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(p.relative_to(self.root).as_posix() for p in base.rglob('*') if p.is_file())

    def read(self, path):
        try:
            return (self.root / path).read_bytes()
        except OSError:
            return None

    def get(self, path, dest):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / path, dest)
        return dest

    def put_many(self, pairs, message=''):
        """pairs: [(path in the store, a file's Path or bytes)]; the last pair is written last (DONE.json)."""
        for path, src in pairs:
            to = self.root / path
            to.parent.mkdir(parents=True, exist_ok=True)
            tmp = to.with_name(to.name + '.part')
            if isinstance(src, (bytes, bytearray)):
                tmp.write_bytes(src)
            else:
                shutil.copyfile(src, tmp)
            os.replace(tmp, to)

    def delete(self, prefix):
        shutil.rmtree(self.root / prefix, ignore_errors=True)


class HFStore:
    """A private Hugging Face dataset as the store. The token comes from the caller (the laptop's private file, or
    molab's Secrets panel); it is never written anywhere by this class."""

    def __init__(self, repo, token, api=None):
        self.repo, self.token = repo, token
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
        self.api = api

    def list(self, prefix=''):
        return sorted(p for p in self.api.list_repo_files(self.repo, repo_type='dataset') if p.startswith(prefix))

    def get(self, path, dest):
        from huggingface_hub import hf_hub_download
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        got = hf_hub_download(self.repo, path, repo_type='dataset', token=self.token, force_download=True,
                              local_dir=str(dest.parent / '_hf'))
        shutil.move(got, dest)
        shutil.rmtree(dest.parent / '_hf', ignore_errors=True)
        return dest

    def read(self, path):
        import tempfile
        try:
            with tempfile.TemporaryDirectory() as tmp:
                return self.get(path, Path(tmp) / 'f').read_bytes()
        except Exception:                                                         # noqa: BLE001 - not there
            return None

    def put_many(self, pairs, message='files'):
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=path, path_or_fileobj=src if isinstance(src, (bytes, bytearray))
                                  else str(src)) for path, src in pairs]
        self.api.create_commit(self.repo, ops, commit_message=message, repo_type='dataset')   # one step: all or none

    def delete(self, prefix):
        try:
            self.api.delete_folder(prefix.rstrip('/'), repo_id=self.repo, repo_type='dataset',
                                   commit_message='done: ' + prefix)
        except Exception:                                                         # noqa: BLE001 - already gone
            pass


# ---------------------------------------------------------------- the list of work
def finished(store):
    return {p.split('/')[1] for p in store.list('outbox/') if p.endswith('/DONE.json')}


def jobs(store, kind=None):
    """What waits in the store now: manifests with no DONE.json, the oldest first."""
    done, out = finished(store), []
    for p in store.list('inbox/'):
        if not p.endswith('/manifest.json'):
            continue
        try:
            m = json.loads(store.read(p))
        except (TypeError, ValueError):
            continue
        if m.get('schema') == SCHEMA and m.get('id') not in done and (kind is None or m.get('type') == kind):
            out.append(m)
    return sorted(out, key=lambda m: (str(m.get('created')), str(m.get('id'))))


# ---------------------------------------------------------------- the engine itself
def engine_version(src):
    """The ENGINE_VERSION written in an engine's source (bytes or text); 0 when there is none."""
    if isinstance(src, (bytes, bytearray)):
        src = src.decode('utf-8', 'replace')
    m = re.search(r'^ENGINE_VERSION = (\d+)', src or '', re.M)
    return int(m.group(1)) if m else 0


def newer_engine(store, here=None):
    """A newer engine that the laptop put in the store (engine/mr_molab.py) replaces this file, so a fix reaches
    molab without a new copy of the notebook. The caller reloads the module. Returns the new version, or 0."""
    src = store.read('engine/mr_molab.py')
    if not src or engine_version(src) <= ENGINE_VERSION:
        return 0
    try:
        compile(src, 'mr_molab.py', 'exec')
    except SyntaxError:
        return 0
    Path(here or __file__).write_bytes(src)
    return engine_version(src)


# ---------------------------------------------------------------- one job
def run_one(store, manifest, work, progress=None, runners=None, where='molab', python=None):
    """One job, start to end: its inputs (checked), the runner, the outputs and DONE.json into the outbox in one step.
    A job that cannot be done (a broken input, the model fails) gets DONE.json with ok false and the reason, so it is
    not taken again and again; the laptop shows it. Returns the DONE dict."""
    runners = runners or RUNNERS
    key, t0 = manifest['id'], time.time()
    job_dir = Path(work) / key
    shutil.rmtree(job_dir, ignore_errors=True)
    in_dir, out_dir = job_dir / 'in', job_dir / 'out'
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {'id': key, 'type': manifest.get('type'), 'ok': False, 'error': '', 'outputs': [], 'where': where}
    try:
        for f in manifest.get('inputs') or []:
            got = store.get(f'inbox/{key}/{f["name"]}', in_dir / f['name'])
            if sha256(got) != f.get('sha256'):
                raise ValueError(f'{f["name"]}: the file is not the one the laptop sent (sha256)')
        runner = runners.get(manifest.get('type'))
        if runner is None:
            raise ValueError(f'no runner for job type {manifest.get("type")!r}')
        info = runner(manifest, in_dir, out_dir, progress or (lambda text: None), python or sys.executable) or {}
        missing = [n for n in manifest.get('expect') or [] if not (out_dir / n).is_file()]
        if missing:
            raise ValueError('outputs missing: ' + ', '.join(missing))
        done.update(ok=True, outputs=[file_row(p) for p in sorted(out_dir.iterdir()) if p.is_file()], **info)
    except Exception as exc:                                                      # noqa: BLE001 - goes into DONE.json
        done['error'] = f'{type(exc).__name__}: {exc}'[:400]
    done.update(seconds=round(time.time() - t0, 1), finished=utc())
    pairs = [(f'outbox/{key}/{o["name"]}', out_dir / o['name']) for o in done['outputs']]
    pairs.append((f'outbox/{key}/DONE.json', json.dumps(done, indent=1, ensure_ascii=False).encode('utf-8')))
    store.put_many(pairs, message=f'done {key}')
    shutil.rmtree(job_dir, ignore_errors=True)
    return done


# ---------------------------------------------------------------- transcribe: speech to text (Whisper large-v3)
GPU_LIBS = {'libcublas.so.12': 'nvidia-cublas-cu12', 'libcudnn.so.9': 'nvidia-cudnn-cu12==9.*'}


def nvidia_lib_path():
    """The folders of the NVIDIA libraries that came with pip, and the machine's CUDA folder (for faster-whisper on
    Linux; the speech step gets them in LD_LIBRARY_PATH)."""
    import site
    dirs = []
    bases = list(getattr(site, 'getsitepackages', lambda: [])()) + [site.getusersitepackages()]
    for base in bases:
        for d in sorted((Path(base) / 'nvidia').glob('*/lib')):
            if d.is_dir() and str(d) not in dirs:
                dirs.append(str(d))
    cuda = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    for sub in ('lib64', 'lib'):
        if cuda and (Path(cuda) / sub).is_dir():
            dirs.append(str(Path(cuda) / sub))
    return dirs


def missing_gpu_libs(dirs=None, ldconfig=None):
    """The GPU libraries faster-whisper needs on Linux (cuBLAS 12, cuDNN 9) that are in none of the library folders.
    molab, 28 Nov 2026: faster-whisper was there but "libcublas.so.12 is not found", so the import alone is no proof."""
    if os.name == 'nt':
        return []
    dirs = nvidia_lib_path() if dirs is None else dirs
    if ldconfig is None:
        try:
            ldconfig = subprocess.run(['ldconfig', '-p'], capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            ldconfig = ''
    return [lib for lib in GPU_LIBS if lib not in ldconfig and not any(any(Path(d).glob(lib + '*')) for d in dirs)]


def ensure(packages=None, python=None, check='faster_whisper', run=subprocess.run, missing=None):
    """The speech packages and the GPU libraries are there (installed once per session when they are missing).
    True when ready."""
    python, missing = python or sys.executable, missing or missing_gpu_libs

    def ok():
        return run([python, '-c', f'import {check}'], capture_output=True).returncode == 0

    need = [] if ok() else list(packages or WHISPER_PACKAGES)
    need += [GPU_LIBS[lib] for lib in missing() if GPU_LIBS[lib] not in need]
    if need:
        for cmd in ([python, '-m', 'pip', 'install', '-q', *need], ['uv', 'pip', 'install', '--python', python, *need]):
            try:
                if run(cmd, capture_output=True).returncode == 0:
                    break
            except OSError:
                continue
    return ok() and not missing()


def gpu():
    """The graphics card's name and memory ('' when there is none): asked from nvidia-smi."""
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else ''
    except (OSError, IndexError, subprocess.SubprocessError):
        return ''


def stamp(seconds):
    ms = int(round(float(seconds) * 1000))
    return f'{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}'


def write_transcript(out_dir, rows, language, duration, model, device):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'transcript.json').write_text(json.dumps(
        {'language': language, 'duration': round(float(duration or 0), 2), 'model': model, 'device': device,
         'segments': rows}, ensure_ascii=False, indent=1), encoding='utf-8')
    (out_dir / 'transcript.txt').write_text('\n'.join(r['text'] for r in rows) + '\n', encoding='utf-8')
    (out_dir / 'transcript.srt').write_text(''.join(
        f'{i}\n{stamp(r["start"])} --> {stamp(r["end"])}\n{r["text"]}\n\n' for i, r in enumerate(rows, 1)),
        encoding='utf-8')


RATE = 16000


def load_sound(path, rate=RATE):
    """A sound or video file as mono float32 numbers at 16 kHz (what Whisper takes). Read with PyAV like
    faster-whisper does, but without the open() argument that newer PyAV no longer has (molab, 28 Nov 2026:
    "open() got an unexpected keyword argument 'metadata_errors'"); ffmpeg when PyAV cannot read the file."""
    import numpy as np
    try:
        return _sound_av(path, rate, np)
    except Exception:                                                             # noqa: BLE001
        ff = shutil.which('ffmpeg')
        if not ff:
            try:
                import imageio_ffmpeg
                ff = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:                                                     # noqa: BLE001
                ff = None
        if not ff:
            raise
        return _sound_ffmpeg(path, rate, np, ff)


def _sound_av(path, rate, np, av=None):
    if av is None:
        import av
    parts = []
    resampler = av.audio.resampler.AudioResampler(format='s16', layout='mono', rate=rate)
    with av.open(str(path), mode='r') as box:
        frames = box.decode(audio=0)
        while True:
            try:
                frame = next(frames)
            except StopIteration:
                break
            except av.error.InvalidDataError:                                    # a broken frame: skipped
                continue
            parts.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
        parts.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    if not parts:
        raise ValueError('no sound in the file')
    return np.concatenate(parts).astype(np.float32) / 32768.0


def _sound_ffmpeg(path, rate, np, ff, run=subprocess.run):
    r = run([ff, '-nostdin', '-v', 'error', '-i', str(path), '-vn', '-ac', '1', '-ar', str(rate), '-f', 's16le', '-'],
            capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError('ffmpeg could not read the sound: ' + r.stderr.decode('utf-8', 'replace')[-200:])
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0


def whisper_file(audio, out_dir, lang='auto', model='large-v3', compute='float16', need_gpu=True):
    """Run in its own process (the NVIDIA library folders are set for it): one sound file -> transcript.json / .txt /
    .srt. Prints PROGRESS lines. With need_gpu the processor is never used instead (hours of slow work, unseen)."""
    from faster_whisper import WhisperModel
    device = 'cuda'
    try:
        m = WhisperModel(model, device='cuda', compute_type=compute)
    except Exception as exc:                                                      # noqa: BLE001
        if need_gpu:
            print(f'ERROR the speech model did not load on the graphics card: {exc}'[:300], flush=True)
            return 3
        device, m = 'cpu', WhisperModel(model, device='cpu', compute_type='int8')
    segs, info = m.transcribe(load_sound(audio), language=None if lang in ('', 'auto', None) else lang, vad_filter=True,
                              beam_size=5)
    rows = []
    for s in segs:
        rows.append({'start': round(s.start, 2), 'end': round(s.end, 2), 'text': s.text.strip()})
        print(f'PROGRESS {s.end:.0f} {info.duration:.0f}', flush=True)
    write_transcript(out_dir, rows, info.language, info.duration, model, device)
    print(f'RESULT {json.dumps({"language": info.language, "audio_seconds": round(info.duration, 1), "device": device})}',
          flush=True)
    return 0


def transcribe(manifest, in_dir, out_dir, progress, python, popen=subprocess.Popen):
    """The runner of job type 'transcribe': the first input file through whisper_file in its own process."""
    params = manifest.get('params') or {}
    audio = Path(in_dir) / manifest['inputs'][0]['name']
    env = dict(os.environ)
    if os.name != 'nt':
        env['LD_LIBRARY_PATH'] = ':'.join(nvidia_lib_path() + [env.get('LD_LIBRARY_PATH', '')])
    cmd = [python, str(Path(__file__).resolve()), 'whisper', str(audio), str(out_dir), str(params.get('lang') or 'auto'),
           str(params.get('model') or 'large-v3'), os.environ.get('MR_MOLAB_COMPUTE', 'float16'),
           '0' if os.environ.get('MR_MOLAB_ALLOW_CPU') == '1' else '1']
    p = popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    info, tail = {}, []
    for line in p.stdout:
        line = line.strip()
        if line.startswith('PROGRESS '):
            a, _, b = line[9:].partition(' ')
            progress(f'{float(a) / 60:.0f} of {float(b or 0) / 60:.0f} min')
        elif line.startswith('RESULT '):
            info = json.loads(line[7:])
        elif line:
            tail.append(line)
    if p.wait() != 0:
        raise RuntimeError(' | '.join(tail[-3:])[:300] or f'the speech step ended with code {p.returncode}')
    return dict(info, model=str(params.get('model') or 'large-v3'))


RUNNERS = {'transcribe': transcribe}

if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['whisper'] and len(a) >= 3:
        sys.exit(whisper_file(a[1], a[2], *(a[3:6]), need_gpu=(a[6] != '0') if len(a) > 6 else True))
    print(__doc__)
'''
    pathlib.Path("mr_molab.py").write_text(ENGINE_SOURCE, encoding="utf-8")
    if "." not in sys.path:
        sys.path.insert(0, ".")
    import mr_molab

    importlib.reload(mr_molab)
    return (mr_molab,)


@app.cell
def _(mo, mr_molab, os, time):
    AUTOSTART = True        # True: the work begins when the notebook runs. False: it waits for the Start button.
    SESSION_MINUTES = 120   # one sitting; what is left waits for the next time
    KIND = "transcribe"

    _missing = [k for k in ("HF_TOKEN", "HF_REPO") if not os.environ.get(k)]
    mo.stop(
        bool(_missing),
        mo.md(
            "## Two secrets are missing: " + ", ".join(_missing) + "\n\n"
            "Open the **Secrets** panel of this notebook and add `HF_TOKEN` (a Hugging Face token that can read and "
            "write only the private dataset) and `HF_REPO` (the dataset's name). Then run the notebook again.\n\n"
            "Never type them into a cell: anyone with this notebook's link can read its code."
        ),
    )
    store = mr_molab.HFStore(os.environ["HF_REPO"], os.environ["HF_TOKEN"])
    if mr_molab.newer_engine(store):      # a fix the laptop sent: this notebook needs no new copy for it
        import importlib as _il

        _il.reload(mr_molab)
    card_name = mr_molab.gpu()
    mo.stop(
        not card_name,
        mo.md("## The GPU is off\n\nTurn it on with the notebook specs button at the top, then run the notebook again."),
    )
    mo.stop(
        not mr_molab.ensure(),
        mo.md("## The speech packages could not be installed\n\nNothing was done. Tell Claude what this page shows."),
    )
    started = time.time()
    _waiting = mr_molab.jobs(store, KIND)
    mo.md(
        f"Graphics card: **{card_name}**. {len(_waiting)} file(s) wait, "
        f"{sum(j.get('units') or 0 for j in _waiting):.0f} minutes of sound. (engine {mr_molab.ENGINE_VERSION})"
    )
    return AUTOSTART, KIND, SESSION_MINUTES, started, store


@app.cell
def _(AUTOSTART, mo):
    get_go, set_go = mo.state(AUTOSTART)
    get_tick, set_tick = mo.state(0, allow_self_loops=True)
    get_rows, set_rows = mo.state([])
    pause = mo.ui.switch(label="Pause after the file in work")
    start = mo.ui.button(label="Start", kind="success", disabled=AUTOSTART, on_click=lambda _: set_go(True))
    mo.hstack([start, pause], justify="start")
    return get_go, get_rows, get_tick, pause, set_rows, set_tick


@app.cell
def _(
    KIND,
    SESSION_MINUTES,
    get_go,
    get_tick,
    mo,
    mr_molab,
    pause,
    set_rows,
    set_tick,
    started,
    store,
    time,
):
    _tick = get_tick()
    mo.stop(not get_go(), mo.md("Press **Start** to begin."))
    mo.stop(pause.value, mo.md("**Paused.** Switch *Pause* off to go on."))
    _left = mr_molab.jobs(store, KIND)
    if not _left:
        _view = mo.md("## Done, you can close this tab.\n\nThe results go back to MR Desk by themselves.")
    elif time.time() - started > SESSION_MINUTES * 60:
        _view = mo.md(
            f"## Enough for one sitting: you can close this tab.\n\n{len(_left)} file(s) wait for the next time."
        )
    else:
        _job = _left[0]
        with mo.status.spinner(
            title=f"File {_tick + 1}: {_job.get('units') or 0:.0f} min of sound ({len(_left)} waiting)",
            subtitle="starting",
        ) as _spin:
            _done = mr_molab.run_one(store, _job, "work", progress=lambda text: _spin.update(subtitle=text))
        set_rows(
            lambda rows: rows
            + [
                {
                    "file": _tick + 1,
                    "job": _done["id"],
                    "minutes of sound": _job.get("units"),
                    "seconds of work": _done.get("seconds"),
                    "language": _done.get("language", ""),
                    "result": "ok" if _done.get("ok") else "NOT done: " + str(_done.get("error"))[:120],
                }
            ]
        )
        _view = mo.md(f"File {_tick + 1} is back in storage. {len(_left) - 1} to go.")
        set_tick(_tick + 1)
    _view
    return


@app.cell
def _(get_rows, mo):
    _rows = get_rows()
    (
        mo.vstack([mo.md("### Finished in this sitting"), mo.ui.table(_rows, selection=None, pagination=False)])
        if _rows
        else mo.md("_Nothing finished yet._")
    )
    return


if __name__ == "__main__":
    app.run()
