"""One-GPU sequential queue and a read-only streaming monitor."""
import ast
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import time


ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / 'run/taier'
FINISHED = {'finished', 'failed', 'interrupted'}
METRICS = ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10', 'HR@20', 'NDCG@20']


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_id(value):
    if not value or len(value) > 100 or not re.fullmatch(r'[A-Za-z0-9_-]+', value):
        raise ValueError('run-id must be 1-100 ASCII letters/digits/_/-')
    return value


def atomic_text(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True))


def environment(seed):
    result = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONDONTWRITEBYTECODE='1',
                  PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', MPLBACKEND='Agg')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        value = result.get(key, '1')
        try:
            parts = value.split(',') if key == 'OMP_NUM_THREADS' else [value]
            if any(int(p) <= 0 for p in parts):
                raise ValueError
        except (TypeError, ValueError):
            value = '1'
        result[key] = value
    return result


def parse_result(console, job_path):
    clean = re.sub(r'\x1b\[[0-9;]*m', '', console)
    matches = re.findall(r'Final Test Metrics:\s*(\{[^\n]+\})', clean)
    if not matches:
        return None, {}
    values = ast.literal_eval(matches[-1])
    try:
        if any(not 0 <= float(values[k]) <= 1 for k in METRICS):
            return None, {}
    except (KeyError, ValueError, TypeError):
        return None, {}
    best = re.findall(r'Best Valid \((\d+)\) Scores:\s*(\{[^\n]+\})', clean)
    metadata = {}
    if best:
        epoch, scores = best[-1]
        scores = ast.literal_eval(scores)
        metadata.update(best_valid_epoch=int(epoch), valid_HR10=scores['HR@10'],
                        valid_NDCG10=scores['NDCG@10'])
    precise = Path(job_path) / 'logs/test_metrics_full_precision.json'
    if precise.is_file():
        record = json.loads(precise.read_text(encoding='utf-8'))
        if all(abs(float(record['metrics'][k]) - float(values[k])) <= .000051 for k in METRICS):
            metadata['test_metrics_full_precision'] = record['metrics']
        else:
            raise ValueError('Full-precision metrics disagree with training console')
    return values, metadata


def write_summary(base, jobs, extra_fields=()):
    fields = ['experiment', 'dataset', 'control', 'seed', 'status', 'elapsed_seconds',
              'Epoch', 'best_valid_epoch', 'valid_HR10', 'valid_NDCG10', *METRICS,
              *[key + '_full_precision' for key in METRICS], *extra_fields, 'path', 'error']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for job in jobs:
        row = {key: job.get(key, '') for key in fields}
        row.update({key: value for key, value in (job.get('final_metrics') or {}).items() if key in fields})
        row.update({key + '_full_precision': value for key, value in job.get('test_metrics_full_precision', {}).items()})
        writer.writerow(row)
    atomic_text(Path(base) / 'summary.csv', stream.getvalue())


def stream_process(command, cwd, env, console_path, emit, on_start):
    with Path(console_path).open('w', encoding='utf-8') as console:
        child = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                 errors='replace', bufsize=1)
        try:
            on_start(child.pid)
            for line in child.stdout:
                console.write(line)
                console.flush()
                emit(line.rstrip('\r\n'))
            return child.wait()
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            child.stdout.close()


def preflight(args):
    for dataset in args.datasets:
        for name in ('train.txt', 'valid.txt', 'between_val_test.txt', 'test.txt'):
            path = ROOT / 'data' / dataset / name
            if not path.is_file():
                raise ValueError('Missing data file: ' + str(path))
    from .training import verify_data
    verify_data(args.datasets)
    if not args.no_cuda:
        import torch
        if not torch.cuda.is_available():
            raise ValueError('CUDA is unavailable; select the working GPU environment')


def fingerprints(jobs, root):
    paths = set(Path(root).glob('*.py'))
    paths.update((Path(root) / 'config').glob('*.yaml'))
    for job in jobs:
        paths.update((Path(root) / 'data' / job['dataset']).glob('*'))
    for folder in ('app', 'model', 'scripts'):
        paths.update((Path(root) / folder).rglob('*.py'))
    return {str(p.relative_to(root)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if p.is_file()}


def execute_queue(jobs, base, settings, root=ROOT, process_runner=stream_process,
                  prepare=None, job_finalizer=None):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=False)
    atomic_text(base.parent / 'LATEST', base.name)
    suite = dict(protocol=settings.get('protocol', 'experiment-queue'), run_id=base.name, status='running',
                 launcher_pid=os.getpid(), created_at=now(), jobs=jobs, settings=settings,
                 fingerprints=fingerprints(jobs, root))
    if prepare is not None:
        prepare(base)
    active = None
    suite_path = base / 'suite.json'
    atomic_json(suite_path, suite)
    extra_fields = settings.get('summary_fields', ())
    write_summary(base, jobs, extra_fields)
    with (base / 'suite.log').open('w', encoding='utf-8') as combined:
        def emit(line):
            combined.write(line + '\n')
            combined.flush()
            print(line, flush=True)

        emit(f'SUITE {base.name}; jobs={len(jobs)}; sequential on one GPU; seed={settings["seed"]}')
        if settings.get('description'):
            emit(settings['description'])
        try:
            for index, job in enumerate(jobs, 1):
                active = job
                path = Path(job['path'])
                path.mkdir(exist_ok=False)
                prefix = f'[{index}/{len(jobs)}][{job["control"]}][{job["dataset"]}] '
                job.update(status='running', started_at=now())
                atomic_json(path / 'manifest.json', job)
                atomic_json(suite_path, suite)
                env = environment(job['seed'])
                job['environment'] = {k: env.get(k) for k in ('PYTHONHASHSEED', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'CUDA_VISIBLE_DEVICES')}
                emit(prefix + 'START ' + subprocess.list2cmdline(job['command']))
                started = time.monotonic()
                def on_start(pid):
                    job['child_pid'] = pid
                    atomic_json(path / 'manifest.json', job)
                    atomic_json(suite_path, suite)
                try:
                    code = process_runner(job['command'], root, env, path / 'console.log',
                                          lambda line: emit(prefix + line), on_start)
                    metrics, metadata = parse_result((path / 'console.log').read_text(encoding='utf-8', errors='replace'), path)
                    success = code == 0 and metrics is not None
                    job.update(metadata)
                    job.update(returncode=code, status='finished' if success else 'failed', final_metrics=metrics)
                    if success and job_finalizer is not None:
                        job_finalizer(job)
                    if not success:
                        job['error'] = 'Training failed or no valid Final Test Metrics were produced'
                except KeyboardInterrupt:
                    raise
                except Exception as error:
                    job.update(status='failed', error=type(error).__name__ + ': ' + str(error))
                job.update(elapsed_seconds=round(time.monotonic() - started, 2), finished_at=now())
                atomic_json(path / 'manifest.json', job)
                atomic_json(suite_path, suite)
                write_summary(base, jobs, extra_fields)
                emit(prefix + job['status'].upper() + ' ' + json.dumps(job.get('final_metrics'), sort_keys=True))
                active = None
                if job['status'] != 'finished' and settings.get('fail_fast'):
                    break
        except BaseException as error:
            if active is not None:
                active.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                              error=type(error).__name__ + ': ' + str(error), finished_at=now())
                atomic_json(Path(active['path']) / 'manifest.json', active)
            suite['error'] = type(error).__name__ + ': ' + str(error)
        finally:
            for job in jobs:
                if job['status'] == 'queued':
                    job['status'] = 'not_started'
            suite.update(status='finished' if all(j['status'] == 'finished' for j in jobs)
                         else 'interrupted' if any(j['status'] == 'interrupted' for j in jobs) else 'failed',
                         finished_at=now())
            atomic_json(suite_path, suite)
            write_summary(base, jobs, extra_fields)
            emit('SUITE ' + suite['status'].upper() + '; summary: ' + str(base / 'summary.csv'))
    return suite['status'] == 'finished'


def process_exists(pid):
    if os.name == 'nt':
        # os.kill(pid, 0) is not a safe existence probe on Windows.
        import ctypes
        from ctypes import wintypes
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return False
        if pid <= 0:
            return False
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5  # access denied is not evidence of death
        try:
            return kernel.WaitForSingleObject(handle, 0) == 0x00000102
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True


def status_lines(suite):
    lines = [f'Suite {suite["run_id"]}: {suite["status"]}']
    for i, job in enumerate(suite['jobs'], 1):
        line = f'{i:02d}/{len(suite["jobs"])} {job["status"]:12s} {job["control"]} | {job["dataset"]}'
        if job.get('child_pid') and job['status'] == 'running':
            line += f' | PID={job["child_pid"]}'
        if job.get('final_metrics'):
            line += ' | ' + ' '.join(k + '=' + str(job['final_metrics'][k]) for k in METRICS[:4])
        lines.append(line)
    return '\n'.join(lines)


def watch(run_id=None, once=False, tail_lines=40, parent=PARENT, expected_pid=None):
    printed = None
    handle = None
    deadline = time.monotonic() + 90
    try:
        while True:
            try:
                selected = validate_id(run_id or (Path(parent) / 'LATEST').read_text(encoding='utf-8').strip())
                base = Path(parent) / selected
                suite = json.loads((base / 'suite.json').read_text(encoding='utf-8'))
            except (FileNotFoundError, json.JSONDecodeError):
                if once or time.monotonic() > deadline or (expected_pid and not process_exists(expected_pid)):
                    print('No running suite appeared; inspect ' + str(Path(parent) / 'launchers/<run-id>.log'), flush=True)
                    return 2
                if printed is None:
                    print('Waiting for the queue to initialize...', flush=True)
                    printed = 'waiting'
                time.sleep(1)
                continue
            current = status_lines(suite)
            if current != printed:
                print('\n' + current + '\n', flush=True)
                printed = current
            if handle is None:
                try:
                    handle = (base / 'suite.log').open('rb')
                except FileNotFoundError:
                    if once:
                        return 0
                    time.sleep(1)
                    continue
                if tail_lines >= 0:
                    initial = handle.read().decode('utf-8', errors='replace').splitlines()
                    print('\n'.join(initial[-tail_lines:] if tail_lines else []), flush=True)
            data = handle.read()
            if data:
                print(data.decode('utf-8', errors='replace'), end='', flush=True)
            if once or suite['status'] in FINISHED:
                return 1 if suite['status'] in {'failed', 'interrupted'} else 0
            if not process_exists(suite.get('launcher_pid')):
                print('Launcher is no longer alive; the unfinished state is preserved for diagnosis.', flush=True)
                return 2
            time.sleep(1)
    except KeyboardInterrupt:
        print('\nMonitor stopped. The background queue was NOT stopped.', flush=True)
        return 0
    finally:
        if handle is not None:
            handle.close()

