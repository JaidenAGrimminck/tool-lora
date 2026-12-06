"""Check real Python execution; isolate interpreter repair without editing old envs.

Run with working system Python3.6+ on the login node. No GPU/model loading.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

PREFIX = 'TOOL_LORA_RUNTIME_OK '
VERSION_CODE = "import sys,json;print('TOOL_LORA_RUNTIME_OK '+json.dumps({'python':list(sys.version_info[:3]),'executable':sys.executable}),flush=True)"
IMPORT_CODE = """import sys,json,torch,transformers,accelerate,datasets
assert sys.version_info[:2] == (3,10), 'Expected Python3.10'
versions={'torch':torch.__version__,'transformers':transformers.__version__,'accelerate':accelerate.__version__,'datasets':datasets.__version__}
expected={'torch':'2.6.0','transformers':'4.51.3','accelerate':'1.6.0','datasets':'3.6.0'}
for name,wanted in expected.items():
    assert versions[name].split('+')[0] == wanted, (name,versions[name],wanted)
assert torch.arange(4).sum().item() == 6
print('TOOL_LORA_RUNTIME_OK '+json.dumps({'python':list(sys.version_info[:3]),'executable':sys.executable,'versions':versions,'cpu_tensor_check':True}),flush=True)
"""


def probe(python, imports=False):
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', ACCELERATE_USE_CPU='true', PYTHONUNBUFFERED='1')
    for name in ('PYTHONHOME', 'PYTHONSTARTUP'):
        environment.pop(name, None)
    command = [str(python), '-I', '-u', '-c', IMPORT_CODE if imports else VERSION_CODE]
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True, env=environment, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, {'command': command, 'error': str(error)}
    markers = [line[len(PREFIX):] for line in result.stdout.splitlines() if line.startswith(PREFIX)]
    evidence = {'command': command, 'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    if result.returncode != 0 or not markers:
        evidence['problem'] = 'Interpreter did not execute the required probe, even if its exit code was zero'
        return None, evidence
    try:
        value = json.loads(markers[-1])
        if value['python'][:2] != [3, 10]:
            evidence['problem'] = 'Python ABI must remain3.10 to reuse the pinned binary packages'
            return None, evidence
        return value, evidence
    except (ValueError, KeyError, TypeError) as error:
        evidence['problem'] = str(error)
        return None, evidence


def ensure(root, base):
    root, base = Path(root).resolve(), Path(base).resolve()
    runtime = root / 'tmp/eval_runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    old = base / '.venv/bin/python'
    evidence = {'old_python': str(old), 'old_environment_modified': False}
    try:
        evidence['old_resolved_python'] = str(old.resolve())
        evidence['old_python_file_bytes'] = old.stat().st_size
    except OSError as error:
        evidence['old_python_stat_error'] = str(error)
    print('CPU runtime check: checking that Python really executes code...', file=sys.stderr, flush=True)
    valid, details = probe(old)
    evidence['old_probe'] = details
    evidence['healthy'] = False
    (runtime / 'health.json').write_text(json.dumps(evidence, indent=2) + '\n')
    selected = old
    if valid is None:
        print('Existing interpreter failed its execution probe. Preparing an isolated Python3.10.22; old environment untouched.', file=sys.stderr, flush=True)
        print(json.dumps(details, indent=2), file=sys.stderr, flush=True)
        uv = shutil.which('uv')
        if uv is None:
            candidate = Path.home() / '.local/bin/uv'
            uv = str(candidate) if candidate.is_file() else None
        if uv is None:
            (runtime / 'health.json').write_text(json.dumps(evidence, indent=2) + '\n')
            raise RuntimeError('uv is unavailable for isolated interpreter repair; no GPU job submitted')
        installs = runtime / 'managed-python'
        environment = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(installs),
                           UV_PYTHON_BIN_DIR=str(runtime / 'bin'), UV_PYTHON_INSTALL_BIN='0')
        subprocess.run([uv, 'python', 'install', '3.10.22'], env=environment,
                       stdin=subprocess.DEVNULL, stdout=sys.stderr, stderr=sys.stderr, check=True, timeout=600)
        binaries = sorted(installs.glob('*/bin/python3.10'))
        fresh = None
        for candidate in binaries:
            checked, detail = probe(candidate)
            if checked and checked['python'] == [3, 10, 22]:
                fresh = candidate
                evidence['fresh_base_probe'] = detail
                break
        if fresh is None:
            raise RuntimeError('No working isolated Python3.10.22 after installation; no GPU job submitted')
        site = base / '.venv/lib/python3.10/site-packages'
        if not site.is_dir():
            raise RuntimeError('Pinned Python3.10 packages missing; stopped before GPU submission')
        private_env = runtime / 'venv'
        if not private_env.exists():
            subprocess.run([str(fresh), '-m', 'venv', '--without-pip', str(private_env)],
                           stdin=subprocess.DEVNULL, stdout=sys.stderr, stderr=sys.stderr, check=True, timeout=120)
        # Reuse package bytes read-only. The new interpreter/venv live in this worktree.
        private_site = private_env / 'lib/python3.10/site-packages'
        private_site.mkdir(parents=True, exist_ok=True)
        (private_site / 'preserved_tool_lora_packages.pth').write_text(
            'import site; site.addsitedir({!r})\n'.format(str(site.resolve())))
        selected = private_env / 'bin/python'
        evidence['isolated_interpreter_repair'] = True
    else:
        evidence['isolated_interpreter_repair'] = False
    print('CPU runtime check: checking the original pinned ML packages...', file=sys.stderr, flush=True)
    checked, details = probe(selected, imports=True)
    evidence['selected_python'] = str(selected)
    evidence['package_probe'] = details
    evidence['healthy'] = checked is not None
    if checked is not None:
        evidence['verified_versions'] = checked['versions']
    (runtime / 'health.json').write_text(json.dumps(evidence, indent=2) + '\n')
    if checked is None:
        print(json.dumps(details, indent=2), file=sys.stderr, flush=True)
        raise RuntimeError('Pinned ML packages did not pass the CPU probe; no GPU submitted. See tmp/eval_runtime/health.json')
    # Consume stdout as a path only after the strict execution/import probes passed.
    (runtime / 'python_path.txt').write_text(str(selected) + '\n')
    print('Runtime healthy: Python{}; pinned torch/transformers/accelerate/datasets verified.'.format(
          '.'.join(map(str, checked['python']))), file=sys.stderr, flush=True)
    return selected


def main():
    if len(sys.argv) != 3:
        raise SystemExit('Usage: ensure_eval_runtime.py NEW_WORKTREE EXISTING_BASE_REPO')
    print(ensure(sys.argv[1], sys.argv[2]), flush=True)


if __name__ == '__main__':
    main()
