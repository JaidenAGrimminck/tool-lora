"""Read-only status/results display using system Python3.6+; no model imports."""
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[2]
receipt = root / 'tmp/two_model_official/submission.json'
if not receipt.is_file():
    raise SystemExit('No new two-model evaluation submission receipt yet.')
submission = json.loads(receipt.read_text())
job = submission.get('job_id')
if not job:
    raise SystemExit('Submission was attempted but no confirmed ID exists. Inspect the receipt before retrying.')
print('Two-model official evaluation job: ' + str(job), flush=True)
subprocess.run(['sacct', '-X', '-j', str(job), '-S', '2026-12-05',
                '--format=JobID,State,Elapsed,ExitCode'])
folder = root / 'official_outputs' / ('job-' + str(job))
status = folder / 'status.json'
if status.is_file():
    saved = json.loads(status.read_text())
    print('Last saved phase: ' + saved['phase'])
    for tag, count in saved.get('model_progress', {}).items():
        print('{}: {}/1600 predictions'.format(tag, count))
    if saved.get('model_errors'):
        print('Worker errors: ' + json.dumps(saved['model_errors']))
else:
    print('No progress file yet; use the scheduler state above.')
report = folder / 'report.json'
if report.is_file():
    result = json.loads(report.read_text())
    for tag, model in result['models'].items():
        print('\n' + tag + ':')
        for row in model['per_file']:
            print('{:<38} {:6.2f}% ({}/200)'.format(row['file'], row['accuracy_percent'], row['correct']))
        for row in model['categories']:
            print('{}: {:.4f}% ({}/{})'.format(row['category'], row['accuracy_percent'], row['correct'], row['examples']))
    if result.get('errors'):
        print('Incomplete model evaluations: ' + json.dumps(result['errors']))
