from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tool_selection.scripts import ensure_eval_runtime as runtime


class RuntimeChecks(unittest.TestCase):
    def test_silent_zero_exit_is_not_accepted_as_working_python(self):
        result = SimpleNamespace(returncode=0, stdout='', stderr='')
        with patch.object(runtime.subprocess, 'run', return_value=result):
            value, evidence = runtime.probe('/fake/python')
        self.assertIsNone(value)
        self.assertIn('even if its exit code was zero', evidence['problem'])

    def test_exec_format_failure_is_recorded(self):
        with patch.object(runtime.subprocess, 'run', side_effect=OSError(8, 'Exec format error')):
            value, evidence = runtime.probe('/empty/python')
        self.assertIsNone(value)
        self.assertIn('Exec format error', evidence['error'])

    def test_probe_requires_python310_abi_and_machine_readable_marker(self):
        value = {'python': [3, 12, 1], 'executable': '/wrong/python'}
        response = SimpleNamespace(returncode=0, stdout=runtime.PREFIX + json.dumps(value), stderr='')
        with patch.object(runtime.subprocess, 'run', return_value=response):
            checked, evidence = runtime.probe('/wrong/python')
        self.assertIsNone(checked)
        self.assertIn('ABI', evidence['problem'])

    def test_healthy_old_runtime_is_reused_without_install_or_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            old = base / 'old/.venv/bin/python'
            old.parent.mkdir(parents=True)
            old.write_bytes(b'preserved interpreter bytes')
            root = base / 'new'
            values = {'python': [3, 10, 22], 'versions': {'torch': '2.6.0'}}
            with patch.object(runtime, 'probe', return_value=(values, {'returncode': 0})), \
                 patch.object(runtime.subprocess, 'run') as commands, redirect_stderr(io.StringIO()):
                selected = runtime.ensure(root, base / 'old')
            self.assertEqual(selected, old)
            self.assertEqual(old.read_bytes(), b'preserved interpreter bytes')
            commands.assert_not_called()
            health = json.loads((root / 'tmp/eval_runtime/health.json').read_text())
            self.assertTrue(health['healthy'])
            self.assertFalse(health['old_environment_modified'])

    def test_isolated_interpreter_repair_does_not_replace_old_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            old_repo, root = base / 'old', base / 'new'
            old = old_repo / '.venv/bin/python'
            old.parent.mkdir(parents=True)
            old.write_bytes(b'broken original')
            old_site = old_repo / '.venv/lib/python3.10/site-packages'
            old_site.mkdir(parents=True)
            (old_site / 'untouched-package.txt').write_text('original packages')
            values = {'python': [3, 10, 22], 'versions': {'torch': '2.6.0'}}
            def command(arguments, **kwargs):
                if arguments[:3] == ['/fake/uv', 'python', 'install']:
                    self.assertEqual(arguments[3], '3.10.22')
                    new = Path(kwargs['env']['UV_PYTHON_INSTALL_DIR']) / 'cpython-test/bin/python3.10'
                    new.parent.mkdir(parents=True)
                    new.write_bytes(b'fresh interpreter')
                else:
                    folder = Path(arguments[-1])
                    (folder / 'bin').mkdir(parents=True)
                    (folder / 'bin/python').write_bytes(b'private venv interpreter')
                return SimpleNamespace(returncode=0)
            with patch.object(runtime, 'probe', side_effect=[(None, {'returncode': 0, 'problem': 'silent'}),
                       (values, {'returncode': 0}), (values, {'returncode': 0})]), \
                 patch.object(runtime.shutil, 'which', return_value='/fake/uv'), \
                 patch.object(runtime.subprocess, 'run', side_effect=command), redirect_stderr(io.StringIO()):
                selected = runtime.ensure(root, old_repo)
            self.assertNotEqual(selected, old)
            self.assertEqual(old.read_bytes(), b'broken original')
            self.assertEqual((old_site / 'untouched-package.txt').read_text(), 'original packages')
            self.assertTrue((root / 'tmp/eval_runtime/venv/lib/python3.10/site-packages/preserved_tool_lora_packages.pth').is_file())
            self.assertTrue(json.loads((root / 'tmp/eval_runtime/health.json').read_text())['healthy'])

    def test_package_failure_is_loud_and_does_not_write_runtime_path(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            with patch.object(runtime, 'probe', side_effect=[({'python': [3, 10, 22]}, {'returncode': 0}),
                       (None, {'returncode': 1, 'stderr': 'native import failed'})]), redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'no GPU submitted'):
                    runtime.ensure(base / 'new', base / 'old')
            self.assertFalse((base / 'new/tmp/eval_runtime/python_path.txt').exists())
            health = json.loads((base / 'new/tmp/eval_runtime/health.json').read_text())
            self.assertFalse(health['healthy'])


if __name__ == '__main__':
    unittest.main()
