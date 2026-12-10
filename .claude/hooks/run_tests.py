"""
PostToolUse hook: runs the unit tests, in the `kpuu` conda env, after Claude edits main.py or a
Python file in src/.
Reads the hook payload from stdin. Exits 0 when the tests pass or the edited file is elsewhere;
exits 2 with the pytest output on stderr when tests fail, so Claude sees the failures.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

payload = json.load(sys.stdin)
edited = payload.get('tool_input', {}).get('file_path') or payload.get('tool_response', {}).get('filePath')
if not edited:
    sys.exit(0)
try:
    rel = Path(edited).resolve().relative_to(ROOT)
except ValueError:
    sys.exit(0)
if not (rel == Path('main.py') or (rel.parts[0] == 'src' and rel.suffix == '.py')):
    sys.exit(0)

# The hook itself only needs the standard library; the tests need the `kpuu` env from environment.yml
conda = os.environ.get('CONDA_EXE', 'conda')
result = subprocess.run([conda, 'run', '-n', 'kpuu', 'python', '-m', 'pytest', '-q'],
                        cwd=ROOT, capture_output=True, text=True)
# 5 means no tests were collected
if result.returncode in (0, 5):
    sys.exit(0)
output = (result.stdout + result.stderr).strip().splitlines()
print(f'Unit tests failed after editing {rel}:\n' + '\n'.join(output[-80:]), file=sys.stderr)
sys.exit(2)
