"""Run the released data-only queue once on the server."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from cohort import atom_json, sha


STAGES = [('catalog',), ('ed',), ('hospital', 'microbiology'), ('hospital', 'radiology'),
          ('hospital', 'poe'), ('hospital', 'pharmacy'), ('hospital', 'emar'),
          ('hospital', 'labs'), ('icu',)]
HERE = Path(__file__).resolve().parent


def run(root, out):
    state = out/'build_status.json'
    with (out/'dataset.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done, failures = [], []
        for stage in STAGES:
            key = '_'.join(stage)
            atom_json(state, dict(phase='RUNNING', pid=os.getpid(), active=key, complete=done,
                                  failures=failures, updated_unix=time.time(), test_used=False))
            with (out/f'{key}.log').open('x') as log:
                result = subprocess.run([sys.executable, '-B', '-u', str(HERE/'build.py'), str(root), *stage],
                                        stdout=log, stderr=subprocess.STDOUT, check=False)
            if result.returncode == 0:
                done.append(key)
            else:
                failures.append(dict(stage=key, code=result.returncode))
        atom_json(state, dict(phase='COMPLETE' if not failures else 'PARTIAL', complete=done,
                              failures=failures, updated_unix=time.time(), test_used=False))


def launch(root, out):
    assert not (out/'build_status.json').exists()
    atom_json(out/'build_release.json', dict(files={p.name: sha(p) for p in sorted(HERE.glob('*.py'))},
              split_manifest_sha256=sha(out/'split_manifest.json'), stages=STAGES,
              test_materialization='sealed; cohort manifest only', gpu_training=False))
    with (out/'driver.log').open('x') as log:
        pid = subprocess.Popen([sys.executable, '-B', '-u', __file__, str(root), 'run'],
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True).pid
    print(json.dumps(dict(pid=pid, status=str(out/'build_status.json'))))


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    out = root/'processed/viamed_multisource_reassessment_v1'
    (run if sys.argv[-1] == 'run' else launch)(root, out)
