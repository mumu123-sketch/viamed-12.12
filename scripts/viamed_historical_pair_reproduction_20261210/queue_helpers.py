from contextlib import contextmanager
from itertools import permutations
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path("/home/liuyuli/code-ty/6")
SOURCE = ROOT / "scripts/viamed_crosscomplaint_state_transition_rl_v1"
ACTION = ROOT / "scripts/viamed_crosscomplaint_action_policy_v1"
PARENT = ROOT / "outputs/viamed_crosscomplaint_state_transition_rl_v1"
ACTION_OUT = ROOT / "outputs/viamed_crosscomplaint_action_policy_v1"
OUT = ROOT / "outputs/viamed_crosscomplaint_boundary_reproduction_v1"
LOCKS = ROOT / "2/outputs/gpu_locks"
NEEDS_TRAIN = (21248, 17920)
NEEDS_EVAL = (21248,)
EXCLUDED = {"0", "6"}

def digest(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)

def prepare():
    if OUT.exists():
        raise FileExistsError(f"Refusing to reuse existing reproduction output: {OUT}")
    OUT.mkdir(mode=0o700, parents=True)
    for name in ("release.json", "review.json", "schedule.json", "states.json",
                 "reference.json", "reference_receipt.json"):
        shutil.copy2(PARENT / name, OUT / name)
    shutil.copy2(ACTION_OUT / "task_manifest.json", OUT / "task_manifest.json")
    release = read(OUT / "release.json")
    assert release["seed"] == 20261091 and release["opportunities"] == 128
    assert release["checkpoint"] == str(ROOT / "outputs/viamed_crosscomplaint_basic_flow_sft_v1/shared_sft/checkpoint-0001356")
    assert digest(OUT / "schedule.json") == release["schedule_sha256"]
    assert read(OUT / "review.json")["approved"]
    assert read(OUT / "reference_receipt.json")["sha256"] == digest(OUT / "reference.json")
    manifest = read(OUT / "task_manifest.json")
    assert len(manifest["tasks"]) == 1439
    save(OUT / "reproduction.json", {
        "purpose": "isolated retraining reproduction of historical 4B Boundary row",
        "source_release_sha256": digest(OUT / "release.json"),
        "seed": release["seed"],
        "opportunities": release["opportunities"],
        "sft_checkpoint": release["checkpoint"],
        "schedule_sha256": release["schedule_sha256"],
        "evaluation_manifest_sha256": digest(OUT / "task_manifest.json"),
        "target_historical_metrics": {"ordinary": "242/300", "single_recovery": "32/900", "composite_recovery": "0/239"},
        "locked_test_used": False,
        "status": "QUEUED"
    })
    save(OUT / "status.json", {"stage": "PREPARED_WAITING_GPU", "pid": os.getpid(), "updated": time.time()})

def cards():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        text=True)
    return {i: (uuid, int(free)) for line in out.splitlines()
            for i, uuid, free in [[part.strip() for part in line.split(",")]]
            if i not in EXCLUDED}

@contextmanager
def reserve(requirements):
    previous = {}
    while True:
        current = cards()
        for indices in permutations(sorted(current, key=lambda i: -current[i][1]), len(requirements)):
            if any(i not in previous or previous[i][0] != current[i][0]
                   or min(previous[i][1], current[i][1]) < needed
                   for i, needed in zip(indices, requirements)):
                continue
            leases = []
            try:
                try:
                    for index in indices:
                        lock = (LOCKS / f"gpu_{index}.lock").open("a")
                        leases.append(lock)
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                fresh = cards()
                if any(i not in fresh or fresh[i][0] != current[i][0] or fresh[i][1] < needed
                       for i, needed in zip(indices, requirements)):
                    continue
                yield indices, [fresh[i][0] for i in indices], leases
                return
            finally:
                for lease in leases:
                    lease.close()
        previous = current
        save(OUT / "status.json", {
            "stage": "WAITING_TRAIN_GPU" if len(requirements) == 2 else "WAITING_EVALUATION_GPU",
            "pid": os.getpid(), "required_free_mib": list(requirements),
            "excluded_gpus": sorted(EXCLUDED), "updated": time.time()
        })
        time.sleep(15)

def worker_train():
    sys.path.insert(0, str(SOURCE))
    spec = importlib.util.spec_from_file_location("boundary_repro_train", SOURCE / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = OUT
    module.run("boundary")

def worker_evaluate():
    sys.path.insert(0, str(ACTION))
    spec = importlib.util.spec_from_file_location("boundary_repro_evaluate", ACTION / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    evaluation = OUT / "boundary/evaluation"
    evaluation.mkdir(parents=True, exist_ok=False)
    source_release = read(ACTION_OUT / "release.json")
    frozen = dict(source_release["models"]["boundary"]["evaluation_release"])
    checkpoint = OUT / "boundary/checkpoint"
    frozen["checkpoint"] = str(checkpoint)
    frozen["checkpoint_files"] = {str(p): digest(p) for p in checkpoint.iterdir() if p.is_file()}
    frozen["training_release_sha256"] = digest(OUT / "release.json")
    frozen["final_training_receipt_sha256"] = digest(OUT / "boundary/trained.json")
    shutil.copy2(OUT / "task_manifest.json", evaluation / "task_manifest.json")
    save(evaluation / "release.json", frozen)
    module.CAMPAIGN = OUT
    module.OUT = evaluation
    module.run()
    result = read(evaluation / "results.json")
    families = result["by_family"]
    summary = {}
    for family, counts in families.items():
        summary[family] = {"tasks": counts["tasks"], "qualified": counts["qualified"]}
    save(OUT / "summary.json", {
        "stage": "COMPLETE", "families": summary,
        "ordinary_expected_tasks": 300, "single_recovery_expected_tasks": 900,
        "composite_recovery_expected_tasks": 239,
        "historical_target": {"ordinary": "242/300", "single_recovery": "32/900", "composite_recovery": "0/239"},
        "test_used": False
    })

def execute(stage, requirements, mode):
    with reserve(requirements) as (indices, uuids, leases):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids),
                   OMP_NUM_THREADS="8", TOKENIZERS_PARALLELISM="false",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        log_path = OUT / f"{stage.lower()}.log"
        with log_path.open("a") as log:
            save(OUT / "status.json", {
                "stage": stage, "pid": os.getpid(), "gpus": indices,
                "gpu_uuids": uuids, "required_free_mib": list(requirements),
                "updated": time.time()
            })
            child = subprocess.Popen(
                [sys.executable, "-B", "-u", str(Path(__file__).resolve()), mode],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                pass_fds=tuple(lock.fileno() for lock in leases))
            code = child.wait()
        if code:
            raise RuntimeError(f"{stage} worker exited with {code}")

def run():
    with (OUT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        release = read(OUT / "release.json")
        assert digest(OUT / "release.json") == read(OUT / "reproduction.json")["source_release_sha256"]
        if not (OUT / "boundary/trained.json").exists():
            execute("TRAINING", NEEDS_TRAIN, "worker-train")
        execute("EVALUATING", NEEDS_EVAL, "worker-evaluate")
        save(OUT / "status.json", {"stage": "COMPLETE", "updated": time.time(), "test_used": False})

if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "prepare":
        prepare()
    elif len(sys.argv) == 2 and sys.argv[1] == "run":
        run()
    elif len(sys.argv) == 2 and sys.argv[1] == "worker-train":
        worker_train()
    elif len(sys.argv) == 2 and sys.argv[1] == "worker-evaluate":
        worker_evaluate()
    else:
        raise SystemExit("usage: reproduce.py prepare|run|worker-train|worker-evaluate")
