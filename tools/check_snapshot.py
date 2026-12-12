"""Check the source archive without data, model weights or GPUs."""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT/"configs/source_sha256.json").read_text())
    for name, expected in manifest.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    scripts = list((ROOT/"scripts").rglob("*.py")) + list((ROOT/"2").rglob("*.py"))
    for path in scripts:
        ast.parse(path.read_bytes(), filename=str(path))
    mapping = json.loads((ROOT/"scripts/viamed_historical_pair_reproduction_20261210/source_manifest.json").read_text())
    for entry in mapping.values():
        if entry["path"].endswith(".py"):
            relative = entry["path"].removeprefix("/home/liuyuli/code-ty/6/")
            assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == entry["sha256"]
    path = ROOT/"scripts/viamed_single_recovery_credit_v3_balanced/recovery_credit.py"
    spec = importlib.util.spec_from_file_location("credit_snapshot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    probabilities = [0.2, 0.8]
    c = module.coefficients(probabilities, [(0, 1)], 0.1)
    assert math.isclose(sum(c), 0.0, abs_tol=1e-12)
    assert c[0] < 0 < c[1]
    assert math.isclose(c[1], 0.08, abs_tol=1e-12)
    h = 1e-6
    def loss(z):
        return -0.1*math.log(math.exp(z)/(math.exp(z)+probabilities[1]))
    z = math.log(probabilities[0])
    derivative = (loss(z+h)-loss(z-h))/(2*h)
    assert math.isclose(derivative, c[0], abs_tol=1e-9)
    print("PASS", len(manifest), "source/config hashes,", len(scripts),
          "Python files, frozen imports, pair coefficient finite difference")


if __name__ == "__main__":
    main()
