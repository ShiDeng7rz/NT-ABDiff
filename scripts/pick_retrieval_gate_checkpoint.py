from pathlib import Path
import re


ROOT = Path("/home/nfs06/liups/diffab-main/logsnew/retrieval_gate_direct/codesign_single_retrieval_gate_2026_04_13__12_00_07_retrieval_gate_direct")


def checkpoint_iter(path: Path):
    match = re.search(r"(\d+)", path.stem)
    return int(match.group(1)) if match else None


print("ROOT", ROOT)
print("exists", ROOT.exists())

for name in ("log.txt", "train.log", "codesign_train.yml", "codesign_train.yaml"):
    path = ROOT / name
    print("file", name, path.exists(), path.stat().st_size if path.exists() else "")

ckpt_dir = ROOT / "checkpoints"
ckpts = []
if ckpt_dir.exists():
    for path in ckpt_dir.glob("*.pt"):
        it = checkpoint_iter(path)
        if it is not None:
            ckpts.append((it, path))
    ckpts.sort()
print("num_ckpts", len(ckpts))
if ckpts:
    print("first_ckpts", [str(p) for _, p in ckpts[:3]])
    print("last_ckpts", [str(p) for _, p in ckpts[-8:]])

log_path = ROOT / "log.txt"
if not log_path.exists():
    raise SystemExit("log.txt not found")

lines = log_path.read_text(errors="ignore").splitlines()
vals = []
for line in lines:
    match = re.search(r"\[val\]\s+Iter\s+(\d+)\s+\|\s+loss\s+([0-9]+(?:\.[0-9]+)?)", line)
    if match:
        vals.append((int(match.group(1)), float(match.group(2)), line.strip()))

if not vals:
    print("NO_PARSED_VALS")
    print("VALIDATION_LIKE_LINES")
    for line in lines:
        if "val" in line.lower() or "validate" in line.lower():
            print(line)
    print("TAIL")
    print("\n".join(lines[-80:]))
    raise SystemExit

best = min(vals, key=lambda item: item[1])
print("parsed_vals", len(vals))
print("best_iter_loss", best[0], best[1])
print("best_line", best[2])
print("last_10_vals")
for item in vals[-10:]:
    print(item[0], item[1], item[2])

if ckpts:
    exact = [path for it, path in ckpts if it == best[0]]
    before = [(it, path) for it, path in ckpts if it <= best[0]]
    after = [(it, path) for it, path in ckpts if it >= best[0]]
    print("exact_ckpt", exact[0] if exact else None)
    print("nearest_le", max(before)[1] if before else None)
    print("nearest_ge", min(after)[1] if after else None)
