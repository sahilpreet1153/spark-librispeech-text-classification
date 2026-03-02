


from __future__ import annotations
from pathlib import Path
import os
import sys
import time

def human_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(n)
    for u in units:
        if size < 1024 or u == units[-1]:
            return f"{size:.2f} {u}"
        size /= 1024
    return f"{size:.2f} B"

def folder_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except FileNotFoundError:
                pass
    return total

def main() -> int:
    try:
        from datasets import load_dataset
    except Exception as e:
        print("ERROR: datasets not installed. Run: pip install datasets", file=sys.stderr)
        print("Details:", e, file=sys.stderr)
        return 1

    repo_id = "openslr/librispeech_lm"
    cache_dir = Path("data/raw/hf_cache").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = logs_dir / "librispeech_lm_download_evidence.txt"

    print(f"Preparing dataset: {repo_id}")
    print(f"Cache dir: {cache_dir}")
    print("This step downloads + prepares the dataset (can take time + disk).")

    t0 = time.time()


    ds = load_dataset(repo_id, cache_dir=str(cache_dir))

    t1 = time.time()
    elapsed = t1 - t0

  
    cache_size = folder_size_bytes(cache_dir)

    with evidence_path.open("w", encoding="utf-8") as f:
        f.write("LibriSpeech LM - Download/Preparation Evidence\n")
        f.write("=============================================\n\n")
        f.write(f"Dataset: {repo_id}\n")
        f.write(f"Cache dir: {cache_dir}\n")
        f.write(f"Elapsed seconds: {elapsed:.2f}\n")
        f.write(f"Cache dir size: {human_bytes(cache_size)}\n\n")

        f.write("Splits:\n")
        for split_name, split_ds in ds.items():
            f.write(f"- {split_name}: rows={split_ds.num_rows}, columns={split_ds.column_names}\n")

      
        sample_split = next(iter(ds.keys()))
        f.write("\nSample example:\n")
        f.write(str(ds[sample_split][0]) + "\n")

    print("\nDONE.")
    print(f"Evidence written to: {evidence_path.resolve()}")
    print(f"Cache folder size now: {human_bytes(cache_size)}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
