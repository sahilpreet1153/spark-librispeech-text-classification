

from __future__ import annotations
import os
import sys
from pathlib import Path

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
        from huggingface_hub import snapshot_download
    except Exception as e:
        print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub", file=sys.stderr)
        print("Details:", e, file=sys.stderr)
        return 1

    repo_id = "openslr/librispeech_lm"
    out_dir = Path("data/raw/librispeech_lm").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading dataset: {repo_id}")
    print(f"Output folder: {out_dir}")

   
    local_path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(out_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
    )

    print("\nDownload completed.")
    print("Local path:", local_path)

 
    size_b = folder_size_bytes(out_dir)
    print("Folder size:", human_bytes(size_b))

    print("\nTop-level contents:")
    for item in sorted(out_dir.iterdir()):
        if item.is_dir():
            print("DIR ", item.name)
        else:
            print("FILE", item.name)

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
