


from pathlib import Path
import time

RAW_GZ = Path("data/raw/openslr11/librispeech-lm-norm.txt.gz")
RAW_TXT = Path("data/raw/openslr11/librispeech-lm-norm.txt")
OUT = Path("logs/openslr11_evidence.txt")

def human_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(n)
    for u in units:
        if size < 1024 or u == units[-1]:
            return f"{size:.2f} {u}"
        size /= 1024
    return f"{size:.2f} B"

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    if not RAW_GZ.exists():
        raise SystemExit(f"Missing: {RAW_GZ} (download it first)")
    if not RAW_TXT.exists():
        raise SystemExit(f"Missing: {RAW_TXT} (run gunzip -k first)")

    gz_size = RAW_GZ.stat().st_size
    txt_size = RAW_TXT.stat().st_size

    t0 = time.time()
    n_lines = 0
    sample = []
    with RAW_TXT.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            n_lines += 1
            if i < 5:
                sample.append(line.rstrip("\n"))
    elapsed = time.time() - t0

    with OUT.open("w", encoding="utf-8") as out:
        out.write("OpenSLR SLR11 - LibriSpeech LM Evidence\n")
        out.write("======================================\n\n")
        out.write(f"GZ path:  {RAW_GZ.resolve()}\n")
        out.write(f"TXT path: {RAW_TXT.resolve()}\n\n")
        out.write(f"GZ size:  {human_bytes(gz_size)}\n")
        out.write(f"TXT size: {human_bytes(txt_size)}\n")
        out.write(f"Total lines: {n_lines}\n")
        out.write(f"Line count time (sec): {elapsed:.2f}\n\n")
        out.write("Sample lines:\n")
        for s in sample:
            out.write(f"- {s}\n")

    print(f"Wrote evidence: {OUT.resolve()}")

if __name__ == "__main__":
    main()
