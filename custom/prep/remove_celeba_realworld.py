"""Keep only in-house images in a real-world set: move every CelebA file out of real/ and fake/.

Works on Windows, Linux and macOS with any Python 3.8+ (standard library only).

  python remove_celeba_realworld.py                          # asks you to paste the data path, dry run
  python remove_celeba_realworld.py "D:\\path\\to\\data"       # dry run: counts only, nothing moved
  python remove_celeba_realworld.py "D:\\path\\to\\data" --apply   # move the files
  python remove_celeba_realworld.py --apply                  # asks for the path, then moves the files

The path can be the folder that holds real/ and fake/, or its parent (one that holds data/real, data/fake).
On Windows, "Copy as path" in Explorer gives a quoted path: paste it as it is.
CelebA files are recognised by name (case-insensitive "celeba", e.g. crop__celeba_train__..., crop__celeba_test__...).
Nothing is deleted: files go to removed_celeba/{real,fake}/ next to the data folder. To undo, move them back.
Same rule as the one-off cleanup of 2026-12-04 (50,000 files, all from fake/).
"""
import argparse
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

CLASSES = ("real", "fake")


def clean_path(text):
    """Tidy a pasted path: spaces, surrounding quotes, a leading ~."""
    text = text.strip().strip('"').strip("'").strip()
    return Path(text).expanduser()


def find_data(src):
    for d in (src, src / "data"):
        if all((d / c).is_dir() for c in CLASSES):
            return d.resolve()
    return None


def files(folder):
    return sorted(p for p in folder.iterdir() if p.is_file())


def is_celeba(p):
    return "celeba" in p.name.lower()


def source_prefix(name):
    s = re.sub(r"\.(jpg|jpeg|png)$", "", name, flags=re.I)
    s = re.sub(r"^crop__", "", s)
    s = re.sub(r"__.*", "", s)
    return re.sub(r"_?[0-9]+$", "", s)


def main():
    ap = argparse.ArgumentParser(description="Move CelebA files out of a real-world liveness set.")
    ap.add_argument("path", nargs="?", help="data folder (holds real/ and fake/) or its parent")
    ap.add_argument("--apply", action="store_true", help="move the files (default: dry run, nothing moved)")
    args = ap.parse_args()

    interactive = args.path is None
    src = clean_path(args.path if args.path else input("Paste the real-world data path: "))
    data = find_data(src)
    if data is None:
        print(f"Could not find real/ and fake/ in: {src} (or in {src / 'data'})", file=sys.stderr)
        return 1
    out = data.parent / "removed_celeba"
    print(f"data folder:     {data}")
    print(f"CelebA moves to: {out}")

    skipped = 0
    for c in CLASSES:
        all_files = files(data / c)
        celeba = [p for p in all_files if is_celeba(p)]
        print(f"{c}: {len(all_files)} files, {len(celeba)} CelebA")
        if args.apply and celeba:
            (out / c).mkdir(parents=True, exist_ok=True)
            for p in celeba:
                dest = out / c / p.name
                if dest.exists():  # never overwrite an earlier move
                    skipped += 1
                    continue
                shutil.move(str(p), str(dest))

    if args.apply:
        left = sum("celeb" in p.name.lower() for c in CLASSES for p in files(data / c))
        counts = ", ".join(f"{c} {len(files(data / c))}" for c in CLASSES)
        print(f"after: {counts}, names with 'celeb' left: {left}")
        if skipped:
            print(f"WARNING: {skipped} file(s) not moved: same name already in {out}", file=sys.stderr)
        elif left:
            print("WARNING: some 'celeb' files remain", file=sys.stderr)
    else:
        print("dry run: nothing moved. Add --apply to move the CelebA files.")

    print("remaining sources by filename prefix:")
    for c in CLASSES:
        print(f"== {c}")
        for name, n in Counter(source_prefix(p.name) for p in files(data / c)).most_common(12):
            print(f"{n:8d} {name}")

    if interactive and sys.platform == "win32":  # keep a double-clicked window open
        input("Press Enter to close.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
