"""
Pack dataset files into one zip (Zip64, deflate) and write its SHA-256 next to it.

    python data_processing/zip_dataset.py release/annotated_cases_v2_pr59_public.zip annotated_cases_v2_pr59_public.csv annotated_cases_v2_pr59_public.csv.scrub_report.json [--level 6]

Every file is stored under its own name. The input files are only read; an existing zip is not overwritten without --force; the zip is written under a temporary name, tested
(`zipfile.testzip`: every CRC) and then moved into place. `<zip>.sha256` has the line `<hash>  <name>` that `sha256sum -c` understands.
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data_processing.atomic_io import atomic_path      # noqa: E402


def sha256_of(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def make_zip(destination, files, level=6):
    destination = Path(destination)
    with atomic_path(destination) as temporary:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=level, allowZip64=True) as z:
            for name in files:
                z.write(name, arcname=Path(name).name)
        with zipfile.ZipFile(temporary) as z:
            bad = z.testzip()
            if bad:
                raise RuntimeError(f"CRC error in {bad}")
    digest = sha256_of(destination)
    Path(f"{destination}.sha256").write_text(f"{digest}  {destination.name}\n")
    return digest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("zip")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--level", type=int, default=6)
    ap.add_argument("--force", action="store_true", help="overwrite an existing zip")
    args = ap.parse_args(argv)
    if Path(args.zip).exists() and not args.force:
        ap.error(f"{args.zip} exists (use --force)")
    names = [Path(f).name for f in args.files]
    if len(set(names)) != len(names):
        ap.error("two files have the same name")
    print(make_zip(args.zip, args.files, args.level), args.zip)


if __name__ == "__main__":
    main()
