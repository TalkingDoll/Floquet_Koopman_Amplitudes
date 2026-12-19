"""Checksums of the data folder (data/results, data/orbits, data/seeds).
  python scripts/data_manifest.py           compare the files in data/ with data/MANIFEST.sha256
  python scripts/data_manifest.py --write   write data/MANIFEST.sha256 for the files now in data/
The manifest lists the SHA-256 of every file under data/ (paths relative to data/)."""
import hashlib, os, sys
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MANIFEST = os.path.join(DATA, "MANIFEST.sha256")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files():
    out = []
    for root, dirs, names in os.walk(DATA):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".ipynb_checkpoints"))
        for n in sorted(names):
            p = os.path.join(root, n)
            if p != MANIFEST:
                out.append(os.path.relpath(p, DATA).replace(os.sep, "/"))
    return sorted(out)


if __name__ == "__main__":
    if "--write" in sys.argv:
        lines = [f"{sha(os.path.join(DATA, f))}  {f}\n" for f in files()]
        with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(lines)
        print(f"{len(lines)} files listed in data/MANIFEST.sha256 (SHA-256 of the manifest: {sha(MANIFEST)})")
        sys.exit()
    if not os.path.exists(MANIFEST):
        sys.exit("data/MANIFEST.sha256 not found: unpack the data archive into data/ (see README, section Data)")
    want = dict(reversed(l.rstrip("\n").split("  ", 1)) for l in open(MANIFEST, encoding="utf-8") if l.strip())
    have = files()
    missing = [f for f in want if f not in have]
    changed = [f for f in want if f in have and sha(os.path.join(DATA, f)) != want[f]]
    extra = [f for f in have if f not in want]
    for label, lst in (("missing", missing), ("changed", changed), ("not in the manifest", extra)):
        for f in lst:
            print(f"{label}: {f}")
    print(f"{len(want)} files in the manifest (its SHA-256: {sha(MANIFEST)}): {len(want) - len(missing) - len(changed)} identical, "
          f"{len(changed)} changed, {len(missing)} missing, {len(extra)} not in the manifest")
    sys.exit(1 if missing or changed else 0)
