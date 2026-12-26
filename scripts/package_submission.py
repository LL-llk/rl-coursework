import argparse
import os
import sys
import tarfile
import zipfile
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SKIP = ["*.pt", "__pycache__", "*.pyc", ".DS_Store", "tb", "debug*"]
PRIVATE = ["Linkai_Liu.pdf", "00_START_HERE.md", "*HANDOVER*.md", "CLAUDE*.md", "ANTIGRAVITY*.md", "paper_overleaf*", "PLAN.md", "PAPER_TABLES_DATA.md",
           "REFERENCE_VERIFICATION.md", "references.bib", "Coursework Brief*.pdf", "*.env", "*secret*", "*token*"]
NOT_REPORTED = ["paper_mujoco", "paper_fig3", "openai_fig3_superseded", "ppo_*", "openai_tune", "delay_tune", "predict_dev", "filter_dev"]
TOP = ["README.md", "ATTRIBUTION.md", "requirements.lock.txt", "requirements-mujoco.lock.txt", "requirements-sb3.lock.txt", "requirements-atari.lock.txt",
       "src", "configs", "scripts", "tests", "figures", "docs", "third_party", "results/processed"]
GITIGNORE = "results/raw/*\n!results/raw/README.md\n*.pt\n__pycache__/\n*.pyc\n.DS_Store\n*.zip\n*.tar.gz\n"


def skipped(rel):
    return any(fnmatch(part, pat) for part in PurePosixPath(rel).parts for pat in SKIP)


def walk(top):
    base = ROOT / top
    if base.is_file():
        yield top
        return
    for d, dirs, files in os.walk(base):
        dirs[:] = sorted(x for x in dirs if not skipped(x))
        for f in sorted(files):
            rel = (Path(d) / f).relative_to(ROOT).as_posix()
            if not skipped(rel):
                yield rel


def files(tier, with_code=True):
    out = [f for t in TOP if (ROOT / t).exists() for f in walk(t)] if with_code else []
    if tier in (1, 2):
        for entry in sorted((ROOT / "results/raw").iterdir()):
            if tier == 2 and any(fnmatch(entry.name, p) for p in NOT_REPORTED):
                continue
            out += list(walk(entry.relative_to(ROOT).as_posix()))
    bad = [f for f in out if any(fnmatch(PurePosixPath(f).name, p) for p in PRIVATE)]
    if bad:
        sys.exit(f"private files would be packed, stopping: {bad[:10]}")
    return out


def size(fs):
    return sum((ROOT / f).stat().st_size for f in fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["repo", "raw", "supp", "sizes"])
    ap.add_argument("--tier", type=int, choices=[1, 2, 3], default=None)
    ap.add_argument("--out", type=Path, default=ROOT.parent / "submission_build")
    a = ap.parse_args()
    if a.what == "sizes":
        for t in (1, 2, 3):
            fs = files(t)
            print(f"tier {t}: {len(fs)} files, {size(fs) / 1e6:.0f} MB uncompressed")
        print(f"raw only, tier 1: {size(files(1, False)) / 1e6:.0f} MB; tier 2: {size(files(2, False)) / 1e6:.0f} MB")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "repo":
        dest = a.out / "rl-coursework"
        if dest.exists():
            sys.exit(f"{dest} exists; remove it first")
        for f in files(3):
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            (dest / f).write_bytes((ROOT / f).read_bytes())
        (dest / ".gitignore").write_text(GITIGNORE)
        (dest / "results/raw").mkdir(parents=True, exist_ok=True)
        (dest / "results/raw/README.md").write_text("Raw logs are not in git. Download results_raw.tar.gz from the release (see the main README) and unpack it in the repository root.\n")
        print(f"wrote {dest} ({len(files(3))} files)")
    elif a.what == "raw":
        tier = a.tier or 1
        assert tier in (1, 2), "raw archives are tier 1 or 2"
        path, fs = a.out / ("results_raw.tar.gz" if tier == 1 else "results_raw_reported.tar.gz"), files(tier, with_code=False)
        with tarfile.open(path, "w:gz", compresslevel=6) as tar:
            for f in fs:
                tar.add(ROOT / f, arcname=f, recursive=False)
        print(f"wrote {path}: {len(fs)} files, {path.stat().st_size / 1e6:.0f} MB")
    else:
        tier = a.tier or 3
        path, fs = a.out / f"Linkai_Liu_supplementary{'' if tier == 3 else f'_tier{tier}'}.zip", files(tier)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in fs:
                z.write(ROOT / f, f"rl-coursework/{f}")
        print(f"wrote {path}: {len(fs)} files, {path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
