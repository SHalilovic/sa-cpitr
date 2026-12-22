#!/usr/bin/env python3
"""Copy a results tree with machine-specific absolute paths removed.

The runs write absolute paths into logs, summary.json (args.outdir), the
runner's manifest.json and the driver's run_manifest.json.  Before any of
these files goes into the anonymous supplement, this script writes a copy of
the tree in which every occurrence of each given prefix is replaced by a
neutral placeholder.  The source tree is not modified, and the destination
must not exist.  Binary files are copied unchanged; a text file whose content
changed is listed in strip_paths_report.json in the destination, with the
SHA-256 of the source and of the copy.  Hashes recorded inside the manifests
refer to the unstripped files.

    python strip_paths.py --src ../runs_modeA_stress --dst ../runs_modeA_stress_anon \\
        --prefix "$STRESS_ROOT" --prefix "$SACPITR_SUPP"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil

TEXT = (".txt", ".json", ".csv", ".md", ".log", ".sh", ".py", ".yaml", ".yml")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True, help="new folder (must not exist)")
    ap.add_argument("--prefix", action="append", required=True,
                    help="absolute path prefix to remove (repeatable; longest first is applied first)")
    ap.add_argument("--placeholder", default="<root>")
    a = ap.parse_args()
    if os.path.exists(a.dst):
        raise SystemExit(f"{a.dst} exists; give a new folder")
    prefixes = sorted({os.path.abspath(p).rstrip("/") for p in a.prefix}, key=len, reverse=True)
    changed = []
    for dp, _dn, fn in os.walk(a.src):
        rel = os.path.relpath(dp, a.src)
        od = os.path.join(a.dst, rel)
        os.makedirs(od, exist_ok=True)
        for f in fn:
            s, d = os.path.join(dp, f), os.path.join(od, f)
            if not f.endswith(TEXT):
                shutil.copy2(s, d)
                continue
            raw = open(s, "rb").read()
            txt = raw.decode("utf-8", errors="surrogateescape")
            new = txt
            for p in prefixes:
                new = new.replace(p, a.placeholder)
            out = new.encode("utf-8", errors="surrogateescape")
            open(d, "wb").write(out)
            shutil.copystat(s, d)
            if out != raw:
                changed.append(dict(file=os.path.normpath(os.path.join(rel, f)), sha256_src=sha(raw), sha256_copy=sha(out)))
    json.dump(dict(placeholder=a.placeholder, n_prefixes=len(prefixes), changed=changed),
              open(os.path.join(a.dst, "strip_paths_report.json"), "w"), indent=1)
    print(f"{len(changed)} text files changed; report in {os.path.join(a.dst, 'strip_paths_report.json')}")


if __name__ == "__main__":
    main()
