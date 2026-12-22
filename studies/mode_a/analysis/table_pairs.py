#!/usr/bin/env python3
"""Table 19 of the paper (paired runs with and without Mode A) from the result tables of this study.

Stress family: results/stress_table.md, the fixtures with a Mode A entry.  Certified only with
(without) Mode A: arm on certified and arm off not (and the reverse); different control: outcome
'returned control differs'; PDE solves: sums over the pairs.
Biased surrogate gradient: results/biased_pairs.csv, family S (state-residual training).  The
anchored terminal test at the entries of the shipped loop is applied to arm on from the logs
(results/entry_test_from_logs.csv): where it changes the returned control, the values after it
are used.  Better / worse: outcome of the pair (C2: distance to the optimum, C4: J/J* - 1).
Also prints the ranges of J/J* - 1 on C4 with and without Mode A.

Output: results/table_pairs.csv (refuses to overwrite with --out pointing to an existing file).

    python table_pairs.py --results ../results --out ../results/table_pairs.csv
"""
import argparse
import csv
import os
import sys


def md_rows(path):
    rows = [l for l in open(path) if l.startswith("|")]
    head = [h.strip() for h in rows[0].strip().strip("|").split("|")]
    return [dict(zip(head, [c.strip() for c in r.strip().strip("|").split("|")])) for r in rows[2:]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    if os.path.exists(A.out):
        sys.exit(f"{A.out} exists")
    out = []
    # stress family
    st = [r for r in md_rows(os.path.join(A.results, "stress_table.md")) if r["entry"] != "none"]
    cert = [tuple(x.strip() != "no" for x in r["certified on / off"].split("/")) for r in st]
    on_s = sum(int(r["PDE solves on / off"].split("/")[0]) for r in st)
    off_s = sum(int(r["PDE solves on / off"].split("/")[1]) for r in st)
    out.append(dict(family="stress (E1, E3, futility, tol)", pairs=len(st),
                    certified_only_with=sum(a and not b for a, b in cert),
                    certified_only_without=sum(b and not a for a, b in cert),
                    different_control=sum(r["outcome"] == "returned control differs" for r in st),
                    better_with=None, worse_with=None, pde_with=on_s, pde_without=off_s))
    # biased surrogate gradient
    bp = [r for r in csv.DictReader(open(os.path.join(A.results, "biased_pairs.csv"))) if r["family"] == "S"]
    et = {r["fixture"]: r for r in csv.DictReader(open(os.path.join(A.results, "entry_test_from_logs.csv")))}
    ok = lambda s: s.startswith("certified")
    jon, joff = [], []
    for r in bp:
        if r["case"] == "C4":
            j = float(r["J_rel_on"])
            e = et.get(r["fixture"])
            if e and e["returned_control_changes"] == "True" and e["J_rel_after"] not in ("", "nan"):
                j = float(e["J_rel_after"])
            jon.append(j)
            joff.append(float(r["J_rel_off"]))
    out.append(dict(family="biased surrogate gradient", pairs=len(bp),
                    certified_only_with=sum(ok(r["status_on"]) and not ok(r["status_off"]) for r in bp),
                    certified_only_without=sum(ok(r["status_off"]) and not ok(r["status_on"]) for r in bp),
                    different_control=sum(r["outcome_with_fix"] != "same control" for r in bp),
                    better_with=sum(r["outcome_with_fix"] == "on better" for r in bp),
                    worse_with=sum(r["outcome_with_fix"] == "on worse" for r in bp),
                    pde_with=sum(int(float(r["pde_on"])) for r in bp), pde_without=sum(int(float(r["pde_off"])) for r in bp)))
    with open(A.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for r in out:
        print(r)
    print(f"C4, J/J*-1 with Mode A {min(jon):.2f}-{max(jon):.2f}, without {min(joff):.2f}-{max(joff):.2f}")


if __name__ == "__main__":
    main()
