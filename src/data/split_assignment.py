#!/usr/bin/env python3
"""Cluster-grouped splits (split-v7) for mid and small. Only this step writes split_assignments.json and selection.txt."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # src/data/
import clustering as cl  # noqa: E402

CURATED = HERE / "curated"
CLUSTER_DIR = CURATED / "clustering"
CONFIG = HERE / "split_config.json"
SPLIT_VERSION = "split-v7"
SCALE = "mid"
SMALL = "small"
SPLITS = ("train", "val", "test")
VERSION_RE = re.compile(r"split-v\d+/mid/s\d+/id\d{3}/cut\d{4}-\d{2}-\d{2}/cap\d+")
SMALL_ARCHIVE = ["selection.txt", "split_assignments.json", "cluster_summary.json", "qc_report.tsv",
                 "msa_failures.tsv", "curation_manifest.json", "mmcifs", "alignments"]
TOL = 1e-9


class SplitError(Exception):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def load_config(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("pretrain_cutoff") is None:
        raise SplitError("pretrain_cutoff is null; refusing to split")
    return cfg


def post_cutoff(release: str, cutoff: date) -> bool:
    """False for empty (unknown) release date; unknown is never test-eligible."""
    return bool(release) and date.fromisoformat(release) > cutoff


def read_tsv(path: Path) -> List[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def order_clusters(cluster_ids: Iterable[str], seed: int) -> List[str]:
    """Deterministic hash order shared by the mid draw and the small pool."""
    return sorted(cluster_ids, key=lambda c: hashlib.sha256(f"{seed}:{c}".encode()).hexdigest())


def groups_of(rows: Dict[str, dict]) -> Dict[str, List[dict]]:
    g: Dict[str, List[dict]] = {}
    for r in rows.values():
        g.setdefault(r["cluster_id"], []).append(r)
    return g


def select_train_chains(members: List[dict], cap: int = 10) -> List[dict]:
    """First cap members by (resolution asc, resolved_residues desc, chain_key asc)."""
    order = sorted(members, key=lambda m: (float(m["resolution"]), -int(m["resolved_residues"]), m["chain_key"]))
    return order[:cap]


def select_all_chains(members: List[dict]) -> List[dict]:
    return sorted(members, key=lambda m: m["chain_key"])


def select_for(split: str, members: List[dict], cap: int) -> List[dict]:
    return select_train_chains(members, cap) if split == "train" else select_all_chains(members)


def weight_of(split: str, n: int, cap: int) -> float:
    """Train 1/min(|C|,cap); val and test 1/|C|."""
    return 1.0 / min(n, cap) if split == "train" else 1.0 / n


def draw(clusters: List[str], eligible: Set[str], cfg: dict) -> Dict[str, str]:
    """Test = all eligible clusters; val = first val_clusters non-test clusters by hash order; rest train."""
    test = [c for c in clusters if c in eligible]
    if len(test) < cfg["min_test_clusters"]:
        raise SplitError(f"E={len(test)} < min_test_clusters={cfg['min_test_clusters']}; no split written")
    rest = [c for c in order_clusters(clusters, cfg["seed"]) if c not in eligible]
    if len(rest) < cfg["val_clusters"]:
        raise SplitError(f"non-test clusters {len(rest)} < val_clusters {cfg['val_clusters']}")
    val = set(rest[:cfg["val_clusters"]])
    return {c: "test" if c in eligible else "val" if c in val else "train" for c in clusters}


def load_canonical(cdir: Path, cfg: dict):
    chains = {r["chain_key"]: r for r in read_tsv(cdir / "chain_clusters.tsv")}
    reps = {r["cluster_id"]: r for r in read_tsv(cdir / "representatives.tsv")}
    summary = json.loads((cdir / "cluster_summary.json").read_text(encoding="utf-8"))
    cutoff = date.fromisoformat(cfg["pretrain_cutoff"])
    if summary["cutoff_used"] != cfg["pretrain_cutoff"]:
        raise SplitError("cluster_summary cutoff differs from config")
    if summary["n_chains_in"] != cfg["expected_pool_size"] or summary["n_clusters"] != cfg["expected_clusters"]:
        raise SplitError(f"clustering guard: |K|={summary['n_chains_in']} n_clusters={summary['n_clusters']}")
    if cfg["input_fasta_sha256"] is not None and summary["input_fasta_sha256"] != cfg["input_fasta_sha256"]:
        raise SplitError("input.fasta sha256 differs from pinned value")
    groups = groups_of(chains)
    eligible = {c for c, ms in groups.items() if all(post_cutoff(m["release_date"], cutoff) for m in ms)}
    flagged = {c for c, r in reps.items() if r["eligible_test"] == "1"}
    if eligible != flagged:
        raise SplitError("representatives.eligible_test disagrees with chain_clusters release dates")
    if len(chains) != cfg["expected_pool_size"] or len(groups) != cfg["expected_clusters"]:
        raise SplitError("chain_clusters.tsv differs from guards")
    return chains, reps, summary, eligible


def build_mid(cfg: dict, out_root: Path, cdir: Path, new_version: bool) -> Path:
    sdir = out_root / SCALE
    out = sdir / "split_assignments.json"
    sel = sdir / "selection.txt"
    if out.exists() and not new_version:
        raise SplitError(f"{out} exists; pass --new-version to supersede it")
    if sel.exists() and not out.exists():
        raise SplitError(f"{sel} exists without split_assignments.json; archive it first")
    chains, _, summary, eligible = load_canonical(cdir, cfg)
    if sha256_file(sdir / "cluster_summary.json") != sha256_file(cdir / "cluster_summary.json"):
        raise SplitError("scale cluster_summary.json differs from canonical copy")
    cap = cfg["max_train_per_cluster"]
    groups = groups_of(chains)
    clusters = sorted(groups)
    role = draw(clusters, eligible, cfg)
    chain_out: Dict[str, dict] = {}
    for c in clusters:
        for m in select_for(role[c], groups[c], cap):
            chain_out[m["chain_key"]] = {"split": role[c], "cluster": c,
                                         "weight": weight_of(role[c], len(groups[c]), cap)}
    keys = sorted(chain_out)
    train_n = sum(min(len(groups[c]), cap) for c in clusters if role[c] == "train")
    vt_n = sum(len(groups[c]) for c in clusters if role[c] != "train")
    if len(keys) != train_n + vt_n:
        raise SplitError(f"N={len(keys)} != formula {train_n} + {vt_n}")
    sel_text = "\n".join(keys) + "\n"
    pin = cfg.get("expected_selection_sha256", {}).get(SCALE)
    if pin is not None and sha256_bytes(sel_text.encode()) != pin:  # guard before any swap
        raise SplitError(f"selection sha256 {sha256_bytes(sel_text.encode())} != pinned {pin}; nothing written")
    counts = {s: {"chains": sum(1 for v in chain_out.values() if v["split"] == s),
                  "clusters": sum(1 for c in clusters if role[c] == s)} for s in SPLITS}
    ident = f"id{round(cfg['identity'] * 100):03d}"
    doc = {
        "version": f"{SPLIT_VERSION}/{SCALE}/s{cfg['seed']}/{ident}/cut{cfg['pretrain_cutoff']}/cap{cap}",
        "scale": SCALE, "seed": cfg["seed"], "algorithm": "cluster_grouped_v5",
        "pretrain_cutoff": cfg["pretrain_cutoff"], "train_cap": cap, "weight_rule": cfg["weight_rule"],
        "test_status": "descriptive_only",
        "clustering": {"tool": summary["tool"], "identity": cfg["identity"], "coverage": cfg["coverage"],
                       "cov_mode": cfg["cov_mode"], "cluster_mode": cfg["cluster_mode"],
                       "input_fasta_sha256": summary["input_fasta_sha256"],
                       "cluster_summary_sha256": sha256_file(cdir / "cluster_summary.json")},
        "selection_sha256": sha256_bytes(sel_text.encode()),
        "selection_count": len(keys),
        "selection_count_formula": {"train_capped": train_n, "val_test_all": vt_n},
        "eligibility": {"eligibility_rule": cfg["eligibility_rule"], "E_full": len(eligible),
                        "n_test": counts["test"]["clusters"], "n_val": counts["val"]["clusters"],
                        "min_test_clusters": cfg["min_test_clusters"]},
        "n_chains": len(keys), "n_clusters": len(clusters), "counts": counts,
        "chains": chain_out,
        "sorted_keys": {s: sorted(k for k in keys if chain_out[k]["split"] == s) for s in SPLITS},
    }
    tmp = out.with_name(out.name + ".tmp")
    sel_tmp = sel.with_name(sel.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    sel_tmp.write_text(sel_text, encoding="utf-8")
    validate(out_root, cdir, cfg, path=tmp, sel_path=sel_tmp)  # validate temp files before any swap
    adir = None
    if out.exists():  # previous pair is archived by move (never deleted)
        old_tag = json.loads(out.read_text(encoding="utf-8"))["version"].split("/")[0]
        adir = sdir / "archive" / f"{old_tag}-final"
        for f in (out, sel):
            if f.exists() and (adir / f.name).exists():
                raise SplitError(f"archive target exists, not overwritten: {adir / f.name}")
    moved: List[Tuple[Path, Path]] = []
    new: List[Path] = []
    try:  # pair swap: on any error restore the old pair or leave none; never a mismatched pair
        if adir is not None:
            adir.mkdir(parents=True, exist_ok=True)
            for f in (out, sel):
                if f.exists():
                    os.replace(f, adir / f.name)
                    moved.append((f, adir / f.name))
            print(f"archived previous split and selection -> {adir}")
        os.replace(sel_tmp, sel)
        new.append(sel)
        os.replace(tmp, out)
        new.append(out)
    except BaseException:
        for f in new:  # only files this call wrote
            f.unlink(missing_ok=True)
        for orig, arch in moved:  # only files this call archived
            os.replace(arch, orig)
        for t in (sel_tmp, tmp):
            t.unlink(missing_ok=True)
        raise
    return out


def validate(out_root: Path, cdir: Path, cfg: dict, path: Optional[Path] = None,
             sel_path: Optional[Path] = None) -> None:
    """Checks version, checksums, cluster consistency, weights, val/test rules, cutoff and guards."""
    sdir = out_root / SCALE
    doc = json.loads((path or sdir / "split_assignments.json").read_text(encoding="utf-8"))
    sel_file = sel_path or sdir / "selection.txt"
    if not VERSION_RE.fullmatch(doc["version"]) or doc["scale"] != SCALE:
        raise SplitError(f"bad version pattern or scale: {doc['version']}")
    if f"/cut{doc['pretrain_cutoff']}/" not in doc["version"] or doc["version"].split("/")[-1] != f"cap{doc['train_cap']}":
        raise SplitError("version cutoff or cap differs from document")
    if doc["train_cap"] != cfg["max_train_per_cluster"] or doc["test_status"] != "descriptive_only":
        raise SplitError("train_cap differs from config or test_status not descriptive_only")
    if sha256_file(sel_file) != doc["selection_sha256"]:
        raise SplitError("selection.txt checksum mismatch")
    if sha256_file(cdir / "cluster_summary.json") != doc["clustering"]["cluster_summary_sha256"]:
        raise SplitError("cluster_summary checksum mismatch")
    sel = sel_file.read_text(encoding="utf-8").split()
    chains = doc["chains"]
    if sel != sorted(chains) or len(set(sel)) != len(sel) or doc["selection_count"] != len(sel) != doc["n_chains"]:
        raise SplitError("selection.txt differs from chains keys, is unsorted or count differs")
    rows = {r["chain_key"]: r for r in read_tsv(cdir / "chain_clusters.tsv")}
    reps = {r["cluster_id"]: r["rep_chain_key"] for r in read_tsv(cdir / "representatives.tsv")}
    cutoff = date.fromisoformat(doc["pretrain_cutoff"])
    cap = doc["train_cap"]
    if not set(chains) <= set(rows):
        raise SplitError("selected chain missing from chain_clusters.tsv")
    groups = groups_of(rows)
    by_split: Dict[str, Set[str]] = {s: set() for s in SPLITS}
    for c, ms in groups.items():
        sel_in = [m["chain_key"] for m in ms if m["chain_key"] in chains]
        if not sel_in:
            raise SplitError(f"cluster {c} has no selected chain")
        splits = {chains[k]["split"] for k in sel_in}
        if len(splits) != 1 or any(chains[k]["cluster"] != c for k in sel_in):
            raise SplitError(f"cluster {c} spans splits or mismatches cluster")
        s = splits.pop()
        by_split[s].add(c)
        n = len(ms)
        want = min(n, cap) if s == "train" else n
        if len(sel_in) != want:
            raise SplitError(f"cluster {c}: {len(sel_in)} selected, expected {want} ({s})")
        if s != "train" and set(sel_in) != {m["chain_key"] for m in ms}:
            raise SplitError(f"cluster {c}: val/test must contain all members")
        if s == "train" and reps[c] not in sel_in:
            raise SplitError(f"cluster {c}: representative not among train chains")
        if any(abs(chains[k]["weight"] - weight_of(s, n, cap)) > TOL for k in sel_in):
            raise SplitError(f"cluster {c}: weight differs from rule")
        if abs(sum(chains[k]["weight"] for k in sel_in) - 1.0) > TOL:
            raise SplitError(f"cluster {c}: weights do not sum to 1")
    if sum(len(v) for v in by_split.values()) != len(groups) or set().union(*by_split.values()) != set(groups):
        raise SplitError("clusters not disjoint or not a full cover")
    eligible = {c for c, ms in groups.items() if all(post_cutoff(m["release_date"], cutoff) for m in ms)}
    if len(eligible) < cfg["min_test_clusters"] or by_split["test"] != eligible:
        raise SplitError(f"test clusters differ from eligible set or E < min (E={len(eligible)})")
    if doc["eligibility"]["E_full"] != len(eligible) or len(by_split["val"]) != cfg["val_clusters"]:
        raise SplitError("E_full or val cluster count differs from config")
    want_val = set(order_clusters(sorted(set(groups) - eligible), cfg["seed"])[:cfg["val_clusters"]])
    if by_split["val"] != want_val:
        raise SplitError("val clusters differ from first val_clusters non-test clusters by hash order")
    if len(groups) != cfg["expected_clusters"] or len(rows) != cfg["expected_pool_size"]:
        raise SplitError("clustering guards differ from config")
    if any(not post_cutoff(rows[k]["release_date"], cutoff) for k in doc["sorted_keys"]["test"]):
        raise SplitError("test chain released on or before pretrain_cutoff")
    recount = {s: {"chains": sum(1 for v in chains.values() if v["split"] == s), "clusters": len(by_split[s])}
               for s in SPLITS}
    keys_by = {s: sorted(k for k, v in chains.items() if v["split"] == s) for s in SPLITS}
    if recount != doc["counts"] or keys_by != doc["sorted_keys"]:
        raise SplitError("counts or sorted_keys disagree with chains")
    if doc["n_clusters"] != len(groups) or len(by_split["test"]) < cfg["min_test_clusters"]:
        raise SplitError("n_clusters or min_test_clusters violated")


def select_small(reps: List[cl.RepRow], seed: int, fixed_counts: Dict[str, int], pool_size: int) -> Dict[str, str]:
    """Test = first eligible cluster in hash order; pool = test + first pool_size-1 others; val = first non-test."""
    if sum(fixed_counts.values()) != pool_size or fixed_counts.get("test") != 1:
        raise SplitError(f"fixed_counts {fixed_counts} must sum to pool_size {pool_size} with test=1")
    by = {r.cluster_id: r for r in reps}
    order = order_clusters(by, seed)
    elig = [c for c in order if by[c].eligible_test]
    if not elig:
        raise SplitError("no eligible test cluster among representatives; small not written")
    t = elig[0]
    pool = [t] + [c for c in order if c != t][:pool_size - 1]
    if len(pool) != pool_size:
        raise SplitError(f"pool has {len(pool)} clusters, expected {pool_size}")
    rest = [c for c in order if c in pool and c != t]
    val = set(rest[:fixed_counts["val"]])
    role = {t: "test"} | {c: ("val" if c in val else "train") for c in rest}
    return {by[c].rep_chain_key: role[c] for c in pool}


def validate_small(doc: dict, selection_keys: List[str], reps: List[cl.RepRow], mid_keys: Set[str],
                   canonical_sha: str, cs: dict) -> List[str]:
    """Checks S1-S8 (returned as errors; empty = pass). S9 is a warning printed only."""
    errs: List[str] = []
    chains, keys = doc["chains"], selection_keys
    cut = date.fromisoformat(doc["pretrain_cutoff"])
    by_key = {r.rep_chain_key: r for r in reps}
    by_cl = {r.cluster_id: r for r in reps}
    if len(keys) != cs["pool_size"] or keys != sorted(set(keys)) or set(keys) != set(chains):
        errs.append(f"S1: selection must be {cs['pool_size']} sorted unique keys equal to chains")
    if any(k not in by_key or by_key[k].cluster_id != chains[k]["cluster"] for k in chains):
        errs.append("S1: a selected key is not the representative of its cluster")
    clusters = [v["cluster"] for v in chains.values()]
    roles = {s: sum(1 for v in chains.values() if v["split"] == s) for s in SPLITS}
    if len(set(clusters)) != len(clusters) or len(clusters) != cs["pool_size"] or roles != cs["fixed_counts"] \
            or roles["test"] < cs["min_test_clusters"]:
        errs.append(f"S2: need {cs['pool_size']} distinct clusters, 1 chain each, roles {cs['fixed_counts']}; got {roles}")
    test_keys = [k for k, v in chains.items() if v["split"] == "test"]
    t = chains[test_keys[0]]["cluster"] if len(test_keys) == 1 else None
    r = by_cl.get(t)
    if r is None or not r.eligible_test or r.rep_release_date is None or r.rep_release_date <= cut \
            or doc["eligibility"]["test_cluster"] != t:
        errs.append("S3: test cluster not eligible, release null or <= cutoff, or differs from eligibility.test_cluster")
    by_split = {s: sorted(k for k, v in chains.items() if v["split"] == s) for s in SPLITS}
    if any(roles[s] == 0 for s in SPLITS) or doc["n_clusters"] != cs["pool_size"]:
        errs.append("S4: a split is empty or n_clusters differs from pool_size")
    outside = sorted(set(keys) - mid_keys)
    if outside:
        errs.append(f"S5: keys not in mid/selection.txt: {outside}")
    sel_sha = sha256_bytes(("\n".join(keys) + "\n").encode())
    if sel_sha != doc["selection_sha256"] or doc["clustering"]["cluster_summary_sha256"] != canonical_sha:
        errs.append("S6: selection sha256 or cluster_summary sha256 mismatch")
    counts = {s: {"chains": len(by_split[s]), "clusters": len(by_split[s])} for s in SPLITS}
    if doc["counts"] != counts or doc["sorted_keys"] != by_split or doc["n_chains"] != len(chains) \
            or doc["selection_count"] != len(keys):
        errs.append("S7: counts, sorted_keys or n_chains disagree with chains")
    el = doc["eligibility"]
    if el.get("test_status") != "smoke_descriptive_only" or el.get("claims") != cs["claims"] \
            or doc["version"] != cs["expected_split_version"]:
        errs.append("S8: test_status, claims or version differs from config")
    pdb = {s: {k.split("_")[0] for k in by_split[s]} for s in SPLITS}
    dup = sorted({p for s in SPLITS for p in pdb[s] if sum(p in pdb[x] for x in SPLITS) > 1})
    if dup:
        print(f"WARNING S9: same pdb_id in two splits: {dup}", file=sys.stderr)
    return errs


def build_small(cfg: dict, new_version: bool, out_root: Optional[Path] = None) -> Path:
    sdir = (out_root or CURATED) / SMALL
    out, sel = sdir / "split_assignments.json", sdir / "selection.txt"
    if out.exists() and not new_version:
        raise SplitError(f"{out} exists; pass --new-version to supersede it")
    cs, seed, cut = cfg["small"], cfg["seed"], cfg["pretrain_cutoff"]
    reps = cl.load_reps(CLUSTER_DIR / "representatives.tsv")
    canon_path = CLUSTER_DIR / "cluster_summary.json"
    canon, summ = sha256_file(canon_path), json.loads(canon_path.read_text(encoding="utf-8"))
    mid_keys = set((CURATED / SCALE / "selection.txt").read_text(encoding="utf-8").split())
    split = select_small(reps, seed, cs["fixed_counts"], cs["pool_size"])
    rep_by = {r.rep_chain_key: r for r in reps}
    keys = sorted(split)
    by_split = {s: [k for k in keys if split[k] == s] for s in SPLITS}
    chains = {k: {"split": split[k], "cluster": rep_by[k].cluster_id, "weight": 1.0} for k in keys}
    counts = {s: {"chains": len(by_split[s]), "clusters": len(by_split[s])} for s in SPLITS}
    sel_text = "\n".join(keys) + "\n"
    test_cl = rep_by[by_split["test"][0]].cluster_id
    ident = f"id{round(cfg['identity'] * 100):03d}"
    doc = {
        "version": f"{SPLIT_VERSION}/{SMALL}/s{seed}/{ident}/cut{cut}/k{cs['chains_per_cluster']}",
        "scale": SMALL, "seed": seed, "algorithm": "cluster_grouped_v5", "split_rule": "fixed_counts",
        "fixed_counts": cs["fixed_counts"], "pretrain_cutoff": cut, "train_cap": 1,
        "chains_per_cluster": cs["chains_per_cluster"], "weight_rule": "1.0 per chain (smoke)",
        "test_status": "smoke_descriptive_only",
        "clustering": {"tool": summ["tool"], "identity": cfg["identity"], "coverage": cfg["coverage"],
                       "cov_mode": cfg["cov_mode"], "cluster_mode": cfg["cluster_mode"],
                       "input_fasta_sha256": summ["input_fasta_sha256"], "cluster_summary_sha256": canon},
        "selection_sha256": sha256_bytes(sel_text.encode()), "selection_count": len(keys),
        "selection_count_formula": {"train_capped": len(by_split["train"]),
                                    "val_test_all": len(keys) - len(by_split["train"])},
        "eligibility": {"eligibility_rule": cfg["eligibility_rule"], "E_full": sum(r.eligible_test for r in reps),
                        "test_cluster": test_cl, "n_test": 1, "n_val": 1,
                        "min_test_clusters": cs["min_test_clusters"], "test_status": "smoke_descriptive_only",
                        "claims": cs["claims"]},
        "n_chains": len(keys), "n_clusters": len(keys), "counts": counts, "chains": chains,
        "sorted_keys": by_split,
    }
    errs = validate_small(doc, keys, reps, mid_keys, canon, cs)
    if errs:
        raise SplitError("; ".join(errs))
    sdir.mkdir(parents=True, exist_ok=True)
    old_tag = json.loads(out.read_text(encoding="utf-8"))["version"].split("/")[0] if out.exists() else SPLIT_VERSION
    arch = sdir / "archive" / old_tag
    present = [n for n in SMALL_ARCHIVE if (sdir / n).exists()]
    if any((arch / n).exists() for n in present):
        raise SplitError(f"archive target exists, not overwritten: {arch}")
    tmp = out.with_name(out.name + ".tmp")
    sel_tmp = sel.with_name(sel.name + ".tmp")
    moved: List[Tuple[Path, Path]] = []
    new: List[Path] = []
    try:  # write temps, archive by move, then swap in; on error restore originals and remove what this call wrote
        tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        sel_tmp.write_text(sel_text, encoding="utf-8")
        for n in present:
            arch.mkdir(parents=True, exist_ok=True)
            os.replace(sdir / n, arch / n)
            moved.append((sdir / n, arch / n))
        if present:
            print(f"archived previous small files -> {arch}")
        os.replace(sel_tmp, sel)
        new.append(sel)
        os.replace(tmp, out)
        new.append(out)
        new.append(sdir / "cluster_summary.json")
        cl.copy_summary(canon_path, sdir)
    except BaseException:
        for f in new:
            f.unlink(missing_ok=True)
        for orig, a in moved:
            os.replace(a, orig)
        for t in (sel_tmp, tmp):
            t.unlink(missing_ok=True)
        raise
    print(f"small: {len(keys)} chains, test cluster {test_cl}, selection sha256 {doc['selection_sha256']}")
    return out


def build(scale: str, new_version: bool, cfg: dict, out_root: Optional[Path] = None) -> int:
    out_root = out_root or CURATED
    if scale == SCALE:
        build_mid(cfg, out_root, CLUSTER_DIR, new_version)
    else:
        build_small(cfg, new_version, out_root)
    return 0


def check(scale: str, cfg: dict, out_root: Optional[Path] = None) -> int:
    """--check: validates existing files, writes nothing."""
    out_root = out_root or CURATED
    if scale == SCALE:
        validate(out_root, CLUSTER_DIR, cfg)
        print("mid: check PASS")
        return 0
    sdir = out_root / SMALL
    doc = json.loads((sdir / "split_assignments.json").read_text(encoding="utf-8"))
    text = (sdir / "selection.txt").read_text(encoding="utf-8")
    keys = text.splitlines()
    reps = cl.load_reps(CLUSTER_DIR / "representatives.tsv")
    mid_keys = set((CURATED / SCALE / "selection.txt").read_text(encoding="utf-8").split())
    canon = sha256_file(CLUSTER_DIR / "cluster_summary.json")
    errs = validate_small(doc, keys, reps, mid_keys, canon, cfg["small"])
    if text != "\n".join(keys) + "\n":
        errs.append("S1: selection.txt is not a plain newline-terminated list")
    if sha256_file(sdir / "cluster_summary.json") != canon:
        errs.append("S6: small cluster_summary differs from canonical")
    sel_sha = sha256_bytes(text.encode())
    pin = cfg["expected_selection_sha256"].get(SMALL)
    if pin is None:
        errs.append("pin not set: expected_selection_sha256.small is null")
    elif pin != sel_sha:
        errs.append(f"S6: selection sha256 {sel_sha} != pinned {pin}")
    if errs:
        raise SplitError("\n".join(errs))
    print(f"small: check PASS selection_sha256={sel_sha}")
    return 0


def run(args) -> int:
    cfg = load_config(Path(args.config))
    if args.max_train_per_cluster is not None:
        cfg = {**cfg, "max_train_per_cluster": args.max_train_per_cluster}
    out_root = Path(args.out) if args.out else CURATED
    if args.check:
        return check(args.scale, cfg, out_root)
    build(args.scale, args.new_version, cfg, out_root)
    if args.scale == SCALE:
        validate(out_root, CLUSTER_DIR, cfg)
    print(f"{args.scale}: {SPLIT_VERSION} written and validated")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description="Cluster-grouped split (split-v7) for mid and small.")
    p.add_argument("--scale", default=SCALE, choices=[SCALE, SMALL])
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--max-train-per-cluster", type=int, default=None, help="mid train cap per cluster (config default 10)")
    p.add_argument("--new-version", action="store_true", help="supersede an existing split_assignments.json")
    p.add_argument("--check", action="store_true", help="validate existing files; writes nothing")
    p.add_argument("--out", default=None, help="output root; scale dir is appended (default: src/data/curated)")
    try:
        sys.exit(run(p.parse_args()))
    except SplitError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
