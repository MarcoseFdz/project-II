#!/usr/bin/env python3
"""Canonical MMseqs2 clustering over the kept pool K (cluster-v2); optional report-only sensitivity run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from itertools import repeat
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))  # src/data/
import preprocessing as pp  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
CURATED = Path(__file__).resolve().parent / "curated"
CLUSTER_DIR = CURATED / "clustering"
CONFIG = Path(__file__).resolve().parent / "split_config.json"
MMCIF_DIR = pp.DEFAULT_MMCIF_DIR
FIXED_MMSEQS = PROJECT / "tools" / "mmseqs" / "bin" / "mmseqs"
MAX_LARGEST_FRACTION = 0.20
CANON_FILES = ["input.fasta", "chain_clusters.tsv", "representatives.tsv", "cluster_summary.json"]


class ClusterError(Exception):
    pass


@dataclass
class ChainMeta:
    chain_key: str
    cluster_id: str
    pdb_id: str
    chain: str
    method: str
    resolution: float
    resolved_residues: int
    release_date: Optional[date]  # None = unknown (empty revision history); never test-eligible


def iso(d: Optional[date]) -> str:
    return d.isoformat() if d else ""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def load_config(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("pretrain_cutoff") is None:
        raise ClusterError("pretrain_cutoff is null in config")
    return cfg


def _meta_one(c: pp.Chain) -> Tuple[str, int]:
    return c.key, pp.count_resolved(c.mmcif_path, c.chain)


def load_pool(in_dir: Path, workers: int, min_resolved: int) -> Tuple[List[ChainMeta], Dict[str, str]]:
    """K: same filters and dedupe as preprocessing.run(); chains under min_resolved residues dropped, logged."""
    obsolete = pp.fetch_obsolete([in_dir / "obsolete.dat"])
    cands = pp.collect_candidates(str(in_dir))
    paths = {p: str(in_dir / f"{p.lower()}.cif") for p in cands if (in_dir / f"{p.lower()}.cif").is_file()}
    meta_dir = str(CURATED / ".cache" / "meta")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parsed = ex.map(pp.load_entry, paths.values(), repeat(meta_dir), chunksize=16)
        entries = [r for r in parsed if r is not None]
    all_chains = [c for _, cs in entries for c in cs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        resolved = dict(ex.map(_meta_one, all_chains, chunksize=8))
    chains = []
    for c in all_chains:
        ok, why = pp.passes_filter(c, pp.DEFAULT_RESOLUTION_CUTOFF, obsolete, resolved[c.key], min_resolved)
        if ok:
            chains.append(c)
        elif why.startswith("resolved_residues"):
            print(f"dropped {c.key}: {why}", file=sys.stderr)
    kept, _ = pp.deduplicate(chains)
    pool = [ChainMeta(c.key, "", c.pdbid, c.chain, c.method, float(c.resolution), resolved[c.key],
                      pp.parse_date(c.release_date)) for c in kept]
    return pool, {c.key: c.sequence for c in kept}


def build_input_fasta(kept: List[ChainMeta], seqres: Dict[str, str], path: Path) -> str:
    missing = [m.chain_key for m in kept if m.chain_key not in seqres]
    if missing:
        raise ClusterError(f"missing SEQRES for {len(missing)} chains, e.g. {missing[0]}")
    text = "".join(f">{m.chain_key}\n{seqres[m.chain_key]}\n" for m in sorted(kept, key=lambda m: m.chain_key))
    path.write_text(text, encoding="utf-8")
    return sha256_bytes(text.encode())


def resolve_mmseqs(arg: str) -> Path:
    """Given path first; shutil.which is only the fallback."""
    if Path(arg).is_file():
        return Path(arg).resolve()
    found = shutil.which("mmseqs" if arg == str(FIXED_MMSEQS) else arg)
    if found is None:
        raise ClusterError(f"mmseqs binary not found: {arg} (expected {FIXED_MMSEQS})")
    return Path(found).resolve()


def run_mmseqs(fasta: Path, prefix: Path, mmseqs: Path, timeout: int, threads: int,
               identity: float, coverage: float, cov_mode: int, cluster_mode: int) -> str:
    """Runs easy-cluster; writes <prefix>_cluster.tsv; returns the mmseqs version string."""
    try:
        version = subprocess.run([str(mmseqs), "version"], capture_output=True, text=True, check=True,
                                 timeout=60).stdout.strip()
        cmd = [str(mmseqs), "easy-cluster", str(fasta), str(prefix), str(prefix.parent / "mmseqs_tmp"),
               "--min-seq-id", str(identity), "-c", str(coverage), "--cov-mode", str(cov_mode),
               "--cluster-mode", str(cluster_mode), "--threads", str(threads)]
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise ClusterError(f"mmseqs timed out after {timeout}s") from e
    except subprocess.CalledProcessError as e:
        raise ClusterError(f"mmseqs failed (exit {e.returncode}): {e.stderr.strip()[-2000:]}") from e
    return version


def parse_clusters(tsv: Path, kept_keys: Set[str]) -> Dict[str, str]:
    """Maps each chain key to its MMseqs2 representative; every key exactly once."""
    out: Dict[str, str] = {}
    for line in tsv.read_text(encoding="utf-8").splitlines():
        rep, member = line.split("\t")
        if member not in kept_keys or rep not in kept_keys or member in out:
            raise ClusterError(f"unexpected or duplicate chain in clustering output: {member}")
        out[member] = rep
    if set(out) != kept_keys:
        raise ClusterError(f"{len(kept_keys - set(out))} chains without cluster")
    return out


def is_eligible_test(members: List[ChainMeta], cutoff: date) -> bool:
    """Eligible iff non-empty and every member has a known release date after the cutoff (None never eligible)."""
    return bool(members) and all(m.release_date is not None and m.release_date > cutoff for m in members)


def pick_representative(members: List[ChainMeta]) -> ChainMeta:
    """Lowest resolution, most residues, lowest key."""
    return min(members, key=lambda m: (m.resolution, -m.resolved_residues, m.chain_key))


@dataclass
class RepRow:
    cluster_id: str
    rep_chain_key: str
    cluster_size: int
    eligible_test: bool
    rep_release_date: Optional[date]


def load_reps(path: Path) -> List[RepRow]:
    """Reads representatives.tsv (cluster-v2); empty release date maps to None."""
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    return [RepRow(c, k, int(n), e == "1", date.fromisoformat(d) if d else None)
            for c, k, n, e, d in (r.split("\t") for r in rows)]


def copy_summary(canonical: Path, scale_dir: Path) -> str:
    """Byte copy of the canonical summary; old differing copy archived first (never deleted). Returns sha256."""
    dst, want = scale_dir / "cluster_summary.json", sha256_file(canonical)
    scale_dir.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        if sha256_file(dst) == want:
            return want
        arch = scale_dir / "archive" / f"cluster_summary.{sha256_file(dst)[:12]}.json"
        if arch.exists():
            raise ClusterError(f"archive target exists, not overwritten: {arch}")
        arch.parent.mkdir(parents=True, exist_ok=True)
        os.replace(dst, arch)
    tmp = scale_dir / "cluster_summary.json.tmp"
    try:
        shutil.copyfile(canonical, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return want


def copy_all() -> None:
    for scale in ("mid", "small"):
        copy_summary(CLUSTER_DIR / "cluster_summary.json", CURATED / scale)


def archive_v3(d: Path, names: List[str]) -> None:
    """Moves split-v3 files to d/archive/split-v3 (never deleted); no-op unless summary is cluster-v1."""
    src = d / "cluster_summary.json"
    if not src.is_file() or json.loads(src.read_text(encoding="utf-8")).get("version") != "cluster-v1":
        return
    dst = d / "archive" / "split-v3"
    dst.mkdir(parents=True, exist_ok=True)
    for n in names:
        if (d / n).is_file():
            if (dst / n).exists():
                raise ClusterError(f"archive target exists, not overwritten: {dst / n}")
            os.replace(d / n, dst / n)


def write_tsv(path: Path, header: List[str], rows: List[List[str]]) -> None:
    path.write_text("\t".join(header) + "\n" + "".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")


def run_sensitivity(args, cfg: dict, pool: List[ChainMeta], seqres: Dict[str, str], mmseqs: Path) -> int:
    """Report-only: same K at a second identity; writes sens<NNN>/ and sensitivity_<id>.json only."""
    ident = args.sensitivity_identity
    d = CLUSTER_DIR / f"sens{round(ident * 100):03d}"
    d.mkdir(parents=True, exist_ok=True)
    fasta_sha = build_input_fasta(pool, seqres, d / "input.fasta")
    version = run_mmseqs(d / "input.fasta", d / "mm", mmseqs, args.timeout, args.threads,
                         ident, cfg["coverage"], cfg["cov_mode"], 0)
    member_rep = parse_clusters(d / "mm_cluster.tsv", set(seqres))
    sizes: Dict[str, int] = {}
    for rep in member_rep.values():
        sizes[rep] = sizes.get(rep, 0) + 1
    largest = max(sizes.values())
    out = {"version": "sensitivity-v1", "identity": ident, "coverage": cfg["coverage"],
           "cov_mode": cfg["cov_mode"], "cluster_mode": 0, "mmseqs_version": version,
           "input_fasta_sha256": fasta_sha, "n_chains_in": len(pool), "n_clusters": len(sizes),
           "largest_cluster_size": largest, "largest_cluster_fraction": largest / len(pool),
           "canonical_n_clusters": cfg["expected_clusters"], "canonical_identity": cfg["identity"]}
    (CLUSTER_DIR / f"sensitivity_{ident:.2f}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"sensitivity identity={ident} clusters={len(sizes)} largest={largest} fraction={largest / len(pool):.4f}")
    return 0


def rescore(cdir: Path, cfg: dict) -> dict:
    """cluster-v3: re-derive eligibility and representatives from canonical chain_clusters.tsv (no mmseqs run)."""
    old = json.loads((cdir / "cluster_summary.json").read_text(encoding="utf-8"))
    rep_path, chain_path = cdir / "representatives.tsv", cdir / "chain_clusters.tsv"
    if old.get("version") not in ("cluster-v2", "cluster-v3") or sha256_file(chain_path) != old["chain_clusters_sha256"]:
        raise ClusterError("cluster-v2/v3 summary or chain_clusters.tsv checksum mismatch; nothing written")
    cutoff = date.fromisoformat(cfg["pretrain_cutoff"])
    lines = chain_path.read_text(encoding="utf-8").splitlines()[1:]
    pool = [ChainMeta(k, c, p, ch, m, float(res), int(rr), date.fromisoformat(d) if d else None)
            for k, c, p, ch, m, res, d, rr in (ln.split("\t") for ln in lines)]
    groups: Dict[str, List[ChainMeta]] = {}
    for m in pool:
        groups.setdefault(m.cluster_id, []).append(m)
    if len(pool) != cfg["expected_pool_size"] or len(groups) != cfg["expected_clusters"]:
        raise ClusterError("chain_clusters.tsv differs from guards; nothing written")
    reps = {cid: pick_representative(ms) for cid, ms in groups.items()}
    old_reps = {ln.split("\t")[0]: ln.split("\t")[1] for ln in rep_path.read_text(encoding="utf-8").splitlines()[1:]}
    if old_reps != {cid: r.chain_key for cid, r in reps.items()}:
        raise ClusterError("representatives differ from pick_representative; nothing written")
    elig = {cid: is_eligible_test(ms, cutoff) for cid, ms in groups.items()}
    rep_rows = [[cid, reps[cid].chain_key, str(len(groups[cid])), "1" if elig[cid] else "0",
                 iso(reps[cid].release_date)] for cid in sorted(groups)]
    arch = cdir / "archive" / old["version"]  # previous summary moved, never deleted
    if any((arch / n).exists() for n in ("representatives.tsv", "cluster_summary.json")):
        raise ClusterError(f"archive target exists, not overwritten: {arch}")
    tmp_rep, tmp_sum = cdir / "representatives.tsv.tmp", cdir / "cluster_summary.json.tmp"
    write_tsv(tmp_rep, ["cluster_id", "rep_chain_key", "cluster_size", "eligible_test", "rep_release_date"], rep_rows)
    new = {**old, "version": "cluster-v3", "cutoff_used": cfg["pretrain_cutoff"],
           "n_eligible_test_clusters": sum(elig.values()), "representatives_sha256": sha256_file(tmp_rep),
           "derived_from": "cluster-v2 chain_clusters.tsv; MMseqs2 outputs unchanged"}
    tmp_sum.write_text(json.dumps(new, indent=2), encoding="utf-8")
    arch.mkdir(parents=True, exist_ok=True)
    os.replace(rep_path, arch / "representatives.tsv")  # old files moved, never deleted
    os.replace(cdir / "cluster_summary.json", arch / "cluster_summary.json")
    os.replace(tmp_rep, rep_path)
    os.replace(tmp_sum, cdir / "cluster_summary.json")
    print(f"cluster-v3: eligible_test_clusters={new['n_eligible_test_clusters']} cutoff={cfg['pretrain_cutoff']}")
    return new


def run(args) -> int:
    if args.copy_summaries:  # copy only; no mmseqs, no pool load
        copy_all()
        print("mid, small: cluster_summary copied")
        return 0
    if args.rescore:  # cluster-v3 from canonical v2 chain file; no mmseqs, no pool load
        rescore(CLUSTER_DIR, load_config(Path(args.config)))
        copy_all()
        print("mid, small: cluster_summary copied")
        return 0
    cfg = load_config(Path(args.config))
    cutoff = date.fromisoformat(cfg["pretrain_cutoff"])
    pool, seqres = load_pool(Path(args.input), args.workers, cfg["min_resolved_residues"])
    print(f"chains_in K={len(pool)} expected={cfg['expected_pool_size']}")
    if len(pool) != cfg["expected_pool_size"]:
        raise ClusterError(f"|K|={len(pool)} != {cfg['expected_pool_size']}; nothing written")
    mmseqs = resolve_mmseqs(args.mmseqs_bin)
    if args.sensitivity_identity is not None:
        return run_sensitivity(args, cfg, pool, seqres, mmseqs)
    if cfg["cluster_mode"] != 0:
        raise ClusterError("cluster_mode must be 0 (design)")
    keys_sha = sha256_bytes("".join(f"{k}\n" for k in sorted(seqres)).encode())
    with tempfile.TemporaryDirectory() as td:  # all outputs staged here; canonical files written last
        stage = Path(td)
        fasta_sha = build_input_fasta(pool, seqres, stage / "input.fasta")
        if cfg["input_fasta_sha256"] not in (None, fasta_sha):
            raise ClusterError(f"input.fasta sha256 {fasta_sha} != pinned {cfg['input_fasta_sha256']}; nothing written")
        version = run_mmseqs(stage / "input.fasta", stage / "mm", mmseqs, args.timeout, args.threads,
                             cfg["identity"], cfg["coverage"], cfg["cov_mode"], cfg["cluster_mode"])
        member_rep = parse_clusters(stage / "mm_cluster.tsv", set(seqres))
        groups: Dict[str, List[ChainMeta]] = {}
        for m in pool:
            m.cluster_id = member_rep[m.chain_key]
            groups.setdefault(m.cluster_id, []).append(m)
        largest = max(len(v) for v in groups.values())
        frac = largest / len(pool)
        print(f"clusters={len(groups)} largest={largest} fraction={frac:.4f}")
        if frac > MAX_LARGEST_FRACTION:
            raise ClusterError(f"largest cluster fraction {frac:.4f} > {MAX_LARGEST_FRACTION}; nothing written")
        if len(groups) != cfg["expected_clusters"]:
            raise ClusterError(f"n_clusters={len(groups)} != {cfg['expected_clusters']}; nothing written")
        reps = {cid: pick_representative(ms) for cid, ms in groups.items()}
        elig = {cid: is_eligible_test(ms, cutoff) for cid, ms in groups.items()}
        n_elig = sum(elig.values())
        print(f"eligible_test_clusters={n_elig}")
        cc_rows = [[m.chain_key, m.cluster_id, m.pdb_id, m.chain, m.method, str(m.resolution),
                    iso(m.release_date), str(m.resolved_residues)] for m in sorted(pool, key=lambda m: m.chain_key)]
        write_tsv(stage / "chain_clusters.tsv", ["chain_key", "cluster_id", "pdb_id", "chain", "method",
                                                 "resolution", "release_date", "resolved_residues"], cc_rows)
        rep_rows = [[cid, reps[cid].chain_key, str(len(groups[cid])), "1" if elig[cid] else "0",
                     iso(reps[cid].release_date)] for cid in sorted(groups)]
        write_tsv(stage / "representatives.tsv", ["cluster_id", "rep_chain_key", "cluster_size",
                                                  "eligible_test", "rep_release_date"], rep_rows)
        summary = {
            "version": "cluster-v2", "tool": "mmseqs2 easy-cluster", "mmseqs_version": version,
            "mmseqs_bin": str(mmseqs), "mmseqs_bin_sha256": sha256_file(mmseqs),
            "identity": cfg["identity"], "coverage": cfg["coverage"], "cov_mode": cfg["cov_mode"],
            "cluster_mode": cfg["cluster_mode"], "cutoff_used": cfg["pretrain_cutoff"],
            "input_fasta_sha256": fasta_sha, "input_chain_keys_sha256": keys_sha,
            "n_chains_in": len(pool), "n_chains_clustered": len(member_rep),
            "n_clusters": len(groups), "n_chains_without_cluster": len(pool) - len(member_rep),
            "largest_cluster_size": largest, "largest_cluster_fraction": frac,
            "n_eligible_test_clusters": n_elig, "n_unknown_release_date": sum(m.release_date is None for m in pool),
            "chain_clusters_sha256": sha256_file(stage / "chain_clusters.tsv"),
            "representatives_sha256": sha256_file(stage / "representatives.tsv"),
        }
        (stage / "cluster_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if sum(len(v) for v in groups.values()) != len(pool):
            raise ClusterError("sum(cluster_size) != |K|")
        if not len(member_rep) == len(pool) == len(seqres) == summary["n_chains_clustered"]:
            raise ClusterError("n_chains_in != n_chains_clustered != |K|")
        if sha256_file(stage / "input.fasta") != fasta_sha or summary["input_fasta_sha256"] != fasta_sha:
            raise ClusterError("input.fasta sha256 mismatch on recompute")
        if (summary["identity"], summary["coverage"], summary["cov_mode"]) != (cfg["identity"], cfg["coverage"], cfg["cov_mode"]):
            raise ClusterError("clustering parameters differ from config (identity, coverage, cov_mode)")
        CLUSTER_DIR.mkdir(parents=True, exist_ok=True)  # stage all, then swap each via os.replace
        archive_v3(CLUSTER_DIR, CANON_FILES)
        tmps = {n: CLUSTER_DIR / f"{n}.tmp" for n in CANON_FILES}
        for name in CANON_FILES:
            shutil.copyfile(stage / name, tmps[name])
        for name in CANON_FILES:
            os.replace(tmps[name], CLUSTER_DIR / name)
    archive_v3(CURATED / "mid", ["selection.txt", "cluster_summary.json"])  # selection.txt: split_assignment only
    copy_all()
    print(f"mid, small: cluster_summary copied; clusters={len(groups)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Canonical clustering (cluster-v2) and sensitivity check.")
    p.add_argument("--input", default=str(MMCIF_DIR), help="mmCIF directory")
    p.add_argument("--config", default=str(CONFIG), help="split config json")
    p.add_argument("--mmseqs-bin", default=str(FIXED_MMSEQS), help="mmseqs binary (fallback: PATH lookup)")
    p.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--timeout", type=int, default=pp.MMSEQS_TIMEOUT, help="mmseqs timeout (s)")
    p.add_argument("--sensitivity-identity", type=float, default=None, help="report-only run at this identity")
    p.add_argument("--copy-summaries", action="store_true", help="copy canonical cluster_summary to mid and small only")
    p.add_argument("--rescore", action="store_true", help="cluster-v3: re-derive eligibility from canonical v2 files")
    return p


def main() -> None:
    try:
        sys.exit(run(build_parser().parse_args()))
    except ClusterError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
