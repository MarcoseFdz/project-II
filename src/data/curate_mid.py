#!/usr/bin/env python3
"""Curate mmCIFs and ColabFold MSAs for the mid selection (split-v5; design: court/01_ARQUITECTURA.md)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # src/
sys.path.insert(0, str(HERE))  # src/data/
import preprocessing as pp  # noqa: E402
import clustering as cl  # noqa: E402
from split_assignment import SPLIT_VERSION  # noqa: E402

LOG = logging.getLogger("curate_mid")
MID_DIR = HERE / "curated" / "mid"
CLUSTER_DIR = HERE / "curated" / "clustering"
SPLIT_CONFIG = HERE / "split_config.json"
MIN_RESOLVED = pp.MIN_RESOLVED_RESIDUES  # overwritten from split_config.json in run()
SCALES = ("mid", "small", "all")
MIN_NEFF = 30.0  # report-only (court/01_ARQUITECTURA.md section 6)
OBSOLETE_URL = "https://files.wwpdb.org/pub/pdb/data/status/obsolete.dat"
BREAKER = 5  # consecutive transient failures
TRANSIENT = re.compile(r"HTTP (5\d\d|429)|time ?out|name resolution|Temporary failure|Connection|Errno|after \d+ attempts|deadline|Remote", re.I)
API_ANOMALY = re.compile(r"submit rejected|server returned ERROR|bad JSON|JSON reply|HTTP \d{3} for ")
QC_COLS = ["chain_key", "pdb_id", "chain", "method", "resolution", "release_date", "resolved_residues",
           "seqres_len", "n_homologs", "median_neff", "query_coverage", "cluster_id", "split", "is_cluster_rep",
           "passes_filters"]
FAIL_COLS = ["chain_key", "stage", "attempts", "transient", "reason", "timestamp"]


class CurateError(Exception):
    def __init__(self, msg: str, transient: bool = False):
        super().__init__(msg)
        self.transient = transient


def load_cfg() -> dict:
    """Counts, per-scale pins and min resolved residues come only from split_config.json; fail closed."""
    cfg = json.loads(SPLIT_CONFIG.read_text(encoding="utf-8"))
    if not isinstance(cfg.get("expected_selection_count"), dict) or not isinstance(cfg.get("expected_selection_sha256"), dict) \
            or not isinstance(cfg.get("min_resolved_residues"), int):
        raise CurateError(f"{SPLIT_CONFIG}: expected_selection_count / expected_selection_sha256 / min_resolved_residues missing")
    return cfg


def scale_of(out_dir: Path) -> str:
    if out_dir.name not in SCALES:
        raise CurateError(f"--out basename must be one of {SCALES}, got {out_dir.name}")
    return out_dir.name


class Breaker(Exception):
    pass


@dataclass
class MidChain:
    chain_key: str
    pdbid: str
    chain: str
    seqres: str
    cluster_id: str
    split: str
    is_rep: bool = False


@dataclass
class QcRow:
    chain_key: str
    pdb_id: str
    chain: str
    method: str
    resolution: Optional[float]
    release_date: str
    resolved_residues: int
    seqres_len: int
    cluster_id: str
    split: str
    is_cluster_rep: bool
    passes_filters: bool
    n_homologs: Optional[int] = None
    query_coverage: Optional[float] = None
    median_neff: Optional[float] = None

    def cells(self) -> List[str]:
        f = lambda v, fmt: "" if v is None else fmt.format(v)  # noqa: E731
        return [self.chain_key, self.pdb_id, self.chain, self.method, f(self.resolution, "{}"),
                self.release_date, str(self.resolved_residues), str(self.seqres_len),
                f(self.n_homologs, "{}"), f(self.median_neff, "{:.2f}"), f(self.query_coverage, "{:.4f}"),
                self.cluster_id, self.split, str(int(self.is_cluster_rep)), str(int(self.passes_filters))]


@dataclass
class Failure:
    chain_key: str
    stage: str
    attempts: int
    transient: bool
    reason: str
    timestamp: str


@dataclass
class State:
    mm: Dict[str, Tuple[str, str]] = field(default_factory=dict)  # key -> (url, sha256)
    qc: Dict[str, QcRow] = field(default_factory=dict)
    fails: Dict[str, Failure] = field(default_factory=dict)
    attempts: Dict[str, int] = field(default_factory=dict)
    streak: int = 0
    obsolete: Set[str] = field(default_factory=set)
    obs_filter: str = "OFF"


class Pacer:
    def __init__(self, min_interval: float = 90.0):
        self.min_interval = min_interval
        self.last: Optional[float] = None

    def wait(self) -> None:
        if self.last is not None:
            left = self.min_interval - (time.monotonic() - self.last)
            if left > 0:
                time.sleep(left)
        self.last = time.monotonic()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def atomic_write(path: Path, text: str) -> None:
    tmp = path.parent / (path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_fasta(path: Path) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    key = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            key = line[1:].strip()
            seqs[key] = ""
        elif key:
            seqs[key] += line.strip()
    return seqs


def read_tsv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_pool(out_dir: Path, clusters_dir: Path, cfg: dict) -> List[MidChain]:
    scale = scale_of(out_dir)
    n, pinned = cfg["expected_selection_count"].get(scale), cfg["expected_selection_sha256"].get(scale)
    if n is None:
        raise CurateError(f"no expected_selection_count for scale {scale}")
    if pinned is None:
        raise CurateError(f"pin not set: expected_selection_sha256.{scale} is null")
    keys = [s.strip() for s in (out_dir / "selection.txt").read_text().splitlines() if s.strip()]
    sha = sha256_file(out_dir / "selection.txt")
    doc = json.loads((out_dir / "split_assignments.json").read_text(encoding="utf-8"))
    if len(keys) != n or len(set(keys)) != len(keys) or keys != sorted(keys) or sha != pinned:
        raise CurateError(f"selection.txt invalid: scale={scale} n={len(keys)} sha256={sha}")
    if not doc.get("version", "").startswith(f"{SPLIT_VERSION}/{scale}/"):
        raise CurateError(f"split version {doc.get('version')} differs from {SPLIT_VERSION}/{scale}")
    split = doc["chains"]
    seqres = read_fasta(clusters_dir / "input.fasta")
    reps = {r["rep_chain_key"] for r in read_tsv(clusters_dir / "representatives.tsv")}
    pool = []
    for k in keys:
        if k not in split or k not in seqres:
            raise CurateError(f"{k}: missing from split_assignments.json or input.fasta")
        pdbid, chain = k.split("_", 1)
        pool.append(MidChain(k, pdbid, chain, seqres[k], split[k]["cluster"], split[k]["split"], k in reps))
    return pool


def canonical(out_dir: Path, clusters_dir: Path) -> Dict[str, str]:
    files = {"selection.txt": out_dir / "selection.txt", "split_assignments.json": out_dir / "split_assignments.json",
             "cluster_summary.json": clusters_dir / "cluster_summary.json",
             "chain_clusters.tsv": clusters_dir / "chain_clusters.tsv",
             "representatives.tsv": clusters_dir / "representatives.tsv"}
    return {n: sha256_file(p) for n, p in files.items()}


def fetch_mmcif(c: MidChain, mmcif_dir: Path, allow_download: bool) -> Tuple[str, str, str]:
    dest = mmcif_dir / f"{c.pdbid.lower()}.cif"
    if not (dest.is_file() and dest.stat().st_size > 0):
        if not allow_download:
            raise CurateError("absent, download not allowed")
        if pp.download_entry(c.pdbid, mmcif_dir) is None:
            raise CurateError("download failed (RCSB, see log)", transient=True)
    return str(dest), pp.RCSB_FILE.format(c.pdbid.lower()), sha256_file(dest)


def qc_from_mmcif(path: str, c: MidChain, obsolete: Set[str]) -> QcRow:
    meta, chains = pp.parse_entry(path)
    ch = next((x for x in chains if x.chain == c.chain), None) if meta else None
    if ch is None:
        raise CurateError(f"chain {c.chain} absent in mmCIF")
    if ch.sequence != c.seqres:
        raise CurateError("SEQRES differs from selection")
    resolved = pp.count_resolved(path, c.chain)
    rel = pp.parse_date(meta.release_date)  # no upper date bound (King's ruling 2026-12-04)
    ok = (meta.method in pp.PROTEIN_METHODS and meta.resolution is not None
          and meta.resolution <= pp.DEFAULT_RESOLUTION_CUTOFF and rel is not None
          and resolved >= MIN_RESOLVED and c.pdbid not in obsolete)  # is_cluster_rep is informational
    if not ok:  # base filters are hard FAILs: no QC row is written
        raise CurateError(f"fails base quality filters: method={meta.method} resolution={meta.resolution} "
                          f"date={meta.release_date} resolved={resolved} obsolete={c.pdbid in obsolete}")
    return QcRow(c.chain_key, c.pdbid, c.chain, meta.method, meta.resolution, meta.release_date or "",
                 resolved, len(c.seqres), c.cluster_id, c.split, c.is_rep, True)


def query_msa(seq: str, pacer: Pacer) -> str:
    pacer.wait()
    try:
        return pp.msa_query(seq)
    except (pp.MsaError, OSError) as e:
        msg = str(e)
        if API_ANOMALY.search(msg):
            raise Breaker(f"ColabFold API anomaly: {msg}") from e
        raise CurateError(msg, transient=bool(TRANSIENT.search(msg))) from e


def parse_a3m(text: str) -> List[List[str]]:
    recs: List[List[str]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(">"):
            recs.append([s, ""])
        elif s and recs:
            recs[-1][1] += s
    return recs


def median_neff(seqs: List[str]) -> float:
    """AF2-style Neff: 80% identity weights (self included), median over query positions (zeros kept)."""
    L = len(seqs[0])
    seqs = [(s + "-" * L)[:L] for s in seqs]
    alpha = sorted({ch for s in seqs for ch in s} - set("-."))
    idx = {ch: i for i, ch in enumerate(alpha)}
    M = np.zeros((len(seqs), L * len(alpha)), dtype=np.float32)  # one-hot, gaps are zero rows
    G = np.zeros((len(seqs), L), dtype=np.float32)  # non-gap indicator
    for n, s in enumerate(seqs):
        for j, ch in enumerate(s):
            if ch not in "-.":
                M[n, j * len(alpha) + idx[ch]] = 1
                G[n, j] = 1
    count = np.zeros(len(seqs))
    for i in range(0, len(seqs), 1024):  # row chunks for memory
        hit = (M[i:i + 1024] @ M.T) * 5 >= 4 * L  # identity >= 0.80, exact integer test
        hit[np.arange(hit.shape[0]), np.arange(i, i + hit.shape[0])] = True  # self
        count[i:i + 1024] = hit.sum(axis=1)
    return round(float(np.median((1.0 / count) @ G)), 2)


def coverage_and_depth(a3m_body: str, query: str) -> Tuple[int, float, float]:
    recs = parse_a3m(a3m_body)
    cols: set = set()
    for _, s in recs:
        s = re.sub(r"[a-z]", "", s)
        cols |= {i for i, ch in enumerate(s[:len(query)]) if ch not in "-."}
    uniq = list(dict.fromkeys([query] + [re.sub(r"[a-z]", "", s)[:len(query)] for _, s in recs]))
    return len(recs), len(cols) / len(query), median_neff(uniq)


def resolve_obsolete(input_dir: Path, out_root: Path, allow_download: bool) -> Tuple[Optional[Path], str]:
    """Lookup: input/obsolete.dat, then out_root/.work/obsolete.dat, then RCSB only if allowed; else missing."""
    local = input_dir / "obsolete.dat"
    if local.is_file():
        return local, "local"
    cache = out_root / ".work" / "obsolete.dat"
    if cache.is_file():
        return cache, "cache"
    if allow_download:
        try:
            with urllib.request.urlopen(OBSOLETE_URL, timeout=60) as r:
                text = r.read().decode("utf-8", errors="replace")
            cache.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(cache, text)
            return cache, "downloaded"
        except Exception as e:  # non-fatal: treated as missing
            LOG.warning("obsolete.dat download failed: %s", e)
    return None, "missing"


def alignment_path(base: Path, c: MidChain) -> Path:
    return base / c.chain_key / "colabfold_hits.a3m"


def write_alignment(base: Path, c: MidChain, body: str) -> str:
    p = alignment_path(base, c)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = f">{c.chain_key}\n{c.seqres}\n{body}"
    sha = sha256_bytes(text.encode("utf-8"))
    atomic_write(p, text)
    atomic_write(p.parent / (p.name + ".sha256"), sha + "\n")
    return sha


def alignment_valid(base: Path, c: MidChain) -> bool:
    p = alignment_path(base, c)
    side = p.parent / (p.name + ".sha256")
    if not (p.is_file() and side.is_file()):
        return False
    data = p.read_bytes()
    if side.read_text().strip() != sha256_bytes(data):
        return False
    recs = parse_a3m(data.decode("utf-8", errors="replace"))
    return bool(recs) and recs[0][0] == f">{c.chain_key}" and recs[0][1] == c.seqres


def read_alignment_body(base: Path, c: MidChain) -> str:
    text = alignment_path(base, c).read_text(encoding="utf-8")
    return text[len(f">{c.chain_key}\n{c.seqres}\n"):]


def validate(out_dir: Path, c_list: List[MidChain], selection_sha: str, cfg: dict) -> List[str]:
    errs: List[str] = []
    keys = {c.chain_key for c in c_list}
    scale = scale_of(out_dir)
    if len(c_list) != cfg["expected_selection_count"].get(scale) or selection_sha != cfg["expected_selection_sha256"].get(scale):
        errs.append(f"selection: n={len(c_list)} sha256={selection_sha}")
    qc_rows = read_tsv(out_dir / "qc_report.tsv")
    qc = {r["chain_key"]: r for r in qc_rows}
    if len(qc) != len(qc_rows) or set(qc) != keys:
        errs.append(f"qc_report rows {len(qc_rows)} differ from selection ({len(keys)})")
    fails = {r["chain_key"]: r for r in read_tsv(out_dir / "msa_failures.tsv")}
    mm_ok = {c.pdbid.lower() + ".cif" for c in c_list}
    for p in (out_dir / "mmcifs").glob("*") if (out_dir / "mmcifs").is_dir() else []:
        if p.name not in mm_ok:
            errs.append(f"extra mmCIF {p.name}")
    for p in (out_dir / "alignments").glob("*") if (out_dir / "alignments").is_dir() else []:
        if p.name not in keys:
            errs.append(f"extra alignment dir {p.name}")
    for c in c_list:
        k, q = c.chain_key, qc.get(c.chain_key)
        mm = out_dir / "mmcifs" / (c.pdbid.lower() + ".cif")
        if not (mm.is_file() and mm.stat().st_size > 0):
            errs.append(f"{k}: mmCIF missing")
        if q is None:
            errs.append(f"{k}: QC row missing")
        else:
            if q["split"] != c.split or q["cluster_id"] != c.cluster_id:
                errs.append(f"{k}: split/cluster differs from split_assignments.json")
        ok = alignment_valid(out_dir / "alignments", c)
        if ok and (q is None or not q["n_homologs"] or int(q["n_homologs"]) < 1):
            errs.append(f"{k}: alignment has no homologs")
        if ok and (q is None or not q["median_neff"]):
            errs.append(f"{k}: median_neff missing")
        if ok == (k in fails):
            errs.append(f"{k}: needs exactly one of valid alignment or failure row (valid={ok})")
    return errs


def attempt(c: MidChain, a: argparse.Namespace, st: State, pacer: Pacer) -> None:
    k = c.chain_key
    st.attempts[k] = n = st.attempts.get(k, 0) + 1
    st.mm.pop(k, None)
    st.qc.pop(k, None)
    stage = "mmcif"
    try:
        path, url, sha = fetch_mmcif(c, Path(a.out) / "mmcifs", a.allow_download)
        st.mm[k] = (url, sha)
        st.qc[k] = qc_from_mmcif(path, c, st.obsolete)
        stage = "msa"
        if not a.skip_msa:
            base = Path(a.out) / "alignments"
            if alignment_valid(base, c):
                body, outcome = read_alignment_body(base, c), "cached"
            else:
                body, outcome = query_msa(c.seqres, pacer), "msa ok"
                write_alignment(base, c, body)
            q = st.qc[k]
            q.n_homologs, q.query_coverage, q.median_neff = coverage_and_depth(body, c.seqres)
            q.passes_filters = q.median_neff >= MIN_NEFF  # report-only component
            if not q.passes_filters:
                LOG.warning("%s median_neff=%.2f < %.0f (reported, not a hard fail)", k, q.median_neff, MIN_NEFF)
        st.fails.pop(k, None)
        st.streak = 0
        LOG.info("%s attempt %d: %s", k, n, "skip-msa" if a.skip_msa else outcome)
    except CurateError as e:
        st.fails[k] = Failure(k, stage, n, e.transient, str(e), now())
        st.streak = st.streak + 1 if e.transient else 0
        LOG.warning("%s attempt %d: %s failed (transient=%d): %s", k, n, stage, e.transient, e)
        if st.streak >= BREAKER:
            raise Breaker(f"{BREAKER} consecutive transient failures; last: {k} {stage}: {e}")


def flush(out: Path, pool: List[MidChain], st: State) -> None:
    rows = [st.qc[c.chain_key].cells() for c in pool if c.chain_key in st.qc]
    atomic_write(out / "qc_report.tsv", "\t".join(QC_COLS) + "\n" + "".join("\t".join(r) + "\n" for r in rows))
    lines = [[f.chain_key, f.stage, str(f.attempts), str(int(f.transient)), f.reason.replace("\t", " ").replace("\n", " "), f.timestamp]
             for f in (st.fails[k] for k in sorted(st.fails))]
    atomic_write(out / "msa_failures.tsv", "\t".join(FAIL_COLS) + "\n" + "".join("\t".join(r) + "\n" for r in lines))


def write_manifest(out: Path, a: argparse.Namespace, pool: List[MidChain], canon: Dict[str, str],
                   st: State, started: str) -> None:
    base = out / "alignments"
    ok = [c for c in pool if alignment_valid(base, c)]
    man = {
        "version": "curate-mid-v1", "scale": scale_of(out), "selection_sha256": canon["selection.txt"],
        "n_chains": len(pool), "n_mmcif_ok": len(st.mm), "n_msa_ok": len(ok), "n_msa_failed": len(st.fails),
        "n_qc_pass": sum(q.passes_filters for q in st.qc.values()),
        "cluster_summary_sha256": canon["cluster_summary.json"], "endpoint": pp.COLABFOLD_API,
        "min_interval_s": a.min_interval, "mode": pp.MSA_MODE, "server_mode": pp.MSA_SERVER_MODE,
        "mmseqs_db": a.mmseqs_db, "mmseqs_version": "n/a", "obsolete_filter": st.obs_filter,
        "started_at": started, "finished_at": now(),
        "mmcifs": {c.chain_key: {"url": st.mm[c.chain_key][0], "sha256": st.mm[c.chain_key][1]}
                   for c in pool if c.chain_key in st.mm},
        "alignments": {c.chain_key: {"sha256": (base / c.chain_key / "colabfold_hits.a3m.sha256").read_text().strip(),
                                     "n_homologs": st.qc[c.chain_key].n_homologs,
                                     "median_neff": st.qc[c.chain_key].median_neff,
                                     "query_coverage": st.qc[c.chain_key].query_coverage} for c in ok},
        "failures": sorted(st.fails), "status": "complete",
    }
    atomic_write(out / "curation_manifest.json", json.dumps(man, indent=2) + "\n")


def run(a: argparse.Namespace) -> int:
    global MIN_RESOLVED
    started = now()
    out = Path(a.out)
    try:  # config read every run; fail closed
        cfg = load_cfg()
        MIN_RESOLVED = cfg["min_resolved_residues"]
    except (OSError, ValueError, CurateError) as e:
        LOG.error("pin load FAIL: %s", e)
        return 4
    if a.mmseqs_db:  # local search not implemented yet; nothing written
        LOG.error("--mmseqs-db given: local MMseqs2 MSA search is not implemented yet; blocked")
        return 4
    try:
        pool = load_pool(out, CLUSTER_DIR, cfg)
    except CurateError as e:
        LOG.error("validation FAIL: %s", e)
        return 4
    (out / "mmcifs").mkdir(parents=True, exist_ok=True)
    (out / "alignments").mkdir(parents=True, exist_ok=True)
    canon = canonical(out, CLUSTER_DIR)
    obs_path, obs_status = resolve_obsolete(pp.DEFAULT_MMCIF_DIR, out.parent, a.allow_download)
    if obs_path is None:
        LOG.warning("obsolete.dat missing (%s): obsolete filter OFF; scale is not claim-grade", obs_status)
    if a.limit:
        pool = pool[:a.limit]
    pacer = Pacer(a.min_interval)
    st = State(obsolete=pp.fetch_obsolete([obs_path]) if obs_path else set(),
               obs_filter="ON" if obs_path else "OFF")
    code = 0
    try:
        for c in pool:
            attempt(c, a, st, pacer)
        for c in [c for c in pool if c.chain_key in st.fails and st.fails[c.chain_key].transient]:
            LOG.info("retry pass: %s", c.chain_key)
            attempt(c, a, st, pacer)
    except Breaker as e:
        LOG.error("circuit breaker: %s", e)
        code = 3
    flush(out, pool, st)
    if code:
        return code
    errs = validate(out, pool, canon["selection.txt"], cfg)
    now_canon = canonical(out, CLUSTER_DIR)
    errs += [f"canonical {n} changed" for n in canon if now_canon[n] != canon[n]]
    if errs:
        for e in errs:
            LOG.error("validation FAIL: %s", e)
        return 4
    write_manifest(out, a, pool, canon, st, started)
    LOG.info("manifest written: %s", out / "curation_manifest.json")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Curate mmCIF and MSA for mid representatives")
    p.add_argument("--out", default=str(MID_DIR))
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--skip-msa", action="store_true")
    p.add_argument("--min-interval", type=float, default=90.0, help="ColabFold pacing (s); ignored with --mmseqs-db")
    p.add_argument("--mmseqs-db", default=None, help="local MMseqs2/ColabFold DB prefix (scale all); blocked for now")
    p.add_argument("--limit", type=int, default=0, help="debug: first N chains only; run is never final")
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(run(build_parser().parse_args()))


if __name__ == "__main__":
    main()
