#!/usr/bin/env python3
"""Curate PDB chains into OpenFold2-ready datasets (small/mid/all).

Stages: collect candidates -> parse mmCIF -> quality filter -> deduplicate ->
cluster (mmseqs2) -> select datasets -> write artifacts. Splits: src/data/split_assignment.py.
Refusal: any run without --dry-run exits 6 and writes nothing; selections come only from
src/data/clustering.py. Dry-run skips clustering and writes nothing.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import io
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date
from itertools import repeat
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

LOG = logging.getLogger("preprocessing")

DEFAULT_MMSEQS_BIN = str(Path(__file__).resolve().parents[2] / "tools" / "mmseqs" / "bin" / "mmseqs")
DEFAULT_RESOLUTION_CUTOFF = 2.5
MIN_RESOLVED_RESIDUES = 16  # min distinct CA residues per chain (King's ruling)
DEFAULT_IDENTITY_CUTOFF = 0.40
DEFAULT_MAX_TEMPLATE_DATE = "2021-10-10"  # template-only option; not a passes_filter bound
DEFAULT_MAX_SMALL = 10
MID_SIZE = 50
SEED = 42
TEST_SEED = 43
COLABFOLD_API = "https://api.colabfold.com"
MSA_MODE = "mmseqs2_uniref_env"  # ColabFold mode name: cache, manifest (UniRef30 + env DBs)
MSA_SERVER_MODE = "env"  # form field: colabfold/colabfold.py run_mmseqs2(use_env, use_filter=True), commit eb061aa
MSA_CACHE_ROOT = Path(__file__).resolve().parent / "curated" / ".cache" / "msa"
MSA_READ_TIMEOUT = 60  # seconds per request (urllib has one timeout)
MSA_JOB_TIMEOUT = 1800  # seconds per query, submit to download
MSA_POLL = 5  # seconds between status polls
MSA_RETRIES = 3
MSA_BACKOFF = (10, 30, 90)
RCSB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_FILE = "https://files.rcsb.org/download/{}.cif.gz"
PROTEIN_METHODS = {"X-RAY DIFFRACTION", "ELECTRON MICROSCOPY"}
MMSEQS_TIMEOUT = 6 * 3600  # seconds
DATA_DIR = Path(__file__).resolve().parent
DEFAULT_MMCIF_DIR = DATA_DIR / "mmcif_files"
DEFAULT_OUTPUT_ROOT = str(DATA_DIR / "curated")


@dataclass
class Chain:
    pdbid: str
    chain: str
    entity_id: str
    sequence: str
    resolution: Optional[float]
    r_factor: Optional[float]
    method: str
    release_date: Optional[str]
    mmcif_path: str

    @property
    def key(self) -> str:
        return f"{self.pdbid}_{self.chain}"


@dataclass
class EntryMeta:
    path: str
    resolution: Optional[float]
    method: str
    release_date: Optional[str]


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(levelname)s: %(message)s")


def to_float(v: Optional[str]) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def parse_date(v: Optional[str]) -> Optional[date]:
    if not v:
        return None
    try:
        return date.fromisoformat(v[:10])
    except ValueError:
        return None


def read_mmcif_text(path: str) -> str:
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.decompress(p.read_bytes()).decode("utf-8", errors="replace")
    return p.read_text(encoding="utf-8", errors="replace")


def _token(raw: str) -> str:
    raw = raw.strip()
    if raw in ("?", "."):
        return ""
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw[1:-1]
    return raw


def _read_value(lines: List[str], i: int, rest: str) -> Tuple[str, int]:
    """Return (value, next_index) handling single and multiline ';' values."""
    n = len(lines)
    if ";" in rest:
        idx = rest.index(";")
        content = [rest[idx + 1:]]
        j = i + 1
        while j < n and lines[j].strip() != ";":
            content.append(lines[j])
            j += 1
        return "\n".join(content), (j + 1 if j < n else j)
    if rest.strip():
        return rest.strip(), i + 1
    if i + 1 < n and lines[i + 1].lstrip().startswith(";"):
        first = lines[i + 1]
        idx = first.index(";")
        content = [first[idx + 1:]]
        j = i + 2
        while j < n and lines[j].strip() != ";":
            content.append(lines[j])
            j += 1
        return "\n".join(content), (j + 1 if j < n else j)
    return "", i + 1


def parse_mmcif(text: str) -> dict:
    singles: Dict[str, str] = {}
    single_items: List[Tuple[str, str]] = []
    loops: Dict[str, dict] = {}
    lines = text.splitlines()
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]
        if not line or line.startswith("#") or line.startswith("data_"):
            i += 1
            continue
        if line.startswith("loop_"):
            items = []
            i += 1
            while i < n and lines[i].startswith("_"):
                items.append(lines[i].strip())
                i += 1
            toks: List[str] = []
            while i < n:
                l = lines[i]
                if l.startswith(";"):  # multi-line ';' value: one token
                    j = i + 1
                    while j < n and not lines[j].startswith(";"):
                        j += 1
                    toks.append("\n".join([l[1:]] + lines[i + 1:j]))
                    i = j + 1
                    continue
                if not l.strip():
                    i += 1
                    continue
                if l.startswith(("#", "data_", "loop_", "_")):
                    break
                toks.extend(re.findall(r"'[^']*'(?=\s|$)|\"[^\"]*\"(?=\s|$)|\S+", l))
                i += 1
            w = max(len(items), 1)
            rows = [toks[k:k + w] for k in range(0, len(toks) - w + 1, w)]
            if items:
                cat = items[0].lstrip("_").split(".")[0]
                loops.setdefault(cat, {"items": items, "rows": []})
                loops[cat]["rows"].extend(rows)
            continue
        if line.startswith("_"):
            parts = line.split(None, 1)
            key = parts[0]
            rest = parts[1] if len(parts) > 1 else ""
            value, i = _read_value(lines, i, rest)
            value = _token(value)
            singles[key] = value
            single_items.append((key, value))
            continue
        i += 1
    return {"singles": singles, "single_items": single_items, "loops": loops}


def _col(loops: dict, cat: str, row: List[str], name: str) -> str:
    items = loops.get(cat, {}).get("items", [])
    full = f"_{cat}.{name}"
    if full in items:
        idx = items.index(full)
        return row[idx] if idx < len(row) else ""
    return ""


def _first(d: dict, key: str) -> str:
    """Singles value, else first row of the loop for the key's category."""
    if d["singles"].get(key):
        return d["singles"][key]
    cat, name = key[1:].split(".", 1)
    rows = d["loops"].get(cat, {}).get("rows", [])
    return _token(_col(d["loops"], cat, rows[0], name)) if rows else ""


def _single_records(single_items: List[Tuple[str, str]], prefix: str) -> List[dict]:
    """Group consecutive single-value lines under prefix into records split on <prefix>.id."""
    records: List[dict] = []
    cur: Optional[dict] = None
    id_key = f"{prefix}.id"
    for key, val in single_items:
        if not key.startswith(prefix + "."):
            if cur is not None:
                records.append(cur)
                cur = None
            continue
        field = key.split(".", 1)[1]
        if field in ("id", "entity_id"):
            if cur is not None:
                records.append(cur)
            cur = {"id": val}
        elif cur is not None:
            cur[field] = val
    if cur is not None:
        records.append(cur)
    return records


def parse_entry(path: str) -> Tuple[Optional[EntryMeta], List[Chain]]:
    d = parse_mmcif(read_mmcif_text(path))
    s = d["singles"]
    loops = d["loops"]
    items = d["single_items"]
    pdbid = _first(d, "_entry.id").upper().strip()
    method = _first(d, "_exptl.method").upper()
    resolution = to_float(_first(d, "_refine.ls_d_res_high") or _first(d, "_em_3d_reconstruction.resolution"))
    r_factor = to_float(_first(d, "_refine.ls_R_factor_R_free") or _first(d, "_refine.ls_R_factor_R_work"))
    rev_rows = loops.get("pdbx_audit_revision_history", {}).get("rows", [])
    rev_first = [r for r in rev_rows if _col(loops, "pdbx_audit_revision_history", r, "ordinal") == "1"]
    initial = _token(_col(loops, "pdbx_audit_revision_history", rev_first[0], "revision_date")) if rev_first else ""
    release_date = initial or s.get("_pdbx_audit_revision_history.revision_date") or None
    meta = EntryMeta(path=path, resolution=resolution, method=method, release_date=release_date)
    chains: List[Chain] = []
    entities: Dict[str, str] = {}
    for row in loops.get("entity", {}).get("rows", []):
        eid = _col(loops, "entity", row, "id")
        etype = _col(loops, "entity", row, "type")
        if eid:
            entities[eid] = etype
    if not entities:
        for rec in _single_records(items, "_entity"):
            entities[rec.get("id", "")] = rec.get("type", "")
    epoly_rows = loops.get("entity_poly", {}).get("rows", [])
    epoly_items = loops.get("entity_poly", {}).get("items", [])
    if epoly_rows:
        for row in epoly_rows:
            eid = _col(loops, "entity_poly", row, "entity_id")
            ptype = _col(loops, "entity_poly", row, "type")
            strands = _col(loops, "entity_poly", row, "pdbx_strand_id")
            seq = re.sub(r"\s+", "", _col(loops, "entity_poly", row, "pdbx_seq_one_letter_code_can")).upper()
            if not eid or not seq:
                continue
            if entities.get(eid) != "polymer" or not ptype.startswith("polypeptide"):
                continue
            for strand in re.split(r"[,;\s]+", strands):
                strand = strand.strip()
                if strand:
                    chains.append(Chain(pdbid=pdbid, chain=strand, entity_id=eid, sequence=seq,
                                        resolution=resolution, r_factor=r_factor, method=method,
                                        release_date=release_date, mmcif_path=path))
    else:
        for rec in _single_records(items, "_entity_poly"):
            eid = rec.get("id", "")
            ptype = rec.get("type", "")
            strands = rec.get("pdbx_strand_id", "")
            seq = re.sub(r"\s+", "", rec.get("pdbx_seq_one_letter_code_can", "")).upper()
            if not eid or not seq:
                continue
            if entities.get(eid) != "polymer" or not ptype.startswith("polypeptide"):
                continue
            for strand in re.split(r"[,;\s]+", strands):
                strand = strand.strip()
                if strand:
                    chains.append(Chain(pdbid=pdbid, chain=strand, entity_id=eid, sequence=seq,
                                        resolution=resolution, r_factor=r_factor, method=method,
                                        release_date=release_date, mmcif_path=path))
    return meta, chains


def fetch_obsolete(local_paths: List[Path]) -> Set[str]:
    text = next((p.read_text(encoding="utf-8", errors="replace") for p in local_paths if p.is_file()), None)
    if text is None:
        LOG.warning("no local obsolete.dat; obsolete filter disabled")
        return set()
    ids: Set[str] = set()
    for line in text.splitlines():
        toks = line.split()
        if not toks or toks[0].startswith("#"):
            continue
        if toks[0].upper() == "OBSLTE":
            if len(toks) > 2:
                ids.add(toks[2].upper())
        else:
            ids.add(toks[0].upper())
    return ids


def query_rcsb() -> List[str]:
    query = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_polymer_entity_annotation.type",
                "operator": "exact_match", "value": "Pfam"}},
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_polymer_entity_annotation.annotation_id",
                "operator": "in", "value": ["PF00069", "PF07714"]}},
        ]},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 10000}},
    }
    data = json.dumps(query).encode()
    req = urllib.request.Request(RCSB_SEARCH, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode())
    except Exception as e:
        LOG.error("rcsb query failed: %s", e)
        return []
    ids = sorted({x["identifier"].upper() for x in d.get("result_set", [])})
    LOG.info("rcsb total=%d ids=%d", d.get("total_count", 0), len(ids))
    return ids


def collect_candidates(input_arg: Optional[str], offline: bool = False) -> List[str]:
    if input_arg is None:
        default = DEFAULT_MMCIF_DIR
        if default.is_dir():
            input_arg = str(default)
        else:
            raise SystemExit("no --input given and src/data/mmcif_files missing")
    p = Path(input_arg)
    if p.is_dir():
        return sorted({f.stem.upper() for f in p.glob("*.cif") if f.is_file()})
    if p.is_file():
        return sorted({line.strip().upper() for line in p.read_text().splitlines() if line.strip()})
    if input_arg.lower() == "rcsb":
        if offline:
            raise SystemExit("rcsb query disabled by --offline")
        return query_rcsb()
    return sorted({input_arg.upper()})


def download_entry(pdbid: str, dest_dir: Path) -> Optional[str]:
    dest = dest_dir / f"{pdbid.lower()}.cif"
    if dest.exists() and dest.stat().st_size > 0:
        return str(dest)
    try:
        with urllib.request.urlopen(RCSB_FILE.format(pdbid.lower()), timeout=60) as r:
            raw = r.read()
        text = gzip.decompress(raw).decode("utf-8", errors="replace")
        if not text.startswith("data_") or "_entry.id" not in text:
            raise ValueError("invalid mmcif")
        dest.write_text(text, encoding="utf-8")
        return str(dest)
    except Exception as e:
        LOG.warning("download failed %s: %s", pdbid, e)
        return None


def count_resolved(path: str, chain: str) -> int:
    """Distinct observed CA residues (model 1) of one chain: auth_seq_id + ins code."""
    loops = parse_mmcif(read_mmcif_text(path))["loops"]
    rows = loops.get("atom_site", {}).get("rows", [])
    col = lambda r, n: _col(loops, "atom_site", r, n)  # noqa: E731
    return len({(col(r, "auth_seq_id"), col(r, "pdbx_PDB_ins_code")) for r in rows
                if col(r, "auth_asym_id") == chain and col(r, "label_atom_id") == "CA"
                and col(r, "pdbx_PDB_model_num") == "1"})


def passes_filter(chain: Chain, cutoff: float, obsolete: Set[str], resolved: int,
                  min_resolved: int) -> Tuple[bool, str]:
    if chain.pdbid in obsolete:
        return False, "obsolete"
    if chain.method not in PROTEIN_METHODS:
        return False, f"method={chain.method}"
    if chain.resolution is None or chain.resolution >= cutoff:
        return False, f"resolution={chain.resolution}"
    if resolved < min_resolved:
        return False, f"resolved_residues={resolved}<{min_resolved}"
    return True, ""


def deduplicate(chains: List[Chain]) -> Tuple[List[Chain], List[str]]:
    groups: Dict[str, List[Chain]] = {}
    for c in chains:
        groups.setdefault(c.sequence, []).append(c)
    kept: List[Chain] = []
    removed: List[str] = []
    for group in groups.values():
        group.sort(key=lambda c: (c.resolution if c.resolution is not None else float("inf"),
                                  c.r_factor if c.r_factor is not None else float("inf"), c.key))
        kept.append(group[0])
        for c in group[1:]:
            removed.append(c.key)
    kept.sort(key=lambda c: c.key)
    return kept, removed


def run_mmseqs(chains: List[Chain], workdir: Path, mmseqs_bin: str, identity: float) -> Dict[str, str]:
    fasta = workdir / "seqs.fasta"
    with fasta.open("w") as fh:
        for c in chains:
            fh.write(f">{c.key}\n{c.sequence}\n")
    out = workdir / "cluster"
    tmp = workdir / "mmseqs_tmp"
    tmp.mkdir(exist_ok=True)
    cmd = [mmseqs_bin, "easy-cluster", str(fasta), str(out), str(tmp),
           "--min-seq-id", str(identity), "-c", "0.8", "--cov-mode", "0"]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=MMSEQS_TIMEOUT)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"mmseqs timed out after {MMSEQS_TIMEOUT}s") from e
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise RuntimeError(f"mmseqs failed: {e}") from e
    keys = {c.key for c in chains}
    cluster_of: Dict[str, str] = {}
    candidates = [out] + [f for f in workdir.iterdir() if f.is_file() and f.name.startswith("cluster") and f != out]
    for cf in candidates:
        if not cf.exists():
            continue
        parsed: Dict[str, str] = {}
        ok = True
        for line in cf.read_text(errors="replace").splitlines():
            parts = line.split()
            if not parts or not all(p in keys for p in parts):
                ok = False
                break
            rep = parts[0]
            for m in parts:
                parsed[m] = rep
        if ok and parsed:
            cluster_of = parsed
            break
    if not cluster_of:
        LOG.warning("mmseqs output unreadable; assigning singleton clusters")
    for c in chains:
        cluster_of.setdefault(c.key, c.key)
    return cluster_of


def load_entry(path: str, cache_dir: str) -> Optional[Tuple[EntryMeta, List[Chain]]]:
    """Worker: parse one entry, read-through metadata cache keyed by path|mtime|size."""
    try:
        st = os.stat(path)
        key = hashlib.sha256(f"{os.path.abspath(path)}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()
        cf = Path(cache_dir) / f"{key}.json" if cache_dir else None
        if cf is not None and cf.is_file():
            try:
                d = json.loads(cf.read_text(encoding="utf-8"))
                return EntryMeta(**d["meta"]), [Chain(**c) for c in d["chains"]]
            except Exception:
                LOG.debug("corrupt meta cache %s; reparsing", cf.name)
        meta, chains = parse_entry(path)
        if cf is not None:
            cf.parent.mkdir(parents=True, exist_ok=True)
            tmp = cf.with_name(f"{cf.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"meta": asdict(meta), "chains": [asdict(c) for c in chains]}), encoding="utf-8")
            os.replace(tmp, cf)
        return meta, chains
    except Exception as e:
        LOG.warning("parse failed %s: %s", path, e)
        return None


def draw_selection(kept: List[Chain], cluster_of: Dict[str, str], max_small: int,
                   max_mid: int) -> Tuple[List[Chain], List[Chain], List[Chain], Optional[Chain]]:
    """Dry-run only: in-memory draw, never writes canonical selections (those live in clustering.py).
    P = Random(42) permutation of K; small=P[:n], mid=M=P[:m]. Test t from T (K minus clusters/pdbids of M, seed 43); all = P minus t's cluster and pdbid."""
    k_sorted = sorted(kept, key=lambda c: c.key)
    perm = random.Random(SEED).sample(k_sorted, len(k_sorted))
    small, mid = perm[:max_small], perm[:max_mid]
    m_cl = {cluster_of[c.key] for c in mid}
    m_pdb = {c.pdbid for c in mid}
    pool = [c for c in k_sorted if cluster_of[c.key] not in m_cl and c.pdbid not in m_pdb]
    if not pool:
        LOG.warning("empty test pool; test skipped, all = K")
        return small, mid, perm, None
    test = random.Random(TEST_SEED).sample(pool, 1)[0]
    t_cl = cluster_of[test.key]
    return small, mid, [c for c in perm if cluster_of[c.key] != t_cl and c.pdbid != test.pdbid], test


def link_or_copy(src: str, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


class MsaError(Exception):
    pass


def _request(url: str, data: Optional[bytes] = None, headers: Optional[dict] = None,
             deadline: float = float("inf")) -> bytes:
    for attempt in range(MSA_RETRIES + 1):
        retry_after = None
        left = deadline - time.monotonic()
        if left <= 0:
            raise MsaError(f"job deadline reached before {url}")
        try:
            req = urllib.request.Request(url, data=data, headers=headers or {})
            with urllib.request.urlopen(req, timeout=min(MSA_READ_TIMEOUT, left)) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise MsaError(f"HTTP {e.code} for {url}") from e
            reason, retry_after = f"HTTP {e.code}", e.headers.get("Retry-After")
        except (OSError, http.client.HTTPException) as e:
            reason = str(e) or type(e).__name__
        if attempt == MSA_RETRIES:
            raise MsaError(f"{reason} after {attempt + 1} attempts")
        wait = float(retry_after) if retry_after and retry_after.isdigit() else MSA_BACKOFF[min(attempt, len(MSA_BACKOFF) - 1)]
        wait = min(wait, max(0.0, deadline - time.monotonic()))
        LOG.warning("MSA request failed (%s); retry in %ss", reason, wait)
        time.sleep(wait)


def _homologs(tar_bytes: bytes, query: str) -> str:
    """UniRef a3m first, then env; drop query and duplicate sequences (first kept)."""
    seen = {query}
    out: List[str] = []
    try:
        tf = tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz")
    except (tarfile.TarError, OSError, EOFError) as e:
        raise MsaError(f"bad result tar: {e}") from e
    with tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".a3m")]
        members.sort(key=lambda m: ("uniref" not in m.name.lower(), m.name))
        for m in members:
            hdr = None
            for line in tf.extractfile(m).read().decode("utf-8", errors="replace").splitlines():
                s = line.strip()
                if s.startswith(">"):
                    hdr = s
                elif s and hdr is not None:
                    key = re.sub(r"[a-z.\-]", "", s)
                    if key and key not in seen:
                        seen.add(key)
                        out.append(f"{hdr}\n{s}\n")
                    hdr = None
    if not out:
        raise MsaError("zero homologs")
    return "".join(out)


def _json(raw: bytes) -> dict:
    try:
        d = json.loads(raw)
    except ValueError as e:
        raise MsaError(f"bad JSON reply: {e}") from e
    if not isinstance(d, dict):
        raise MsaError("JSON reply is not an object")
    return d


def msa_query(seq: str) -> str:
    """ColabFold server: submit, poll, download. Returns homolog a3m body (no query)."""
    deadline = time.monotonic() + MSA_JOB_TIMEOUT
    body = urllib.parse.urlencode({"q": f">query\n{seq}\n", "mode": MSA_SERVER_MODE}).encode()
    out = _json(_request(f"{COLABFOLD_API}/ticket/msa", body,
                         {"Content-Type": "application/x-www-form-urlencoded"}, deadline))
    if "id" not in out:
        raise MsaError(f"submit rejected: {out.get('status')}")
    tid, status = out["id"], out.get("status")
    while status != "COMPLETE":
        if status == "ERROR":
            raise MsaError("server returned ERROR")
        if time.monotonic() > deadline:
            raise MsaError(f"job timeout after {MSA_JOB_TIMEOUT}s")
        time.sleep(MSA_POLL)
        status = _json(_request(f"{COLABFOLD_API}/ticket/{tid}", deadline=deadline)).get("status")
    return _homologs(_request(f"{COLABFOLD_API}/result/download/{tid}", deadline=deadline), seq)


def msa_cache_dir() -> Path:
    return MSA_CACHE_ROOT / MSA_MODE


def archive_legacy_msa_cache() -> List[Path]:
    """Moves cache entries made with mode 'all' (directly under .cache/msa) to legacy_all/; never deletes."""
    legacy = MSA_CACHE_ROOT / "legacy_all"
    moved = []
    for p in sorted(MSA_CACHE_ROOT.glob("*.a3m")) if MSA_CACHE_ROOT.is_dir() else []:
        legacy.mkdir(parents=True, exist_ok=True)
        os.replace(p, legacy / p.name)
        moved.append(legacy / p.name)
    return moved


def ensure_msa(seqs: List[str], cache_dir: Path, offline: bool) -> Dict[str, Tuple[Optional[str], str]]:
    """One query per unique sequence; sha256 cache; returns seq -> (body or None, reason)."""
    uniq = sorted(set(seqs))
    cache_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Tuple[Optional[str], str]] = {}
    pending = [s for s in uniq if not (cache_dir / f"{hashlib.sha256(s.encode()).hexdigest()}.a3m").is_file()]
    LOG.info("MSA: %d unique sequences, %d uncached (ETA ~%d min at 1 query/90 s)",
             len(uniq), len(pending), len(pending) * 90 // 60)
    for i, seq in enumerate(uniq, 1):
        h = hashlib.sha256(seq.encode()).hexdigest()
        cf = cache_dir / f"{h}.a3m"
        if cf.is_file():
            body = cf.read_text(encoding="utf-8", errors="replace")
            result[seq] = (body, "") if body.strip() else (None, "empty cached MSA")
            continue
        if offline:
            result[seq] = (None, "offline cache miss")
            LOG.warning("offline: no cached MSA for %s", h[:12])
            continue
        LOG.info("MSA query %d/%d %s", i, len(uniq), h[:12])
        try:
            body = msa_query(seq)
            if not body.strip():
                raise MsaError("empty MSA body")
            tmp = cf.with_name(f"{cf.name}.tmp")
            tmp.write_text(body, encoding="utf-8")
            os.replace(tmp, cf)
            result[seq] = (body, "")
        except Exception as e:  # never kill the run; recorded in msa_failures.tsv
            result[seq] = (None, str(e) or type(e).__name__)
            LOG.warning("MSA failed %s: %s", h[:12], result[seq][1])
    return result


def _from_base(base: Optional[Path], rel: str, dst: Path) -> bool:
    """Link rel from the all/ scale (copy fallback); False if base lacks it."""
    if base is None or not (base / rel).is_file():
        return False
    link_or_copy(str(base / rel), dst)
    return True


def write_scale(scale: str, chains: List[Chain],
                cluster_of: Dict[str, str], root: Path,
                msa: Optional[Dict[str, Tuple[Optional[str], str]]],
                dry_run: bool, resume_cache: Optional[Dict] = None,
                base: Optional[Path] = None) -> Dict:
    """msa None means no MSA step; otherwise chains without an MSA are skipped and logged.
    base = all/ dir: nested scales hardlink its mmcifs and alignments."""
    scale_dir = root / scale
    mmcif_dir = scale_dir / "mmcifs"
    aln_dir = scale_dir / "alignments"
    if not dry_run:
        mmcif_dir.mkdir(parents=True, exist_ok=True)
        aln_dir.mkdir(parents=True, exist_ok=True)
    failures: List[Tuple[str, str, str]] = []
    if msa is not None:
        ok_chains = []
        for c in chains:
            body, reason = msa.get(c.sequence, (None, "no MSA result"))
            if body is None:
                failures.append((c.key, hashlib.sha256(c.sequence.encode()).hexdigest(), reason))
                LOG.warning("%s skipped: %s", c.key, reason)
            else:
                ok_chains.append(c)
        chains = ok_chains
    chain_data: Dict = {}
    mmcif_cache: Dict[str, dict] = {}
    for c in chains:
        key = c.key
        if not dry_run and not _from_base(base, f"mmcifs/{key}.cif", mmcif_dir / f"{key}.cif") and c.mmcif_path:
            link_or_copy(c.mmcif_path, mmcif_dir / f"{key}.cif")
        if msa is not None and not dry_run:  # failures already filtered out above
            a3m_file = aln_dir / key / "colabfold_hits.a3m"
            a3m_file.parent.mkdir(parents=True, exist_ok=True)
            if not _from_base(base, f"alignments/{key}/colabfold_hits.a3m", a3m_file):
                a3m_file.write_text(f">{key}\n{c.sequence}\n" + msa[c.sequence][0], encoding="utf-8")
        chain_data[key] = {
            "mmcif": f"mmcifs/{key}.cif",
            "msa": f"alignments/{key}/colabfold_hits.a3m" if msa is not None else "",
            "sequence": c.sequence,
            "cluster": cluster_of.get(key, key),
        }
        mmcif_cache[key] = {  # keyed by chain key, not PDB ID
            "path": f"mmcifs/{key}.cif",
            "resolution": c.resolution,
            "method": c.method,
            "release_date": c.release_date,
        }
    if resume_cache:
        LOG.info("%s: resume refreshed %d chains, dropped %d stale", scale, len(chain_data),
                 len(set(resume_cache) - set(chain_data)))
    if not dry_run:
        (scale_dir / "chain_data_cache.json").write_text(json.dumps(chain_data, indent=1), encoding="utf-8")
        (scale_dir / "mmcif_cache.json").write_text(json.dumps(mmcif_cache, indent=1), encoding="utf-8")
        if msa is not None:
            rows = "".join(f"{k}\t{h}\t{r}\n" for k, h, r in failures)
            (scale_dir / "msa_failures.tsv").write_text("chain\tsha256\treason\n" + rows, encoding="utf-8")
    return chain_data


def run(args) -> int:
    """Dry-run only. Any non-dry run exits 6 before touching disk; write/MSA/download code is kept but unreachable from here."""
    setup_logging(args.verbose)
    try:
        cutoff = float(args.resolution_cutoff)
        identity = float(args.identity_cutoff)
        if cutoff <= 0:
            raise ValueError("resolution-cutoff must be > 0")
        if not (0 < identity <= 1):
            raise ValueError("identity-cutoff must be in (0, 1]")
        if parse_date(args.max_template_date) is None:
            raise ValueError("max-template-date must be YYYY-MM-DD")
        if args.max_small <= 0 or args.max_mid <= 0 or args.workers < 1:
            raise ValueError("max-small, max-mid and workers must be > 0")
    except ValueError as e:
        LOG.error("config error: %s", e)
        return 1
    if not args.dry_run:  # canonical selections live in src/data/clustering.py only
        LOG.error("preprocessing writes no selections; run src/data/clustering.py (or --dry-run)")
        return 6
    root = DATA_DIR / args.output_root
    in_dir = Path(args.input) if args.input and Path(args.input).is_dir() else DEFAULT_MMCIF_DIR
    workdir = root / ".work"
    obsolete = fetch_obsolete([in_dir / "obsolete.dat", workdir / "obsolete.dat"])
    try:
        candidates = collect_candidates(args.input, args.offline)
    except SystemExit as e:
        LOG.error("%s", e)
        return 1
    if not candidates:
        LOG.error("no candidate PDB ids collected")
        return 2
    paths: Dict[str, str] = {}
    for pdbid in candidates:
        local = in_dir / f"{pdbid.lower()}.cif"
        if local.is_file():
            paths[pdbid] = str(local)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        parsed = ex.map(load_entry, paths.values(), repeat(""), chunksize=16)
        entries = {pid: r for pid, r in zip(paths, parsed) if r is not None}
    chains: List[Chain] = []
    for pdbid, (meta, cs) in entries.items():
        for c in cs:
            ok, reason = passes_filter(c, cutoff, obsolete, count_resolved(c.mmcif_path, c.chain), MIN_RESOLVED_RESIDUES)
            if ok:
                chains.append(c)
            else:
                LOG.debug("filtered %s (%s)", c.key, reason)
    if not chains:
        LOG.error("no chains passed quality filters")
        return 2
    kept, removed = deduplicate(chains)
    LOG.info("curated chains=%d duplicates_removed=%d", len(kept), len(removed))
    if not args.skip_clustering:
        LOG.info("dry-run: mmseqs clustering skipped")
    cluster_of = {c.key: c.key for c in kept}
    small_chains, mid_chains, all_chains, _ = draw_selection(kept, cluster_of, args.max_small, args.max_mid)
    scales = {"all": all_chains, "mid": mid_chains, "small": small_chains}
    wanted = {args.datasets} if args.datasets != "all" else {"all", "mid", "small"}
    if "all" in wanted and not args.skip_msa:
        LOG.error("scale 'all' needs a local MSA database (public ColabFold server not viable); use --datasets small|mid")
        return 5
    for scale in ("all", "mid", "small"):
        if scale not in wanted:
            continue
        chain_data = write_scale(scale, scales[scale], cluster_of, root, None, True)
        LOG.info("scale %s: chains=%d", scale, len(chain_data))
    LOG.info("dry-run complete; no artifacts written")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Curate PDB chains into OpenFold2-ready datasets (small/mid/all).")
    p.add_argument("--input", default=None,
                   help="mmcif dir, PDB-id file, 'rcsb', or comma-separated ids (default: src/data/mmcif_files if present)")
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="output root directory")
    p.add_argument("--datasets", default="mid", choices=["all", "small", "mid"],
                   help="scales to produce (all needs a local MSA DB; use --skip-msa to bypass)")
    p.add_argument("--max-small", type=int, default=DEFAULT_MAX_SMALL, help="max chains in small")
    p.add_argument("--max-mid", type=int, default=MID_SIZE, help="max chains in mid")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="parse worker processes")
    p.add_argument("--offline", action="store_true", help="MSA from cache only; no network")
    p.add_argument("--resolution-cutoff", type=float, default=DEFAULT_RESOLUTION_CUTOFF, help="max resolution (A)")
    p.add_argument("--identity-cutoff", type=float, default=DEFAULT_IDENTITY_CUTOFF, help="mmseqs identity cutoff")
    p.add_argument("--max-template-date", default=DEFAULT_MAX_TEMPLATE_DATE, help="template-only max release date YYYY-MM-DD (not a chain filter)")
    p.add_argument("--mmseqs-bin", default=DEFAULT_MMSEQS_BIN, help="mmseqs binary path")
    p.add_argument("--skip-msa", action="store_true", help="skip MSA generation")
    p.add_argument("--skip-clustering", action="store_true", help="skip mmseqs clustering")
    p.add_argument("--resume", action="store_true", help="resume using existing caches")
    p.add_argument("--verbose", action="store_true", help="debug logging")
    p.add_argument("--dry-run", action="store_true", help="show what would be processed, write nothing")
    p.add_argument("--allow-download", action="store_true", help="download missing entries from RCSB (default: off)")
    return p


def main() -> None:
    args = build_parser().parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
