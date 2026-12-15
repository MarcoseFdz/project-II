import asyncio, gzip, json, pathlib, random, sys, time
import httpx

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "mmcif_files"
OUT.mkdir(parents=True, exist_ok=True)

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
QUERY = {
    "query": {
        "type": "group", "logical_operator": "and",
        "nodes": [
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_polymer_entity_annotation.type",
                "operator": "exact_match", "value": "Pfam"}},
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_polymer_entity_annotation.annotation_id",
                "operator": "in", "value": ["PF00069", "PF07714"]}},
        ],
    },
    "return_type": "entry",
    "request_options": {"paginate": {"start": 0, "rows": 10000}},
}

def get_ids():
    r = httpx.post(SEARCH, json=QUERY, timeout=120)
    r.raise_for_status()
    d = r.json()
    ids = sorted({x["identifier"].upper() for x in d["result_set"]})
    print(f"total_count={d['total_count']}  IDs unicos={len(ids)}")
    if len(ids) != d["total_count"]:
        sys.exit("ERROR: IDs devueltos != total_count (paginar con start o dividir por anio)")
    return ids

async def fetch(client, sem, pid, fails):
    dest = OUT / f"{pid.lower()}.cif"
    if dest.exists() and dest.stat().st_size > 0:
        return "skipped"
    url = f"https://files.rcsb.org/download/{pid}.cif.gz"
    async with sem:
        for attempt in range(5):
            try:
                r = await client.get(url, timeout=60)
                if r.status_code == 200:
                    text = gzip.decompress(r.content).decode("utf-8")
                    if not text.startswith("data_") or "_entry.id" not in text:
                        raise ValueError("contenido no es mmCIF valido")
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_text(text)
                    tmp.rename(dest)
                    return "ok"
                if r.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(2 ** attempt + random.random())
                    continue
                break
            except (httpx.HTTPError, OSError, ValueError, EOFError):
                await asyncio.sleep(2 ** attempt + random.random())
    fails.append(pid)
    return "fail"

async def main():
    ids = get_ids()
    (ROOT / "kinase_ids.txt").write_text("\n".join(ids) + "\n")
    (ROOT / "index.json").write_text(json.dumps({
        "total_entries": len(ids),
        "entry_ids": ids,
        "format": "cif",
        "source": "RCSB Search API v2, Pfam PF00069 OR PF07714, paginate rows=10000",
        "download_date": time.strftime("%Y-%m-%d"),
    }, indent=1))
    fails, t0 = [], time.time()
    sem = asyncio.Semaphore(16)
    async with httpx.AsyncClient(http2=True) as client:
        res = await asyncio.gather(*(fetch(client, sem, p, fails) for p in ids))
    print({k: res.count(k) for k in ("ok", "skipped", "fail")}, f"{time.time()-t0:.0f}s")
    (ROOT / "failed_ids.txt").write_text("\n".join(fails))

asyncio.run(main())