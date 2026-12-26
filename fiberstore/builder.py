"""BAM -> fiberstore file.  The only module that imports pysam."""
import glob
import json
import os
import shutil
import time
import uuid
import multiprocessing as mp

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .codec import (FORMAT, INDEX_SUFFIX, META_KEY, PART_SCHEMA, ROW_GROUP, SCHEMA, STATS_COLS,
                    enc_ints, enc_pos)
from .lift import flip_intervals, lift_intervals, query_to_ref

__version_note__ = "uint8 escape-255 deltas"


def fiber_row(r, rg_index, movie_index, min_ml=0):
    """One primary pysam AlignedSegment -> dict matching SCHEMA.  m6A entries with an ML
    byte below `min_ml` are not calls (files that list a probability for every A/T)."""
    q2r = query_to_ref(r)
    aligned_q = np.nonzero(q2r >= 0)[0]
    L = r.query_length
    mb = r.modified_bases or {}
    m6a_q, c5m_q, c5m_ml = [], [], []
    for (canon, strand, code), lst in mb.items():
        if code == "a":
            m6a_q.extend(p for p, q in lst if q >= min_ml)
        elif code == "m":
            c5m_q.extend(p for p, _ in lst)
            c5m_ml.extend(q for _, q in lst)
    m6a_ref = q2r[np.asarray(m6a_q, np.int64)] if m6a_q else np.zeros(0, np.int64)
    m6a_ref = np.sort(m6a_ref[m6a_ref >= 0])
    if c5m_q:
        c5m_q = np.asarray(c5m_q, np.int64)
        c5m_ml = np.asarray(c5m_ml, np.uint8)
        order = np.argsort(c5m_q, kind="stable")
        c5m_q, c5m_ml = c5m_q[order], c5m_ml[order]
        c5m_ref = q2r[c5m_q]
        ok = c5m_ref >= 0
        c5m_ref, c5m_ml = c5m_ref[ok], c5m_ml[ok]
    else:
        c5m_ref, c5m_ml = np.zeros(0, np.int64), np.zeros(0, np.uint8)

    def ft_intervals(stag, ltag):
        if not r.has_tag(stag):
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        s = np.asarray(r.get_tag(stag), np.int64)
        l = np.asarray(r.get_tag(ltag), np.int64)
        if r.is_reverse:
            s, l = flip_intervals(s, l, L)
        return lift_intervals(q2r, aligned_q, s, l)

    ns, ne = ft_intervals("ns", "nl")
    ms, me = ft_intervals("as", "al")
    movie, zmw = r.query_name.split("/")[:2]
    start = r.reference_start
    return {
        "start": start, "end": r.reference_end, "reverse": r.is_reverse,
        "rg": rg_index[r.get_tag("RG")], "movie": movie_index.setdefault(movie, len(movie_index)),
        "zmw": int(zmw), "qlen": L,
        "np": min(int(r.get_tag("np")), 255) if r.has_tag("np") else 0,
        "rq": float(r.get_tag("rq")) if r.has_tag("rq") else 0.0,
        "nm": min(int(r.get_tag("NM")), 65535) if r.has_tag("NM") else 0,
        "m6a": enc_pos(m6a_ref, start),
        "c5m": enc_pos(c5m_ref, start), "c5m_ml": c5m_ml.astype(np.uint8).tobytes(),
        "nuc_s": enc_pos(ns, start), "nuc_l": enc_ints(ne - ns),
        "msp_s": enc_pos(ms, start), "msp_l": enc_ints(me - ms),
    }


def _write_rows(writer, rows):
    cols = {k: [row[k] for row in rows] for k in PART_SCHEMA.names}
    writer.write_table(pa.table(cols, schema=PART_SCHEMA))


def build_chunk(args):
    """Worker: primary fibers with reference_start in [s, e) of chrom -> one parquet part."""
    import pysam
    bam_path, chrom, s, e, out, rg_index, movies, min_ml = args
    movie_index = {m: i for i, m in enumerate(movies)}
    bam = pysam.AlignmentFile(bam_path, "rb")
    writer = pq.ParquetWriter(out, PART_SCHEMA, compression="zstd", compression_level=3)
    rows, n = [], 0
    for r in bam.fetch(chrom, s, e):
        if r.is_supplementary or r.is_secondary or r.is_unmapped:
            continue
        if not (s <= r.reference_start < e):
            continue
        rows.append(fiber_row(r, rg_index, movie_index, min_ml))
        n += 1
        if len(rows) == ROW_GROUP:
            _write_rows(writer, rows)
            rows = []
    if rows:
        _write_rows(writer, rows)
    writer.close()
    if n == 0:
        os.remove(out)
    # movies missing from the header get chunk-local indices; build() makes them global
    return chrom, s, n, out, list(movie_index)[len(movies):]


def assemble(out, names, parts_dir, meta, log, movie_lut=None):
    """Stream the parts (genomic order) into one file: row groups of exactly ROW_GROUP
    rows, restarted at every chromosome boundary, with the chrom column added.
    `movie_lut` maps a part path to the array turning its movie indices into global ones."""
    movie_lut = movie_lut or {}
    parts = {c: sorted(glob.glob(os.path.join(parts_dir, f"{c}.*.parquet"))) for c in names}
    chrom_rows, rg, row = {}, 0, 0
    for c in names:
        n = sum(pq.read_metadata(p).num_rows for p in parts[c])
        nrg = -(-n // ROW_GROUP)
        chrom_rows[c] = [rg, nrg, n]
        rg, row = rg + nrg, row + n
    meta = dict(meta, chrom_rows=chrom_rows, n_fibers=row)
    schema = SCHEMA.with_metadata({META_KEY: json.dumps(meta).encode()})
    w = pq.ParquetWriter(out, schema, compression="zstd", compression_level=9,
                         write_statistics=STATS_COLS)
    for c in names:
        buf = None
        for p in parts[c]:
            t = pq.read_table(p)
            if p in movie_lut:
                j = t.schema.get_field_index("movie")
                m = movie_lut[p][t.column(j).to_numpy()]
                t = t.set_column(j, t.schema.field(j), pa.array(m, t.schema.field(j).type))
            t = t.add_column(0, "chrom", pa.array([c] * t.num_rows, pa.string()))
            buf = t if buf is None else pa.concat_tables([buf, t])
            n_full = (buf.num_rows // ROW_GROUP) * ROW_GROUP
            if n_full:
                w.write_table(buf.slice(0, n_full), row_group_size=ROW_GROUP)
                buf = buf.slice(n_full)
        if buf is not None and buf.num_rows:
            w.write_table(buf, row_group_size=ROW_GROUP)
        log(f"assembled {c}: {chrom_rows[c][2]} fibers from {len(parts[c])} parts")
    w.close()
    return row


def build(bam_path, out, workers=20, chunk=1_000_000, chroms=None, log=print, min_ml=0):
    """Build the fiberstore file `out` (and its `.fsi` index) from an indexed,
    coordinate-sorted BAM.  Keeps primary alignments only; `chunk` is the genomic
    span per worker task.  `min_ml`: an m6A entry is a call only if its ML byte is at least
    this (0 keeps every entry: files in which fibertools already dropped the others).
    Returns the number of fibers written."""
    import pysam
    from .store import FiberStore
    log = log or (lambda *a, **k: None)
    bam = pysam.AlignmentFile(bam_path, "rb")
    rgs = [rg["ID"] for rg in bam.header.get("RG", [])]
    if len(rgs) > 65536:
        raise ValueError(f"{len(rgs)} read groups do not fit the uint16 read group index")
    rg_index = {k: i for i, k in enumerate(rgs)}
    # movies are the PU field of each RG (qname prefix); order fixes the uint8 index.
    # Movies found only in query names (merged BAMs with incomplete headers) are appended.
    movies = []
    for rg in bam.header.get("RG", []):
        if rg.get("PU") and rg["PU"] not in movies:
            movies.append(rg["PU"])
    names = list(chroms) if chroms else list(bam.references)
    parts_dir = out + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    tasks = []
    for c in names:
        L = bam.get_reference_length(c)
        for s in range(0, L, chunk):
            tasks.append((bam_path, c, s, min(s + chunk, L),
                          os.path.join(parts_dir, f"{c}.{s:012d}.parquet"), rg_index, movies, min_ml))
    bam.close()
    log(f"{len(tasks)} chunks over {len(names)} chromosomes, {workers} workers")
    t0 = time.time()
    done = total = 0
    extras = {}
    ctx = mp.get_context("spawn")   # fork is unsafe once pyarrow's thread pool exists
    with ctx.Pool(workers) as pool:
        for c, s, n, part, extra in pool.imap_unordered(build_chunk, tasks):
            done += 1
            total += n
            if extra and n:
                extras[part] = extra
            log(f"[{done}/{len(tasks)} {time.time()-t0:7.0f}s] {c}:{s} {n} fibers")
    n_header = len(movies)
    movies = movies + sorted(set(m for e in extras.values() for m in e) - set(movies))
    if len(movies) > 256:
        raise ValueError(f"{len(movies)} movies do not fit the uint8 movie index")
    if len(movies) > n_header:
        log(f"{len(movies) - n_header} movies taken from query names (absent from @RG PU)")
    pos = {m: i for i, m in enumerate(movies)}
    movie_lut = {p: np.array(list(range(n_header)) + [pos[m] for m in e], np.uint8)
                 for p, e in extras.items()}
    source = bam_path if "://" in bam_path else os.path.abspath(bam_path)
    meta = {"format": FORMAT, "build_id": uuid.uuid4().hex, "source_bam": source,
            "read_groups": rgs, "movies": movies, "min_ml": int(min_ml), "row_group": ROW_GROUP, "chroms": names,
            "encoding": __version_note__, "built": time.strftime("%Y-%m-%d %H:%M")}
    n = assemble(out, names, parts_dir, meta, log, movie_lut)
    assert n == total, (n, total)
    shutil.rmtree(parts_dir)
    if os.path.exists(out + INDEX_SUFFIX):
        os.remove(out + INDEX_SUFFIX)
    FiberStore(out)  # writes the sidecar index
    log(f"done: {total} fibers in {time.time()-t0:.0f}s")
    return total
