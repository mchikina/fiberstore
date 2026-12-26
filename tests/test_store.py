import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fiberstore import FiberStore, read_meta
from fiberstore.cli import main
from fiberstore.codec import ROW_GROUP
from fiberstore.validation import validate


def _rows_by_key(fs, chrom):
    n = len(fs.start[chrom])
    t = fs.fetch(chrom, np.arange(n))
    return {(fs.qname(m, z), int(s)): i for i, (m, z, s) in enumerate(zip(t["movie"], t["zmw"], t["start"]))}, t


def test_primary_only_and_complete(store):
    fs, truth = store
    assert len(fs) == len(truth)
    for c in fs.chroms:
        keys, _ = _rows_by_key(fs, c)
        assert set(keys) == {k for k, v in truth.items() if v["chrom"] == c}
        assert np.all(np.diff(fs.start[c].astype(np.int64)) >= 0)


def test_every_field_matches_truth(store):
    fs, truth = store
    for c in fs.chroms:
        keys, t = _rows_by_key(fs, c)
        for k, i in keys.items():
            tr = truth[k]
            assert t["end"][i] == tr["end"] and bool(t["reverse"][i]) == tr["reverse"]
            assert t["qlen"][i] == tr["qlen"] and t["rg"][i] == tr["rg"] and t["movie"][i] == tr["movie"]
            assert t["np"][i] == tr["np"] and t["nm"][i] == tr["nm"]
            assert abs(float(t["rq"][i]) - tr["rq"]) < 1e-6
            assert np.array_equal(t["m6a"][i], tr["m6a"]), k
            assert np.array_equal(t["c5m"][i], tr["c5m"]), k
            assert np.array_equal(t["c5m_ml"][i], tr["c5m_ml"]), k
            for kind in ("nuc", "msp"):
                got = list(zip(t[f"{kind}_s"][i].tolist(), (t[f"{kind}_s"][i] + t[f"{kind}_l"][i]).tolist()))
                assert got == tr[kind], (k, kind)


def test_file_layout(store):
    """One Parquet file: rows in (chrom, start) order, uniform row groups that never
    straddle a chromosome, metadata row-group table consistent with the file."""
    fs, _ = store
    md = pq.read_metadata(fs.path)
    assert md.num_row_groups == sum(v[1] for v in fs._rg.values())
    assert md.num_rows == len(fs)
    for c, (rg0, nrg, n) in fs._rg.items():
        sizes = [md.row_group(rg0 + i).num_rows for i in range(nrg)]
        assert sizes[:-1] == [ROW_GROUP] * (nrg - 1) and 0 < sizes[-1] <= ROW_GROUP
        assert sum(sizes) == n == len(fs.start[c])
        if n > ROW_GROUP:
            assert nrg >= 2
    # readable as a plain table by anything that speaks Parquet
    t = pq.read_table(fs.path, columns=["chrom", "start"])
    chrom = np.array(t["chrom"].to_pylist())
    for c, (rg0, nrg, n) in fs._rg.items():
        rows = np.nonzero(chrom == c)[0]
        assert len(rows) == n and (n == 0 or rows[-1] - rows[0] + 1 == n)
        assert np.array_equal(t["start"].to_numpy()[rows], fs.start[c])
    assert read_meta(fs.path)["n_fibers"] == len(fs)
    assert md.row_group(0).column(md.schema.names.index("m6a")).statistics is None


def test_sidecar_index(store, tmp_path):
    fs, _ = store
    idx = fs.index_path
    assert os.path.exists(idx)
    # missing sidecar: rebuilt from the file, identical, and written back
    os.remove(idx)
    fs2 = FiberStore(fs.path)
    assert os.path.exists(idx)
    for c in fs.chroms:
        assert np.array_equal(fs2.start[c], fs.start[c]) and np.array_equal(fs2.end[c], fs.end[c])
    # sidecar from another build: ignored and replaced
    with open(idx, "wb") as f:
        np.savez(f, build_id=np.array("stale"), **{f"{c}_s": fs.start[c][:1] for c in fs.chroms},
                 **{f"{c}_e": fs.end[c][:1] for c in fs.chroms})
    fs3 = FiberStore(fs.path)
    assert len(fs3.start[fs.chroms[0]]) == len(fs.start[fs.chroms[0]])
    assert str(np.load(idx)["build_id"]) == fs.meta["build_id"]
    # a store copied elsewhere without its sidecar still opens
    shutil.copy(fs.path, tmp_path / "copy.parquet")
    fs4 = FiberStore(str(tmp_path / "copy.parquet"))
    assert len(fs4) == len(fs) and os.path.exists(str(tmp_path / "copy.parquet.fsi"))


def test_not_a_store(tmp_path):
    p = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"a": [1, 2]}), p)
    with pytest.raises(ValueError, match="not a fiberstore"):
        FiberStore(str(p))


def test_select_matches_bruteforce(store):
    fs, _ = store
    rng = np.random.default_rng(0)
    for c in fs.chroms:
        st, en = fs.start[c].astype(np.int64), fs.end[c].astype(np.int64)
        L = int(en.max())
        for _ in range(200):
            s = int(rng.integers(0, L))
            e = s + int(rng.integers(1, 3000))
            frac = float(rng.choice([0.0, 0.5, 0.88, 1.0]))
            ov = np.minimum(en, e) - np.maximum(st, s)
            need = max(1, frac * (e - s))
            assert np.array_equal(fs.select(c, s, e, frac), np.nonzero(ov >= need)[0])
        assert fs.count(c, [0, 100], [50, 200]).tolist() == [len(fs.select(c, 0, 50)), len(fs.select(c, 100, 200))]


def test_fetch_scattered_rows_and_columns(store):
    fs, _ = store
    c = fs.chroms[0]
    n = len(fs.start[c])
    rows = np.array([0, 1, ROW_GROUP - 1, ROW_GROUP, n - 1, 2 * ROW_GROUP + 3])
    rows = np.unique(rows[rows < n])
    full = fs.fetch(c, np.arange(n))
    part = fs.fetch(c, rows, columns=["zmw", "m6a", "nuc_l"])
    assert set(part) == {"zmw", "m6a", "nuc_l"}
    assert np.array_equal(part["zmw"], full["zmw"][rows])
    for j, r in enumerate(rows):
        assert np.array_equal(part["m6a"][j], full["m6a"][r])
        assert np.array_equal(part["nuc_l"][j], full["nuc_l"][r])
    raw = fs.fetch(c, rows, columns=["m6a"], decode=False)
    assert all(isinstance(b, bytes) for b in raw["m6a"])
    empty = fs.fetch(c, [], columns=["zmw", "m6a"])
    assert len(empty["zmw"]) == 0 and empty["m6a"] == []


def test_query_and_intervals(store):
    fs, _ = store
    c = fs.chroms[0]
    q = fs.query(c, 10_000, 11_000, min_frac=0.88, columns=["start", "end"])
    assert len(q["row"]) > 0
    assert np.all(np.minimum(q["end"], 11_000) - np.maximum(q["start"], 10_000) >= 880)
    s, e = fs.intervals(c, q["row"], "nuc")
    for a, b in zip(s, e):
        assert np.all(b > a)


def test_validate_against_bam(bam, store):
    path, _, _ = bam
    fs, _ = store
    assert validate(str(path), fs.path, n=40, region_len=500, min_start=0, log=None)


def test_cli_query_and_info(store, capsys):
    fs, _ = store
    c = fs.chroms[0]
    main(["query", fs.path, f"{c}:10000-11000", "--min_frac", "0.5"])
    out = capsys.readouterr().out
    assert "fibers in" in out and "m6A=" in out
    main(["info", fs.path])
    assert f"{len(fs)} fibers" in capsys.readouterr().out


def test_movies_missing_from_header(tmp_path):
    """Merged BAM: most movies occur only in query names; indices must be global."""
    from fiberstore.builder import build
    from fiberstore.testing import synthetic_bam
    bam = tmp_path / "merged.bam"
    truth, _ = synthetic_bam(bam, n_reads=400, seed=3, movies=["m1", "mC", "mA", "mB"])
    out = tmp_path / "fs.parquet"
    build(str(bam), str(out), workers=2, chunk=3_000, log=None)
    fs = FiberStore(str(out))
    assert fs.meta["movies"] == ["m1", "m2", "mA", "mB", "mC"]
    assert len(fs) == len(truth)
    for c in fs.chroms:
        keys, t = _rows_by_key(fs, c)
        assert set(keys) == {k for k, v in truth.items() if v["chrom"] == c}
        for k, i in keys.items():
            assert fs.meta["movies"][t["movie"][i]] == truth[k]["movie"]
    assert validate(str(bam), str(out), n=20)


def test_many_read_groups(tmp_path):
    """A merged file with more than 256 read groups (the rg column is uint16)."""
    from fiberstore.builder import build
    from fiberstore.testing import synthetic_bam
    bam = tmp_path / "many_rg.bam"
    truth, _ = synthetic_bam(bam, n_reads=900, seed=5, n_rg=400)
    assert max(v["rg"] for v in truth.values()) > 255
    out = tmp_path / "fs.parquet"
    build(str(bam), str(out), workers=2, chunk=3_000, log=None)
    fs = FiberStore(str(out))
    assert len(fs.meta["read_groups"]) == 400 and fs.meta["movies"] == ["m1", "m2"]
    assert len(fs) == len(truth)
    for c in fs.chroms:
        keys, t = _rows_by_key(fs, c)
        for k, i in keys.items():
            assert t["rg"][i] == truth[k]["rg"] and t["movie"][i] == truth[k]["movie"]
    assert validate(str(bam), str(out), n=20)


def test_min_ml(tmp_path):
    """A file that lists an ML byte for every candidate A/T: only entries >= min_ml are calls."""
    from fiberstore.builder import build
    from fiberstore.testing import synthetic_bam
    bam = tmp_path / "all_ml.bam"
    truth, _ = synthetic_bam(bam, n_reads=300, seed=7, low_ml=0.3)
    out, raw = tmp_path / "fs.parquet", tmp_path / "raw.parquet"
    build(str(bam), str(out), workers=2, chunk=3_000, log=None, min_ml=125)
    build(str(bam), str(raw), workers=2, chunk=3_000, log=None)
    fs, fr = FiberStore(str(out)), FiberStore(str(raw))
    assert fs.meta["min_ml"] == 125 and fr.meta["min_ml"] == 0
    n = n_raw = 0
    for c in fs.chroms:
        keys, t = _rows_by_key(fs, c)
        keys_raw, tr = _rows_by_key(fr, c)
        for k, i in keys.items():
            assert np.array_equal(t["m6a"][i], truth[k]["m6a"])
            n += len(t["m6a"][i])
            n_raw += len(tr["m6a"][keys_raw[k]])
    assert n_raw > 2 * n
    assert validate(str(bam), str(out), n=20) and validate(str(bam), str(raw), n=20)
