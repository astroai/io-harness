"""Count which compression codecs and tile shapes the public archives use.

    python census.py count      count CADC's public files on its TAP service, about 40 minutes
    python census.py draw       draw a random sample of the FITS files
    python census.py headers    read the headers of the sample with range requests, about 30 minutes
    python census.py others     read the headers of a few files from other archives
    python census.py report     print the tables and draw census.svg, offline

Every step writes a small file next to this script and keeps what it fetched in a cache, so that a second run asks for
nothing twice. The cache is $IO_HARNESS_CENSUS, by default ~/.cache/io-harness/census. Needs NumPy and requests.
"""

import argparse
import bz2
import contextlib
import csv
import gzip
import hashlib
import io
import json
import os
import random
import subprocess
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import requests

HERE = Path(__file__).parent
CACHE = Path(os.environ.get("IO_HARNESS_CENSUS", "~/.cache/io-harness/census")).expanduser()
TAP = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus"
FILES = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/"
TODAY = "2026-12-24"
SEED = 20261224

# --- Counting ---------------------------------------------------------------------------------------------------------
#
# Sums over a whole collection run for hours, because the server visits every row at random places on its disk. Artifact
# identifiers are random numbers with an index, so a range of identifiers is a random sample that the server finds
# quickly. New identifiers are random in all bits. Old ones start with 16 zeros, and most of them continue with 8 to b.

OLD = "00000000-0000-0000-{:03x}0-000000000000", "00000000-0000-0000-{:03x}f-ffffffffffff"
NEW = "{:03x}00000-0000-0000-0000-000000000000", "{:03x}fffff-ffff-ffff-ffff-ffffffffffff"
SLICES = {  # kind: every slice, how many to count, how many to list file by file, first and last identifier of slice x
    "old": (range(0x800, 0xC00), 32, 12, OLD),
    "oldest": ([*range(0x800), *range(0xC00, 0x1000)], 48, 24, OLD),
    "new": (range(0x001, 0x1000), 64, 24, NEW),
}
SCHEMES = ["cadc", "mast", "gemini", "esa", "nrao", "vos", "noao", "sdss", "subaru", "xmm", "chandra"]
ENDINGS = {  # the first that fits counts
    "fz": ["%.fz"],
    "fits.gz": ["%.fits.gz", "%.fit.gz", "%.fts.gz"],
    "fits.bz2": ["%.fits.bz2", "%.fit.bz2"],
    "fits": ["%.fits", "%.fit", "%.fts"],
    "sdf": ["%.sdf"],
    "sdf.gz": ["%.sdf.gz"],
    "hdf5": ["%.hdf5", "%.h5", "%.hdf"],
    "asdf": ["%.asdf"],
    "tar": ["%.tar", "%.tar.gz", "%.tgz"],
    "picture": ["%.jpg", "%.jpeg", "%.png", "%.gif", "%.pdf", "%.ps"],
    "text": ["%.txt", "%.json", "%.xml", "%.csv", "%.ecsv", "%.cat", "%.html", "%.log", "%.dat"],
}
FITS_ENDINGS = ["fits", "fz", "fits.gz", "fits.bz2"]
JOINED = """from caom2.Artifact a join caom2.Plane p on a.planeID = p.planeID \
join caom2.Observation o on p.obsID = o.obsID
where a.artifactID between '{first}' and '{last}' and p.dataRelease <= '{today}'
and (a.contentRelease is null or a.contentRelease <= '{today}')"""


def case(tests, name):
    whens = " ".join(f"when {test} then '{value}'" for value, test in tests.items())
    return f"case {whens} else 'other' end as {name}"


SCHEME = case({s: f"a.uri like '{s}:%'" for s in SCHEMES}, "scheme")
ENDING = case(
    {e: "(" + " or ".join(f"lower(a.uri) like '{p}'" for p in ps) + ")" for e, ps in ENDINGS.items()}, "ending"
)
COUNT = f"""select o.collection, {SCHEME}, a.productType, a.contentType, {ENDING},
count(*) as files, sum(a.contentLength) as bytes, sum(case when a.contentLength is null then 1 else 0 end) as unsized
{JOINED} group by o.collection, scheme, a.productType, a.contentType, ending"""
LIST = f"""select o.collection, {SCHEME}, a.productType, {ENDING}, a.contentLength, a.uri {JOINED}
and a.contentLength > 0 and ({" or ".join(f"lower(a.uri) like '{p}'" for e in FITS_ENDINGS for p in ENDINGS[e])})"""


def tap(query):
    """The rows of one asynchronous TAP job, as dictionaries."""
    cached = CACHE / "tap" / (hashlib.sha1(query.encode()).hexdigest() + ".tsv.gz")
    if not cached.exists():
        with requests.Session() as http:
            job = http.post(TAP + "/async", {"LANG": "ADQL", "FORMAT": "tsv", "QUERY": query}, timeout=60).url
            http.post(job + "/phase", {"PHASE": "RUN"}, timeout=60)
            while (phase := http.get(job + "/phase", timeout=60).text.strip()) in ("PENDING", "QUEUED", "EXECUTING"):
                time.sleep(3)
            if phase != "COMPLETED":
                raise RuntimeError(f"{phase}: {http.get(job + '/error', timeout=60).text[:500]}")
            answer = http.get(job + "/results/result", timeout=300)
            answer.raise_for_status()
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(gzip.compress(answer.content))
    return list(csv.DictReader(io.StringIO(gzip.decompress(cached.read_bytes()).decode()), delimiter="\t"))


def slices(kind, n):
    """n random slices of this kind, as (number, first identifier, last identifier). More slices begin with the same."""
    numbers, _, _, (first, last) = SLICES[kind]
    for x in random.Random(SEED).sample(numbers, len(numbers))[:n]:
        yield x, first.format(x), last.format(x)


def count():
    def one(kind, x, first, last):
        rows = tap(COUNT.format(first=first, last=last, today=TODAY))
        print(kind, f"{x:03x}", sum(int(r["files"]) for r in rows), flush=True)
        return [{"kind": kind, "slice": f"{x:03x}", **r} for r in rows]

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(one, kind, *s) for kind in SLICES for s in slices(kind, SLICES[kind][1])]
        rows = [row for job in jobs for row in job.result()]
    write_csv("counts.csv.gz", rows)


# --- Drawing ----------------------------------------------------------------------------------------------------------
#
# Files are drawn per stratum: a collection, science or support files (calibration, weights, noise), and an ending.
# Half of the chance is the same for every file and half goes with its size, so that shares by number and shares by
# bytes both get narrow errors. A draw is weighted with 1 / chance.

DRAWS = 1500
NOT_DATA = {"preview", "thumbnail", "documentation", "info"}


def stratum(row):
    role = "science" if row["productType"] == "science" else "support"
    return f"{row['collection']}|{role}|{row['ending']}"


def draw():
    frame = {}
    for kind, (numbers, _, n, _) in SLICES.items():
        share = n / len(numbers)
        for _, first, last in slices(kind, n):
            for row in tap(LIST.format(first=first, last=last, today=TODAY)):
                if row["productType"] not in NOT_DATA:
                    frame.setdefault(stratum(row), []).append((row["uri"], int(row["contentLength"]), 1 / share))
        print(kind, {name: len(files) for name, files in frame.items()}, flush=True)

    stored = {name: sum(size * weight for _, size, weight in files) for name, files in frame.items()}
    root = {name: b**0.5 * (1 if "|science|" in name else 0.5) for name, b in stored.items()}
    rng = np.random.default_rng(SEED)
    rows = []
    for name, files in sorted(frame.items()):
        n = max(5, round(DRAWS * root[name] / sum(root.values())))
        weight = np.array([w for _, _, w in files])
        size = np.array([s for _, s, _ in files], float)
        chance = 0.5 * weight / weight.sum() + 0.5 * weight * size / (weight * size).sum()
        for i in rng.choice(len(files), n, p=chance):
            uri, stored_bytes, w = files[i]
            rows.append({"stratum": name, "uri": uri, "bytes": stored_bytes, "weight": f"{w / (n * chance[i]):.6g}"})
    print(len(rows), "draws,", len({r["uri"] for r in rows}), "files")
    write_csv("sample.csv", rows)


# --- Reading headers --------------------------------------------------------------------------------------------------

CARD, BLOCK = 80, 2880
FIRST = 8 * BLOCK  # enough for most headers
MAX_HDUS = 120
FRONT = 1 << 20  # what to read of a file that can only be read from its start
MAX_HEADER = 2000 * BLOCK
MAX_BYTES = 2e9  # to fetch in one run


class Remote:
    """Bytes of a remote file, read with range requests on one kept connection."""

    def __init__(self, http, url):
        self.http, self.url, self.size, self.start, self.data, self.fetched = http, url, None, 0, b"", 0

    def read(self, start, length):
        """At least `length` bytes from `start` on, or fewer at the end of the file."""
        if not self.start <= start <= self.start + len(self.data):
            self.start, self.data = start, b""
        end = self.start + len(self.data)
        if start + length > end and (self.size is None or end < self.size):
            self.data += self._get(end, max(start + length - end, FIRST))
        return self.data[start - self.start :]

    def _get(self, start, length):
        headers = {"Range": f"bytes={start}-{start + length - 1}", "Accept-Encoding": "identity"}
        for attempt in range(6):
            began = time.time()
            try:
                with self.http.get(self.url, headers=headers, timeout=60, stream=True) as answer:
                    if answer.status_code in (429, 500, 502, 503, 504):
                        raise requests.ConnectionError(f"HTTP {answer.status_code}")
                    if answer.status_code != 416:  # ESO says 416 for its products, but sends the file from its start
                        answer.raise_for_status()
                    self.url = answer.url  # skip the redirects next time
                    if answer.status_code == 206:
                        self.size = int(answer.headers["Content-Range"].rpartition("/")[2])
                        data = answer.raw.read(length, decode_content=False)
                    else:
                        data = answer.raw.read(min(start + length, FRONT), decode_content=False)[start:]
            except (requests.ConnectionError, requests.Timeout) as error:
                if attempt == 5:
                    raise
                print("waiting:", type(error).__name__, flush=True)
                time.sleep(5 * 2**attempt)
                continue
            self.fetched += len(data)
            if (spent := time.time() - began) > 3:  # the server is busy
                time.sleep(spent)
            return data


class Unzipped:
    """The front of a file that is compressed as a whole. Later parts cannot be reached without all before them."""

    def __init__(self, remote, opener):
        self.remote, self.opener, self.size, self.packed, self.data = remote, opener, None, 0, b""

    def read(self, start, length):
        if start > 8 * FRONT:  # out of reach
            return b""
        while len(self.data) < start + length and self.packed < FRONT:
            self.packed = max(4 * self.packed, 1 << 16)
            self.data = self.opener().decompress(self.remote.read(0, self.packed))
        return self.data[start : start + length]


class Uncompress:
    """The old Unix format .Z, which the gzip program still reads."""

    def decompress(self, data):
        return subprocess.run(["gzip", "-dc"], input=data, capture_output=True, check=False).stdout


def header_text(source, start):
    """The header that starts at a byte, without padding, or None when there is none."""
    length = FIRST
    while True:
        data = source.read(start, length)[:length]
        for at in range(0, len(data) - CARD + 1, CARD):
            if data[at : at + 8] == b"END     ":
                return data[:at].decode("latin-1"), start + (at // BLOCK + 1) * BLOCK
        if len(data) < length or length >= MAX_HEADER:
            return None, start
        length += FIRST


def cards(text):
    """Keywords and values. Comments and long strings do not matter here."""
    found = {}
    for at in range(0, len(text), CARD):
        card = text[at : at + CARD]
        if card[8:10] != "= ":
            continue
        value = card[10:].strip()
        if value.startswith("'"):
            value = value[1:].split("'")[0].rstrip()
        else:
            value = value.split("/")[0].strip()
            value = {"T": True, "F": False}.get(value, value)
            for number in (int, float):
                with contextlib.suppress(ValueError):
                    value = number(value) if isinstance(value, str) else value
        found.setdefault(card[:8].rstrip(), value)
    return found


def axes(h, prefix):
    return [h.get(f"{prefix}{i + 1}", 0) for i in range(h.get("ZNAXIS" if prefix.startswith("Z") else "NAXIS", 0))]


def data_bytes(h):
    shape = axes(h, "NAXIS")
    if h.get("GROUPS") is True and shape and shape[0] == 0:
        shape = shape[1:]
    pixels = int(np.prod(shape, dtype=object)) if shape else 0
    return abs(h.get("BITPIX", 8)) // 8 * h.get("GCOUNT", 1) * (h.get("PCOUNT", 0) + pixels)


def walk(source, at, end):
    """The header texts of all HDUs with the bytes that each one stores, and why the walk ended."""
    found = []
    while len(found) < MAX_HDUS:
        if at >= (end or source.size or float("inf")):
            return found, "complete"
        text, data_at = header_text(source, at)
        if text is None or not text.startswith(("SIMPLE", "XTENSION")):
            return found, "no header" if found else "not FITS"
        following = data_at + -(-data_bytes(cards(text)) // BLOCK) * BLOCK
        found.append({"stored": following - at, "header": text})
        at = following
    return found, "too many HDUs"


def read_headers(http, url, begin=0, end=None):
    """What the file at this address holds, from the cache when it was read before."""
    cached = CACHE / "headers" / (hashlib.sha1(f"{url} {begin}".encode()).hexdigest() + ".json.gz")
    if cached.exists():
        return json.loads(gzip.decompress(cached.read_bytes()))
    remote = Remote(http, url)
    result = {"url": url, "wrapper": "", "hdus": [], "error": ""}
    try:
        magic = remote.read(begin, 4)[:4]
        source = remote
        if magic[:2] == b"\x1f\x8b":
            result["wrapper"], source = "gzip", Unzipped(remote, lambda: zlib.decompressobj(31))
        elif magic[:3] == b"BZh":
            result["wrapper"], source = "bzip2", Unzipped(remote, bz2.BZ2Decompressor)
        elif magic[:2] == b"\x1f\x9d":
            result["wrapper"], source = "compress", Unzipped(remote, Uncompress)
        result["hdus"], result["end"] = walk(source, begin, end)
        if result["end"] == "no header" and (result["wrapper"] or remote.size is None):
            result["end"] = "only the front can be read"
    except requests.HTTPError as error:
        result["error"] = f"HTTP {error.response.status_code}"
    except requests.RequestException as error:
        return result | {"error": type(error).__name__, "host": urlsplit(url).hostname, "size": None, "fetched": 0}
    result |= {"host": urlsplit(remote.url).hostname, "size": remote.size, "fetched": remote.fetched}
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(gzip.compress(json.dumps(result).encode()))
    return result


def describe(header):
    """One HDU in the words of the census. An empty field means that the keyword is absent."""
    h = cards(header)
    kind = h.get("XTENSION", "IMAGE").strip()
    row = {
        "kind": "empty",
        "codec": "",
        "bitpix": h.get("BITPIX"),
        "shape": "",
        "ztile": "",
        "quantiz": "",
        "blocksize": "",
        "bytepix": "",
        "smooth": "",
        "scale": "",
        "descriptor": "",
        "columns": "",
        "notes": "",
    }
    if kind == "BINTABLE" and h.get("ZIMAGE") is True:
        parameters = {h.get(f"ZNAME{i}"): h.get(f"ZVAL{i}", "") for i in range(1, 10)}
        columns = {h.get(f"TTYPE{i}"): h.get(f"TFORM{i}", "") for i in range(1, h.get("TFIELDS", 0) + 1)}
        shape = axes(h, "ZNAXIS")
        tile = [h.get(f"ZTILE{i + 1}") for i in range(len(shape))]
        row |= {
            "kind": "tiled image",
            "codec": h.get("ZCMPTYPE", "absent"),
            "bitpix": h.get("ZBITPIX"),
            "shape": "x".join(map(str, shape)),
            "ztile": "x".join(map(str, tile)) if any(tile) else "",
            "quantiz": h.get("ZQUANTIZ", ""),
            "blocksize": parameters.get("BLOCKSIZE", ""),
            "bytepix": parameters.get("BYTEPIX", ""),
            "smooth": parameters.get("SMOOTH", ""),
            "scale": parameters.get("SCALE", ""),
            "descriptor": "".join(c for c in columns.get("COMPRESSED_DATA", "") if c in "PQ"),
            "columns": " ".join(c for c in columns if c != "COMPRESSED_DATA"),
        }
        notes = {"ZBLANK": "ZBLANK" in h, "ZMASKCMP": "ZMASKCMP" in h, "ZDITHER0": "ZDITHER0" in h}
    elif kind == "BINTABLE" and h.get("ZTABLE") is True:
        codecs = {h.get(f"ZCTYP{i}", "absent") for i in range(1, h.get("TFIELDS", 0) + 1)}
        row |= {"kind": "tiled table", "codec": "+".join(sorted(codecs)), "ztile": h.get("ZTILELEN", "")}
        notes = {}
    elif kind in ("BINTABLE", "TABLE", "A3DTABLE"):
        row |= {"kind": "table", "shape": f"{h.get('NAXIS1')}x{h.get('NAXIS2')}"}
        notes = {"heap": h.get("PCOUNT", 0) > 0}
    elif data_bytes(h):
        row |= {"kind": "image", "shape": "x".join(map(str, axes(h, "NAXIS")))}
        notes = {"BLANK": "BLANK" in h, "groups": h.get("GROUPS") is True}
    else:
        notes = {}
    if row["kind"] in ("image", "tiled image"):
        notes |= {"BZERO": h.get("BZERO", 0) != 0, "BSCALE": h.get("BSCALE", 1) != 1}
    row["notes"] = " ".join(name for name, present in notes.items() if present)
    return row


def headers():
    draws = read_csv("sample.csv")
    uris = list({r["uri"]: None for r in draws})
    random.Random(SEED).shuffle(uris)  # spread the archives, so that none of them gets all requests at once
    spent = 0

    def one(uri):
        nonlocal spent
        if spent > MAX_BYTES:
            return None
        with requests.Session() as http:
            result = read_headers(http, FILES + uri)
        spent += result["fetched"]
        return result

    with ThreadPoolExecutor(4) as pool:
        results = []
        for i, result in enumerate(pool.map(one, uris)):
            results.append(result)
            if i % 50 == 0:
                print(i, f"{spent / 1e6:.0f} MB", result and result["error"], flush=True)
    write_csv("hdus.csv.gz", [row for uri, r in zip(uris, results, strict=True) if r for row in summary(uri, r)])


def summary(name, result):
    """One row per file and kind of HDU. HDUs that differ only in their size on disk share a row."""
    base = {"uri": name, "host": result["host"], "bytes": result["size"], "wrapper": result["wrapper"]}
    base["end"] = result["error"] or result["end"]
    groups = {}
    for hdu in result["hdus"]:
        about = describe(hdu["header"])
        groups.setdefault(json.dumps(about), []).append(hdu["stored"])
    if not groups:
        return [base | {"hdus": 0, "stored": 0} | describe("")]
    return [base | {"hdus": len(s), "stored": sum(s)} | json.loads(about) for about, s in groups.items()]


# --- Other archives ---------------------------------------------------------------------------------------------------
#
# A handful of files each, picked by hand: what the archive serves most, plus weights and masks. No shares follow from
# these. The Rubin file lies inside a tar archive, so its place is given.

STACK = "https://ps1images.stsci.edu/rings.v3.skycell/1360/059/rings.v3.skycell.1360.059"
MAST = "https://stpubdata.s3.us-east-1.amazonaws.com"
BRICK = "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/coadd/000/0001m002/legacysurvey-0001m002"
DES = "https://desdr-server.ncsa.illinois.edu/despublic/dr2_tiles/DES0000-0207/DES0000-0207_r4907p01"
SDSS = "https://data.sdss.org/sas/dr17/eboss"
ZTF = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products"
ZTF_NIGHT = "2018/0714/212465/ztf_20180714212465_000681_zr_c01_o"
EUCLID = "https://nasa-irsa-euclid-q1.s3.us-east-1.amazonaws.com/q1"
EUCLID_MOSAIC = (
    f"{EUCLID}/MER/102018211/VIS/EUC_MER_BGSUB-MOSAIC-VIS_TILE102018211-ACBD03_20241018T142710.276838Z_00.00.fits"
)
ESO = "https://dataportal.eso.org/dataPortal/file"
RUBIN = "https://zenodo.org/records/19244429/files/Rubin_3I_ATLAS_Chandler%2B26.tar"
OTHERS = [
    ("Pan-STARRS stack", STACK + ".stk.r.unconv.fits"),
    ("Pan-STARRS stack weight", STACK + ".stk.r.unconv.wt.fits"),
    ("Pan-STARRS stack mask", STACK + ".stk.r.unconv.mask.fits"),
    ("Pan-STARRS warp", STACK + ".wrp.r.55191_53391.fits"),
    ("HST ACS raw", MAST + "/hst/public/j8pu/j8pu42ecq/j8pu42ecq_raw.fits"),
    ("HST ACS calibrated", MAST + "/hst/public/j8pu/j8pu42ecq/j8pu42ecq_flc.fits"),
    ("JWST NIRCam raw", MAST + "/jwst/public/jw02733/jw02733001001/jw02733001001_02101_00001_nrcb1_uncal.fits"),
    ("JWST NIRCam calibrated", MAST + "/jwst/public/jw02733/jw02733001001/jw02733001001_02101_00001_nrcb1_cal.fits"),
    ("Legacy Survey DR10 image", BRICK + "-image-r.fits.fz"),
    ("Legacy Survey DR10 weight", BRICK + "-invvar-r.fits.fz"),
    ("Legacy Survey DR10 mask", BRICK + "-maskbits.fits.fz"),
    ("Legacy Survey DR10 exposures", BRICK + "-nexp-r.fits.fz"),
    ("Legacy Survey DR10 WISE image", BRICK + "-image-W1.fits.fz"),
    ("DES DR2 coadd", DES + "_r.fits.fz"),
    ("DES DR2 detection image", DES + "_det.fits.fz"),
    ("SDSS frame", SDSS + "/photoObj/frames/301/3712/3/frame-r-003712-3-0100.fits.bz2"),
    ("SDSS spectrum", SDSS + "/spectro/redux/v5_13_2/spectra/lite/4055/spec-4055-55359-0596.fits"),
    ("ZTF raw", f"{ZTF}/raw/{ZTF_NIGHT}.fits.fz"),
    ("ZTF science image", f"{ZTF}/sci/{ZTF_NIGHT}_q1_sciimg.fits"),
    ("ZTF science mask", f"{ZTF}/sci/{ZTF_NIGHT}_q1_mskimg.fits"),
    ("ZTF difference image", f"{ZTF}/sci/{ZTF_NIGHT}_q1_scimrefdiffimg.fits.fz"),
    ("ZTF reference image", ZTF + "/ref/000/field000679/zr/ccd15/q1/ztf_000679_zr_c15_q1_refimg.fits"),
    ("Euclid Q1 NISP raw", EUCLID + "/RAW/2681/EUC_LE1_NISP-02681-1-D_20240717T160629.000000Z_01_01_01.00.fits"),
    ("Euclid Q1 VIS exposure", EUCLID + "/VIS/2681/EUC_VIS_SWL-DET-002681-00-1-0000000__20241017T042839.727728Z.fits"),
    ("Euclid Q1 VIS mosaic", EUCLID_MOSAIC),
    ("ESO OmegaCAM raw", ESO + "/OMEGA.2011-04-05T08:27:45.557"),
    ("ESO VST ATLAS image", ESO + "/ADP.2013-10-15T15:59:51.190"),
    ("ESO KiDS image", ESO + "/ADP.2015-02-05T12:41:23.050"),
    ("ESO VPHAS+ image", ESO + "/ADP.2013-08-19T15:03:41.750"),
    ("ESO VHS image", ESO + "/ADP.2011-10-01T03:32:02.140"),
    ("ESO HAWK-I image", ESO + "/ADP.2016-07-18T09:00:02.473"),
    ("ESO MUSE cube", ESO + "/ADP.2016-06-01T14:07:30.134"),
    ("NOIRLab", "https://astroarchive.noirlab.edu/api/"),
    ("Rubin stamp of 3I/ATLAS", RUBIN, 10240, 5433280),
]


def others():
    rows = []
    with requests.Session() as http:
        for name, url, *place in OTHERS:
            result = read_headers(http, url, *place)
            rows += summary(name, result | {"host": url})
            print(name, "|", result["error"] or result["end"], len(result["hdus"]), flush=True)
    write_csv("others.csv", rows)


# --- Report -----------------------------------------------------------------------------------------------------------

LAYOUTS = {  # how a layout is found in the header, or in the name for files that are not FITS
    "Rice tiles": ("RICE_1", "RICE_ONE"),
    "GZIP tiles": ("GZIP_1", "GZIP_2"),
    "HCOMPRESS tiles": ("HCOMPRESS_1",),
    "PLIO tiles": ("PLIO_1",),
    "Tiles without a codec": ("NOCOMPRESS",),
    "Whole file gzipped": (),
    "Image, not compressed": (),
    "Table": (),
    "Header only": (),
    "Not FITS": (),
    "Not looked at": (),
}
NAMES = list(LAYOUTS)
BY_CODEC = {codec: name for name, codecs in LAYOUTS.items() for codec in codecs}
CUTOUT = 64
REPLICAS = 2000


def layout(hdu):
    if hdu["wrapper"]:
        return NAMES.index("Whole file gzipped")
    if hdu["kind"] == "tiled image":
        return NAMES.index(BY_CODEC[hdu["codec"]])
    return NAMES.index("Image, not compressed" if hdu["kind"] == "image" else "Table")


def shape(text):
    return [int(n) for n in text.split("x")] if text else []


def pixels(hdu):
    return int(np.prod(shape(hdu["shape"]), dtype=object)) if hdu["kind"] in ("image", "tiled image") else 0


def tile_of(hdu):
    """The tile shape. The standard says one row when the keywords are absent."""
    return shape(hdu["ztile"]) or shape(hdu["shape"])[:1] + [1] * (len(shape(hdu["shape"])) - 1)


def decoded_per_wanted(hdu):
    """Pixels to decode for each wanted pixel of a random cutout, when a tile is decoded as a whole."""
    size, tile, ratio = shape(hdu["shape"]), tile_of(hdu), 1.0
    for n, t in zip(size[:2], tile, strict=False):
        cut = min(CUTOUT, n)
        starts = np.arange(0, n, t)
        ends = np.minimum(starts + t, n)
        # A tile is touched by the cutouts whose first pixel lies between these two, both included.
        first, last = np.maximum(starts - cut + 1, 0), np.minimum(ends - 1, n - cut)
        ratio *= ((last - first + 1) * (ends - starts)).sum() / (n - cut + 1) / cut
    return ratio * np.prod(tile[2:])


def resample(rng, n):
    """How often each of n draws counts: once in the estimate, then as n - 1 new draws in every replica."""
    if n == 1:
        return np.ones((REPLICAS + 1, 1))
    return np.vstack([np.ones(n), rng.multinomial(n - 1, np.ones(n) / n, REPLICAS) * n / (n - 1)])


class Estimate:
    """Totals of the public files by collection, role and layout, with replicas that carry the sampling errors.

    A replica draws the slices again, which moves the totals of a stratum, and the files within each stratum, which
    moves their split into layouts.
    """

    def __init__(self):
        rng = np.random.default_rng(SEED)
        counts = [r for r in read_csv("counts.csv.gz") if r["productType"] not in NOT_DATA]
        weights = {}  # (kind, slice) -> how many slices it stands for: the estimate, then the replicas
        for kind, (numbers, *_) in SLICES.items():
            seen = sorted({r["slice"] for r in counts if r["kind"] == kind})
            times = resample(rng, len(seen))
            weights |= {(kind, x): times[:, i] * len(numbers) / len(seen) for i, x in enumerate(seen)}

        self.listed_only = {}
        strata = {}
        for r in counts:
            weight = weights[r["kind"], r["slice"]]
            if int(r["unsized"]):
                key = r["collection"], r["ending"]
                self.listed_only[key] = self.listed_only.get(key, 0) + int(r["unsized"]) * weight
            else:
                files, stored = strata.get(stratum(r), (0, 0))
                strata[stratum(r)] = files + int(r["files"]) * weight, stored + int(r["bytes"]) * weight

        hdus = {}
        for h in read_csv("hdus.csv.gz"):
            hdus.setdefault(h["uri"], []).append(h)
        draws = {}
        for d in read_csv("sample.csv"):
            draws.setdefault(d["stratum"], []).append(d)
        self.draws, self.hdus = draws, hdus

        self.stored = {name: stored[0] for name, (_, stored) in strata.items()}
        self.cells = {}  # (collection, role) -> files, bytes, pixels [measure, layout, replica]
        for name, (files, stored) in strata.items():
            collection, role, ending = name.split("|")
            total = self.cells.setdefault((collection, role), np.zeros((3, len(NAMES), REPLICAS + 1)))
            readable = [d for d in draws.get(name, []) if d["uri"] in hdus and int(hdus[d["uri"]][0]["hdus"])]
            if not readable:
                column = NAMES.index("Not looked at" if ending in FITS_ENDINGS else "Not FITS")
                total[0, column] += files
                total[1, column] += stored
                continue
            split = np.array([self.split(d) for d in readable])  # [draw, measure, layout]
            n = len(readable)
            times = resample(rng, n)
            weight = times * np.array([float(d["weight"]) for d in readable])  # [replica, draw]
            size = np.array([float(d["bytes"]) for d in readable])
            sums = np.einsum("rd,dml->mlr", weight, split)
            total[0] += files * sums[0] / weight.sum(1)
            total[1:] += stored * sums[1:] / (weight @ size)

    def split(self, draw):
        """How one file divides into layouts, by number, by bytes and by pixels."""
        by = np.zeros((3, len(NAMES)))
        for h in self.hdus[draw["uri"]]:
            if h["kind"] != "empty":
                by[1, layout(h)] += int(h["stored"])
                by[2, layout(h)] += int(h["hdus"]) * pixels(h)
        if not by[1].any():
            by[1, NAMES.index("Header only")] = 1
        by[0, by[1].argmax()] = 1
        by[1] *= float(draw["bytes"]) / by[1].sum()
        return by


def span(values, unit=1.0):
    """The estimate and its 95% range. The first value is the estimate, the others are replicas."""
    value, low, high = np.array([values[0], *np.percentile(values[1:], [2.5, 97.5])]) / unit
    if max(value, high) < 0.05:
        return "< 0.1"
    value, low, high = (f"{v:.{1 if value < 9.95 else 0}f}" for v in (value, low, high))
    return value if low == value == high else f"{value} ({low} to {high})"


def table(head, rows):
    print("\n| " + " | ".join(head) + " |\n|" + " --- |" * len(head))
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")


def weighted_median(values, weights):
    order = np.argsort(values)
    running = np.cumsum(np.array(weights)[order])
    return np.array(values)[order][np.searchsorted(running, running[-1] / 2)]


def tile_kind(hdu):
    tile, size = tile_of(hdu), shape(hdu["shape"])
    if tile[0] == size[0]:
        return "one row" if tile[1:2] in ([1], []) else "several rows" if tile[1] < size[1] else "whole image"
    return f"{tile[0]} x {tile[1]}"


def plain_kind(hdu):
    bits = int(hdu["bitpix"])
    return f"float{-bits}" if bits < 0 else "uint8" if bits == 8 else f"int{bits}"


def values_kind(hdu):
    """What the codec stores: integers, or floats rounded to integers in one of four ways."""
    bits = int(hdu["bitpix"])
    if bits > 0:
        return plain_kind(hdu)
    if "ZSCALE" not in hdu["columns"].split():
        return f"{plain_kind(hdu)}, exact"
    return f"{plain_kind(hdu)}, {(hdu['quantiz'] or 'ZQUANTIZ absent').lower().replace('_', ' ')}"


def report():
    e = Estimate()
    science = {c: cell for (c, role), cell in e.cells.items() if role == "science"}
    support = {c: cell for (c, role), cell in e.cells.items() if role == "support"}
    outside = {c: cell for c, cell in science.items() if c != "TESS"}
    groups = {
        "Science files": science,
        "Science files without TESS": outside,
        "Calibration, weights and other": support,
    }
    for title, cells in groups.items():
        total = sum(cells.values())
        print(
            f"\n{title}: {span(total[0].sum(0), 1e6)} million files, {span(total[1].sum(0), 1e12)} TB, "
            f"{span(total[2].sum(0), 1e12)} trillion pixels"
        )
        share = 100 * total / total.sum(1, keepdims=True)
        table(
            ["Layout", "% of files", "% of bytes", "% of pixels"],
            [[name, *(span(share[m, i]) for m in range(3))] for i, name in enumerate(NAMES) if total[:, i].any()],
        )

    tiled = []  # every tiled image seen: collection, role, file, pixels that it stands for, HDU
    for name, draws in e.draws.items():
        collection, role, _ = name.split("|")
        for d in draws:
            for h in e.hdus.get(d["uri"], []):
                if h["kind"] == "tiled image" and not h["wrapper"]:
                    tiled.append((collection, role, d["uri"], float(d["weight"]) * int(h["hdus"]) * pixels(h), h))
    report_unseen(e, science)
    report_collections(e, science, tiled)
    report_plain(e)
    report_tiles(tiled)
    report_others()

    ends = Counter((h[0]["host"], h[0]["end"], h[0]["wrapper"]) for h in e.hdus.values())
    table(["Served by", "End of the walk", "Wrapper", "Files"], [[*key, n] for key, n in sorted(ends.items())])
    table(
        ["Listed by CADC but not served", "Ending", "Million files"],
        [[*k, span(v, 1e6)] for k, v in sorted(e.listed_only.items(), key=lambda i: -i[1][0]) if v[0] > 5e4],
    )
    draw_chart(science)


def report_collections(e, science, tiled):
    rows = []
    everything = sum(cell[1, :, 0].sum() for cell in science.values())
    for collection, cell in sorted(science.items(), key=lambda item: -item[1][1, :, 0].sum()):
        stored = cell[1].sum(0)
        if stored[0] < 1e-3 * everything:
            continue
        share = 100 * cell[1] / stored
        parts = [f"{NAMES[i]} {span(share[i])}" for i in np.argsort(-share[:, 0]) if share[i, 0] >= 0.5]
        mine = [(w, h) for c, role, _, w, h in tiled if (c, role) == (collection, "science")]
        tiles = Counter()
        for w, h in mine:
            tiles[" x ".join(map(str, tile_of(h)[:2]))] += w
        cost = f"{weighted_median([decoded_per_wanted(h) for _, h in mine], [w for w, _ in mine]):.0f}" if mine else ""
        n = sum(len(d) for name, d in e.draws.items() if name.startswith(collection + "|science|"))
        rows.append(
            [
                collection,
                span(stored, 1e12),
                span(cell[0].sum(0), 1e6),
                n,
                "<br>".join(parts),
                tiles.most_common(1)[0][0] if tiles else "",
                cost,
            ]
        )
    table(["Collection", "TB", "Million files", "Draws", "% of bytes", "Usual tile", "Decoded per wanted"], rows)


def report_plain(e):
    """What a kernel for images without a codec has to convert, in science files."""
    groups = Counter()
    for name, draws in e.draws.items():
        for d in draws if "|science|" in name else []:
            for h in e.hdus.get(d["uri"], []):
                if h["kind"] == "image":
                    scaled = " ".join(k for k in ("BZERO", "BSCALE", "BLANK") if k in h["notes"].split())
                    groups[plain_kind(h), scaled] += float(d["weight"]) * int(h["hdus"]) * pixels(h)
    rows = [[*key, f"{100 * w / groups.total():.1f}"] for key, w in groups.most_common()]
    table(["Values, not compressed", "Scaled by", "% of their pixels"], rows)


def report_unseen(e, science):
    """The largest share of bytes that a layout can have although no draw found it.

    With 95% confidence, n draws rule out a share above 3 / n of what they were drawn from. The chance of a file is at
    least half of its share of the bytes, which doubles that. The worst case puts all of it into the stratum with the
    most bytes per draw.
    """
    total = sum(cell[1, :, 0].sum() for cell in science.values())
    worst = max(e.stored[name] / len(d) for name, d in e.draws.items() if "|science|" in name)
    print(f"\nA layout that no draw found holds less than {100 * 2 * 3 * worst / total:.1f}% of the science bytes.")


def report_others():
    files = {}
    for h in read_csv("others.csv"):
        files.setdefault((h["uri"], h["host"]), []).append(h)
    rows = []
    for (name, url), hdus in files.items():
        seen = {}  # what is said about an HDU -> its bytes
        for h in hdus:
            if h["kind"] == "tiled image":
                tile = " x ".join(map(str, tile_of(h)))
                about = f"{h['codec']}, {values_kind(h)}, tiles {tile}"
            elif h["kind"] == "image":
                about = f"not compressed, {plain_kind(h)}"
            else:
                about = h["kind"]
            seen[about] = seen.get(about, 0) + int(h["stored"])
        parts = [about for about, stored in seen.items() if stored > 0.001 * sum(seen.values()) and about != "empty"]
        wrapper = {"bzip2": "whole file in bzip2: ", "compress": "whole file in .Z: "}.get(hdus[0]["wrapper"], "")
        tiled = [h for h in hdus if h["kind"] == "tiled image"]
        cost = f"{decoded_per_wanted(max(tiled, key=pixels)):,.0f}" if tiled else ""
        about = wrapper + "; ".join(parts) if parts else f"not read ({hdus[0]['end']})"
        rows.append([f"[{name}]({url})", about, cost])
    table(["File", "What it holds", "Decoded per wanted"], rows)


def report_tiles(tiled):
    groups = {}
    for collection, _, uri, w, h in tiled:
        absent = " ".join(k for k in ("blocksize", "bytepix") if h["codec"].startswith("RICE") and not h[k]).upper()
        extra = " ".join(c for c in h["columns"].split() if c not in ("ZSCALE", "ZZERO"))
        key = h["codec"], values_kind(h), tile_kind(h), absent, h["descriptor"], extra
        group = groups.setdefault(key, [set(), 0, set()])
        group[0].add(uri)
        group[1] += w
        group[2].add(collection)
    everything = sum(g[1] for g in groups.values())
    table(
        [
            "Codec",
            "Values",
            "Tile",
            "Absent",
            "Descriptor",
            "Other columns",
            "Files",
            "% of tiled pixels",
            "Collections",
        ],
        [
            [*key, len(uris), f"{100 * w / everything:.1f}", " ".join(sorted(names))]
            for key, (uris, w, names) in sorted(groups.items(), key=lambda item: -item[1][1])
        ],
    )
    print()
    for codec in sorted({h["codec"] for *_, h in tiled}):
        cost, weight = np.array([(decoded_per_wanted(h), w) for *_, w, h in tiled if h["codec"] == codec]).T
        print(
            f"{codec}: {100 * weight.sum() / everything:.2f}% of tiled pixels. Decoded per wanted pixel: "
            f"median {weighted_median(cost, weight):.0f}, mean {np.average(cost, weights=weight):.0f}"
        )


COLORS = {  # colors for compressed pixels, greys for what needs no codec
    "Rice tiles": ("#257de0", ["Rice tiles"]),
    "Other tiles": ("#f47230", ["GZIP tiles", "HCOMPRESS tiles", "PLIO tiles", "Tiles without a codec"]),
    "Whole file gzipped": ("#00b894", ["Whole file gzipped"]),
    "Image, not compressed": ("#b9b9b9", ["Image, not compressed"]),
    "Table": ("#7d7d7d", ["Table", "Header only"]),
    "Not FITS, or not read": ("#e4e4e4", ["Not FITS", "Not looked at"]),
}


BOLD = ' font-weight="600"'


def share_of(stored, members):
    return stored[[NAMES.index(m) for m in members]].sum() / stored.sum()


def draw_chart(science):
    """The bytes of each collection by layout, as bars of equal length."""
    order = sorted(science, key=lambda c: -science[c][1, :, 0].sum())
    everything = sum(cell[1, :, 0] for cell in science.values())
    large = [c for c in order if science[c][1, :, 0].sum() > 0.002 * everything.sum()]
    rows = [("All", everything), *((c, science[c][1, :, 0]) for c in large)]
    rows.append((f"{len(order) - len(large)} others", everything - sum(row[1] for row in rows[1:])))

    left, width, step, bar = 150, 640, 26, 16
    height = 112 + step * len(rows) + 34
    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {height}" font-family="system-ui, sans-serif" '
            f'font-size="13" fill="#191919"><rect width="900" height="{height}" fill="#ffffff"/>'
        ),
        f'<text x="20" y="30" font-size="17"{BOLD}>How public science files at CADC store their bytes</text>',
        f'<text x="20" y="50" fill="#666666">Share of stored bytes in each collection, {TODAY}</text>',
    ]
    x = 20
    shown = {name for name, (_, members) in COLORS.items() if share_of(everything, members) > 5e-4}
    for name, (color, _) in COLORS.items():
        if name not in shown:
            continue
        out.append(
            f'<rect x="{x}" y="66" width="12" height="12" rx="3" fill="{color}"/>'
            f'<text x="{x + 17}" y="77">{name}</text>'
        )
        x += 36 + 7.1 * len(name)
    out.append(f'<text x="{left + width + 80}" y="100" text-anchor="end" fill="#666666">TB</text>')
    for i, (name, stored) in enumerate(rows):
        y = 108 + step * i + (6 if i else 0)
        out.append(f'<text x="{left - 10}" y="{y + 13}" text-anchor="end"{"" if i else BOLD}>{name}</text>')
        x = left
        for color, members in COLORS.values():
            part = width * share_of(stored, members)
            if part > 2:
                out.append(f'<rect x="{x:.1f}" y="{y}" width="{part - 2:.1f}" height="{bar}" rx="3" fill="{color}"/>')
            x += part
        size = f"{stored.sum() / 1e12:,.{0 if stored.sum() > 9.95e12 else 1}f}"
        out.append(f'<text x="{left + width + 80}" y="{y + 13}" text-anchor="end"{"" if i else BOLD}>{size}</text>')
    (HERE / "census.svg").write_text("\n".join([*out, "</svg>"]) + "\n")


# --- Files ------------------------------------------------------------------------------------------------------------


def write_csv(name, rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = text.getvalue().encode()
    (HERE / name).write_bytes(gzip.compress(data, mtime=0) if name.endswith(".gz") else data)


def read_csv(name):
    data = (HERE / name).read_bytes()
    return list(csv.DictReader(io.StringIO((gzip.decompress(data) if name.endswith(".gz") else data).decode())))


if __name__ == "__main__":
    steps = {"count": count, "draw": draw, "headers": headers, "others": others, "report": report}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=steps)
    steps[parser.parse_args().step]()
