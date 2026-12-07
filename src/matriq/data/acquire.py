"""Acquire legally public raw datasets for MATRIQ without modifying them.

Downloads:
1. Liu et al. (2020), Acta Materialia 195, 454-467 (DOI: 10.1016/j.actamat.2020.05.001)
   from the authors' public GitHub repository (wujunming1/mla-shu).
2. Taylor & Conduit (2023), Computational Materials Science 227, 112265
   (DOI: 10.1016/j.commatsci.2023.112265, arXiv:2212.06755) from the University of
   Cambridge Apollo repository (handles 1810/344679 & 1810/350299, CC BY 4.0).
   Extracts the CSV tables and README from alloy_database.zip via HTTP Range
   requests (avoiding downloading 478 unrelated micrograph PNGs) and verifies CRC32.

Records exact URLs, DOIs/handles, licences, UTC retrieval timestamps, file sizes,
SHA-256 hashes, and upstream checksums in data/raw/MANIFEST.json.
"""
from __future__ import annotations

import hashlib
import json
import struct
import time
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

USER_AGENT = "MATRIQ-Research-Audit/0.1"

LIU_REPO = "wujunming1/mla-shu"
LIU_FILES = [
    ("creeplife_superalloy.xlsx", "liu2020/creeplife_superalloy_root.xlsx"),
    ("代码/data_files/creeplife_superalloy.xlsx", "liu2020/creeplife_superalloy_datafiles.xlsx"),
    ("代码/data_files/多尺度样本_creep_revision.xlsx", "liu2020/multiscale_creep_revision.xlsx"),
    ("8-new validated instance_revision.xlsx", "liu2020/8_new_validated_revision.xlsx"),
]

APOLLO_DATASET_URL = (
    "https://api.repository.cam.ac.uk/server/api/core/bitstreams/"
    "5cf35ed6-2bfc-4cdd-8c5d-d15e365b71a5/content"
)
APOLLO_DATASET_SIZE = 308_694_459
APOLLO_DATASET_MD5 = "7f0c7fe5e8806da072971dbf80ac1eaa"
APOLLO_TARGET_MEMBERS = {
    "alloy_database/alloy_spreadsheet_v3.1.csv": "taylor2023/alloy_spreadsheet_v3.1.csv",
    "alloy_database/alloy_spreadsheet_v3.1_input.csv": "taylor2023/alloy_spreadsheet_v3.1_input.csv",
    "alloy_database/README.txt": "taylor2023/README.txt",
}

APOLLO_PAPER_URL = (
    "https://api.repository.cam.ac.uk/server/api/core/bitstreams/"
    "1e51eb41-c506-474b-b61d-eb00863fbab6/content"
)
APOLLO_PAPER_SIZE = 2_227_856
APOLLO_PAPER_MD5 = "8b21fd62efd8bc36869786d178e64e8f"


def _http_get(url: str, headers: dict[str, str] | None = None, retries: int = 4, timeout: int = 25) -> bytes:
    hdrs = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    if headers:
        hdrs.update(headers)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            print(f"[acquire] retry {attempt}/{retries} for {url[:70]}: {exc}", flush=True)
            if attempt < retries:
                time.sleep(1.0 * attempt)
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_err}") from last_err


def _http_get_range(url: str, start: int, end: int, chunk_size: int = 65536) -> bytes:
    """Fetch [start, end] inclusive in bounded Range chunks so slow/chunked streams don't stall."""
    parts = []
    pos = start
    while pos <= end:
        chunk_end = min(pos + chunk_size - 1, end)
        part = _http_get(url, headers={"Range": f"bytes={pos}-{chunk_end}"}, retries=4, timeout=25)
        expected = chunk_end - pos + 1
        if len(part) != expected:
            # Server ignored Range or returned partial; guard explicitly
            raise RuntimeError(f"Range bytes={pos}-{chunk_end} returned {len(part)} bytes (expected {expected})")
        parts.append(part)
        pos = chunk_end + 1
    return b"".join(parts)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def acquire_liu2020(raw_dir: Path, force: bool = False) -> list[dict]:
    meta_bytes = _http_get(f"https://api.github.com/repos/{LIU_REPO}", headers={"Accept": "application/vnd.github+json"})
    repo_meta = json.loads(meta_bytes.decode("utf-8"))
    branch = repo_meta.get("default_branch", "master")
    commit_bytes = _http_get(
        f"https://api.github.com/repos/{LIU_REPO}/commits/{branch}",
        headers={"Accept": "application/vnd.github+json"},
    )
    commit_sha = json.loads(commit_bytes.decode("utf-8")).get("sha", "unknown")

    entries = []
    for remote_path, local_rel in LIU_FILES:
        quoted = urllib.parse.quote(remote_path, safe="/")
        url = f"https://raw.githubusercontent.com/{LIU_REPO}/{commit_sha}/{quoted}"
        dest = raw_dir / local_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and not force:
            raw = dest.read_bytes()
        else:
            raw = _http_get(url)
            dest.write_bytes(raw)
        entries.append({
            "dataset": "Liu et al. (2020)",
            "doi": "10.1016/j.actamat.2020.05.001",
            "local_path": local_rel,
            "source_url": url,
            "git_commit": commit_sha,
            "licence": "Unspecified on GitHub (wujunming1/mla-shu); not redistributed in git",
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "size_bytes": len(raw),
            "sha256": _sha256_bytes(raw),
            "md5": _md5_bytes(raw),
        })
        print(f"[acquire] wrote {local_rel} ({len(raw)} bytes, sha256={entries[-1]['sha256'][:12]}...)")
    return entries


def acquire_taylor2023(raw_dir: Path, force: bool = False) -> list[dict]:
    # Check if all 3 CRC32-verified members already exist locally
    expected_crcs = {
        "taylor2023/alloy_spreadsheet_v3.1.csv": (0x150B726B, 1313729),
        "taylor2023/alloy_spreadsheet_v3.1_input.csv": (0x9DFCFD63, 1018272),
        "taylor2023/README.txt": (0xBDD3F3CB, 2688),
    }
    all_cached = all(
        (raw_dir / rel).exists()
        and len((raw_dir / rel).read_bytes()) == sz
        and (zlib.crc32((raw_dir / rel).read_bytes()) & 0xFFFFFFFF) == crc
        for rel, (crc, sz) in expected_crcs.items()
    )
    entries = []
    if all_cached and not force:
        for member_name, local_rel in APOLLO_TARGET_MEMBERS.items():
            raw = (raw_dir / local_rel).read_bytes()
            crc = zlib.crc32(raw) & 0xFFFFFFFF
            entries.append({
                "dataset": "Taylor & Conduit (2023) - Superalloy Database",
                "doi": "10.17863/CAM.92063",
                "handle": "https://www.repository.cam.ac.uk/handle/1810/344679",
                "local_path": local_rel,
                "source_url": APOLLO_DATASET_URL,
                "archive_member": member_name,
                "archive_md5": APOLLO_DATASET_MD5,
                "member_crc32": f"{crc:08x}",
                "licence": "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)",
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "size_bytes": len(raw),
                "sha256": _sha256_bytes(raw),
                "md5": _md5_bytes(raw),
            })
            print(f"[acquire] verified cached {local_rel} ({len(raw)} bytes, crc32={crc:08x} OK)")
    else:
        # 1. Read ZIP End-of-Central-Directory from the last 64 KB
        tail_len = 65536
        tail = _http_get_range(APOLLO_DATASET_URL, APOLLO_DATASET_SIZE - tail_len, APOLLO_DATASET_SIZE - 1)
        eocd_idx = tail.rfind(b"PK\x05\x06")
        if eocd_idx == -1:
            raise RuntimeError("Could not find ZIP EOCD signature in alloy_database.zip tail")
        _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack("<4sHHHHIIH", tail[eocd_idx : eocd_idx + 22])

        cd = _http_get_range(APOLLO_DATASET_URL, cd_offset, cd_offset + cd_size - 1)

        pos = 0
        targets: dict[str, tuple[int, int, int, int, int]] = {}
        while pos < len(cd):
            if cd[pos : pos + 4] != b"PK\x01\x02":
                break
            method, _, _, crc, comp_size, uncomp_size, fn_len, ex_len, cm_len = struct.unpack(
                "<HHHIIIHHH", cd[pos + 10 : pos + 34]
            )
            local_hdr_off, = struct.unpack("<I", cd[pos + 42 : pos + 46])
            fn = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
            if fn in APOLLO_TARGET_MEMBERS:
                targets[fn] = (method, crc, comp_size, uncomp_size, local_hdr_off)
            pos += 46 + fn_len + ex_len + cm_len

        missing = set(APOLLO_TARGET_MEMBERS) - set(targets)
        if missing:
            raise RuntimeError(f"Missing expected members in alloy_database.zip: {sorted(missing)}")

        for member_name, local_rel in APOLLO_TARGET_MEMBERS.items():
            method, crc, comp_size, uncomp_size, off = targets[member_name]
            end_byte = off + 30 + len(member_name.encode("utf-8")) + 512 + comp_size - 1
            blob = _http_get_range(APOLLO_DATASET_URL, off, end_byte)
            if blob[:4] != b"PK\x03\x04":
                raise RuntimeError(f"Invalid local file header for {member_name}")
            _, _, _, _, _, _, _, _, _, lfn_len, lex_len = struct.unpack("<4sHHHHHIIIHH", blob[:30])
            start = 30 + lfn_len + lex_len
            comp_data = blob[start : start + comp_size]
            raw = zlib.decompress(comp_data, -15) if method == 8 else comp_data
            if len(raw) != uncomp_size:
                raise RuntimeError(f"Size mismatch for {member_name}: got {len(raw)}, expected {uncomp_size}")
            actual_crc = zlib.crc32(raw) & 0xFFFFFFFF
            if actual_crc != crc:
                raise RuntimeError(f"CRC32 mismatch for {member_name}: {actual_crc:#x} != {crc:#x}")

            dest = raw_dir / local_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            entries.append({
                "dataset": "Taylor & Conduit (2023) - Superalloy Database",
                "doi": "10.17863/CAM.92063",
                "handle": "https://www.repository.cam.ac.uk/handle/1810/344679",
                "local_path": local_rel,
                "source_url": APOLLO_DATASET_URL,
                "archive_member": member_name,
                "archive_md5": APOLLO_DATASET_MD5,
                "member_crc32": f"{crc:08x}",
                "licence": "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)",
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "size_bytes": len(raw),
                "sha256": _sha256_bytes(raw),
                "md5": _md5_bytes(raw),
            })
            print(f"[acquire] extracted {local_rel} ({len(raw)} bytes, crc32={crc:08x} OK)")

    # 2. Fetch paper PDF (try Apollo CC BY 4.0 accepted/published PDF, fall back to arXiv:2212.06755)
    pdf_dest = raw_dir / "taylor2023/published.pdf"
    arxiv_dest = raw_dir / "taylor2023/arxiv_2212.06755.pdf"
    if pdf_dest.exists() and _md5_bytes(pdf_dest.read_bytes()) == APOLLO_PAPER_MD5:
        pdf_raw = pdf_dest.read_bytes()
        entries.append({
            "dataset": "Taylor & Conduit (2023) - Published Paper",
            "doi": "10.1016/j.commatsci.2023.112265",
            "handle": "https://www.repository.cam.ac.uk/handle/1810/350299",
            "local_path": "taylor2023/published.pdf",
            "source_url": APOLLO_PAPER_URL,
            "upstream_md5": APOLLO_PAPER_MD5,
            "licence": "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)",
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "size_bytes": len(pdf_raw),
            "sha256": _sha256_bytes(pdf_raw),
            "md5": APOLLO_PAPER_MD5,
        })
    elif arxiv_dest.exists() and not force:
        arx_raw = arxiv_dest.read_bytes()
        entries.append({
            "dataset": "Taylor & Conduit (2023) - arXiv Preprint",
            "doi": "10.48550/arXiv.2212.06755",
            "local_path": "taylor2023/arxiv_2212.06755.pdf",
            "source_url": "https://arxiv.org/pdf/2212.06755",
            "licence": "arXiv / CC BY 4.0",
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "size_bytes": len(arx_raw),
            "sha256": _sha256_bytes(arx_raw),
            "md5": _md5_bytes(arx_raw),
        })
    else:
        print("[acquire] fetching arXiv:2212.06755 preprint PDF (CC BY 4.0)...", flush=True)
        arx_url = "https://arxiv.org/pdf/2212.06755"
        arx_raw = _http_get(arx_url, timeout=45)
        arxiv_dest.write_bytes(arx_raw)
        entries.append({
            "dataset": "Taylor & Conduit (2023) - arXiv Preprint",
            "doi": "10.48550/arXiv.2212.06755",
            "local_path": "taylor2023/arxiv_2212.06755.pdf",
            "source_url": arx_url,
            "licence": "arXiv / CC BY 4.0 (associated with Apollo handle 1810/350299)",
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "size_bytes": len(arx_raw),
            "sha256": _sha256_bytes(arx_raw),
            "md5": _md5_bytes(arx_raw),
        })
        print(f"[acquire] wrote taylor2023/arxiv_2212.06755.pdf ({len(arx_raw)} bytes)")
    return entries


def acquire_all(project_root: Path | None = None) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    entries.extend(acquire_liu2020(raw_dir))
    entries.extend(acquire_taylor2023(raw_dir))

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "notes": (
            "Raw files are never modified after acquisition. "
            "Taylor & Conduit (2023) CSVs were extracted verbatim from alloy_database.zip "
            "via HTTP Range requests and verified against ZIP CRC32 checksums."
        ),
        "files": entries,
    }
    manifest_path = raw_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[acquire] wrote {manifest_path}")
    return manifest


if __name__ == "__main__":
    acquire_all()
