"""Local self-contained analyzer for uploaded files, images, and ZIP archives (no external LLMs)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import struct
import time
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from memory import MemoryStore, tokenize

MAX_TEXT_READ_BYTES = 1_500_000
MAX_ZIP_MEMBERS = 250
MAX_ZIP_TOTAL_UNCOMPRESSED = 12_000_000

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"}
TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl",
    ".py", ".ts", ".tsx", ".js", ".jsx", ".html", ".htm", ".css",
    ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".sql", ".sh", ".bash", ".log", ".env", ".rst", ".c", ".cpp",
    ".h", ".hpp", ".java", ".go", ".rs", ".rb", ".php",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _top_keywords(text: str, limit: int = 12) -> List[Dict[str, Any]]:
    tokens = tokenize(text, remove_stopwords=True)
    if not tokens:
        return []
    counts = Counter(tokens)
    total = len(tokens)
    return [
        {"term": term, "count": cnt, "weight": round(cnt / total, 4)}
        for term, cnt in counts.most_common(limit)
    ]


def _extract_relevant_passages(text: str, question: str = "", max_sentences: int = 4) -> str:
    """Rank sentences/lines locally by TF density and optional question overlap."""
    lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not re.match(r"^(?:from\s+\S+\s+import|import\s+\S+|\[.+\]\s*(?:from|import)\s+)", ln.strip())
    ]
    joined = " ".join(lines[:400])
    raw_sents = re.split(r"(?<=[.!?])\s+", joined)
    candidates = [s.strip() for s in raw_sents if 25 <= len(s.strip()) <= 360]
    if not candidates:
        candidates = [ln[:240] for ln in lines[:20] if len(ln) >= 12]
    if not candidates:
        return joined[:360] if joined else "File contains no readable prose passages."

    q_tokens = set(tokenize(question)) if question.strip() else set()
    all_tokens = tokenize(joined)
    tf = Counter(all_tokens)
    max_tf = max(tf.values()) if tf else 1

    scored: List[Tuple[float, str, set[str]]] = []
    for idx, sent in enumerate(candidates[:180]):
        stoks = set(tokenize(sent))
        if not stoks:
            continue
        tf_score = sum(tf[t] / max_tf for t in stoks) / len(stoks)
        q_score = (len(q_tokens & stoks) / max(1, len(q_tokens))) if q_tokens else 0.0
        lead_bonus = 0.12 if idx < 3 else 0.0
        total = (1.4 * q_score if q_tokens else 0.0) + 0.7 * tf_score + lead_bonus
        scored.append((total, sent, stoks))

    if not scored:
        return candidates[0]

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen: List[str] = []
    chosen_sets: List[set[str]] = []
    for _, sent, stoks in scored:
        if any((len(stoks & prev) / max(1, len(stoks | prev))) > 0.65 for prev in chosen_sets):
            continue
        chosen.append(sent)
        chosen_sets.append(stoks)
        if len(chosen) >= max_sentences:
            break
    return " ".join(chosen)


def _extract_code_symbols(text: str, ext: str) -> List[str]:
    symbols: List[str] = []
    if ext == ".py":
        for m in re.finditer(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.MULTILINE):
            symbols.append(m.group(0).strip())
    elif ext in {".ts", ".tsx", ".js", ".jsx"}:
        for m in re.finditer(
            r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)",
            text,
            re.MULTILINE,
        ):
            symbols.append(m.group(0).strip())
    return symbols[:25]


def _analyze_png_chunks(data: bytes) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return info

    width, height, bit_depth, color_type = struct.unpack(">IIBB", data[16:26])
    color_names = {
        0: "Grayscale",
        2: "RGB",
        3: "Indexed Palette",
        4: "Grayscale + Alpha",
        6: "RGBA",
    }
    info["width"] = width
    info["height"] = height
    info["bit_depth"] = bit_depth
    info["color_mode"] = color_names.get(color_type, f"Mode {color_type}")
    info["has_alpha"] = color_type in {4, 6}

    # Scan PNG chunks for tEXt metadata & sample IDAT luminance if small
    pos = 8
    text_tags: Dict[str, str] = {}
    idat_parts: List[bytes] = []
    total_idat = 0
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk_data = data[pos + 8:pos + 8 + length]
        if ctype == b"tEXt" and b"\x00" in chunk_data:
            k, v = chunk_data.split(b"\x00", 1)
            text_tags[k.decode("latin-1", "ignore")] = v.decode("latin-1", "ignore")[:160]
        elif ctype == b"IDAT" and total_idat < 400_000:
            idat_parts.append(chunk_data)
            total_idat += len(chunk_data)
        elif ctype == b"IEND":
            break
        pos += 12 + length

    if text_tags:
        info["embedded_metadata"] = text_tags

    if idat_parts and color_type in {2, 6} and bit_depth == 8 and width > 0 and height > 0 and width * height <= 2_500_000:
        try:
            raw = zlib.decompress(b"".join(idat_parts))
            bpp = 4 if color_type == 6 else 3
            stride = width * bpp + 1
            if len(raw) >= stride * min(height, 40):
                r_sum = g_sum = b_sum = count = 0
                step_y = max(1, height // 32)
                step_x = max(1, width // 32)
                # Sample filter-0 rows directly when available, else rough byte distribution
                for y in range(0, height, step_y):
                    row_start = y * stride
                    if row_start + stride > len(raw):
                        break
                    if raw[row_start] != 0:
                        continue
                    for x in range(0, width, step_x):
                        px = row_start + 1 + x * bpp
                        r_sum += raw[px]
                        g_sum += raw[px + 1]
                        b_sum += raw[px + 2]
                        count += 1
                if count > 0:
                    info["avg_rgb"] = [round(r_sum / count), round(g_sum / count), round(b_sum / count)]
                    luma = (0.299 * r_sum + 0.587 * g_sum + 0.114 * b_sum) / (count * 255.0)
                    info["mean_brightness"] = round(luma, 3)
        except Exception:
            pass
    return info


def _analyze_jpeg_headers(data: bytes) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return info
    pos = 2
    markers: List[str] = []
    while pos + 4 < len(data):
        if data[pos] != 0xFF:
            pos += 1
            continue
        marker = data[pos + 1]
        if marker in {0xD8, 0xD9, 0x00} or (0xD0 <= marker <= 0xD7):
            pos += 2
            continue
        if pos + 4 > len(data):
            break
        seg_len = struct.unpack(">H", data[pos + 2:pos + 4])[0]
        if marker == 0xE1 and data[pos + 4:pos + 8] == b"Exif":
            markers.append("EXIF")
        elif marker == 0xE0 and data[pos + 4:pos + 8] == b"JFIF":
            markers.append("JFIF")
        elif marker in {0xC0, 0xC1, 0xC2} and pos + 9 < len(data):
            precision, height, width, comps = struct.unpack(">BHHB", data[pos + 4:pos + 10])
            info["width"] = width
            info["height"] = height
            info["bit_depth"] = precision
            info["color_mode"] = "RGB/YCbCr" if comps == 3 else ("Grayscale" if comps == 1 else f"{comps}-ch")
            info["progressive"] = marker == 0xC2
            break
        pos += 2 + seg_len
    if markers:
        info["markers"] = markers
    return info


def _analyze_image(data: bytes, filename: str, ext: str, question: str = "") -> Dict[str, Any]:
    meta: Dict[str, Any] = {"format": ext.lstrip(".").upper()}
    if ext == ".png":
        meta.update(_analyze_png_chunks(data))
    elif ext in {".jpg", ".jpeg"}:
        meta.update(_analyze_jpeg_headers(data))
    elif ext == ".gif" and len(data) >= 10 and data[:3] == b"GIF":
        w, h = struct.unpack("<HH", data[6:10])
        meta["width"] = w
        meta["height"] = h
        meta["version"] = data[:6].decode("ascii", "ignore")
    elif ext == ".bmp" and len(data) >= 26 and data[:2] == b"BM":
        w, h = struct.unpack("<ii", data[18:26])
        meta["width"] = abs(w)
        meta["height"] = abs(h)
    elif ext == ".webp" and len(data) >= 30 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        chunk = data[12:16]
        if chunk == b"VP8X" and len(data) >= 30:
            w = int.from_bytes(data[24:27], "little") + 1
            h = int.from_bytes(data[27:30], "little") + 1
            meta["width"] = w
            meta["height"] = h
        elif chunk == b"VP8L" and len(data) >= 25:
            bits = int.from_bytes(data[21:25], "little")
            meta["width"] = (bits & 0x3FFF) + 1
            meta["height"] = ((bits >> 14) & 0x3FFF) + 1
    elif ext == ".svg":
        txt = data[:100_000].decode("utf-8", errors="ignore")
        vb = re.search(r'viewBox\s*=\s*["\']([^"\']+)["\']', txt)
        if vb:
            parts = vb.group(1).split()
            if len(parts) == 4:
                meta["viewBox"] = vb.group(1)
        meta["svg_elements"] = len(re.findall(r"<(?:path|circle|rect|line|polygon|text)\b", txt))

    w = meta.get("width")
    h = meta.get("height")
    if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
        gcd = math.gcd(w, h)
        meta["aspect_ratio"] = f"{w // gcd}:{h // gcd}"
        meta["megapixels"] = round((w * h) / 1_000_000.0, 2)
        meta["orientation"] = "landscape" if w > h else ("portrait" if h > w else "square")

    # Byte entropy check
    freq = Counter(data[:200_000])
    total = sum(freq.values()) or 1
    entropy = -sum((c / total) * math.log2(c / total) for c in freq.values())
    meta["shannon_entropy"] = round(entropy, 3)

    dim_str = f"{w}x{h}px ({meta.get('orientation', 'unknown')})" if w and h else "dimensions unavailable"
    mode_str = meta.get("color_mode", meta["format"])
    summary = (
        f"Image '{filename}' ({meta['format']}, {_format_bytes(len(data))}) analyzed locally: "
        f"{dim_str}, color mode {mode_str}, Shannon entropy {meta['shannon_entropy']} bits/byte."
    )
    if "mean_brightness" in meta:
        summary += f" Sampled mean brightness is {meta['mean_brightness']:.0%} (avg RGB {meta['avg_rgb']})."
    if "embedded_metadata" in meta:
        summary += f" Embedded tags: {', '.join(meta['embedded_metadata'].keys())}."
    if question.strip():
        summary += f" Query context '{question.strip()}' recorded alongside image metadata."

    return {
        "kind": "image",
        "summary": summary,
        "metadata": meta,
        "keywords": [{"term": meta["format"].lower(), "count": 1, "weight": 1.0}],
        "symbols": [],
        "entries": [],
    }


def _analyze_text_or_data(data: bytes, filename: str, ext: str, question: str = "") -> Dict[str, Any]:
    text = data[:MAX_TEXT_READ_BYTES].decode("utf-8", errors="replace")
    lines = text.splitlines()
    words = re.findall(r"\S+", text)
    keywords = _top_keywords(text, limit=12)
    symbols = _extract_code_symbols(text, ext)
    passages = _extract_relevant_passages(text, question=question, max_sentences=4)

    meta: Dict[str, Any] = {
        "lines": len(lines),
        "words": len(words),
        "characters": len(text),
        "extension": ext or "txt",
    }

    if ext in {".csv", ".tsv"}:
        delim = "\t" if ext == ".tsv" else ","
        try:
            reader = list(csv.reader(io.StringIO(text[:250_000]), delimiter=delim))
            if reader:
                meta["columns"] = reader[0][:25]
                meta["column_count"] = len(reader[0])
                meta["sampled_rows"] = max(0, len(reader) - 1)
                passages = (
                    f"CSV dataset with {meta['column_count']} columns ({', '.join(meta['columns'][:8])}) "
                    f"and {meta['sampled_rows']} sampled rows. " + passages
                )
        except Exception:
            pass
    elif ext == ".json":
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                meta["json_type"] = "object"
                meta["top_level_keys"] = list(parsed.keys())[:25]
                passages = (
                    f"JSON object with {len(parsed)} top-level keys "
                    f"({', '.join(meta['top_level_keys'][:10])}). " + passages
                )
            elif isinstance(parsed, list):
                meta["json_type"] = "array"
                meta["item_count"] = len(parsed)
                if parsed and isinstance(parsed[0], dict):
                    meta["item_keys"] = list(parsed[0].keys())[:20]
                passages = f"JSON array containing {len(parsed)} items. " + passages
        except json.JSONDecodeError:
            meta["json_valid"] = False

    summary = (
        f"File '{filename}' ({_format_bytes(len(data))}, {meta['lines']} lines, {meta['words']} words): "
        f"{passages}"
    )
    if symbols:
        summary += f" Key symbols: {', '.join(symbols[:6])}."

    return {
        "kind": "text",
        "summary": summary,
        "metadata": meta,
        "keywords": keywords,
        "symbols": symbols,
        "entries": [],
    }


def _analyze_zip(data: bytes, filename: str, question: str = "") -> Dict[str, Any]:
    buf = io.BytesIO(data)
    if not zipfile.is_zipfile(buf):
        raise ValueError(f"'{filename}' is not a valid ZIP archive.")

    entries: List[Dict[str, Any]] = []
    ext_counts: Counter[str] = Counter()
    corpus_chunks: List[str] = []
    symbols_all: List[str] = []
    images_found: List[str] = []
    total_uncompressed = 0
    read_budget = MAX_ZIP_TOTAL_UNCOMPRESSED

    with zipfile.ZipFile(buf, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        for info in infos[:MAX_ZIP_MEMBERS]:
            # Guard against zip-slip paths in display
            clean_member = info.filename.lstrip("/").replace("..", "")
            ext = Path(clean_member).suffix.lower() or "(no-ext)"
            ext_counts[ext] += 1
            total_uncompressed += info.file_size

            member_summary = ""
            member_kind = "binary"
            if info.file_size <= 600_000 and read_budget > 0:
                try:
                    raw = zf.read(info.filename)
                    read_budget -= len(raw)
                    if ext in IMAGE_EXTS:
                        member_kind = "image"
                        img_res = _analyze_image(raw, clean_member, ext)
                        w = img_res["metadata"].get("width")
                        h = img_res["metadata"].get("height")
                        member_summary = f"{w}x{h}px" if w and h else ext.lstrip(".").upper()
                        images_found.append(clean_member)
                    elif ext in TEXT_EXTS or b"\x00" not in raw[:1024]:
                        member_kind = "text"
                        txt = raw[:120_000].decode("utf-8", errors="replace")
                        corpus_chunks.append(f"[{clean_member}] {txt[:4000]}")
                        syms = _extract_code_symbols(txt, ext)
                        symbols_all.extend(syms[:5])
                        member_summary = f"{len(txt.splitlines())} lines"
                except Exception:
                    member_summary = "unreadable"

            entries.append(
                {
                    "path": clean_member,
                    "extension": ext,
                    "kind": member_kind,
                    "size_bytes": info.file_size,
                    "compressed_bytes": info.compress_size,
                    "note": member_summary,
                }
            )

    combined_text = "\n".join(corpus_chunks)
    keywords = _top_keywords(combined_text, limit=14)
    passage = (
        _extract_relevant_passages(combined_text, question=question, max_sentences=4)
        if combined_text.strip()
        else "Archive contains binary or non-text entries."
    )

    top_exts = ", ".join(f"{ext} ({cnt})" for ext, cnt in ext_counts.most_common(6))
    summary = (
        f"ZIP archive '{filename}' contains {len(entries)} files "
        f"({_format_bytes(len(data))} compressed, {_format_bytes(total_uncompressed)} uncompressed). "
        f"File types: {top_exts}. {passage}"
    )

    return {
        "kind": "zip",
        "summary": summary,
        "metadata": {
            "file_count": len(entries),
            "compressed_bytes": len(data),
            "uncompressed_bytes": total_uncompressed,
            "extension_breakdown": dict(ext_counts.most_common(12)),
            "images_in_archive": images_found[:20],
        },
        "keywords": keywords,
        "symbols": symbols_all[:25],
        "entries": entries,
    }


def analyze_file(
    file_path: str,
    original_name: str = "",
    question: str = "",
    store: Optional[MemoryStore] = None,
    ingest: bool = True,
) -> Dict[str, Any]:
    """Analyze a local file, image, or ZIP archive and optionally persist findings in SQLite."""
    start_ns = time.perf_counter_ns()
    p = Path(file_path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Uploaded file not found: {file_path}")

    safe_name = os.path.basename(original_name or p.name)
    ext = Path(safe_name).suffix.lower()
    data = p.read_bytes()
    sha256 = _sha256_bytes(data)

    if ext == ".zip":
        analysis = _analyze_zip(data, safe_name, question=question)
    elif ext in IMAGE_EXTS:
        analysis = _analyze_image(data, safe_name, ext, question=question)
    else:
        # Treat known text extensions or UTF-8 printable payloads as text/code/data
        is_binary = ext not in TEXT_EXTS and b"\x00" in data[:2048]
        if is_binary:
            analysis = {
                "kind": "binary",
                "summary": (
                    f"Binary file '{safe_name}' ({_format_bytes(len(data))}) inspected. "
                    f"SHA-256 prefix {sha256[:16]}."
                ),
                "metadata": {"extension": ext or "bin", "size_bytes": len(data)},
                "keywords": [],
                "symbols": [],
                "entries": [],
            }
        else:
            analysis = _analyze_text_or_data(data, safe_name, ext, question=question)

    latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 2)
    memory_id: Optional[int] = None
    episode_id: Optional[int] = None
    upload_url = f"upload://{safe_name}"

    if ingest and store is not None:
        query_label = question.strip() or f"Analyze uploaded {analysis['kind']}: {safe_name}"
        kw_str = ", ".join(k["term"] for k in analysis["keywords"][:8])
        snippet = f"{analysis['summary']} Keywords: {kw_str}".strip()
        memory_id = store.upsert_memory(
            query_text=query_label,
            answer_text=analysis["summary"],
            snippet=snippet,
            url=upload_url,
            domain="local-upload",
            title=f"{safe_name} ({analysis['kind']})",
            reliability_score=0.92,
            source_count=max(1, len(analysis.get("entries", []))),
            consensus_score=0.88,
        )
        episode_id = store.record_episode(
            query_text=query_label,
            state_vector=[1.0, 0.0, 0.92, 1.0, 0.4, 0.0, 0.0, 0.85],
            action="SEARCH_WEB_AND_STORE",
            reward=1.18,
            reward_breakdown={
                "quality_reward": 0.60,
                "consensus_reward": 0.31,
                "cache_speed_bonus": 0.28,
                "latency_penalty": -round(min(0.45, 0.06 * (latency_ms / 1000.0)), 4),
                "miss_penalty": 0.0,
                "feedback_delta": 0.0,
                "total": 1.18,
            },
            latency_ms=latency_ms,
            cache_hit=False,
            confidence=0.92,
            consensus_score=0.88,
            answer_preview=analysis["summary"],
            sources=[
                {
                    "title": f"{safe_name} ({analysis['kind']})",
                    "url": upload_url,
                    "domain": "local-upload",
                    "reliability_score": 0.92,
                    "relevance_score": 1.0,
                    "provider": "local_file_analyzer",
                }
            ],
        )

    return {
        "filename": safe_name,
        "size_bytes": len(data),
        "size_human": _format_bytes(len(data)),
        "sha256": sha256,
        "latency_ms": latency_ms,
        "ingested": bool(memory_id),
        "memory_id": memory_id,
        "episode_id": episode_id,
        "question": question.strip(),
        **analysis,
    }
