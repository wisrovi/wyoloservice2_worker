"""Offline ISO/IEC 18004 Version 4-L QR code generator for report traceability."""

import os
from typing import Any, Dict, List, Tuple

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from PIL import Image


def _gf_tables() -> Tuple[List[int], List[int]]:
    """Build GF(256) exponent and logarithm lookup tables (poly 0x11d).

    Returns:
        Tuple[List[int], List[int]]: Exponential and logarithm tables.
    """
    exp_t = [0] * 512
    log_t = [0] * 256
    x = 1
    for i in range(255):
        exp_t[i] = x
        log_t[x] = i
        x = (x << 1) ^ 0x11D if x & 0x80 else (x << 1)
    for i in range(255, 512):
        exp_t[i] = exp_t[i - 255]
    return exp_t, log_t


def _rs_encode(data: List[int], n_ec: int) -> List[int]:
    """Compute Reed-Solomon error correction codewords over GF(256).

    Args:
        data (List[int]): Input data codewords.
        n_ec (int): Number of error correction codewords.

    Returns:
        List[int]: Error correction codewords.
    """
    exp_t, log_t = _gf_tables()
    gen = [1]
    for i in range(n_ec):
        nxt = [0] * (len(gen) + 1)
        for j, g in enumerate(gen):
            nxt[j] ^= g
            if g:
                nxt[j + 1] ^= exp_t[(log_t[g] + i) % 255]
        gen = nxt
    buf = list(data) + [0] * n_ec
    for i in range(len(data)):
        coef = buf[i]
        if coef:
            lcoef = log_t[coef]
            for j, g in enumerate(gen):
                if g:
                    buf[i + j] ^= exp_t[(lcoef + log_t[g]) % 255]
    return buf[len(data):]


def _set_module(grid: List[List[int]], fixed: List[List[bool]], r: int, c: int, val: int) -> None:
    """Assign a fixed QR module coordinate if within matrix bounds.

    Args:
        grid (List[List[int]]): QR module grid.
        fixed (List[List[bool]]): Reserved module mask.
        r (int): Row index.
        c (int): Column index.
        val (int): Module bit (0 or 1).
    """
    if 0 <= r < len(grid) and 0 <= c < len(grid):
        grid[r][c] = val
        fixed[r][c] = True


def _place_patterns(size: int) -> Tuple[List[List[int]], List[List[bool]]]:
    """Place Version 4 finder, separator, timing, dark, and alignment patterns.

    Args:
        size (int): Matrix dimension (33 for Version 4).

    Returns:
        Tuple[List[List[int]], List[List[bool]]]: Module grid and reserved mask.
    """
    grid = [[0] * size for _ in range(size)]
    fixed = [[False] * size for _ in range(size)]

    for r0, c0 in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                on = (dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4)) if (0 <= dr <= 6 and 0 <= dc <= 6) else False
                _set_module(grid, fixed, r0 + dr, c0 + dc, 1 if on else 0)

    for dr in range(-2, 3):
        for dc in range(-2, 3):
            _set_module(grid, fixed, 26 + dr, 26 + dc, 1 if max(abs(dr), abs(dc)) in (0, 2) else 0)

    for i in range(8, size - 8):
        _set_module(grid, fixed, 6, i, 1 - (i % 2))
        _set_module(grid, fixed, i, 6, 1 - (i % 2))
    _set_module(grid, fixed, size - 8, 8, 1)

    fmt_bits = "111011111000100"
    coords1 = [(8, c) for c in (0, 1, 2, 3, 4, 5, 7, 8)] + [(r, 8) for r in (7, 5, 4, 3, 2, 1, 0)]
    coords2 = [(size - 1 - i, 8) for i in range(7)] + [(8, size - 8 + i) for i in range(8)]
    for idx, ch in enumerate(fmt_bits):
        _set_module(grid, fixed, *coords1[idx], int(ch))
        _set_module(grid, fixed, *coords2[idx], int(ch))
    return grid, fixed


def generate_offline_qr_png(payload: str, out_path: str, box_size: int = 8) -> str:
    """Generate a scannable Version 4-L QR code PNG completely offline.

    Args:
        payload (str): Text/URL payload (truncated to 78 UTF-8 bytes if longer).
        out_path (str): Destination PNG file path.
        box_size (int, optional): Pixel size per QR module. Defaults to 8.

    Returns:
        str: Output PNG file path.
    """
    raw = payload.encode("utf-8")[:78]
    bits = "0100" + f"{len(raw):08b}" + "".join(f"{b:08b}" for b in raw) + "0000"
    while len(bits) % 8 != 0:
        bits += "0"
    data = [int(bits[i : i + 8], 2) for i in range(0, len(bits), 8)]
    pad_bytes = (0xEC, 0x11)
    idx = 0
    while len(data) < 80:
        data.append(pad_bytes[idx % 2])
        idx += 1
    codewords = data + _rs_encode(data, 20)
    bitstream = "".join(f"{cw:08b}" for cw in codewords) + "0000000"

    size = 33
    grid, fixed = _place_patterns(size)
    b_idx, up, col = 0, True, size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if up else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not fixed[r][c]:
                    bit = int(bitstream[b_idx]) if b_idx < len(bitstream) else 0
                    grid[r][c] = bit ^ (1 if (r + c) % 2 == 0 else 0)
                    b_idx += 1
        up = not up
        col -= 2

    quiet = 4
    base_dim = size + 2 * quiet
    img = Image.new("RGB", (base_dim, base_dim), (255, 255, 255))
    px = img.load()
    for r in range(size):
        for c in range(size):
            if grid[r][c]:
                px[c + quiet, r + quiet] = (15, 23, 42)
    img = img.resize((base_dim * box_size, base_dim * box_size), Image.NEAREST)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def append_traceability_qr_block(
    doc: Document,
    report_dir: str,
    run_id: str,
    official_url: str,
    i18n: Dict[str, Any],
) -> None:
    """Embed an offline traceability QR code and caption in the document sign-off.

    Args:
        doc (Document): Target Word document.
        report_dir (str): Report output directory for PNG artifact storage.
        run_id (str): MLflow run UUID.
        official_url (str): Official project portal URL.
        i18n (Dict[str, Any]): Localized string templates.
    """
    short_run = (run_id or "local")[:12]
    base = (official_url or "https://neuralforge.wisrovi.dev/").rstrip("/")
    qr_payload = f"{base}/?run={short_run}"
    qr_path = generate_offline_qr_png(qr_payload, os.path.join(report_dir, "traceability_qr.png"))
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(qr_path, width=Inches(1.35))
    cap = i18n.get(
        "qr_trace_caption",
        "Offline Traceability QR -> {url} | MLflow Run: {run_id}",
    ).format(url=qr_payload, run_id=run_id or "local")
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(6)
    r_cap = p_cap.add_run(cap)
    r_cap.italic = True
    r_cap.font.size = Pt(8.5)
    r_cap.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
