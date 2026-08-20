#!/usr/bin/env python3
"""Render the strict black-and-white QR code for the RRPR 2026 deck.

Same parameters as the AIMedMaier deck generator: pure black modules on a
pure white background, no anti-aliasing, error-correction level M.
"""

from __future__ import annotations

from pathlib import Path

import qrcode
from qrcode.constants import ERROR_CORRECT_M

TARGETS = [
    ("https://github.com/akmaier/personal_style_postedit", "qr_github.png"),
]

FIG_DIR = Path(__file__).parent / "figures"


def render_qr(url: str, out_path: Path) -> None:
    qr = qrcode.QRCode(
        version=None,             # auto-pick smallest version that fits
        error_correction=ERROR_CORRECT_M,
        box_size=20,              # px per module
        border=2,                 # quiet zone (modules)
    )
    qr.add_data(url)
    qr.make(fit=True)

    img = qr.make_image(fill_color="black", back_color="white").convert("1")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)

    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes, "
          f"{img.size[0]}x{img.size[1]} px, mode={img.mode})")


def main() -> None:
    for url, name in TARGETS:
        render_qr(url, FIG_DIR / name)


if __name__ == "__main__":
    main()
