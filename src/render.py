"""Authentic Saitamaar (MS PGothic 16px / 18px line-height) Shift_JIS AA PNG & gallery renderer."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DEFAULT_FONT = Path(__file__).resolve().parent.parent / "fonts" / "Saitamaar.ttf"


def _trim_lines(art: str) -> list[str]:
    lines = art.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return ["(empty)"]
    non_empty = [l for l in lines if l.strip()]
    if non_empty:
        min_fw = min(len(l) - len(l.lstrip("　")) for l in non_empty)
        if min_fw > 2:
            lines = [l[min_fw - 1 :] if l.startswith("　" * (min_fw - 1)) else l for l in lines]
    return lines


def render_card(
    art: str,
    title: str = "",
    badge: str = "",
    badge_color: tuple[int, int, int] = (29, 78, 216),
    bar_bg: tuple[int, int, int] = (238, 243, 252),
    font_path: Path | str | None = None,
    scale: int = 2,
) -> Image.Image:
    """Render a single Shift_JIS AA piece at exact MS PGothic proportions (16px font, 18px line-height)."""
    fp = str(font_path or DEFAULT_FONT)
    font = ImageFont.truetype(fp, 16 * scale)
    title_font = ImageFont.truetype(fp, 13 * scale)
    line_h = 18 * scale
    lines = _trim_lines(art)

    pad_x, pad_y = 24 * scale, 20 * scale
    hdr_h = (28 * scale) if (title or badge) else 0
    badge_txt = f"[{badge}] " if badge else ""
    full_title = badge_txt + title
    max_w = max([int(font.getlength(l)) for l in lines] + ([int(title_font.getlength(full_title))] if full_title else [0]))
    w = max(360 * scale, max_w + 2 * pad_x)
    h = pad_y + hdr_h + len(lines) * line_h + pad_y

    img = Image.new("RGB", (w, h), (253, 253, 251))
    draw = ImageDraw.Draw(img)
    if hdr_h:
        draw.rectangle([0, 0, w, hdr_h + 6 * scale], fill=bar_bg)
        draw.line([0, hdr_h + 6 * scale, w, hdr_h + 6 * scale], fill=(214, 222, 234), width=scale)
        x_cur = pad_x
        if badge_txt:
            draw.text((x_cur, 8 * scale), badge_txt, font=title_font, fill=badge_color)
            x_cur += int(title_font.getlength(badge_txt))
        if title:
            draw.text((x_cur, 8 * scale), title, font=title_font, fill=(45, 55, 72))

    y = (hdr_h + pad_y // 2 + 6 * scale) if hdr_h else pad_y
    for l in lines:
        draw.text((pad_x, y), l, font=font, fill=(18, 20, 24))
        y += line_h
    return img


def render_grid(
    cards: list[Image.Image],
    cols: int,
    heading: str,
    subheading: str = "",
    cell_w: int = 680,
    cell_h: int = 520,
    font_path: Path | str | None = None,
) -> Image.Image:
    """Compose a clean responsive contact-sheet grid of rendered Shift_JIS AA cards."""
    fp = str(font_path or DEFAULT_FONT)
    rows = (len(cards) + cols - 1) // cols
    top_h = 96 if subheading else 72
    sheet = Image.new("RGB", (cols * cell_w + 48, rows * cell_h + top_h + 16), (235, 239, 246))
    draw = ImageDraw.Draw(sheet)
    draw.text((28, 20), heading, font=ImageFont.truetype(fp, 26), fill=(18, 24, 38))
    if subheading:
        draw.text((28, 56), subheading, font=ImageFont.truetype(fp, 17), fill=(71, 85, 105))

    for idx, card in enumerate(cards):
        r, c = divmod(idx, cols)
        ic = card.copy()
        ic.thumbnail((cell_w - 20, cell_h - 20), Image.Resampling.LANCZOS)
        x = 24 + c * cell_w + (cell_w - ic.width) // 2
        y = top_h + r * cell_h + (cell_h - ic.height) // 2
        draw.rectangle([x - 2, y - 2, x + ic.width + 2, y + ic.height + 2], outline=(192, 200, 214), width=2)
        sheet.paste(ic, (x, y))
    return sheet
