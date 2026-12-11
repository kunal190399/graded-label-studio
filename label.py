"""Canonical label geometry, field validation, and 600 dpi label rendering."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
import re
import unicodedata

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
LABEL_SIZE = 1050, 350
SLAB_SIZE = 760, 1050
SLAB_LABEL_BOX = 70, 84, 690, 291
PRINT_DPI = 600
PRINT_MM = 60, 20
PRINT_SIZE = tuple(round(mm / 25.4 * PRINT_DPI) for mm in PRINT_MM)
FONTS = ROOT / "ui" / "fonts"
FIELDS = {
    "card_name": ("Card name", (30, 101, 738, 157)),
    "set_name": ("Set", (30, 184, 540, 233)),
    "year": ("Year", (568, 184, 741, 233)),
    "card_number": ("Card number", (30, 271, 223, 325)),
    "cert_id": ("Certification ID", (251, 271, 738, 325)),
    "grade": ("Grade", (792, 109, 1024, 225)),
}
OCR_LANG = "eng"


@lru_cache(maxsize=80)
def font(size, mono=False, bold=False):
    name = "jetbrains-mono.ttf" if mono else "manrope.ttf"
    font = ImageFont.truetype(str(FONTS / name), size)
    font.set_variation_by_axes([720 if bold else 510])
    return font


def png_bytes(image, dpi=None):
    buffer = BytesIO()
    params = {"dpi": (dpi, dpi)} if dpi else {}
    image.save(buffer, "PNG", **params)
    return buffer.getvalue()


def decode_image(data: bytes):
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError("Choose a PNG, JPEG or WebP scan.")
            if min(image.size) < 45 or image.width * image.height > 25_000_000:
                raise ValueError("Use a scan at least 45 px across and under 25 megapixels.")
            image = ImageOps.exif_transpose(image).convert("RGBA")
            base = Image.new("RGBA", image.size, "#ffffff")
            base.alpha_composite(image)
            return base.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
        raise ValueError("The image could not be decoded.") from error


def label_region(image, layout="auto"):
    ratio = image.width / image.height
    if layout == "auto":
        layout = "label" if ratio > 1.7 else "slab"
    if layout == "slab":
        if not .60 <= ratio <= .86:
            raise ValueError("Use a straight-on portrait slab scan or select Cropped label.")
        box = tuple(round(value * scale) for value, scale in zip(
            SLAB_LABEL_BOX, (image.width / SLAB_SIZE[0], image.height / SLAB_SIZE[1]) * 2
        ))
        image = image.crop(box)
    elif layout != "label" or not 2.3 <= ratio <= 3.8:
        raise ValueError("Crop to the full label, including its edges, before uploading.")
    return image.resize(LABEL_SIZE, Image.Resampling.LANCZOS), layout


def canonical(field, value):
    clean = " ".join(unicodedata.normalize("NFKC", str(value)).split())
    if not clean:
        return None
    if field == "year":
        return clean if re.fullmatch(r"(?:19|20)[0-9]{2}", clean) else None
    if field == "grade":
        if not re.fullmatch(r"[0-9]{1,2}(?:[.,][05])?", clean):
            return None
        grade = float(clean.replace(",", "."))
        return f"{grade:g}" if 1 <= grade <= 10 else None
    if field in {"card_number", "cert_id"}:
        token = clean.upper().replace(" ", "").removeprefix("#").replace("–", "-")
        pattern = r"[A-Z0-9][A-Z0-9-]{0,17}" if field == "card_number" else r"[A-Z0-9][A-Z0-9-]{4,19}"
        return token if re.fullmatch(pattern, token) else None
    if field in {"card_name", "set_name"}:
        if not 2 <= len(clean) <= 60 or not any(ch.isalnum() for ch in clean):
            return None
        return clean if all(ch.isprintable() for ch in clean) else None
    raise KeyError(field)


def validate(fields):
    normalised = {}
    errors = {}
    for field, (label, _) in FIELDS.items():
        value = fields.get(field)
        result = canonical(field, value) if isinstance(value, str) else None
        if result is None:
            errors[field] = f"Enter a valid {label.lower()}."
        else:
            normalised[field] = result
    return normalised, errors


def render_label(fields, print_size=False):
    scale = PRINT_SIZE[0] / LABEL_SIZE[0] if print_size else 1.0
    size = PRINT_SIZE if print_size else LABEL_SIZE
    image = Image.new("RGB", size, "#faf9f6")
    draw = ImageDraw.Draw(image)

    def s(values):
        return tuple(round(value * scale) for value in values)

    draw.rectangle(s((0, 0, 1050, 66)), fill="#291c3e")
    draw.rectangle(s((1, 1, 1048, 348)), outline="#291c3e", width=max(1, round(2 * scale)))
    draw.text(s((28, 34)), "ASTER ARCHIVE", anchor="lm", font=font(round(30 * scale), bold=True), fill="#ffffff")
    draw.text(s((1016, 34)), "CATALOGUE LABEL", anchor="rm", font=font(round(20 * scale), mono=True), fill="#e5d5ff")
    draw.line(s((768, 82, 768, 330)), fill="#cfc4d6", width=max(1, round(2 * scale)))
    draw.line(s((25, 242, 745, 242)), fill="#d6ccd9", width=max(1, round(2 * scale)))
    sizes = {"card_name": 51, "set_name": 36, "year": 36, "card_number": 37, "cert_id": 34, "grade": 82}
    for key, (caption, (x1, y1, x2, y2)) in FIELDS.items():
        center = key == "grade"
        x = (x1 + x2) // 2 if center else x1 + 5
        top = y1 - 16
        draw.text(s((x, top)), caption.upper(), anchor="mm" if center else "lm",
                  font=font(round(16 * scale), mono=True), fill="#5b5069")
        text = fields[key]
        pt = round(scale * sizes[key])
        mono = key in {"cert_id", "year", "card_number"}
        selected = font(pt, mono, bold=True)
        while draw.textlength(text, font=selected) > (x2 - x1 - 15) * scale and pt > 10:
            pt -= 1
            selected = font(pt, mono, bold=True)
        draw.text(s((x, (y1 + y2) / 2)), text, anchor="mm" if center else "lm",
                  font=selected, fill="#1e1726")
    draw.text(s((908, 281)), "CATALOGUE USE", anchor="mm", font=font(round(14 * scale), mono=True), fill="#6d6175")
    return image
