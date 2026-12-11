"""Original fictional slabs and scans for the local demo."""

from functools import lru_cache

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from label import ROOT, SLAB_LABEL_BOX, SLAB_SIZE, font, png_bytes, render_label

SAMPLES = {
    "nebula": {"card_name": "Violet Nebula", "set_name": "Celestial Archive", "year": "2024",
               "card_number": "042", "cert_id": "ST-724681", "grade": "9.5"},
    "ember": {"card_name": "Ember Ridge", "set_name": "Solar Atlas", "year": "2023",
              "card_number": "S-018", "cert_id": "ST-195427", "grade": "8.5"},
    "lunar": {"card_name": "Lunar Drift", "set_name": "Night Observations", "year": "2025",
              "card_number": "106", "cert_id": "ST-357182", "grade": "10"},
}


def make_slab(fields):
    w, h = SLAB_SIZE
    shade = ImageOps.colorize(Image.linear_gradient("L").resize((w, h)), "#aaa3c5", "#d7d1e9")
    shadow = Image.new("RGBA", shade.size)
    ImageDraw.Draw(shadow).rounded_rectangle((42, 49, 727, 1022), radius=59, fill=(46, 28, 68, 110))
    shade = Image.alpha_composite(shade.convert("RGBA"), shadow.filter(ImageFilter.GaussianBlur(21)))
    plate = ImageDraw.Draw(shade)
    plate.rounded_rectangle((36, 34, 723, 1005), radius=55, fill="#e6e2f0", outline="#faf8ff", width=5)
    plate.rounded_rectangle((48, 46, 710, 993), radius=47, fill="#c7bed8", outline="#a8a0b9", width=2)
    plate.rounded_rectangle((59, 69, 699, 306), radius=16, fill="#988ca8", outline="#eee9f4", width=3)
    x1, y1, x2, y2 = SLAB_LABEL_BOX
    shade.paste(render_label(fields).resize((x2 - x1, y2 - y1), Image.Resampling.LANCZOS), (x1, y1))
    plate.rounded_rectangle((76, 329, 681, 965), radius=25, fill="#aea4bd", outline="#ece8f4", width=4)
    plate.rounded_rectangle((154, 341, 603, 954), radius=17, fill="#312342", outline="#9988a9", width=4)
    with Image.open(ROOT / "demo" / "cosmic-cliffs.jpg") as art:
        photo = ImageOps.fit(art.convert("RGB"), (399, 433), centering=(.47, .55))
    lavender = Image.new("RGB", photo.size, "#8e61be")
    photo = Image.blend(photo, lavender, .24)
    shade.paste(photo, (180, 414))
    plate.rectangle((179, 413, 579, 847), outline="#cbb0e8", width=2)
    plate.text((179, 365), "A S T E R   A R C H I V E", font=font(14, mono=True), fill="#d9cce6")
    plate.text((179, 868), fields["card_name"], font=font(34, bold=True), fill="#f7effb")
    plate.text((180, 918), fields["set_name"].upper(), font=font(13, mono=True), fill="#d9c0ee")
    return shade.convert("RGB")


@lru_cache(maxsize=6)
def sample_png(sample_id, layout="slab"):
    fields = SAMPLES[sample_id]
    image = render_label(fields) if layout == "label" else make_slab(fields)
    return png_bytes(image)
