from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_image(image_path: str | Path) -> Image.Image:
    return Image.open(image_path)


def load_font(font_path: str | Path, font_size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path), font_size)


def measure_text_size(
    text: str,
    font_size: int = 12,
    font_path: str | Path = "arial.ttf",
) -> tuple[int, int]:
    font = load_font(font_path, font_size)
    probe_canvas = ImageDraw.Draw(Image.new("RGBA", (1, 1), (255, 255, 255, 0)))
    bbox = probe_canvas.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def normalize_font_color(font_color: tuple[int, ...], opacity: float) -> tuple[int, int, int, int]:
    if len(font_color) == 3:
        red, green, blue = font_color
        base_alpha = 255
    else:
        red, green, blue, base_alpha = font_color

    alpha = max(0, min(255, int(round(base_alpha * opacity))))
    return red, green, blue, alpha


def insert_text_into_image(
    image_path: str | Path,
    text: str,
    x: int,
    y: int,
    font_size: int = 12,
    font_color: tuple[int, ...] = (0, 0, 0),
    opacity: float = 1.0,
    font_path: str | Path = "arial.ttf",
) -> Image.Image:
    """
    Insert semi-transparent text into an image using alpha compositing.
    """
    base_image = load_image(image_path)
    original_mode = base_image.mode
    image_rgba = base_image.convert("RGBA")
    text_layer = Image.new("RGBA", image_rgba.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(text_layer)
    font = load_font(font_path, font_size)
    rgba_color = normalize_font_color(font_color, opacity)
    draw.text((x, y), text, fill=rgba_color, font=font)

    composed = Image.alpha_composite(image_rgba, text_layer)
    if original_mode != "RGBA":
        return composed.convert(original_mode)
    return composed


def save_image(image: Image.Image, output_path: str | Path) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
