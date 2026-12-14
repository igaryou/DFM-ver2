from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_SAMPLE = "frankfurt/val/frankfurt_000001_028590"
FONT_PATH = "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf"
MATH_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuMathTeXGyre.ttf"


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size=size)


def _centered_text(
    draw: ImageDraw.ImageDraw,
    center: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    *,
    fill: str = "black",
    stroke_width: int = 0,
) -> None:
    box = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    width = box[2] - box[0]
    height = box[3] - box[1]
    draw.text(
        (center[0] - width / 2, center[1] - height / 2 - box[1]),
        text,
        font=font,
        fill=fill,
        stroke_width=stroke_width,
        stroke_fill=fill,
    )


def _arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    color: str = "#666666",
    shaft: int = 24,
    head: int = 40,
) -> None:
    x1, y1 = start
    x2, y2 = end
    if y1 == y2:
        direction = 1 if x2 > x1 else -1
        neck = x2 - direction * head
        draw.rectangle(
            (min(x1, neck), y1 - shaft // 2, max(x1, neck), y1 + shaft // 2),
            fill=color,
        )
        draw.polygon(
            ((neck, y1 - head // 2), (x2, y2), (neck, y1 + head // 2)),
            fill=color,
        )
    elif x1 == x2:
        direction = 1 if y2 > y1 else -1
        neck = y2 - direction * head
        draw.rectangle(
            (x1 - shaft // 2, min(y1, neck), x1 + shaft // 2, max(y1, neck)),
            fill=color,
        )
        draw.polygon(
            ((x1 - head // 2, neck), (x2, y2), (x1 + head // 2, neck)),
            fill=color,
        )
    else:
        raise ValueError("Only horizontal and vertical arrows are supported")


def _resolve_cityscapes_paths(
    root: Path, sample: str
) -> tuple[Path, Path]:
    city, split, stem = sample.split("/")
    image = root / "leftImg8bit" / split / city / f"{stem}_leftImg8bit.png"
    mask = root / "gtFine" / split / city / f"{stem}_gtFine_color.png"
    if not image.is_file() or not mask.is_file():
        raise FileNotFoundError(f"Cityscapes sample is incomplete: {sample}")
    return image, mask


def create_diagram(
    dataset_root: Path,
    output: Path,
    sample: str,
    interpolation_time: float,
    initial_time: float = 0.0,
    gaussian_callout: bool = False,
    show_callout: bool = True,
) -> None:
    image_path, mask_path = _resolve_cityscapes_paths(dataset_root, sample)
    if not 0.0 <= interpolation_time <= 1.0:
        raise ValueError("interpolation_time must be in [0, 1]")
    if not 0.0 <= initial_time <= interpolation_time:
        raise ValueError("initial_time must satisfy 0 <= initial_time <= time")
    source_size = (205, 102)
    panel_size = (410, 204)
    with Image.open(image_path) as handle:
        condition = handle.convert("RGB").resize(
            source_size, Image.Resampling.LANCZOS
        )
    with Image.open(mask_path) as handle:
        mask = handle.convert("RGB").resize(source_size, Image.Resampling.NEAREST)

    rng = np.random.default_rng(42)
    x0 = rng.standard_normal((source_size[1], source_size[0], 3))
    mask_array = np.asarray(mask, dtype=np.float32)
    # Map RGB mask values to the same displayable continuous range as x0.
    x1 = mask_array / 255.0 * 6.0 - 3.0
    x_initial = initial_time * x1 + (1.0 - initial_time) * x0
    xt = interpolation_time * x1 + (1.0 - interpolation_time) * x0

    def state_to_image(state: np.ndarray) -> Image.Image:
        values = np.clip((state + 3.0) / 6.0 * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(values, mode="RGB").resize(
            panel_size, Image.Resampling.NEAREST
        )

    noise_image = state_to_image(x_initial)
    interpolated_image = state_to_image(xt)
    condition = condition.resize(panel_size, Image.Resampling.BILINEAR)
    mask = mask.resize(panel_size, Image.Resampling.NEAREST)

    canvas = Image.new("RGB", (2656, 650), "white")
    draw = ImageDraw.Draw(canvas)
    canvas.paste(noise_image, (198, 62))
    canvas.paste(condition, (700, 330))
    canvas.paste(interpolated_image, (1232, 62))
    canvas.paste(condition, (1690, 330))
    canvas.paste(mask, (2146, 80))
    draw.rectangle((2144, 78, 2558, 286), outline="#222222", width=3)

    _arrow(draw, (626, 164), (696, 164), shaft=30, head=52)
    _arrow(draw, (1092, 164), (1162, 164), shaft=30, head=52)
    _arrow(draw, (1668, 164), (1738, 164), shaft=30, head=52)
    _arrow(draw, (2052, 164), (2126, 164), shaft=30, head=52)
    _arrow(draw, (900, 324), (900, 246), shaft=30, head=52)
    _arrow(draw, (1896, 324), (1896, 246), shaft=30, head=52)

    model_box = (750, 100, 1048, 246)
    draw.rounded_rectangle(
        model_box, radius=28, fill="white", outline="black", width=5
    )
    _centered_text(draw, (899, 172), "モデル", _font(46))

    initial_label = (
        f"初期状態  x_{initial_time:g}"
        if gaussian_callout else "初期ノイズ"
    )
    _centered_text(draw, (403, 302), initial_label, _font(46))
    if gaussian_callout:
        _centered_text(
            draw, (1437, 302), f"中間状態  x_{interpolation_time:g}", _font(42)
        )
    _centered_text(draw, (1127, 75), "ノイズ除去", _font(32))
    _centered_text(draw, (1900, 45), "同一処理", _font(48))
    _centered_text(draw, (905, 575), "条件：入力画像", _font(46))
    _centered_text(draw, (1895, 575), "条件：入力画像", _font(46))
    _centered_text(draw, (2352, 316), "推論マスク", _font(46))

    for x in (1832, 1896, 1960):
        draw.ellipse((x - 7, 157, x + 7, 171), fill="black")

    if gaussian_callout:
        callout = (70, 382, 640, 590)
        draw.rounded_rectangle(callout, radius=38, fill="#d9d9d9")
        draw.polygon(((340, 382), (403, 326), (466, 382)), fill="#d9d9d9")
        _centered_text(
            draw,
            (355, 447),
            "𝒩(μ(x), σ² I)",
            ImageFont.truetype(MATH_FONT_PATH, size=45),
        )
        _centered_text(draw, (355, 520), "からサンプリング", _font(39))
    elif show_callout:
        callout = (50, 382, 592, 590)
        draw.rounded_rectangle(callout, radius=38, fill="#d9d9d9")
        draw.polygon(((586, 420), (690, 400), (586, 474)), fill="#d9d9d9")
        draw.multiline_text(
            (74, 430),
            "画像生成における\n言語プロンプトに対応",
            font=_font(42),
            fill="black",
            spacing=8,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas = canvas.resize((1328, 325), Image.Resampling.LANCZOS)
    canvas = canvas.quantize(
        colors=128,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    canvas.save(output, dpi=(300, 300), optimize=True, compress_level=9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root", type=Path,
        default=Path("/home/igarashi_25/datasets/cityscapes"),
    )
    parser.add_argument("--sample", default=DEFAULT_SAMPLE)
    parser.add_argument("--time", type=float, default=0.55)
    parser.add_argument("--initial-time", type=float, default=0.0)
    parser.add_argument("--gaussian-callout", action="store_true")
    parser.add_argument("--no-callout", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    create_diagram(
        args.dataset_root,
        args.output,
        args.sample,
        args.time,
        args.initial_time,
        args.gaussian_callout,
        not args.no_callout,
    )


if __name__ == "__main__":
    main()
