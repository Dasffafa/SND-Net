"""Rasterize the bundled 10px Fusion Pixel TTF into a libGDX BMFont atlas."""
from __future__ import annotations

import argparse
from pathlib import Path

import freetype
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FONT = Path(
    r"D:\TheCatistProjects\GodotGames\Radish_Pixel_Dungeon\build\gate-verification"
    r"\modules\_desktop\resources\main\fonts\fusion_pixel_10px_zh_hans.ttf"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "build" / "hud-font")
    args = parser.parse_args()
    if not args.font.is_file():
        parser.error(f"font file does not exist: {args.font}")

    chars = set(range(32, 127))
    chars.update(map(ord, "中文建议概率锁定骰子重掷首选动作目标胜利失败返回合成毒雾贷款跳过调整项英雄怪物生命法术选择装备层级道具回合治疗伤害护盾强度保持取消攻击能力增益消耗不选推荐当前状态左上右下停骰重新掷骰方向位置回车进行切换读取重试值等级关卡死亡投掷目标造成的"))
    chars.update((0x3000, 0x3001, 0x3002, 0x300C, 0x300D, 0xFF01, 0xFF08, 0xFF09, 0xFF0C, 0xFF1A, 0xFF1F, 0xFF5E))
    face = freetype.Face(str(args.font))
    face.set_pixel_sizes(0, 10)
    codepoint, glyph_index = face.get_first_char()
    while glyph_index:
        if 0x2E80 <= codepoint <= 0xFFFF:
            chars.add(codepoint)
        codepoint, glyph_index = face.get_next_char(codepoint, glyph_index)

    glyphs: list[tuple[int, int, int, int, int, int, int, bytes]] = []
    for codepoint in sorted(chars):
        if not face.get_char_index(codepoint):
            continue
        face.load_char(codepoint, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_TARGET_MONO)
        glyph = face.glyph
        bitmap = glyph.bitmap
        width, height = bitmap.width, bitmap.rows
        pixels = bytes(bitmap.buffer)
        if bitmap.pitch < 0:
            rows = [pixels[y * -bitmap.pitch : (y + 1) * -bitmap.pitch] for y in range(height)]
            pixels = b"".join(reversed(rows))
        glyphs.append((codepoint, width, height, glyph.bitmap_left, glyph.bitmap_top, glyph.advance.x // 64, bitmap.pitch, pixels))

    # Use paged power-of-two atlases; one glyph per cell prevents adjacent sampling.
    cell_w, cell_h, columns, rows_per_page = 12, 12, 64, 64
    glyphs_per_page = columns * rows_per_page
    page_count = (len(glyphs) + glyphs_per_page - 1) // glyphs_per_page
    atlas_w, atlas_h = columns * cell_w, rows_per_page * cell_h
    atlases = [Image.new("RGBA", (atlas_w, atlas_h), (255, 255, 255, 0)) for _ in range(page_count)]
    lines: list[str] = []
    for index, (cp, width, height, left, top, advance, pitch, packed) in enumerate(glyphs):
        page = index // glyphs_per_page
        page_index = index % glyphs_per_page
        x, y = (page_index % columns) * cell_w + 1, (page_index // columns) * cell_h + 1
        if width and height:
            # FT_PIXEL_MODE_MONO stores one MSB-first bit per pixel.
            stride = (width + 7) // 8
            mask = Image.new("L", (width, height))
            pix = mask.load()
            for gy in range(height):
                row_start = gy * abs(pitch)
                for gx in range(width):
                    pix[gx, gy] = 255 if packed[row_start + gx // 8] & (0x80 >> (gx & 7)) else 0
            atlases[page].paste((255, 255, 255, 255), (x, y), mask)
        else:
            x = y = 0
        lines.append(
            f"char id={cp} x={x} y={y} width={width} height={height} "
            f"xoffset={left} yoffset={11 - top} xadvance={advance} page={page} chnl=15"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for page, atlas in enumerate(atlases):
        atlas.save(args.out_dir / f"fusion_pixel_10px_{page}.png")
    fnt = [
        'info face="Fusion Pixel 10px zh_hans" size=10 bold=0 italic=0 charset="" unicode=1 stretchH=100 smooth=0 aa=1 padding=0,0,0,0 spacing=0,0',
        f"common lineHeight=12 base=10 scaleW={atlas_w} scaleH={atlas_h} pages={page_count} packed=0",
        *(f'page id={page} file="fusion_pixel_10px_{page}.png"' for page in range(page_count)),
        f"chars count={len(lines)}",
        *lines,
    ]
    (args.out_dir / "fusion_pixel_10px.fnt").write_text("\n".join(fnt) + "\n", encoding="utf-8")

    print(f"Generated {len(lines)} glyphs at 10px: {args.out_dir}")


if __name__ == "__main__":
    main()
