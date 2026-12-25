from dataclasses import dataclass
from functools import cache
from html import escape
import os
from pathlib import Path
import re
from unicodedata import normalize

import pymupdf


PDF_BODY_FONT_SIZE = 11


def tim_font_tieng_viet(*, monospaced=False):
    app_dir = Path(__file__).resolve().parent
    windows_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    mac_fonts = Path("/System/Library/Fonts/Supplemental")
    linux_fonts = Path("/usr/share/fonts/truetype/dejavu")
    font_paths = (
        app_dir / "DejaVuSans.ttf",
        windows_fonts / "arial.ttf",
        linux_fonts / "DejaVuSans.ttf",
        mac_fonts / "Arial.ttf",
    )
    if monospaced:
        font_paths = (
            app_dir / "DejaVuSansMono.ttf",
            windows_fonts / "consola.ttf",
            linux_fonts / "DejaVuSansMono.ttf",
            mac_fonts / "Courier New.ttf",
            *font_paths,
        )
    for path in font_paths:
        if path.is_file():
            return path
    raise RuntimeError("Không tìm thấy font tiếng Việt. Đặt DejaVuSans.ttf cạnh file Python.")


@cache
def story_font(weight, slant):
    path = tim_font_tieng_viet()
    variants = {
        "arial.ttf": {
            ("bold", "normal"): "arialbd.ttf",
            ("normal", "italic"): "ariali.ttf",
            ("bold", "italic"): "arialbi.ttf",
        },
        "Arial.ttf": {
            ("bold", "normal"): "Arial Bold.ttf",
            ("normal", "italic"): "Arial Italic.ttf",
            ("bold", "italic"): "Arial Bold Italic.ttf",
        },
        "DejaVuSans.ttf": {
            ("bold", "normal"): "DejaVuSans-Bold.ttf",
            ("normal", "italic"): "DejaVuSans-Oblique.ttf",
            ("bold", "italic"): "DejaVuSans-BoldOblique.ttf",
        },
    }
    styled_path = path.with_name(variants[path.name].get((weight, slant), path.name))
    return pymupdf.Archive(str(styled_path if styled_path.is_file() else path), "translation.ttf")


@dataclass
class TextBlock:
    rect: pymupdf.Rect
    lines: list[pymupdf.Rect]
    text: str
    size: float
    color: str
    flags: int
    rotation: int
    table_cell: bool
    reflow: bool

    @property
    def font_group(self):
        return round(self.size * 2), self.table_cell, self.rotation


def read_text_blocks(page):
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    groups = []
    for block in page.get_text("dict", flags=flags)["blocks"]:
        if block["type"] != 0:
            continue
        lines = []
        for line in block["lines"]:
            text = "".join(span["text"] for span in line["spans"])
            if text.strip():
                lines.append((line, text))
        if not lines:
            continue
        # MuPDF can group separate table cells into one block.
        rectangles = [pymupdf.Rect(line["bbox"]) for line, _ in lines]
        cells_share_row = any(
            abs(left.y0 - right.y0) < min(left.height, right.height) / 3
            and (left.x1 <= right.x0 or right.x1 <= left.x0)
            for left, right in zip(rectangles, rectangles[1:])
        )
        if cells_share_row:
            groups.extend(([line], True) for line in lines)
        elif groups and not groups[-1][1] and continues_paragraph(groups[-1][0], lines):
            groups[-1][0].extend(lines)
        else:
            groups.append((lines, False))
    return [make_text_block(lines, table_cell) for lines, table_cell in groups]


def is_prose_line(line, text):
    return (
        line["dir"][0] > 0.95
        and not any(span["flags"] & pymupdf.TEXT_FONT_MONOSPACED for span in line["spans"])
        and not re.search(r"^(?:\t| {2}|\s*(?:[•◦▪]|[-*]|\d+[.)]|[A-Za-z][.)])\s)|\S[ \t]{3,}\S", text)
    )


def continues_paragraph(previous, following):
    last_line, last_text = previous[-1]
    next_line, next_text = following[0]
    if len(last_text.split()) < 5 or last_text.rstrip().rstrip("\"'”’)]").endswith((".", "!", "?", ":", ";")):
        return False
    if not all(is_prose_line(line, text) for line, text in (*previous, *following)):
        return False
    last_x, last_y = last_line["spans"][0]["origin"]
    next_x, next_y = next_line["spans"][0]["origin"]
    size = last_line["spans"][0]["size"]
    return abs(next_x - last_x) <= 0.6 * size and 0.7 * size <= next_y - last_y <= 2.25 * size


def make_text_block(lines, table_cell):
    first_line = lines[0][0]
    styles = {}
    for line, _ in lines:
        for span in line["spans"]:
            length = len(span["text"].strip())
            if length:
                style = span["size"], span["color"], span["flags"]
                styles[style] = styles.get(style, 0) + length
    size, color, flags = max(styles, key=styles.get)
    dx, dy = first_line["dir"]
    rotation = (90 if dy < 0 else 270) if abs(dy) > abs(dx) else (180 if dx < 0 else 0)
    rectangles = [pymupdf.Rect(line["bbox"]) for line, _ in lines]
    rect = pymupdf.Rect(rectangles[0])
    for rectangle in rectangles[1:]:
        rect.include_rect(rectangle)
    reflow = not table_cell and len(lines) > 1 and all(is_prose_line(line, text) for line, text in lines)
    text = " ".join(text.strip() for _, text in lines) if reflow else "\n".join(text for _, text in lines)
    return TextBlock(rect, rectangles, text, size, f"#{color:06x}", flags, rotation, table_cell, reflow)


def normalize_block_translation(text):
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = re.sub(r"\A(?:[ \t]*\n)+|\n[ \t\n]*\Z", "", text)
    return re.sub(r"\n(?:[ \t]*\n)+", "\n\n", text)


def make_story(block, text, size, *, body, leading, padding=0.24):
    weight = "bold" if block.flags & pymupdf.TEXT_FONT_BOLD else "normal"
    slant = "italic" if block.flags & pymupdf.TEXT_FONT_ITALIC else "normal"
    css = (
        "@font-face { font-family: Translation; src: url(translation.ttf); "
        f"font-weight: {weight}; font-style: {slant}; }}"
        f"body {{ margin: 0; padding: {padding}em 0.1em; font-family: Translation; white-space: pre-wrap; "
        f"font-size: {size:.4f}pt; line-height: {leading}; color: {block.color}; "
        f"font-weight: {weight}; font-style: {slant}; }}"
    )
    if body:
        paragraphs = text.split("\n\n")
        content = "<br><br>".join(escape(" ".join(paragraph.split())) for paragraph in paragraphs)
    elif len(block.lines) == 1:
        content = escape(re.sub(r"[ \t]*\n[\n \t]*", " ", text))
        content = content.replace(" ", "&#160;")
    else:
        content = escape(text).replace("\n", "<br>")
    return pymupdf.Story(html=content, user_css=css, archive=story_font(weight, slant))


def collect_font_sizes(blocks, translations, font_sizes):
    for block, text in zip(blocks, translations, strict=True):
        if not needs_replacement(block, text):
            continue
        group = block.font_group
        font_sizes[group] = min(block.size, font_sizes.get(group, block.size))


def needs_replacement(block, text):
    return bool(text.strip()) and normalize_block_translation(block.text) != text


def flows_after(block, previous):
    return (
        previous is not None
        and (previous.reflow or block.reflow)
        and block.font_group == previous.font_group
        and abs(block.rect.x0 - previous.rect.x0) <= 0.6 * block.size
        and abs(block.rect.x1 - previous.rect.x1) <= block.size
        and 0 <= block.rect.y0 - previous.rect.y1 <= 2 * block.size
    )


def fit_block_story(block, text, size, rect, bottom, body):
    for leading in (1.2, 1.12) if body else (1,):
        story = make_story(block, text, size, body=body, leading=leading)
        if block.rotation != 0:
            break
        fit = story.fit(
            lambda height: pymupdf.Rect(0, 0, rect.width, height),
            pmin=rect.height, pmax=bottom - rect.y0,
            flags=pymupdf.mupdf.FZ_PLACE_STORY_FLAG_NO_OVERFLOW,
        )
        if fit.big_enough:
            rect.y1 = rect.y0 + fit.parameter
            break
    else:
        rect.y1 = bottom
    return story, leading


def stage_block(layers, rect, block, text, size, story, body, leading):
    expected = "".join(normalize("NFKC", text).replace("\u00ad", "-").split())
    # Story fits line boxes, but glyphs can extend beyond them. Reserve room for
    # that overhang on the last attempt without expanding the replacement area.
    inset = min(0.5, rect.width / 20, rect.height / 20)
    for padding, margin in ((None, 0), (0.45, 0), (0.24, inset)):
        if padding is not None:
            story = make_story(block, text, size, body=body, leading=leading, padding=padding)
        layer = layers.new_page(width=rect.width, height=rect.height)
        inner_rect = layer.rect + (margin, margin, -margin, -margin)
        remaining, _ = layer.insert_htmlbox(inner_rect, story, scale_low=0, rotate=block.rotation)
        rendered = "".join(normalize("NFKC", layer.get_text()).replace("\u00ad", "-").split())
        ink = [pymupdf.Rect(bounds) for kind, bounds in layer.get_bboxlog() if kind == "fill-text"]
        # MuPDF's text log pads ink bounds by one point.
        ink_limit = layer.rect + (-1.1, -1.1, 1.1, 1.1)
        if remaining >= 0 and rendered == expected and ink and all(ink_limit.contains(bounds) for bounds in ink):
            return layer.number, max(bounds.y1 for bounds in ink) - 1
        layers.delete_page(layer.number)
    return None


def plan_replacements(page, blocks, translations, font_sizes, layers):
    page_bounds = page.rect * page.derotation_matrix
    artwork = [(kind, pymupdf.Rect(bounds)) for kind, bounds in page.get_bboxlog() if kind in {
        "fill-image", "fill-path", "stroke-path", "fill-shade",
    }]
    link_rects = [link["from"] for link in page.get_links()]
    occupied = [block.rect for block in blocks]
    previous = None
    planned = []
    for index, (block, text) in enumerate(zip(blocks, translations, strict=True)):
        if not needs_replacement(block, text):
            previous = None
            continue
        rect = block.rect & page_bounds
        if rect.is_empty:
            continue
        if flows_after(block, previous):
            gap = min(rect.y0 - previous.rect.y1, 0.8 * block.size)
            top = min(rect.y0, occupied[index - 1].y1 + gap)
            sweep = pymupdf.Rect(rect.x0, top, rect.x1, rect.y0)
            expanded = pymupdf.Rect(rect.x0, top, rect.x1, rect.y1)
            if (
                not sweep.is_empty
                and not any(sweep.intersects(other) for other in occupied)
                and not any(expanded.intersects(link) for link in link_rects)
                and not any(sweep.intersects(bounds) and (kind == "fill-image" or not bounds.contains(expanded))
                            for kind, bounds in artwork)
            ):
                rect = expanded

        before = blocks[index - 1] if index else None
        after = blocks[index + 1] if index + 1 < len(blocks) else None
        body = block.reflow or flows_after(block, before) or (after is not None and flows_after(after, block))
        size = PDF_BODY_FONT_SIZE if body else font_sizes.get(block.font_group, block.size)
        bottom = rect.y1
        if block.rotation == 0 and not block.table_cell and not any(rect.intersects(link) for link in link_rects):
            below = pymupdf.Rect(rect.x0, rect.y1, rect.x1, page_bounds.y1)
            obstacles = occupied + link_rects + [
                bounds for kind, bounds in artwork if kind == "fill-image" or not bounds.contains(rect)
            ]
            limit = min((obstacle.y0 - 1 for obstacle in obstacles if below.intersects(obstacle)), default=page_bounds.y1)
            bottom = max(bottom, limit)

        story, leading = fit_block_story(block, text, size, rect, bottom, body)
        staged = stage_block(layers, rect, block, text, size, story, body, leading)
        if staged is None:
            raise RuntimeError(f"Không thể vẽ đủ bản dịch vùng chữ {index + 1} ở trang {page.number + 1}.")
        layer_number, text_bottom = staged
        planned.append((block, rect, layer_number))
        if block.rotation == 0:
            occupied[index] = pymupdf.Rect(rect.x0, rect.y0, rect.x1, text_bottom + rect.y0)
        previous = block
    return planned


def replace_text_blocks(page, blocks, translations, font_sizes=None):
    translations = [normalize_block_translation(text) for text in translations]
    if font_sizes is None:
        font_sizes = {}
        collect_font_sizes(blocks, translations, font_sizes)
    with pymupdf.open() as layers:
        planned = plan_replacements(page, blocks, translations, font_sizes, layers)
        if planned:
            apply_replacements(page, planned, layers)


def apply_replacements(page, planned, layers):
    links = page.get_links()
    for block, _, _ in planned:
        for line in block.lines:
            # A thin strip through the glyphs avoids touching neighboring lines.
            x, y = (line.x0 + line.x1) / 2, (line.y0 + line.y1) / 2
            if block.rotation in (90, 270):
                rect = pymupdf.Rect(x - 0.1, line.y0, x + 0.1, line.y1)
            else:
                rect = pymupdf.Rect(line.x0, y - 0.1, line.x1, y + 0.1)
            page.add_redact_annot(rect, fill=False, cross_out=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    remaining_links = {link["xref"] for link in page.get_links()}
    for link in links:
        if link["xref"] not in remaining_links:
            page.insert_link(link)

    for _, rect, layer_number in planned:
        page.show_pdf_page(rect, layers, layer_number)
