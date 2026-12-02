#!/usr/bin/env python3
"""Lay out the editable poster HTML and vector plots on one 40-by-30-inch PDF page."""

from pathlib import Path

import pymupdf as pdf
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
POSTER = ROOT / "poster"
FIGURES = ROOT / "figures"
WIDTH, HEIGHT = 2880, 2160
INK = "#182a31"
TEAL = "#0d6b63"
MUTED = "#455b62"
RULE = (0.81, 0.86, 0.84)
PALE = (0.93, 0.97, 0.95)


def add_text(page, x, y, width, content, size, color=INK, bold=False):
    css = (
        f"body {{ margin: 0; color: {color}; font-family: sans-serif; "
        f"font-size: {size}pt; line-height: 1.22; font-weight: {700 if bold else 400}; }}"
    )
    height = min(350, HEIGHT - y)
    remaining, scale = page.insert_htmlbox(
        pdf.Rect(x, y, x + width, y + height), str(content), css=css, scale_low=1
    )
    if remaining < 0 or scale != 1:
        raise ValueError(f"Poster text box does not fit: {content!s}")
    return y + height - remaining


def content(node):
    return node.decode_contents()


def rule(page, x1, y1, x2, y2, *, color=RULE, width=1.7):
    page.draw_line(pdf.Point(x1, y1), pdf.Point(x2, y2), color=color, width=width)


def picture(page, image_node, x, y, width):
    source = FIGURES / (Path(image_node["src"]).stem + ".pdf")
    with pdf.open(source) as figure:
        height = width * figure[0].rect.height / figure[0].rect.width
        page.show_pdf_page(pdf.Rect(x, y, x + width, y + height), figure, 0)
    return y + height


def callout(page, node, x, y, width):
    end = add_text(page, x + 22, y + 15, width - 40, content(node), 27)
    page.draw_rect(pdf.Rect(x, y, x + width, end + 13), color=None, fill=PALE, overlay=False)
    rule(page, x, y, x, end + 13, color=(0.05, 0.42, 0.39), width=5)
    return end + 13


def context_column(page, section, x, y, width):
    for node in section.find_all(recursive=False):
        if node.name == "h2":
            y = add_text(page, x, y, width, content(node), 40, TEAL, True) + 21
        elif node.name == "h3":
            y = add_text(page, x, y + 29, width, content(node), 32, INK, True) + 16
        elif node.name == "figure":
            y = picture(page, node.img, x, y + 14, width)
            if node.figcaption:
                y = add_text(page, x + 2, y + 6, width - 4, content(node.figcaption), 24, MUTED)
            y += 22
        elif node.name == "div":
            for line in node.find_all("p"):
                rule(page, x, y, x + width, y)
                add_text(page, x + 7, y + 14, width - 14, content(line.span), 30)
                add_text(page, x + width - 124, y + 14, 114, content(line.strong), 29, TEAL, True)
                y += 66
            rule(page, x, y, x + width, y)
            y += 29
        elif "callout" in node.get("class", []):
            y = callout(page, node, x, y + 20, width)
        elif node.name == "p":
            y = add_text(page, x, y, width, content(node), 30) + 21
        else:
            raise ValueError(f"Unexpected poster element: {node.name}")
    return y


def results_column(page, section, x, y, width):
    y = add_text(page, x, y, width, content(section.h2), 40, TEAL, True) + 32
    for i, figure in enumerate(section.find_all("figure")):
        if i:
            rule(page, x, y, x + width, y)
            y += 25
        y = add_text(page, x, y, width, content(figure.h3), 32, INK, True) + 8
        y = picture(page, figure.img, x, y, width)
        y = add_text(page, x, y + 9, width, content(figure.figcaption), 26, MUTED) + 45
    return y


def main():
    soup = BeautifulSoup((POSTER / "poster.html").read_text(), "html.parser")
    with pdf.open() as document:
        page = document.new_page(width=WIDTH, height=HEIGHT)
        # A newly created page renders white. Paint color accents behind content only.
        left, available = 74, WIDTH - 148
        header = soup.header
        y = add_text(page, left, 64, available, content(header.select_one(".course")), 23, TEAL, True)
        y = add_text(page, left, y + 13, available, content(header.h1), 78, INK, True)
        y = add_text(page, left, y + 15, available, content(header.select_one(".authors")), 30, MUTED)
        rule(page, left, y + 27, WIDTH - left, y + 27, color=(0.05, 0.42, 0.39), width=5)
        y += 78
        col_left, col_method, col_results = left, 801, 1885
        widths = (664, 988, WIDTH - left - col_results)
        footer_y = 2040
        rule(page, 764, y - 3, 764, footer_y - 38)
        rule(page, 1848, y - 3, 1848, footer_y - 38)
        ends = [
            context_column(page, soup.select_one(".motivation"), col_left, y, widths[0]),
            context_column(page, soup.select_one(".method"), col_method, y, widths[1]),
            results_column(page, soup.select_one(".results"), col_results, y, widths[2]),
        ]
        if max(ends) > footer_y - 19:
            raise ValueError(f"Poster content reaches footer: columns end at {ends}")
        rule(page, left, footer_y, WIDTH - left, footer_y)
        add_text(page, left, footer_y + 19, 1240, content(soup.footer.strong), 23, MUTED, True)
        add_text(page, WIDTH - left - 1100, footer_y + 19, 1100, content(soup.footer.span), 23, MUTED)
        document.set_metadata({"title": soup.title.get_text(), "subject": "11-777 course project checkpoint poster"})
        document.save(POSTER / "checkpoint_poster.pdf", garbage=4, deflate=True)
        print(f"Saved one {WIDTH / 72:g} × {HEIGHT / 72:g}-inch page. Columns end at {ends} points.")


if __name__ == "__main__":
    main()

