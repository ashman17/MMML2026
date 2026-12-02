"""Deterministic Pillow drawing; no geometry estimation or answer computation."""
from __future__ import annotations

import io
import math
import textwrap

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .state import validate_state

SIZE = (1280, 1040)
VIEW_BOXES = [(24, 58, 624, 498), (656, 58, 1256, 498)]
PALETTE = ["#1064b0", "#bc3b32", "#278452", "#8742a0", "#ab6c00", "#007d8b", "#943b6b", "#60532b"]


def font(size=20):
    return ImageFont.load_default(size=size)


def decode_image(raw):
    with Image.open(io.BytesIO(raw)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def normalized_image(raw, max_side=768):
    im = decode_image(raw)
    if max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return png_bytes(im)


def png_bytes(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def paste_view(canvas, raw, box):
    im = decode_image(raw)
    x0, y0, x1, y1 = box
    im.thumbnail((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
    x = x0 + (x1 - x0 - im.width) // 2
    y = y0 + (y1 - y0 - im.height) // 2
    canvas.paste(im, (x, y))
    return x, y, im.width, im.height


def projected(point, geometry):
    x, y, w, h = geometry
    return x + point[0] * (w - 1), y + point[1] * (h - 1)


def line(draw, start, end, color, tentative=False, width=3):
    if not tentative:
        draw.line((start, end), fill=color, width=width)
        return
    dx, dy = end[0] - start[0], end[1] - start[1]
    distance = math.hypot(dx, dy)
    for step in range(0, max(1, int(distance)), 16):
        a, b = step / max(distance, 1), min(step + 8, distance) / max(distance, 1)
        draw.line(((start[0] + dx * a, start[1] + dy * a),
                   (start[0] + dx * b, start[1] + dy * b)), fill=color, width=width)


def arrow(draw, start, heading, color, tentative=False):
    theta = math.radians(heading)
    end = start[0] + 45 * math.sin(theta), start[1] - 45 * math.cos(theta)
    line(draw, start, end, color, tentative)
    for delta in (-0.55, 0.55):
        wing = end[0] - 14 * math.sin(theta + delta), end[1] + 14 * math.cos(theta + delta)
        draw.line((end, wing), fill=color, width=3)


def label(draw, xy, text, color="#172536"):
    # Keep IDs inside the board, including observations at normalized x/y = 1.
    box = draw.textbbox((0, 0), text, font=font(18))
    x, y = max(4, min(xy[0], SIZE[0] - box[2] - 8)), max(4, min(xy[1], SIZE[1] - 26))
    draw.rectangle((x - 3, y - 2, x + box[2] + 3, y + 23), fill="white")
    draw.text((x, y), text, fill=color, font=font(18))


def schematic_point(position):
    return 340 + position[0] * 230, 802 - position[1] * 180


def render(images, state, annotated=True):
    if len(images) != 2:
        raise ValueError("The pilot renderer requires exactly two original views")
    validate_state(state)
    canvas = Image.new("RGB", SIZE, "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    for i, box in enumerate(VIEW_BOXES):
        draw.rectangle(box, fill="#e1e6ec")
        draw.text((box[0], 22), f"Image {i + 1}", fill="#172536", font=font(24))
    geometry = {f"image_{i+1}": paste_view(canvas, raw, VIEW_BOXES[i]) for i, raw in enumerate(images)}
    draw.rectangle((24, 560, 1256, 1014), fill="white", outline="#cbd4df", width=2)
    draw.text((40, 526), "Workspace | qualitative schematic, not measured 3D geometry", fill="#172536", font=font(21))
    if not annotated:
        return png_bytes(canvas)
    centers = {}
    for i, entity in enumerate(state["entities"]):
        color = PALETTE[i]
        for ob in entity["observations"]:
            g = geometry[ob["image_id"]]
            if ob["point"] is not None:
                center = projected(ob["point"], g)
                x, y = center
                draw.ellipse((x-8, y-8, x+8, y+8), outline=color, width=4)
            else:
                x0, y0, x1, y1 = ob["bbox"]
                a, b = projected((x0, y0), g), projected((x1, y1), g)
                x, y = a
                for c, d in ((a, (b[0], a[1])), ((b[0], a[1]), b), (b, (a[0], b[1])), ((a[0], b[1]), a)):
                    line(draw, c, d, color, ob["status"] == "tentative")
                center = (a[0] + b[0])/2, (a[1] + b[1])/2
            centers[ob["id"]] = center
            label(draw, (x + 8, y + 8), f'{entity["id"]}/{ob["id"]}' + (" ?" if ob["status"] == "tentative" else ""), color)
    for edge in state["correspondences"]:
        a, b = centers[edge["from_observation"]], centers[edge["to_observation"]]
        line(draw, a, b, "#506273", edge["status"] == "tentative", width=2)
        if edge["status"] == "tentative":
            label(draw, ((a[0]+b[0])/2, (a[1]+b[1])/2), "?")
    draw.text((48, 580), "+y = Image 1 forward; +x = right", font=font(18), fill="#172536")
    line(draw, (340, 980), (340, 622), "#e2e7ed", width=1)
    line(draw, (110, 802), (570, 802), "#e2e7ed", width=1)
    unknown = []
    for camera in state["cameras"]:
        name = "C" + camera["image_id"][-1]
        color = "#536476" if name == "C1" else "#ad481e"
        if camera["position"] is None:
            unknown.append(f"{name}: position unknown")
            continue
        p = schematic_point(camera["position"])
        draw.ellipse((p[0]-6, p[1]-6, p[0]+6, p[1]+6), fill=color)
        offset = -42 if name == "C1" else 12
        label(draw, (p[0]+offset, p[1]+14), name + (" ?" if camera["status"] == "tentative" else ""), color)
        if camera["heading_deg"] is not None:
            arrow(draw, p, camera["heading_deg"], color, camera["status"] == "tentative")
        else:
            unknown.append(f"{name}: heading unknown")
    for i, entity in enumerate(state["entities"]):
        if entity["position"] is None:
            unknown.append(f'{entity["id"]}: position unknown')
        else:
            x, y = schematic_point(entity["position"])
            draw.rectangle((x-6, y-6, x+6, y+6), fill=PALETTE[i])
            label(draw, (x+9, y-20), entity["id"] + (" ?" if entity["status"] == "tentative" else ""), PALETTE[i])
    text_lines = textwrap.wrap("Requested frame: " + (state["query_frame"] or "unknown"), width=53)
    text_lines += ["C1 = Image 1 camera; C2 = Image 2 camera", "Dashed / ? = tentative", ""]
    for entity in state["entities"]:
        text_lines += textwrap.wrap(f'{entity["id"]}: {entity["label"]}', width=53)
    text_lines += [""] + unknown
    # Variable information stays in a fixed region; overflow is explicitly disclosed.
    if len(text_lines) > 20:
        text_lines = text_lines[:19] + ["More details in the accompanying state record."]
    for i, content in enumerate(text_lines):
        draw.text((640, 580 + i*20), content, font=font(17), fill="#172536")
    return png_bytes(canvas)
