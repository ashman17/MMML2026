"""Transparent synthetic map-reading checks, separate from MMSI evaluation."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

from idea3_consistency.mmsi_consistency import POST_PROMPT, extract
from .data import write_json
from .render import png_bytes, render
from .runner import image_part
from .state import empty_state


def prepare_calibration(out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new calibration directory")
    out.mkdir(parents=True, exist_ok=True)
    images = []
    for i in (1, 2):
        im = Image.new("RGB", (600, 440), "#e7edf5")
        d = ImageDraw.Draw(im)
        d.rectangle((270, 190, 330, 250), fill="#1064b0")
        d.text((24, 24), f"Synthetic view {i}: schematic reading test only", fill="black")
        images.append(png_bytes(im))
    cases = []
    for index, (position, heading, answer) in enumerate([
        ([-0.6, 0], 0, "A"), ([0.6, 0], 0, "B"), ([0, 0.6], 0, "C"),
        ([0, -0.6], 0, "D"), ([0, 0.6], 90, "A"), ([0, 0.6], -90, "B")], 1):
        state = empty_state()
        state["query_frame"] = "image_2"
        state["cameras"][1].update(position=[0, 0], heading_deg=heading, status="supported",
                                     supporting_images=["image_2"], evidence="Synthetic fixture definition.")
        state["entities"] = [{"id": "e1", "label": "blue block", "position": position,
                               "status": "supported", "supporting_images": ["image_1", "image_2"],
                               "evidence": "Synthetic fixture definition; read the schematic.",
                               "observations": [{"id": f"o{i}", "image_id": f"image_{i}", "point": [0.5, 0.5],
                                                 "bbox": None, "status": "supported"} for i in (1, 2)]}]
        state["correspondences"] = [{"from_observation": "o1", "to_observation": "o2", "status": "supported", "evidence": "Same synthetic block."}]
        question = "Using the schematic, in which direction is e1 relative to camera C2 and its facing arrow?\nOptions: A: Left, B: Right, C: Front, D: Behind"
        filename = f"case_{index}.png"
        (out / filename).write_bytes(render(images, state))
        write_json(out / f"case_{index}.json", state)
        cases.append({"id": index, "image": filename, "question": question, "answer": answer})
    write_json(out / "cases.json", {"purpose": "Synthetic map-reading checks; not MMSI or human validation", "cases": cases})
    return cases


def run_calibration(folder, backend):
    folder = Path(folder)
    synthetic = backend.metadata["backend"] == "mock"
    target = folder / ("mock_results.json" if synthetic else "qwen_results.json")
    if target.exists():
        raise ValueError("Calibration result already exists; preserve it and use a new directory")
    cases = json.loads((folder / "cases.json").read_text())["cases"]
    rows = []
    for case in cases:
        prompt = [{"role": "user", "content": [image_part((folder / case["image"]).read_bytes()),
                   {"type": "text", "text": case["question"] + POST_PROMPT}]}]
        try:
            output = backend.generate(prompt, 64, "answer")
            pred = extract(output["text"]) if output.get("finish_reason") != "length" else None
            rows.append({**case, "pred": pred, "correct": pred == case["answer"], "response": output})
        except Exception as exc:
            rows.append({**case, "pred": None, "correct": False, "error": str(exc)})
    result = {"synthetic_backend": backend.metadata["backend"] == "mock", "backend": backend.metadata,
              "correct": sum(r["correct"] for r in rows), "n": len(rows), "cases": rows}
    write_json(target, result)
    return result
