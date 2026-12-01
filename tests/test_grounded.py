import contextlib
import json
import os
import tempfile
import threading
import unittest
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import grounded as g
import workflow as wf

IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
SIZE = 56   # letterbox size used by the fake reconstruction


class FakeImage:
    size = (112, 56)   # width, height: letterboxed at scale 0.5 into 56 x 56, 14 px padding above and below


def fake_reconstruct(images):
    depth = [[2.0] * SIZE for _ in range(SIZE)]
    conf = [[1.0] * SIZE for _ in range(SIZE)]
    K = [[28.0, 0, 28.0], [0, 28.0, 28.0], [0, 0, 1]]
    return {"extrinsic": [IDENTITY] * len(images), "intrinsic": [K] * len(images),
            "depth": [depth] * len(images), "conf": [conf] * len(images), "size": SIZE}


def fake_detect(image, labels):
    boxes = {"chair": [0, 20, 30, 40], "table": [80, 20, 110, 40]}   # chair on the left, table on the right
    return [(boxes[g.canon(l)], 0.9, g.canon(l)) for l in labels if g.canon(l) in boxes]


class Mock(BaseHTTPRequestHandler):
    received = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.received.append(body)
        text = json.dumps(body)
        if "for a detector that will draw a box" in text:
            reply = json.dumps([{"image": 1, "label": "chair"}, {"image": 1, "label": "table"},
                                {"image": 2, "label": "chair"}, {"image": 2, "label": "lamp"}])
        elif "List every explicit spatial claim" in text:
            reply = json.dumps([{"type": "relation", "quote": "E1 chair is right of E2 table", "subject": "E1",
                                 "object": "E2", "relation": "right", "view": 1}])
        elif "has been eliminated" in text:
            reply = "P1: the chair is left of the table [grounding E1]\nI1: P1 implies B\nFinal answer: B"
        else:
            reply = ("P1: as seen from Image 1, E1 chair is right of E2 table [grounding E1]\n"
                     "I1: P1 implies A\nFinal answer: A")
        data = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class GroundedTests(unittest.TestCase):
    def test_box_point_unprojects_box_center(self):
        geom = g.letterbox_geometry(112, 56, size=SIZE)
        self.assertEqual(geom, (0.5, 0, 14, 56, 28))
        r = fake_reconstruct([None])
        point, n = g.box_point([0, 20, 30, 40], geom, r["depth"][0], r["conf"][0], r["intrinsic"][0], IDENTITY)
        self.assertGreater(n, 0)
        self.assertLess(point[0], 0)                     # left half of the image -> negative x
        self.assertAlmostEqual(point[2], 2.0)            # depth
        moved = [[1, 0, 0, -1], [0, 1, 0, 0], [0, 0, 1, 0]]   # camera 1 unit to the right of the world origin
        shifted, _ = g.box_point([0, 20, 30, 40], geom, r["depth"][0], r["conf"][0], r["intrinsic"][0], moved)
        self.assertAlmostEqual(shifted[0] - point[0], 1.0)

    def test_stitch_relations_and_checks(self):
        item = {"id": "7", "question": "Is the chair left of the table? Options: A: yes, B: no, C: maybe, D: never",
                "images": ["a", "b"]}
        record = g.ground_item(item, [{"image": 1, "label": "chair"}, {"image": 1, "label": "table"},
                                      {"image": 2, "label": "Chairs"}, {"image": 2, "label": "lamp"}],
                               fake_detect, fake_reconstruct, lambda p: FakeImage())
        self.assertEqual(record["missing"], [{"image": 2, "label": "lamp"}])
        entities = g.stitch(record)
        self.assertEqual([(e["eid"], g.canon(e["label"]), e["images"]) for e in entities],
                         [("E1", "chair", [1, 2]), ("E2", "table", [1])])          # chair merged across views
        th = {k: v for k, v in g.DEFAULTS.items()}
        args = (entities, record["extrinsic"], record["scene_scale"], th["rel_frac"], th["min_sep_frac"])
        claim = lambda rel, view=1: {"subject": "E1", "object": "E2", "relation": rel, "view": view}
        self.assertEqual(g.check_relation(claim("left"), *args), "supported")
        self.assertEqual(g.check_relation(claim("right"), *args), "contradicted")
        self.assertEqual(g.check_relation(claim("above"), *args), "uncertain")    # same height: no clear relation
        self.assertEqual(g.check_relation(claim("right", 0), *args), "uncertain")  # no camera viewpoint
        text = g.grounding_text(record, entities, item, th)
        self.assertIn("E1 chair: seen in images 1, 2", text)
        self.assertIn("As seen from Image 1: E1 chair is left of E2 table", text)
        self.assertIn("As seen from Image 2: E1 chair is left of E2 table", text)  # both named: every view
        self.assertEqual(g.coverage(item, record, [{"image": 1, "label": "chair"}, {"image": 1, "label": "table"}]), 1.0)
        wrong_record, wrong = g.wrong_geometry(record, entities, None, 0)
        self.assertEqual([e["point"] for e in wrong], [entities[1]["point"], entities[0]["point"]])
        self.assertEqual(g.check_relation(claim("right"), wrong, record["extrinsic"], record["scene_scale"],
                                          th["rel_frac"], th["min_sep_frac"]), "supported")

    def test_parsers(self):
        self.assertEqual(g.split_options("Where? Options: A: left, B: right, C: up, D: down")[1]["B"], "right")
        self.assertEqual(g.parse_objects('```json\n[{"image": 1, "label": "Chair"}, {"image": 1, "label": "chair"},'
                                         ' {"image": 3, "label": "x"}]\n```', 2), [{"image": 1, "label": "Chair"}])
        self.assertIsNone(g.parse_objects("no idea", 2))
        many = json.dumps([{"image": 1, "label": f"thing {n}"} for n in range(30)] + [{"image": 2, "label": "chair"}])
        capped = g.parse_objects(many, 2, "Where is the chair?", max_labels=20)
        self.assertEqual(len(capped), 20)
        self.assertIn({"image": 2, "label": "chair"}, capped)          # question-named objects are kept first
        self.assertEqual(capped[0], {"image": 1, "label": "thing 0"})  # otherwise original order
        self.assertEqual(g.wilson(0, 0), (None, None))
        lo, hi = g.wilson(5, 10)
        self.assertLess(lo, 0.5); self.assertGreater(hi, 0.5)
        tally = g.Running({"1": "A", "2": "B"})
        tally.add("1", "A")
        self.assertIn("running 1/2 = 50%", tally.add("2", None))
        self.assertTrue(g.is_structured("P1: a [image 1]\nI1: P1 implies b\nFinal answer: A"))
        self.assertFalse(g.is_structured("STRUCTURED: no\nP1: a\nI1: b"))
        self.assertTrue(g.mentioned("black chairs", "Where is the chair?"))
        self.assertFalse(g.mentioned("table", "Where is the chair?"))
        claims, dropped = g.parse_grounded_claims(json.dumps([
            {"type": "relation", "quote": "E1 is left of E2", "subject": "e1", "object": "E2", "relation": "left", "view": 1},
            {"type": "relation", "quote": "E1 is left of E9", "subject": "E1", "object": "E9", "relation": "left", "view": 1},
            {"type": "camera", "quote": "the camera turned right", "from": 1, "to": 2, "motion": "turn", "direction": "right"},
            {"type": "relation", "quote": "not in the trace", "subject": "E1", "object": "E2", "relation": "left", "view": 1}]),
            "E1 is left of E2, and the camera turned right. E1 is left of E9.", 2, {"E1", "E2"})
        self.assertEqual([c["type"] for c in claims], ["relation", "camera"])
        self.assertEqual(dropped, 2)
        self.assertLess(g.mcnemar([False] * 10, [True] * 10), 0.01)
        self.assertEqual(g.mcnemar([True] * 10 + [False] * 10, [False] * 10 + [True] * 10), 1.0)
        self.assertEqual(g.mcnemar([True, False], [True, False]), 1.0)
        self.assertEqual(g.auroc([0.9, 0.1], [True, False]), 1.0)

    def test_pipeline_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, runs, reports = (Path(tmp) / p for p in ("data", "runs", "reports"))
            (data / "images").mkdir(parents=True)
            for name in ("1_0.jpg", "1_1.jpg"):
                (data / "images" / name).write_bytes(b"\xff\xd8\xff\xd9")
            question = "Is the chair left of the table? Options: A: no, B: yes, C: maybe, D: never"
            wf.write_jsonl(data / "items.jsonl", [{"id": "1", "question_type": "cat", "question": question,
                                                   "images": ["images/1_0.jpg", "images/1_1.jpg"]}])
            wf.write_jsonl(data / "keys.jsonl", [{"id": "1", "answer": "B"}])
            server = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{server.server_port}/v1"
            llm = dict(provider="compatible", model="m", base_url=url, timeout=5, retries=0, ids="all", limit=None,
                       force=False, seed=0, **g.DEFAULTS)
            try:
                with patch.object(wf, "DATA", data), patch.object(wf, "RUNS", runs), patch.object(wf, "REPORTS", reports), \
                        patch.object(g, "load_models", lambda args: (fake_detect, fake_reconstruct, lambda p: FakeImage())), \
                        contextlib.redirect_stdout(open(os.devnull, "w")):
                    g.objects(Namespace(**llm, per_image=8, max_tokens=256, max_labels=20, repetition_penalty=1.15))
                    objects_call = [b for b in Mock.received if "for a detector" in json.dumps(b)][-1]
                    self.assertEqual(objects_call["repetition_penalty"], 1.15)
                    self.assertIn("at most 20 entries", json.dumps(objects_call))
                    g.ground(Namespace(**{k: llm[k] for k in ("ids", "limit", "force")}))
                    self.assertTrue((data / "grounded" / g.GROUND_VERSION / "1.json").exists())
                    g.reason(Namespace(**llm, conditions=["g_cot", "g_struct"], max_tokens=256))
                    prompt = [b for b in Mock.received if "Write your reasoning as an argument" in json.dumps(b)][-1]
                    self.assertIn("E1 chair", json.dumps(prompt))
                    self.assertIn("image_url", json.dumps(prompt))
                    g.verify(Namespace(**llm, source="g_struct", wrong_geometry=False, max_rounds=2, max_tokens=256,
                                       extract_tokens=256))
                    extract = [b for b in Mock.received if "List every explicit spatial claim" in json.dumps(b)][0]
                    self.assertNotIn("position (", json.dumps(extract))   # the extractor never sees the geometry
                    record = wf.read_jsonl(wf.run_path("compatible", "m", "g_struct_verified"))[-1]
                    self.assertEqual((record["first_answer"], record["parsed_answer"]), ("A", "B"))
                    self.assertEqual(record["rounds"][0]["verdict"], "inconsistent")
                    self.assertEqual(record["rounds"][0]["eliminated"], "A")
                    self.assertEqual(record["rounds"][1]["verdict"], "no_claims")   # quote not in the new trace
                    g.report(Namespace(**llm))
                    summary = json.loads(next(reports.glob("grounded_*.json")).read_text())
                    self.assertEqual(summary["rows"]["all"]["g_struct"]["accuracy"], 0.0)
                    self.assertEqual(summary["rows"]["all"]["g_struct_verified"]["accuracy"], 1.0)
                    self.assertEqual(summary["elimination"]["wrong_to_right"], 1)
                    self.assertEqual(summary["n_grounded_ok"], 1)
                    g.progress(Namespace(**llm))
                    progress = json.loads(next(reports.glob("progress_*.json")).read_text())
                    self.assertEqual(progress["conditions"]["g_struct"]["accuracy"], 0.0)
                    self.assertEqual(progress["conditions"]["g_struct_verified"]["accuracy"], 1.0)
                    self.assertEqual(progress["stages"], {"objects_done": 1, "objects_unparsed": 0, "grounded": 1})
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
