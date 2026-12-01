import contextlib
import json
import math
import os
import sys
import tempfile
import threading
import unittest
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import workflow


class MockHandler(BaseHTTPRequestHandler):
    received = []

    def do_GET(self):
        data = json.dumps({"data": [{"id": "vision-model"}, {"id": "text-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.received.append((self.path, body))
        if self.path.endswith("/responses"):
            result = {"id": "openai-test", "output": [{"content": [{"type": "output_text", "text": "Evidence. Final answer: B"}]}]}
        elif ":generateContent" in self.path:
            result = {"responseId": "gemini-test", "candidates": [{"content": {"parts": [{"text": "Evidence. Final answer: B"}]}}]}
        elif "makes no explicit claim about the camera" in json.dumps(body):
            claims = [{"quote": "The camera turned left", "from": 1, "to": 2, "motion": "turn", "direction": "left"},
                      {"quote": "walked backward", "from": 1, "to": 2, "motion": "move", "direction": "backward"}]
            result = {"id": "extract-test", "choices": [{"message": {"content": "```json\n" + json.dumps(claims) + "\n```"}}]}
        elif "Reasoning trace:" in json.dumps(body):
            result = {"id": "judge-test", "choices": [{"message": {"content": "The trace says left; geometry says right.\nInconsistent: True"}}]}
        else:
            result = {"id": "qwen-test", "choices": [{"message": {"content": "Evidence. Final answer: B"}}]}
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class WorkflowTests(unittest.TestCase):
    def test_answer_parser_does_not_guess_from_rationale(self):
        self.assertEqual(workflow.parse_answer("A is tempting.\nFinal answer: C"), "C")
        self.assertIsNone(workflow.parse_answer("A is tempting, but I am uncertain."))

    def test_provider_payloads_and_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, runs = Path(tmp) / "data", Path(tmp) / "runs"
            (data / "images").mkdir(parents=True)
            (data / "images/1_0.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            workflow.write_jsonl(data / "items.jsonl", [{"id": "1", "question": "Which? Options: A: no, B: yes, C: no, D: no", "images": ["images/1_0.jpg"]}])
            (data / "sample.json").write_text(json.dumps({"ids": ["1"]}))
            (data / "provenance.json").write_text(json.dumps({"sha256": "test"}))
            server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.object(workflow, "DATA", data), patch.object(workflow, "RUNS", runs), patch.dict(os.environ, {"MMML_OPENAI_API_KEY": "test", "MMML_GEMINI_API_KEY": "test", "MMML_LITELLM_API_KEY": "test"}):
                    base = f"http://127.0.0.1:{server.server_port}/v1"
                    workflow.gateway_models(Namespace(base_url=base))
                    for provider in ("openai", "gemini", "litellm", "compatible"):
                        for condition in ("images",):
                            args = Namespace(provider=provider, model="test-model", base_url=base,
                                condition=condition, ids="sample", temperature=None, max_tokens=128, timeout=5,
                                retries=0, delay=0, limit=None, force=False)
                            workflow.model_run(args)
                            record = workflow.read_jsonl(workflow.run_path(provider, "test-model", condition))[0]
                            self.assertEqual(record["parsed_answer"], "B")
                            self.assertEqual(record["prompt_version"], workflow.PROMPT_VERSION)
                            self.assertIn("using the supplied images", record["prompt"])
                            sent = MockHandler.received[-1][1]
                            if provider == "gemini":
                                content = sent["contents"][0]["parts"]
                                image_count = sum("inline_data" in x for x in content)
                            elif provider == "openai":
                                content = sent["input"][0]["content"]
                                image_count = sum(x["type"] == "input_image" for x in content)
                            else:
                                content = sent["messages"][0]["content"]
                                image_count = sum(x["type"] == "image_url" for x in content)
                                if provider == "litellm":
                                    self.assertNotIn("temperature", sent)
                            self.assertEqual(image_count, 1)
                            self.assertTrue(any(x.get("text") == "Image 1:" for x in content))
            finally:
                server.shutdown()
                server.server_close()

    def test_camera_hints_use_image1_frame(self):
        # Camera 2 sits 1 right and 2 forward of camera 1, looking along camera 1's +x (turned right 90°).
        R = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
        t = [2, 0, -1]
        identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
        line = workflow.camera_hint_lines([identity, [R[k] + [t[k]] for k in range(3)]])[0]
        self.assertIn("1.00 right", line)
        self.assertIn("2.00 forward", line)
        self.assertIn("turned 90° right", line)
        self.assertIn("tilted 0° up", line)
        # Camera looking slightly up (forward has negative y in OpenCV) and left.
        pitch = math.radians(20)
        R_up = [[1, 0, 0], [0, math.cos(pitch), math.sin(pitch)], [0, -math.sin(pitch), math.cos(pitch)]]
        line = workflow.camera_hint_lines([identity, [row + [0] for row in R_up]])[0]
        self.assertIn("tilted 20° up", line)

    def test_vggt_condition_adds_hints_and_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, runs, reports = (Path(tmp) / p for p in ("data", "runs", "reports"))
            (data / "images").mkdir(parents=True)
            (data / "vggt").mkdir()
            for n in range(2):
                (data / f"images/1_{n}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            workflow.write_jsonl(data / "items.jsonl", [{"id": "1", "question_type": "cat", "question": "Which?",
                                                        "images": ["images/1_0.jpg", "images/1_1.jpg"]}])
            workflow.write_jsonl(data / "keys.jsonl", [{"id": "1", "answer": "B", "thought": ""}])
            (data / "provenance.json").write_text(json.dumps({"sha256": "test"}))
            identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
            (data / "vggt/1.json").write_text(json.dumps({"extrinsic": [identity, [[1, 0, 0, -1], [0, 1, 0, 0], [0, 0, 1, 0]]]}))
            server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                with patch.object(workflow, "DATA", data), patch.object(workflow, "RUNS", runs), patch.object(workflow, "REPORTS", reports):
                    for condition in workflow.CONDITIONS:
                        workflow.model_run(Namespace(provider="compatible", model="test-model",
                            base_url=f"http://127.0.0.1:{server.server_port}/v1", condition=condition, ids="all",
                            temperature=None, max_tokens=128, timeout=5, retries=0, delay=0, limit=None, force=False))
                    record = workflow.read_jsonl(workflow.run_path("compatible", "test-model", "images_vggt"))[0]
                    self.assertIn("Image 2 camera relative to Image 1 camera: moved 1.00 right", record["prompt"])
                    self.assertEqual(record["prompt_version"], workflow.prompt_version("images_vggt"))
                    baseline = workflow.read_jsonl(workflow.run_path("compatible", "test-model", "images"))[0]
                    self.assertNotIn("camera geometry", baseline["prompt"])
                    workflow.score(Namespace(provider="compatible", model="test-model", ids="all",
                                             conditions=list(workflow.CONDITIONS)))
                    summary = json.loads((reports / "score_test-model_all.json").read_text())
                    self.assertEqual(summary["accuracy"]["overall"]["images_vggt"], 1)
                    self.assertEqual(summary["accuracy"]["cat"]["n"], 1)
            finally:
                server.shutdown()
                server.server_close()

    def test_vggt_writes_batches_and_hints_read_them(self):
        class FakeTensor:
            def __init__(self, data):
                self.data = data
                self.shape = (len(data), 3, 518, 518)
            def __getitem__(self, i):
                return FakeTensor(self.data[i])
            def to(self, *args):
                return self
            float = cpu = to
            def flatten(self, dim):
                return self
            def median(self, dim):
                return Namespace(values=FakeTensor([0.5] * len(self.data)))
            def tolist(self):
                return self.data

        identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
        fake_model = Namespace(to=lambda device: Namespace(eval=lambda: lambda images: {
            "pose_enc": images, "depth_conf": FakeTensor([[1] * len(images.data)])}))
        modules = {
            "torch": Namespace(cuda=Namespace(is_available=lambda: False), no_grad=contextlib.nullcontext,
                               autocast=lambda **kw: contextlib.nullcontext(), bfloat16="bf16", float16="fp16"),
            "vggt": Namespace(), "vggt.models": Namespace(), "vggt.utils": Namespace(),
            "vggt.models.vggt": Namespace(VGGT=Namespace(from_pretrained=lambda name: fake_model)),
            "vggt.utils.load_fn": Namespace(load_and_preprocess_images=lambda paths: FakeTensor([0] * len(paths))),
            "vggt.utils.pose_enc": Namespace(pose_encoding_to_extri_intri=lambda enc, hw: (
                FakeTensor([[identity] * len(enc.data)]), FakeTensor([[identity] * len(enc.data)]))),
        }
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir()
            workflow.write_jsonl(data / "items.jsonl", [{"id": str(i), "images": [f"images/{i}_0.jpg", f"images/{i}_1.jpg"]}
                                                        for i in range(3)])
            with patch.object(workflow, "DATA", data), patch.dict(sys.modules, modules):
                args = Namespace(ids="all", model="fake", limit=None, batch_size=2, force=False)
                workflow.vggt_run(args)
                bundles = sorted(p.name for p in (data / "vggt/batches").glob("*.jsonl"))
                self.assertEqual(bundles, ["all_batch_001.jsonl", "all_batch_002.jsonl"])
                self.assertEqual([r["id"] for r in workflow.read_jsonl(data / "vggt/batches/all_batch_001.jsonl")], ["0", "1"])
                # A downloaded bundle alone is enough to build hints.
                for p in (data / "vggt").glob("*.json"):
                    p.unlink()
                self.assertIn("Image 2 camera relative to Image 1 camera: moved 0.00 right", workflow.vggt_hint_block("2"))
                workflow.vggt_run(args)  # completed batches are skipped, not recomputed
                self.assertFalse(list((data / "vggt").glob("*.json")))

    @staticmethod
    def _cameras(world_poses, ref, scale=1.0):
        """World-to-camera extrinsics for camera poses (yaw degrees, center), with camera `ref` as the world frame."""
        def rot(yaw):
            c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            return [[c, 0, -s], [0, 1, 0], [s, 0, c]]
        def mul(A, B):
            return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        def apply(R, v):
            return [sum(R[i][k] * v[k] for k in range(3)) for i in range(3)]
        Rr, cr = rot(world_poses[ref][0]), world_poses[ref][1]
        out = []
        for yaw, c in world_poses:
            R = mul(rot(yaw), [list(r) for r in zip(*Rr)])   # R_k R_ref^T
            center = [scale * x for x in apply(Rr, [a - b for a, b in zip(c, cr)])]
            t = [-x for x in apply(R, center)]
            out.append([R[i] + [t[i]] for i in range(3)])
        return out

    def test_pose_consistency_ignores_reference_frame_and_scale(self):
        poses = [(0, [0, 0, 0]), (30, [1, 0, 0.5]), (-20, [0.3, 0, 2])]
        images = ["a", "b", "c"]
        forward = {"id": "1", "images": images, "extrinsic": self._cameras(poses, 0)}
        reverse = {"id": "1", "images": images[::-1], "extrinsic": self._cameras(poses[::-1], 0, scale=3.0)}
        rot, trans = workflow.pose_consistency(forward, reverse)
        self.assertLess(rot, 1e-6)
        self.assertLess(trans, 1e-4)
        bad = [(0, [0, 0, 0]), (50, [1, 0, 0.5]), (-20, [0.3, 0, 2])]   # second camera turned 20 deg more
        rot, _ = workflow.pose_consistency(forward, {"id": "1", "images": images[::-1],
                                                     "extrinsic": self._cameras(bad[::-1], 0)})
        self.assertAlmostEqual(rot, 20, places=4)
        # A pure rotation has no translation direction to compare.
        still = [(0, [0, 0, 0]), (40, [0, 0, 0])]
        _, trans = workflow.pose_consistency({"id": "2", "images": ["a", "b"], "extrinsic": self._cameras(still, 0)},
                                             {"id": "2", "images": ["b", "a"], "extrinsic": self._cameras(still[::-1], 0)})
        self.assertIsNone(trans)

    def test_subset_filters_and_feeds_ids(self):
        cam, obj = workflow.CAMERA_CATEGORIES[0], "Attribute (Appr.)"
        good = self._cameras([(0, [0, 0, 0]), (30, [1, 0, 0])], 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, subsets = root / "data", root / "protocol" / "subsets"
            (data / "vggt").mkdir(parents=True)
            (data / "vggt_rev").mkdir()
            types = {"0": cam, "1": cam, "2": cam, "3": obj, "4": cam}
            workflow.write_jsonl(data / "items.jsonl", [{"id": i, "question_type": t, "images": [f"{i}a", f"{i}b"]}
                                                        for i, t in types.items()])
            split = root / "split.json"
            split.write_text(json.dumps({"explore": [0, 1, 3], "confirm": [2, 4]}))
            blind = root / "blind.csv"
            blind.write_text("id,all_correct\n0,False\n1,True\n2,False\n3,False\n4,False\n")
            for i in types:
                (data / "vggt" / f"{i}.json").write_text(json.dumps({"id": i, "images": [f"{i}a", f"{i}b"], "extrinsic": good}))
                rev = self._cameras([(30 if i != "4" else 60, [1, 0, 0]), (0, [0, 0, 0])], 0)  # item 4: poses disagree
                (data / "vggt_rev" / f"{i}.json").write_text(json.dumps({"id": i, "images": [f"{i}b", f"{i}a"], "extrinsic": rev}))
            with patch.object(workflow, "DATA", data), patch.object(workflow, "ROOT", root), \
                    patch.object(workflow, "SUBSETS", subsets), patch.object(workflow, "TEAM_SPLIT", split), \
                    contextlib.redirect_stdout(open(os.devnull, "w")):
                workflow.subset(Namespace(name="t", categories=[cam], blind_csv=str(blind), max_rotation_deg=10.0,
                                          max_translation_deg=45.0, min_baseline=0.05, force=False))
                record = json.loads((subsets / "t.json").read_text(encoding="utf-8"))
                self.assertEqual((record["dev"], record["test"]), (["0"], ["2"]))
                self.assertEqual(record["excluded"], {"1": "text_only_correct_all_rotations", "4": "vggt_pose_inconsistent"})
                self.assertEqual(workflow.select_ids("subset:t:dev", []), ["0"])
                self.assertEqual(workflow.select_ids("subset:t", []), ["0", "2"])
                with self.assertRaises(SystemExit):   # frozen unless forced
                    workflow.subset(Namespace(name="t", categories=[cam], blind_csv=None, max_rotation_deg=10.0,
                                              max_translation_deg=45.0, min_baseline=0.05, force=False))
        self.assertEqual(workflow.ids_arg("subset:camgeo-v1:test"), "subset:camgeo-v1:test")
        with self.assertRaises(Exception):
            workflow.ids_arg("subset:../x")

    def test_verdict_parser(self):
        self.assertTrue(workflow.parse_verdict("Turned left vs right.\nInconsistent: True"))
        self.assertFalse(workflow.parse_verdict("Consistent.\n**Inconsistent:** False"))
        self.assertFalse(workflow.parse_verdict("Inconsistent: True? No.\nInconsistent: false"))
        self.assertIsNone(workflow.parse_verdict("I cannot tell."))

    def test_judge_sees_only_trace_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, runs, reports = (Path(tmp) / p for p in ("data", "runs", "reports"))
            (data / "vggt").mkdir(parents=True)
            workflow.write_jsonl(data / "items.jsonl", [
                {"id": "1", "question_type": "cat", "question": "SECRET QUESTION? Options: A: x, B: y", "images": ["images/1_0.jpg", "images/1_1.jpg"]},
                {"id": "2", "question_type": "cat", "question": "No VGGT for this one", "images": ["images/2_0.jpg"]}])
            workflow.write_jsonl(data / "keys.jsonl", [{"id": "1", "answer": "B", "thought": ""}, {"id": "2", "answer": "A", "thought": ""}])
            identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
            (data / "vggt/1.json").write_text(json.dumps({"extrinsic": [identity, [[1, 0, 0, -1], [0, 1, 0, 0], [0, 0, 1, 0]]]}))
            server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                with patch.object(workflow, "DATA", data), patch.object(workflow, "RUNS", runs), patch.object(workflow, "REPORTS", reports):
                    workflow.write_jsonl(workflow.run_path("compatible", "test-model", "images"), [
                        {"id": i, "prompt_version": workflow.PROMPT_VERSION, "error": None, "parsed_answer": "B",
                         "raw_output": "The camera turned left. Final answer: B"} for i in ("1", "2")])
                    workflow.judge(Namespace(provider="compatible", model="test-model", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                             source_provider=None, source_model=None, source_condition="images", ids="all",
                                             max_tokens=64, timeout=5, retries=0, limit=None, force=False))
                    records = workflow.read_jsonl(workflow.run_path("compatible", "test-model", "judge_images"))
                    self.assertEqual([r["id"] for r in records], ["1"])  # item without VGGT output is skipped
                    self.assertTrue(records[0]["inconsistent"])
                    prompt = MockHandler.received[-1][1]["messages"][0]["content"]
                    self.assertIn("The camera turned left.", prompt)
                    self.assertIn("moved 1.00 right", prompt)
                    self.assertNotIn("SECRET QUESTION", prompt)
                    self.assertNotIn("image_url", json.dumps(MockHandler.received[-1][1]))
                    summary = json.loads((reports / "judge_test-model_images_all.json").read_text())
                    self.assertEqual(summary["by_category"]["overall"]["inconsistent_rate"], 1)
                    self.assertEqual(summary["by_category"]["overall"]["accuracy_when_inconsistent"], 1)
                    self.assertEqual(summary["by_category"]["overall"]["confusion"],
                                     {"inconsistent": {"correct": 1, "wrong": 0}, "consistent": {"correct": 0, "wrong": 0},
                                      "unparsed": {"correct": 0, "wrong": 0}})
                    self.assertEqual(summary["flag_as_error_detector"], {"precision": 0.0, "recall": None})
            finally:
                server.shutdown()
                server.server_close()

    def test_parse_claims_keeps_only_quoted_valid_claims(self):
        trace = 'From Image 1 to Image 2 the camera **turned right**, then "moved forward".'
        raw = ("Here you go:\n```json\n" + json.dumps([
            {"quote": "the camera turned right", "from": 1, "to": 2, "motion": "turn", "direction": "right"},
            {"quote": "moved forward", "from": 1, "to": 2, "motion": "move", "direction": "forward"},
            {"quote": "the camera tilted up", "from": 1, "to": 2, "motion": "tilt", "direction": "up"},     # not in trace
            {"quote": "moved forward", "from": 1, "to": 3, "motion": "move", "direction": "forward"},     # no image 3
            {"quote": "turned right", "from": 1, "to": 2, "motion": "turn", "direction": "forward"},      # bad pair
            {"quote": "turned right", "from": 1}]) + "\n```")
        claims, dropped = workflow.parse_claims(raw, trace, 2)
        self.assertEqual([(c["motion"], c["direction"]) for c in claims], [("turn", "right"), ("move", "forward")])
        self.assertEqual(dropped, 4)
        self.assertEqual(workflow.parse_claims("[]", trace, 2), ([], 0))
        self.assertEqual(workflow.parse_claims("I cannot tell.", trace, 2), (None, 0))

    def test_claim_checks_use_dead_zones_and_turn_move_ambiguity(self):
        th = {"rot_deg": 5.0, "trans_frac": 0.3, "min_baseline": 0.05}
        claim = lambda motion, direction, a=1, b=2: {"quote": "q", "from": a, "to": b, "motion": motion, "direction": direction}
        turned_right = self._cameras([(0, [0, 0, 0]), (30, [0, 0, 0.01])], 0)
        self.assertEqual(workflow.check_claim(claim("turn", "right"), turned_right, **th), "supported")
        self.assertEqual(workflow.check_claim(claim("turn", "left"), turned_right, **th), "contradicted")
        self.assertEqual(workflow.check_claim(claim("turn", "left", 2, 1), turned_right, **th), "supported")
        self.assertEqual(workflow.check_claim(claim("move", "forward"), turned_right, **th), "uncertain")  # tiny baseline
        wobble = self._cameras([(0, [0, 0, 0]), (2, [0, 0, 1])], 0)
        self.assertEqual(workflow.check_claim(claim("turn", "left"), wobble, **th), "uncertain")
        self.assertEqual(workflow.check_claim(claim("turn", "left"), wobble, rot_deg=0, trans_frac=0, min_baseline=0), "contradicted")
        self.assertEqual(workflow.check_claim(claim("move", "forward"), wobble, **th), "supported")
        self.assertEqual(workflow.check_claim(claim("move", "backward"), wobble, **th), "contradicted")
        self.assertEqual(workflow.check_claim(claim("move", "left"), wobble, **th), "uncertain")   # off the main axis
        # Turned left while sliding right: "moved left" probably describes the pan, so it is not a contradiction.
        pan = self._cameras([(0, [0, 0, 0]), (-30, [1, 0, 0])], 0)
        self.assertEqual(workflow.check_claim(claim("move", "left"), pan, **th), "uncertain")
        self.assertEqual(workflow.check_claim(claim("move", "right"), pan, **th), "supported")
        self.assertEqual(workflow.item_verdict([claim("turn", "right"), claim("turn", "left")], turned_right, **th), "inconsistent")
        self.assertEqual(workflow.item_verdict([claim("move", "forward")], turned_right, **th), "uncertain")
        self.assertEqual(workflow.item_verdict([], turned_right, **th), "no_claims")
        self.assertEqual(workflow.item_verdict(None, turned_right, **th), "unparsed")

    def test_judge2_extracts_without_geometry_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, runs, reports = (Path(tmp) / p for p in ("data", "runs", "reports"))
            (data / "vggt").mkdir(parents=True)
            workflow.write_jsonl(data / "items.jsonl", [
                {"id": i, "question_type": "cat", "question": "SECRET QUESTION? Options: A: x, B: y",
                 "images": [f"images/{i}_0.jpg", f"images/{i}_1.jpg"]} for i in ("1", "2")])
            workflow.write_jsonl(data / "keys.jsonl", [{"id": "1", "answer": "A", "thought": ""}, {"id": "2", "answer": "B", "thought": ""}])
            right = self._cameras([(0, [0, 0, 0]), (30, [1, 0, 0])], 0)
            for i in ("1", "2"):
                (data / f"vggt/{i}.json").write_text(json.dumps({"id": i, "extrinsic": right}))
            server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                with patch.object(workflow, "DATA", data), patch.object(workflow, "RUNS", runs), \
                        patch.object(workflow, "REPORTS", reports), contextlib.redirect_stdout(open(os.devnull, "w")):
                    workflow.write_jsonl(workflow.run_path("compatible", "m", "images_vggt"), [
                        {"id": "1", "prompt_version": workflow.prompt_version("images_vggt"), "error": None, "parsed_answer": "B",
                         "raw_output": "The camera turned left. Final answer: B"},
                        {"id": "2", "prompt_version": workflow.prompt_version("images_vggt"), "error": None, "parsed_answer": "B",
                         "raw_output": "Nothing about the camera. Final answer: B"}])
                    args = Namespace(provider="compatible", model="m", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                     source_provider=None, source_model=None, source_condition="images_vggt", ids="all",
                                     max_tokens=64, timeout=5, retries=0, limit=None, force=False, report_only=False,
                                     rot_deg=5.0, trans_frac=0.3, min_baseline=0.05, jitter_deg=2.0, jitter_trans=0.02,
                                     jitter_draws=3, seed=0)
                    workflow.judge2(args)
                    prompt = MockHandler.received[-1][1]["messages"][0]["content"]
                    self.assertNotIn("SECRET QUESTION", prompt)
                    self.assertNotIn("moved", prompt.split("Reasoning:")[1])   # no geometry in the extraction prompt
                    records = {r["id"]: r for r in workflow.read_jsonl(workflow.run_path("compatible", "m", "judge2_images_vggt"))}
                    self.assertEqual(len(records["1"]["claims"]), 1)          # invented "walked backward" dropped
                    self.assertEqual(records["2"]["claims"], [])              # its quote isn't in this trace
                    summary = json.loads((reports / "judge2_m_images_vggt_all.json").read_text())
                    self.assertEqual(summary["overall"]["verdicts"], {"inconsistent": 1, "no_claims": 1})
                    self.assertEqual(summary["overall"]["precision"], 1.0)    # the flagged answer (item 1) is wrong
                    self.assertIn("wrong_geometry", summary)
                    self.assertEqual(summary["jitter"]["verdict_flip_rate"]["dead_zone"], 0.0)
                    n_calls = len(MockHandler.received)
                    workflow.judge2(Namespace(**{**vars(args), "report_only": True, "rot_deg": 45.0}))
                    self.assertEqual(len(MockHandler.received), n_calls)       # report-only makes no requests
                    summary = json.loads((reports / "judge2_m_images_vggt_all.json").read_text())
                    self.assertEqual(summary["overall"]["verdicts"], {"uncertain": 1, "no_claims": 1})
            finally:
                server.shutdown()
                server.server_close()

    def test_report_with_humans_before_model_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, runs, reports = (Path(tmp) / p for p in ("data", "runs", "reports"))
            data.mkdir()
            workflow.write_jsonl(data / "items.jsonl", [{"id": "1", "question_type": "test", "difficulty": "easy", "question": "Which?", "images": []}])
            workflow.write_jsonl(data / "keys.jsonl", [{"id": "1", "answer": "A", "thought": ""}])
            (data / "sample.json").write_text(json.dumps({"ids": ["1"], "sets": {"A": ["1"], "B": []}}))
            with patch.object(workflow, "DATA", data), patch.object(workflow, "RUNS", runs), patch.object(workflow, "REPORTS", reports):
                with workflow.db_connect() as conn:
                    conn.execute("INSERT INTO answers VALUES (?,?,?,?,?,?,?,?)", ("R1", "1", "A", 3, 10, "", "", 0))
                    conn.execute("INSERT INTO answers VALUES (?,?,?,?,?,?,?,?)", ("R2", "1", "A", 4, 11, "", "", 0))
                workflow.report(Namespace(provider="compatible", model="test-model"))
                summary = json.loads((reports / "summary.json").read_text())
                self.assertEqual(summary["overall"]["human_accuracy"], 1)
                self.assertEqual(summary["categories"]["test"]["human_correct_model_wrong_n"], 0)
                self.assertEqual(summary["sets"]["A"]["n"], 1)

    def test_sample_balances_difficulty_and_reviewer_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            items = [{"id": f"{cat}-{difficulty}-{n}", "question_type": cat,
                      "difficulty": difficulty} for cat in ("first", "second")
                     for difficulty in workflow.DIFFICULTIES for n in range(4)]
            workflow.write_jsonl(data / "items.jsonl", items)
            with patch.object(workflow, "DATA", data), patch.object(workflow, "ROOT", root):
                workflow.sample(Namespace(seed=777, reviewers=["R1", "R2", "R3", "R4"], force=False))
                sample = json.loads((data / "sample.json").read_text())
                self.assertEqual((root / "protocol/sample.json").read_bytes(), (data / "sample.json").read_bytes())
                self.assertEqual(len(sample["ids"]), 12)
                self.assertEqual(len(set(sample["ids"])), 12)
                lookup = {item["id"]: item for item in items}
                for set_name, reviewers in (("A", ["R1", "R2"]), ("B", ["R3", "R4"])):
                    self.assertEqual(len(sample["sets"][set_name]), 6)
                    for cat in ("first", "second"):
                        for difficulty in workflow.DIFFICULTIES:
                            matches = [item_id for item_id in sample["sets"][set_name]
                                       if lookup[item_id]["question_type"] == cat and lookup[item_id]["difficulty"] == difficulty]
                            self.assertEqual(len(matches), 1)
                            self.assertEqual(sample["assignments"][matches[0]], reviewers)

    def test_review_export_import_matches_fixed_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir()
            sample = {"reviewers": ["R1", "R2", "R3", "R4"], "assignments": {"1": ["R1", "R2"]}, "ids": ["1"]}
            (data / "sample.json").write_text(json.dumps(sample))
            out = Path(tmp) / "R1.json"
            with patch.object(workflow, "DATA", data):
                with workflow.db_connect() as conn:
                    conn.execute("INSERT INTO answers VALUES (?,?,?,?,?,?,?,?)", ("R1", "1", "B", 3, 10, "1", "note", 0))
                workflow.export_review(Namespace(reviewer="R1", out=str(out), force=False))
                with workflow.db_connect() as conn:
                    conn.execute("DELETE FROM answers")
                workflow.import_review(Namespace(path=str(out)))
                workflow.import_review(Namespace(path=str(out)))
                with workflow.db_connect() as conn:
                    self.assertEqual(conn.execute("SELECT answer FROM answers WHERE reviewer='R1'").fetchone()[0], "B")


if __name__ == "__main__":
    unittest.main()
