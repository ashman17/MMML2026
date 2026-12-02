"""Protocol tests use synthetic data and synthetic reviewer attestations only."""
import copy
import csv
import json
import sys
import types
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from idea4_visual_reasoning import analysis, data, runner
from idea4_visual_reasoning.backends import MockBackend


def test_api_backend_budgets_metadata_and_safe_errors(monkeypatch):
    from idea4_visual_reasoning.backends import APIBackend
    import openai
    seen = []
    def create(**kwargs):
        seen.append(kwargs)
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="A"), finish_reason="stop")],
            usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=1),
            model="served-model", id="response-test", system_fingerprint="fp-test")
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)), close=lambda: None)
    monkeypatch.setenv("LITELLM_API_KEY", "TEST_SECRET")
    def factory(**kwargs):
        assert kwargs["max_retries"] == 0
        assert kwargs["timeout"] == 12
        return client
    monkeypatch.setattr(openai, "OpenAI", factory)
    backend = APIBackend("test-model", "https://example.invalid", timeout=12)
    first = backend.generate([], 2048, "state")
    backend.generate([], 64, "answer")
    assert [s["max_tokens"] for s in seen] == [2048, 64]
    assert all(s["temperature"] == 0 and s["seed"] == 0 for s in seen)
    assert first["served_model"] == "served-model" and first["input_tokens"] == 100
    assert "TEST_SECRET" not in json.dumps(backend.metadata)
    def fail(**kwargs):
        raise ValueError("TEST_SECRET")
    client.chat.completions.create = fail
    with pytest.raises(RuntimeError) as error:
        backend.generate([], 64, "answer")
    assert "TEST_SECRET" not in str(error.value)
from idea4_visual_reasoning.render import decode_image, png_bytes, projected, render, SIZE
from idea4_visual_reasoning.state import canonical, digest, empty_state, parse_state, validate_state


@pytest.fixture
def state():
    s = empty_state()
    s["query_frame"] = "image_2"
    s["entities"] = [{"id": "e1", "label": "box", "position": [0.5, 0.2], "status": "tentative",
                      "supporting_images": ["image_1", "image_2"], "evidence": "Same distinctive box, uncertain pose.",
                      "observations": [
                          {"id": "o1", "image_id": "image_1", "point": None, "bbox": [0.1, 0.2, 0.4, 0.5], "status": "supported"},
                          {"id": "o2", "image_id": "image_2", "point": [0.6, 0.4], "bbox": None, "status": "tentative"}]}]
    s["correspondences"] = [{"from_observation": "o1", "to_observation": "o2", "status": "tentative", "evidence": "Same box appearance."}]
    return s


@pytest.fixture
def images():
    return [png_bytes(Image.new("RGB", (320, 200), color)) for color in ("#eeeecc", "#ccdddd")]


@pytest.fixture
def packet(tmp_path):
    rows = []
    categories = list(data.CATEGORY_MAP)[:3]
    for i in range(12):
        rows.append({"id": i, "question_type": categories[i % 3],
                     "question": "Where is the box relative to you in Image 2?\nOptions: A: Left, B: Right, C: Front, D: Behind",
                     "answer": "ABCD"[i % 4], "thought": "GOLD_REASONING_SENTINEL",
                     "images": [{"bytes": png_bytes(Image.new("RGB", (80, 60), (i*12, j*80, 120))), "path": None} for j in (1, 2)]})
    dataset = tmp_path / "data.parquet"
    pq.write_table(pa.Table.from_pylist(rows), dataset)
    split = tmp_path / "split.json"
    pin = tmp_path / "pin.json"
    data.write_json(split, {"explore": list(range(6)), "confirm": list(range(6, 12))})
    data.write_json(pin, {"parquet": {"sha256": data.sha256_file(dataset)}})
    out = tmp_path / "packet"
    data.prepare(dataset, split, pin, out)
    return out, dataset


def approve_screening(packet):
    path = packet / "screening.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows({**r, "decision": "include", "reviewer": "SYNTHETIC_TEST_REVIEWER", "reason": "Synthetic fixture."} for r in rows)
    return data.freeze(packet)


def test_state_roundtrip_and_unknowns(state):
    assert parse_state("```json\n" + canonical(state) + "\n```") == state
    assert validate_state(empty_state())["cameras"][1]["position"] is None


@pytest.mark.parametrize("mutation", [
    lambda s: s.update(answer="A"),
    lambda s: s["correspondences"][0].update(from_observation="o999"),
    lambda s: s["entities"][0]["observations"][0].update(bbox=[0.5, 0.2, 0.1, 0.8]),
    lambda s: s["entities"][0].update(status="unknown"),
    lambda s: s["entities"][0].update(position=[float("nan"), 0]),
    lambda s: s["cameras"][0].update(heading_deg=90),
    lambda s: s["cameras"][1].update(image_id="image_1"),
    lambda s: s["entities"][0]["observations"][0].update(point=[0.1, 0.2]),
    lambda s: s.update(correspondences=[]),
])
def test_invalid_states_rejected(state, mutation):
    mutation(state)
    with pytest.raises((ValueError, TypeError)):
        validate_state(state)


def test_duplicate_json_keys_rejected():
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        parse_state('{"version":1,"version":2}')


def test_renderer_deterministic_and_neutral_state_independent(state, images):
    before = copy.deepcopy(state)
    annotated = render(images, state)
    neutral = render(images, state, annotated=False)
    assert annotated == render(images, state)
    assert annotated != neutral
    assert neutral == render(images, empty_state(), annotated=False)
    assert decode_image(annotated).size == decode_image(neutral).size == SIZE
    assert state == before
    assert projected([0, 1], (10, 20, 300, 100)) == (10, 119)


def test_packet_is_blinded_and_immutable(packet):
    folder, _ = packet
    manifest = data.checked_manifest(folder / "selection.json")
    assert len(manifest["items"]) == 12
    assert {i["partition"] for i in manifest["items"]} == {"dev", "eval"}
    for path in list(folder.glob("items/*/*.json")) + [folder / "index.html"]:
        text = path.read_text()
        assert "GOLD_REASONING_SENTINEL" not in text
        assert "Options:" not in text
        assert '"answer"' not in text
    manifest["items"][0]["stem"] = "tampered"
    data.write_json(folder / "selection.json", manifest)
    with pytest.raises(ValueError, match="changed"):
        data.checked_manifest(folder / "selection.json")


def test_selection_prevents_transitive_shared_image_leakage():
    records = [dict(id=0, category="Cam-Cam", image_hashes=["a", "b"]),
               dict(id=1, category="Cam-Cam", image_hashes=["b", "c"]),
               dict(id=2, category="Cam-Cam", image_hashes=["c", "d"]),
               dict(id=3, category="Cam-Cam", image_hashes=["e", "f"])]
    result = data.choose(records, {"explore": [0, 3], "confirm": [1, 2]})
    assert len(result) == 2
    assert len({r["image_group"] for r in result}) == 2
    assert 0 not in {r["id"] for r in result}


def test_screening_requires_human_decisions(packet):
    folder, _ = packet
    with pytest.raises(ValueError, match="human"):
        data.freeze(folder)
    manifest = approve_screening(folder)
    assert manifest["status"] == "eligibility_frozen"
    with pytest.raises(ValueError, match="already"):
        data.freeze(folder)


def test_annotation_requires_independent_review_and_current_hash(packet, state):
    folder, _ = packet
    path = next(folder.glob("items/*/annotation.json"))
    annotation = data.read_json(path)
    annotation.update(state=state, author="Synthetic Author", reviewer="Synthetic Reviewer", status="reviewed", reviewed_state_sha256=digest(state))
    data.write_json(path, annotation)
    assert data.reviewed_annotation(path)["state"] == state
    annotation["state"]["notes"].append("changed after review")
    data.write_json(path, annotation)
    with pytest.raises(ValueError, match="review"):
        data.reviewed_annotation(path)


class RecordingBackend(MockBackend):
    def __init__(self):
        self.requests = []

    def generate(self, messages, max_tokens, kind):
        self.requests.append((copy.deepcopy(messages), max_tokens, kind))
        return super().generate(messages, max_tokens, kind)


@pytest.fixture
def sample(images):
    return dict(id=3, category="Cam-Obj", partition="eval", image_group="3", images=images,
                stem="Where is the box relative to Image 2?",
                question="Where is the box relative to Image 2?\nOptions: A: Left, B: Right, C: Front, D: Behind")


def test_constructor_cannot_receive_options(images):
    with pytest.raises(ValueError, match="Construction"):
        runner.messages(images, "stem", question="Options: A: ...", construction=True)


def test_shared_initial_state_and_exact_withholding_probe(tmp_path, sample):
    backend = RecordingBackend()
    log = runner.CallLog(tmp_path, backend, {"test": "paired"})
    records = {r["condition"]: r for r in runner.stage_b(log, sample, 2048, 64, 768)}
    assert set(records) == set(runner.B_CONDITIONS)
    assert len({r["calls"][0] for r in records.values()}) == 1
    v, w = records["b_visual_feedback"], records["b_visual_withheld"]
    assert v["state_sha256"] == w["state_sha256"]
    assert v["calls"][:2] == w["calls"][:2]
    pv = data.read_json(tmp_path / "requests" / f"{v['calls'][-1]}.json")[0]["content"]
    pw = data.read_json(tmp_path / "requests" / f"{w['calls'][-1]}.json")[0]["content"]
    assert [p for p in pv if p["type"] == "text"] == [p for p in pw if p["type"] == "text"]
    assert [p for p in pv if p["type"] == "image"][:2] == [p for p in pw if p["type"] == "image"][:2]
    assert [p for p in pv if p["type"] == "image"][-1] != [p for p in pw if p["type"] == "image"][-1]
    for prompt, tokens, kind in backend.requests:
        text = "\n".join(p["text"] for p in prompt[0]["content"] if p["type"] == "text")
        assert "GOLD_REASONING_SENTINEL" not in text
        if kind == "state":
            assert "Options:" not in text
            assert tokens == 2048
        else:
            assert tokens == 64
    before = len(backend.requests)
    list(runner.stage_b(log, sample, 2048, 64, 768))
    assert len(backend.requests) == before


def test_human_conditions_hold_text_evidence_fixed(tmp_path, sample, state):
    backend = RecordingBackend()
    log = runner.CallLog(tmp_path, backend, {})
    records = {r["condition"]: r for r in runner.stage_a(log, sample, {"state": state}, 64, 768)}
    assert len(records) == 5
    prompts = [data.read_json(tmp_path / "requests" / (records[c]["calls"][0] + ".json"))[0]["content"]
               for c in ("a_packaging", "a_visual")]
    assert [[p for p in prompt if p["type"] == "text"] for prompt in prompts][0] == [[p for p in prompt if p["type"] == "text"] for prompt in prompts][1]


@pytest.mark.parametrize("mode", ["invalid", "timeout", "truncated"])
def test_failed_construction_keeps_all_conditions(tmp_path, sample, mode):
    class BrokenBackend(MockBackend):
        def generate(self, messages, max_tokens, kind):
            if mode == "timeout":
                raise TimeoutError("synthetic timeout")
            return {"text": "bad state" if mode == "invalid" else canonical(empty_state()),
                    "finish_reason": "length" if mode == "truncated" else "stop",
                    "input_tokens": None, "output_tokens": None, "latency_seconds": 0}
    log = runner.CallLog(tmp_path, BrokenBackend(), {})
    records = list(runner.stage_b(log, sample, 2048, 64, 768))
    assert len(records) == 3
    assert all(r["pred"] is None and r["status"] == "construction_failed" for r in records)
    assert len(log.cache) == 1


def test_paired_statistics_and_cluster_handling():
    result = analysis.paired_stats([1, 1, 0, 0], [0, 0, 1, 0], ["a", "b", "c", "d"], reps=100)
    assert result["delta"] == 0.25
    assert result["corrected"] == 2 and result["introduced_errors"] == 1
    assert result["mcnemar_exact_p"] == 1
    clustered = analysis.paired_stats([1, 1], [0, 0], ["shared", "shared"], reps=100)
    assert clustered["image_groups"] == 1 and clustered["mcnemar_exact_p"] is None


def test_end_to_end_mock_and_missing_denominators(packet, tmp_path):
    folder, dataset = packet
    out = tmp_path / "run"
    config = runner.run(folder, dataset, out, MockBackend(), stage="both")
    result = analysis.analyze(out, dataset, bootstrap=100)
    assert result["synthetic"] and result["expected_records"] == 6 * 8
    assert result["completed_records"] == result["expected_records"]
    audit = analysis.make_audit(out, folder)
    assert audit["states"] == 24
    assert analysis.audit_summary(out)["reviewed_states"] == 0
    with pytest.raises(ValueError, match="overwrite"):
        analysis.make_audit(out, folder)
    next((out / "records").glob("*__a_visual.json")).unlink()
    result = analysis.analyze(out, dataset, bootstrap=100)
    assert result["conditions"]["a_visual"]["n"] == 6
    assert result["conditions"]["a_visual"]["statuses"]["missing"] == 1
    assert "NOT MODEL RESULTS" in (out / "report.md").read_text()


def test_real_inference_blocked_before_human_review(packet, tmp_path):
    folder, dataset = packet
    class FakeReal(MockBackend):
        metadata = {"backend": "vllm", "model": "TEST_ONLY", "revision": "test"}
    with pytest.raises(FileNotFoundError):
        runner.run(folder, dataset, tmp_path / "real", FakeReal())
    approve_screening(folder)
    with pytest.raises(ValueError, match="review"):
        runner.run(folder, dataset, tmp_path / "real", FakeReal(), stage="a")


def test_subset_preserves_reviews_and_parent(packet, tmp_path):
    folder, dataset = packet
    approve_screening(folder)
    original = (folder / "screening.csv").read_bytes()
    child = tmp_path / "subset"
    selected = data.subset(folder, child, "Cam-Cam")
    assert len(selected["items"]) == 4
    assert len(selected["deferred_ids"]) == 8
    assert selected["parent_selection_sha256"] == data.checked_manifest(folder / "selection.json")["manifest_sha256"]
    frozen = data.freeze(child)
    assert all(r["category"] == "Cam-Cam" for r in frozen["items"])
    assert (folder / "screening.csv").read_bytes() == original
    with pytest.raises(ValueError, match="already exists"):
        data.subset(folder, child, "Cam-Cam")


@pytest.mark.parametrize("stage,count", [("raw", 1), ("raw-b", 4)])
def test_baselines_without_human_states(packet, tmp_path, stage, count):
    folder, dataset = packet
    approve_screening(folder)
    for path in (folder / "items").glob("*/annotation.json"):
        path.unlink()
    class FakeReal(MockBackend):
        metadata = {"backend": "vllm", "model": "TEST_ONLY", "revision": "test"}
    out = tmp_path / stage
    config = runner.run(folder, dataset, out, FakeReal(), stage=stage)
    assert "a_raw" in config["conditions"]
    assert len(config["conditions"]) == count
    assert len(list((out / "records").glob("*.json"))) == 6 * count
    assert config["annotations_sha256"] == digest({})


def test_shared_vllm_backend_configurable_limit(monkeypatch):
    seen = []
    class LLM:
        def __init__(self, **kwargs):
            pass
        def chat(self, convs, sp, **kwargs):
            seen.append(sp.max_tokens)
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="``A``")])]
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **kwargs: types.SimpleNamespace(**kwargs)))
    from idea3_consistency.mmsi_consistency import VLLMBackend
    backend = VLLMBackend("test", max_tokens=2048)
    assert backend.generate([[]]) == [["``A``"]]
    backend.generate([[]], max_tokens=64)
    assert seen == [2048, 64]


def test_gpu_worker_pins_revision_and_returns_usage(monkeypatch):
    import queue
    import idea4_visual_reasoning.backends as module
    import idea3_consistency.mmsi_consistency as shared
    loaded = {}
    class FakeLLM:
        llm_engine = types.SimpleNamespace(model_config=types.SimpleNamespace(dtype="bfloat16", quantization=None))
        def chat(self, messages, sampling_params, **kwargs):
            assert sampling_params.max_tokens == 2048
            return [types.SimpleNamespace(prompt_token_ids=[1, 2, 3], outputs=[
                types.SimpleNamespace(text="{}", token_ids=[4, 5], finish_reason="stop")])]
    class FakeBase:
        def __init__(self, model, **kwargs):
            loaded.update(kwargs)
            self.llm = FakeLLM()
    monkeypatch.setattr(module.os, "setsid", lambda: None)
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _: "fixture")
    monkeypatch.setattr(shared, "VLLMBackend", FakeBase)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(model_info=lambda *a, **kw: types.SimpleNamespace(sha="pinned-commit")))
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kw: types.SimpleNamespace(**kw)))
    requests, results = queue.Queue(), queue.Queue()
    requests.put({"messages": [], "max_tokens": 2048})
    requests.put(None)
    module._gpu_worker(requests, results, "model", "main", 1)
    ready, response = results.get_nowait(), results.get_nowait()
    assert ready["ready"] and ready["metadata"]["revision"] == "pinned-commit"
    assert loaded["revision"] == "pinned-commit"
    assert response["input_tokens"] == 3 and response["output_tokens"] == 2
