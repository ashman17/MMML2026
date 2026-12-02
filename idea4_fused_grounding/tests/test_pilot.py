import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from idea4_visual_reasoning import data, render
from idea4_world_state import backend, calllog, inventory, serialize
from .. import analysis, evidence, geometry, runner, selection


def image(size=(128, 128), color=(50, 60, 70)):
    return render.png_bytes(Image.new("RGB", size, color))


def synthetic(rects=None):
    size = geometry.SIZE
    k, poses, depth, conf = geometry.mock_predict(np.zeros((2, size, size, 3)))
    return {
        "intrinsics": k, "poses": poses, "depth": depth, "confidence": conf,
        "rects": np.array(rects if rects is not None else [[0, 0, size, size]] * 2),
        "metadata": {"key": "fixture", "latency_seconds": 0},
    }


def localization():
    return {"label": "chair", "source_image": "image_1", "bbox_2d": [650, 350, 900, 650], "query_camera": "cam2"}


@pytest.mark.parametrize("size", [(80, 160), (160, 80)])
def test_box_alignment_excludes_padding(size):
    pixels, rect = geometry.image_grid(image(size))
    g = synthetic([rect, rect])
    box = evidence.parse_localization(json.dumps(localization()))["box"]
    points = geometry.box_points(g, box, 0)
    xy = points @ g["intrinsics"][0].T
    xy = xy[:, :2] / xy[:, 2, None]
    expected = rect[:2] + np.array([0.775, 0.5]) * (rect[2:] - rect[:2])
    np.testing.assert_allclose(np.median(xy, axis=0), expected, atol=1)
    assert pixels.shape == (518, 518, 3)
    assert geometry.in_rect(xy[:, 0], xy[:, 1], rect).all()


def test_two_frames_and_behind_camera():
    poses = np.array([[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
                      [[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, -2]]], dtype=float)
    locations = geometry.centers(poses)
    np.testing.assert_allclose(locations[1], [2, 0, 0])
    np.testing.assert_allclose(geometry.to_camera(locations[[0]], poses[1]), [[0, 0, -2]])
    assert geometry.supported_axes(geometry.to_camera(locations[[1]], poses[0]), 4) == ["right_of"]
    assert geometry.supported_axes(geometry.to_camera(locations[[0]], poses[1]), 4) == ["behind"]
    assert geometry.supported_axes(np.array([[0.01, 0, -0.01]]), 4) == []
    assert geometry.supported_axes(np.array([[-1., 0, 2.], [1., 0, 2.]]), 4) == ["in_front_of"]


def test_abstention_for_bad_depth_and_pose():
    local = evidence.parse_localization(json.dumps(localization()))
    g = synthetic()
    g["depth"][1] = np.nan
    missing = evidence.make_evidence("Cam-Obj", local, g)
    assert missing["abstention"] == "missing_depth"
    assert not missing["relations"] and missing["localized"]["entities"]
    g["depth"][1] = 10
    assert geometry.quality(g)[2] == "weak_cross_view_reprojection"
    g["poses"][1, 0] *= -1
    assert geometry.quality(g)[2] == "invalid_camera_pose"
    assert evidence.make_evidence("Cam-Obj", local, None)["abstention"] == "missing_geometry"


@pytest.mark.parametrize("bad", [[3, 5, 2, 12], [0, 0, 1001, 50], [True, 0, 20, 60], [0, 0, float("nan"), 3]])
def test_invalid_boxes(bad):
    with pytest.raises(ValueError, match="box"):
        evidence.parse_localization(json.dumps({**localization(), "bbox_2d": bad}))


def test_render_conditions_hold_facts_and_images_constant():
    local = evidence.parse_localization(json.dumps(localization()))
    record = evidence.make_evidence("Cam-Obj", local, synthetic())
    atom_set = inventory.atoms(record["fused"])
    assert serialize.parse_flat(serialize.render_flat(record["fused"])) == atom_set
    assert serialize.parse_graph(serialize.render_graph(record["fused"])) == atom_set
    images = [image(), image()]
    boards = evidence.boards(images, record)
    assert boards["neutral"] != boards["annotated"]
    assert render.decode_image(boards["neutral"]).size == render.decode_image(boards["annotated"]).size
    sample = {"images": images, "question": "Where is the chair?"}
    left, right = [evidence.answer_messages(sample, evidence.evidence_text(record, kind), boards[kind])[0]["content"]
                   for kind in boards]
    assert left[:-2] == right[:-2] and left[-1] == right[-1] and left[-2] != right[-2]
    assert "right_of" not in evidence.evidence_text(record, "localized")
    assert {rel["geometry_key"] for rel in record["relations"].values()} == {"fixture"}


def test_geometry_cache_key_changes_on_image_order_and_settings():
    cfg = selection.seal({"settings": geometry.SETTINGS})
    other = selection.seal({"settings": {**geometry.SETTINGS, "size": 420}})
    assert len({geometry.artifact_key(images, config) for images, config in (
        (["a", "b"], cfg), (["b", "a"], cfg), (["a", "b"], other),
    )}) == 3


def fixture_protocol(tmp):
    samples, items, rows = {}, [], []
    for i, (part, category) in enumerate(
        (("dev", "Cam-Cam"), ("dev", "Cam-Obj"), ("eval", "Cam-Cam"), ("eval", "Cam-Obj")), 1,
    ):
        images = [image(color=(i * 10, view * 30, 20)) for view in (1, 2)]
        stem = f"Where is the chair relative to camera 2 in item {i}?"
        question = f"{stem}\nOptions:\nA. Left\nB. Right\nC. Front\nD. Behind"
        row = dict(id=i, category=category, partition=part, image_group=i, stem=stem,
                   question_sha256=hashlib.sha256(question.encode()).hexdigest(),
                   image_hashes=[data.pixel_hash(raw) for raw in images], prior_eval_id=False, prior_eval_group=False)
        items.append(row)
        rows.append(dict(id=i, question=question, images=images, answer="A"))
        samples[i] = {**row, "question": question, "images": images}
    dataset = tmp / "fixtures.parquet"
    pq.write_table(pa.Table.from_pylist(rows), dataset)
    packet = selection.seal({"items": items, "dataset_sha256": data.sha256_file(dataset)})
    decisions = {"candidates_sha256": packet["sha256"], "reviewer": "synthetic fixture",
                 "items": {str(i): {"include": True, "reason": ""} for i in samples}}
    target = tmp / "selection.json"
    data.write_json(target, selection.select(packet, decisions))
    return dataset, target, samples


class PauseOnce(runner.PilotMock):
    def generate(self, messages, max_tokens, kind):
        if kind == "flat_answer":
            raise backend.TransportError("APITimeoutError", None, "fixture timeout")
        return super().generate(messages, max_tokens, kind)


def reviewed(run_path, out):
    packet = data.read_json(run_path / "audit.template.json")
    packet["reviewer"] = "synthetic fixture"
    for row in packet["items"].values():
        row["edges"] = {edge_id: "correct" for edge_id in row["edges"]}
        if row["reference_camera"] is not None:
            row.update(reference_camera="cam2", oracle_box=localization())
    data.write_json(out, packet)
    return packet


def test_mock_paired_run_freeze_resume_and_score(tmp_path):
    dataset, manifest, samples = fixture_protocol(tmp_path)
    geo = tmp_path / "geometry"
    geometry.export(samples, geo, mock=True)
    args = SimpleNamespace(
        selection=manifest, dataset=dataset, partition="dev", family="qwen3", geometry=geo,
        evidence_run=None, protocol=None, mock=True, out=tmp_path / "dev", cache=tmp_path / "calls",
        server_manifest=None, resume=False,
    )
    with pytest.raises(calllog.PauseRun):
        runner.run(args, client=PauseOnce())
    assert data.read_json(args.out / "status.json")["state"] == "paused"
    args.resume = True
    runner.run(args)
    assert "fixture timeout" in (args.out / "attempts.jsonl").read_text()
    assert "Options:" not in (args.out / "audit.html").read_text()

    audit_path, freeze_path = tmp_path / "dev_review.json", tmp_path / "freeze.json"
    audit = reviewed(args.out, audit_path)
    edge = next(iter(audit["items"]["1"]["edges"]))
    audit["items"]["1"]["edges"][edge] = "wrong_sign"
    data.write_json(audit_path, audit)
    freeze_args = SimpleNamespace(selection=manifest, dev_run=args.out, audit=audit_path, geometry=geo, out=freeze_path)
    with pytest.raises(ValueError, match="sign"):
        runner.freeze(freeze_args)
    reviewed(args.out, audit_path)
    assert "2" in runner.freeze(freeze_args)["oracle"]

    args.partition, args.protocol, args.out, args.resume = "eval", freeze_path, tmp_path / "eval", False
    runner.run(args)
    audit_path = tmp_path / "eval_review.json"
    reviewed(args.out, audit_path)
    args.family, args.evidence_run, args.out = "qwen25", args.out, tmp_path / "qwen25"
    runner.run(args)
    assert data.sha256_file(args.out / "evidence/4.json") == data.sha256_file(args.evidence_run / "evidence/4.json")
    report = analysis.analyze(SimpleNamespace(
        run=args.evidence_run, qwen25_run=args.out, selection=manifest, dataset=dataset,
        audit=audit_path, out=tmp_path / "report",
    ))
    assert report["mock"] and report["qwen3"]["paired"][0]["n"] == 1
    assert report["grounding"]["Cam-Obj"]["items_with_edge"] == 1
    assert report["qwen3_minus_qwen25"]["raw"]["n"] == 2
    assert (tmp_path / "report/report.md").read_text().startswith("# MOCK")
