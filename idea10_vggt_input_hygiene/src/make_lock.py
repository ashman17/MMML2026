"""Write / extend lock.json.
  python -I idea10_vggt_input_hygiene/src/make_lock.py pre_dev                 # plan, code, dev + test id lists
  python -I idea10_vggt_input_hygiene/src/make_lock.py rule <arm> <summary>   # add the dev-selected rule (before test)
Earlier stages are never rewritten; each stage is appended with its own timestamp and hashes.
"""
import datetime
import hashlib
import json
import sys
from pathlib import Path

P4 = Path(__file__).resolve().parent.parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def id_lists():
    ak = json.loads((P4 / "data/arkit/sets_used.json").read_text())
    re = json.loads((P4 / "data/re10k/sets.json").read_text())["sets"]
    hs = json.loads((P4 / "data/hypersim/pairs.json").read_text())["pairs"]
    out = {}
    for sp in ("dev", "test"):
        out[sp] = dict(arkit=sorted(f"ak-{x['video_id']}" for x in ak if x["split"] == sp),
                       re10k=sorted(s["id"] for s in re if s["split"] == sp),
                       hypersim=sorted(p["id"] for p in hs if p["split"] == sp))
    return out


def frame_hashes(split):
    h = hashlib.sha256()
    ak = json.loads((P4 / "data/arkit/sets_used.json").read_text())
    for x in sorted(ak, key=lambda x: x["video_id"]):
        if x["split"] == split:
            d = P4 / "data/arkit/sets" / x["video_id"]
            h.update(sha(d / "set.json").encode())
            for k in range(1, 6):
                h.update(sha(d / f"view{k}.png").encode())
    for s in sorted(json.loads((P4 / "data/re10k/sets.json").read_text())["sets"], key=lambda s: s["id"]):
        if s["split"] == split:
            for k in range(len(s["frames"])):
                h.update(sha(P4 / "data/re10k/frames" / f"{s['id']}_{k}.jpg").encode())
    return h.hexdigest()


def main():
    lock = json.loads((P4 / "lock.json").read_text()) if (P4 / "lock.json").exists() else {"stages": []}
    now = datetime.datetime.now().isoformat(timespec="seconds")
    if sys.argv[1] == "pre_dev":
        assert not lock["stages"], "pre_dev already locked"
        ids = id_lists()
        files = ["PLAN.md", "src/p4common.py", "src/modal_sweep.py", "src/score_sweep.py",
                 "data_build/arkit_build.py", "data_build/hypersim_build.py", "audit/PREPROCESSING_AUDIT.md",
                 "data/arkit/sets_used.json", "data/re10k/sets.json", "data/hypersim/pairs.json"]
        lock["stages"].append(dict(stage="pre_dev", time=now, files={f: sha(P4 / f) for f in files},
                                   test_ids=ids["test"], dev_ids=ids["dev"],
                                   test_frames_sha256=frame_hashes("test"), dev_frames_sha256=frame_hashes("dev"),
                                   counts={sp: {k: len(v) for k, v in ids[sp].items()} for sp in ids}))
    elif sys.argv[1] == "rule":
        assert lock["stages"] and "locked_rule" not in lock
        arm, summ = sys.argv[2], P4 / sys.argv[3]
        lock["locked_rule"] = arm
        lock["stages"].append(dict(stage="rule", time=now, locked_rule=arm, dev_summary_sha256=sha(summ),
                                   files={f: sha(P4 / f) for f in ("PLAN.md", "src/p4common.py", "src/modal_sweep.py", "src/score_sweep.py")}))
    (P4 / "lock.json").write_text(json.dumps(lock, indent=1))
    print(json.dumps(lock["stages"][-1].get("counts", lock.get("locked_rule"))))


if __name__ == "__main__":
    main()
