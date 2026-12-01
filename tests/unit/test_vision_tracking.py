"""Tracker + designated-target tests on synthetic scenes.

"Faces" are fixed random-texture patches drawn on a grey canvas (so KLT has features to
follow); detections are their exact boxes. No real images.
"""

import cv2
import numpy as np
import pytest

from facevitals.contracts import Frame
from facevitals.vision.detectors import FaceDetection, FaceDetector
from facevitals.vision.frontend import FaceFrontend
from facevitals.vision.target import TargetSelector, TargetState
from facevitals.vision.tracking import TRACKERS, create_tracker, iou_xywh

W, H = 640, 480
_rng = np.random.default_rng(0)
TEXTURES = {k: cv2.GaussianBlur(_rng.integers(0, 256, (64, 64, 3), dtype=np.uint8), (3, 3), 0)
            for k in "ABCDE"}


class StubDetector(FaceDetector):
    name = "stub"
    default_threshold = 0.5


def render(boxes: dict[str, tuple]) -> np.ndarray:
    img = np.full((H, W, 3), 120, np.uint8)
    for k, (x, y, w, h) in boxes.items():
        x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(W, int(x + w)), min(H, int(y + h))
        if x1 > x0 and y1 > y0:
            patch = cv2.resize(TEXTURES[k], (int(w), int(h)), interpolation=cv2.INTER_LINEAR)
            img[y0:y1, x0:x1] = patch[y0 - int(y):y1 - int(y), x0 - int(x):x1 - int(x)]
    return img


def run(scene, tracker="kalman", fps=30.0, detect_every_n=1, jitter_s=0.0, **sel):
    """scene: list of dicts {identity: box} per frame (box = visible AND detected),
    optionally ("hidden", {...}) entries rendered but not detected. Returns results."""
    fe = FaceFrontend(StubDetector(None), create_tracker(tracker), TargetSelector(**sel), detect_every_n)
    rng = np.random.default_rng(1)
    out = []
    for i, boxes in enumerate(scene):
        t = i / fps + (rng.uniform(0, jitter_s) if jitter_s else 0.0)
        visible = {k: v for k, v in boxes.items() if not k.endswith("*")}
        drawn = {k.rstrip("*"): v for k, v in boxes.items()}
        dets = [FaceDetection(tuple(map(float, b)), 0.9) for b in visible.values()]
        frame = Frame(rgb=render(drawn), timestamp_s=t, sequence_id=i, source_id="synthetic")
        out.append((boxes, fe.process(frame, detections=dets)))
    return out


def identity_of(result, boxes):
    """Which scene identity the target box overlaps most (None if no target box)."""
    if result.target is None:
        return None
    best = max(boxes.items(), key=lambda kv: iou_xywh(result.target.bbox_xywh, kv[1]))
    return best[0].rstrip("*") if iou_xywh(result.target.bbox_xywh, best[1]) > 0.3 else "?"


def target_identities(res):
    return [identity_of(r, b) for b, r in res if r.target is not None]


ALL = sorted(TRACKERS)


@pytest.mark.parametrize("tracker", ALL)
def test_designation_picks_larger_central_face(tracker):
    scene = [{"A": (260, 160, 120, 140), "B": (20, 30, 70, 80)}] * 60
    res = run(scene, tracker)
    assert res[10][1].target_state == TargetState.SEARCHING  # still in designation window
    assert set(target_identities(res)) == {"A"}
    assert res[-1][1].target_reason == "tracking"


@pytest.mark.parametrize("tracker", ALL)
def test_crossing_faces_never_switch_target(tracker):
    scene = []
    for i in range(150):
        ax = 80 + 3 * i if i > 45 else 80 + 3 * 45 * i / 45  # A moves right after lock
        scene.append({"A": (min(ax, 520), 150, 100, 110), "B": (max(500 - 3 * i, 20), 230, 100, 110)})
    res = run(scene, tracker)
    ids = target_identities(res)
    assert ids and set(ids) == {ids[0]}  # whoever was designated stays the target
    assert {r.target_id for _, r in res if r.target_id is not None} == {res[-1][1].target_id}


@pytest.mark.parametrize("tracker", ALL)
def test_short_occlusion_keeps_same_track(tracker):
    a = (250, 150, 120, 130)
    scene = [{"A": a}] * 45 + [{"A*": a}] * 9 + [{"A": a}] * 30  # hidden 0.3 s
    res = run(scene, tracker)
    gap = [r for b, r in res[45:54]]
    assert all(r.target is None and r.target_state == TargetState.LOCKED for r in gap)
    assert gap[-1].target_reason == "target_missed"
    assert res[-1][1].target is not None and res[-1][1].target_id == res[44][1].target_id
    assert res[-1][1].target_epoch == 1


@pytest.mark.parametrize("tracker", ALL)
def test_bigger_bystander_arriving_later_is_ignored(tracker):
    a, b = (60, 160, 90, 100), (260, 120, 160, 180)
    scene = [{"A": a}] * 40 + [{"A": a, "B": b}] * 60
    res = run(scene, tracker)
    assert set(target_identities(res)) == {"A"}
    assert all(not t.is_designated_target for _, r in res for t in r.tracks if iou_xywh(t.bbox_xywh, b) > 0.5)


@pytest.mark.parametrize("tracker", ALL)
def test_target_leaves_bystander_stays_never_switches(tracker):
    a, b = (250, 150, 120, 130), (20, 40, 100, 110)
    scene = [{"A": a, "B": b}] * 40 + [{"B": b}] * 120  # A leaves at 1.33 s
    res = run(scene, tracker)
    assert set(target_identities(res)) == {"A"}
    states = [r.target_state for _, r in res[40:]]
    assert TargetState.LOST in states and states[-1] == TargetState.LOST
    assert res[-1][1].target_reason == "lost_permanent"


@pytest.mark.parametrize("tracker", ALL)
def test_bystander_moving_into_target_place_is_not_reacquired(tracker):
    a = (250, 150, 120, 130)
    scene = [{"A": a, "B": (20, 150, 120, 130)}] * 40
    scene += [{"B": (20 + 4 * i, 150, 120, 130)} for i in range(60)]  # B walks to A's place
    res = run(scene, tracker)
    assert set(target_identities(res)) == {"A"}


@pytest.mark.parametrize("tracker", ALL)
def test_target_returns_nearby_is_reacquired_with_new_epoch(tracker):
    a = (250, 150, 120, 130)
    scene = [{"A": a}] * 40 + [{}] * 36 + [{"A": (270, 160, 120, 130)}] * 40  # gone 1.2 s
    res = run(scene, tracker)
    first_id = res[39][1].target_id
    end = res[-1][1]
    assert end.target_state == TargetState.LOCKED and end.target_id != first_id
    assert end.target_epoch == 2 and set(target_identities(res)) == {"A"}


@pytest.mark.parametrize("tracker", ALL)
def test_one_frame_false_detection_never_becomes_track(tracker):
    a = (250, 150, 120, 130)
    scene = [{"A": a}] * 40 + [{"A": a, "E": (500, 50, 60, 60)}] + [{"A": a}] * 20
    res = run(scene, tracker)
    assert max(len(r.tracks) for _, r in res) == 1


@pytest.mark.parametrize("tracker", ALL)
def test_10fps_with_jitter_moving_face(tracker):
    scene = [{"A": (100 + 6 * i, 150 + 2 * i, 110, 120)} for i in range(60)]
    res = run(scene, tracker, fps=10.0, jitter_s=0.03)
    ids = {r.target_id for _, r in res if r.target_id is not None}
    assert len(ids) == 1 and res[-1][1].target is not None


def test_ids_are_never_reused():
    tr = create_tracker("kalman", min_hits=1)
    det = [FaceDetection((10.0, 10.0, 50.0, 50.0), 0.9)]
    first = tr.update(det, 0.0)[0].track_id
    tr.update([], 2.0)  # deleted after max_missed_s
    second = tr.update(det, 2.1)[0].track_id
    assert second > first


def test_klt_detect_every_3_frames_outputs_flow_boxes():
    scene = [{"A": (100 + 2 * i, 140 + i, 130, 140)} for i in range(90)]
    res = run(scene, "klt", detect_every_n=3)
    flow = [(b, r) for b, r in res[40:] if not r.detector_ran]
    assert flow and all(r.target is not None for _, r in flow)
    assert min(iou_xywh(r.target.bbox_xywh, b["A"]) for b, r in flow) > 0.8


def test_kalman_does_not_output_predictions_between_detections():
    scene = [{"A": (100 + 2 * i, 140, 130, 140)} for i in range(60)]
    res = run(scene, "kalman", detect_every_n=3)
    assert all(r.target is None for _, r in res[40:] if not r.detector_ran)


def test_operator_designation_and_reset():
    sel = TargetSelector()
    fe = FaceFrontend(StubDetector(None), create_tracker("kalman"), sel)
    boxes = {"A": (250, 150, 120, 130), "B": (20, 40, 100, 110)}
    for i in range(10):
        frame = Frame(rgb=render(boxes), timestamp_s=i / 30, sequence_id=i, source_id="s")
        r = fe.process(frame, detections=[FaceDetection(b, 0.9) for b in boxes.values()])
    b_id = next(t.track_id for t in r.tracks if iou_xywh(t.bbox_xywh, boxes["B"]) > 0.5)
    sel.designate(b_id)
    frame = Frame(rgb=render(boxes), timestamp_s=11 / 30, sequence_id=11, source_id="s")
    r = fe.process(frame, detections=[FaceDetection(b, 0.9) for b in boxes.values()])
    assert r.target_id == b_id and r.target_state == TargetState.LOCKED
    fe.reset()
    assert sel.state == TargetState.SEARCHING and sel.target_id is None
