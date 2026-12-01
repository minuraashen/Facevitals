"""Buffer acceptance checks (docs/ROUND1_WORKPLAN.md section 1).

The two that matter most: memory stays constant over a long run, and the
buffer resets rather than splicing samples across an identity change or a gap.
"""

import numpy as np
import pytest

from facevitals.buffer import BufferEvent, RoiRingBuffer
from facevitals.contracts import ROI_ORDER, RoiObservation

K = len(ROI_ORDER)


def obs(t, target_id=1, valid=True, roi_ids=ROI_ORDER):
    k = len(roi_ids)
    flags = np.full(k, valid, dtype=bool)
    mean = np.full((k, 3), 120.0)
    std = np.full((k, 3), 4.0)
    if not valid:
        mean[:] = np.nan
        std[:] = np.nan
    return RoiObservation(
        target_id=target_id,
        timestamp_s=float(t),
        sequence_id=int(t * 30),
        roi_ids=roi_ids,
        mean_rgb=mean,
        spatial_std_rgb=std,
        valid_pixel_count=np.full(k, 500 if valid else 0, dtype=np.int64),
        visibility=np.full(k, 1.0 if valid else 0.0),
        valid=flags,
    )


# -- boundedness -------------------------------------------------------------


def test_memory_is_constant_over_a_long_run():
    """Ten minutes at 30 fps must not grow the buffer past its window."""
    buf = RoiRingBuffer(window_s=20.0, max_gap_s=0.5)
    sizes = []
    for i in range(30 * 600):
        buf.append(obs(i / 30.0))
        if i % 3000 == 0:
            sizes.append(len(buf))

    assert len(buf) <= buf.capacity
    # After warm-up the size settles and stops growing.
    assert max(sizes[2:]) == min(sizes[2:]), f"buffer size drifted: {sizes}"
    assert buf.duration_s <= 20.0 + 1 / 30.0


def test_capacity_is_a_hard_bound():
    buf = RoiRingBuffer(window_s=1.0, max_gap_s=10.0, max_fps=30.0)
    for i in range(10_000):
        buf.append(obs(i / 1000.0))  # 1000 fps, far above max_fps
    assert len(buf) <= buf.capacity


def test_old_samples_are_evicted_by_time():
    buf = RoiRingBuffer(window_s=2.0, max_gap_s=1.0)
    for i in range(100):
        buf.append(obs(i / 10.0))
    assert buf.duration_s <= 2.0 + 1e-9


# -- identity ----------------------------------------------------------------


def test_target_change_clears_the_buffer():
    """Two people's samples must never share a window."""
    buf = RoiRingBuffer(window_s=20.0)
    for i in range(10):
        buf.append(obs(i / 30.0, target_id=1))
    assert len(buf) == 10

    result = buf.append(obs(10 / 30.0, target_id=2))
    assert result.event is BufferEvent.RESET_TARGET_CHANGED
    assert result.did_reset
    assert len(buf) == 1
    assert buf.target_id == 2


def test_window_never_mixes_targets():
    buf = RoiRingBuffer(window_s=20.0)
    for i in range(5):
        buf.append(obs(i / 30.0, target_id=1))
    for i in range(5, 10):
        buf.append(obs(i / 30.0, target_id=7))

    window = buf.window()
    assert window.target_id == 7
    assert window.n_samples == 5


def test_roi_layout_change_clears_the_buffer():
    buf = RoiRingBuffer(window_s=20.0)
    buf.append(obs(0.0))
    result = buf.append(obs(0.1, roi_ids=ROI_ORDER[:2]))
    assert result.event is BufferEvent.RESET_ROI_LAYOUT_CHANGED
    assert len(buf) == 1


# -- gaps --------------------------------------------------------------------


def test_long_gap_clears_the_buffer():
    """Do not join two segments into one apparently continuous signal."""
    buf = RoiRingBuffer(window_s=20.0, max_gap_s=0.5)
    for i in range(10):
        buf.append(obs(i / 30.0))

    result = buf.append(obs(5.0))  # ~4.7 s gap
    assert result.event is BufferEvent.RESET_GAP
    assert len(buf) == 1


def test_gap_within_tolerance_is_kept():
    buf = RoiRingBuffer(window_s=20.0, max_gap_s=0.5)
    buf.append(obs(0.0))
    result = buf.append(obs(0.4))
    assert result.event is BufferEvent.APPENDED
    assert len(buf) == 2


def test_reset_reason_is_reported():
    buf = RoiRingBuffer(window_s=20.0, max_gap_s=0.5)
    buf.append(obs(0.0))
    buf.append(obs(9.0))
    assert buf.last_reset is BufferEvent.RESET_GAP


# -- ordering ----------------------------------------------------------------


def test_out_of_order_sample_is_rejected_not_stored():
    buf = RoiRingBuffer(window_s=20.0)
    buf.append(obs(0.0))
    buf.append(obs(0.1))
    result = buf.append(obs(0.05))

    assert result.event is BufferEvent.REJECTED_NON_MONOTONIC
    assert not result.accepted
    assert len(buf) == 2


def test_duplicate_timestamp_is_rejected():
    buf = RoiRingBuffer(window_s=20.0)
    buf.append(obs(1.0))
    assert buf.append(obs(1.0)).event is BufferEvent.REJECTED_NON_MONOTONIC


# -- output ------------------------------------------------------------------


def test_window_is_none_until_there_is_enough():
    buf = RoiRingBuffer(window_s=20.0, min_samples=5)
    assert buf.window() is None
    for i in range(4):
        buf.append(obs(i / 30.0))
    assert buf.window() is None
    buf.append(obs(4 / 30.0))
    assert buf.window() is not None


def test_require_full_waits_for_the_whole_window():
    buf = RoiRingBuffer(window_s=1.0, max_gap_s=1.0)
    for i in range(10):
        buf.append(obs(i / 30.0))
    assert buf.window() is not None
    assert buf.window(require_full=True) is None

    for i in range(10, 40):
        buf.append(obs(i / 30.0))
    assert buf.window(require_full=True) is not None


def test_window_contents_match_what_went_in():
    buf = RoiRingBuffer(window_s=20.0)
    for i in range(6):
        buf.append(obs(i / 30.0))

    window = buf.window()
    assert window.n_samples == 6
    assert window.effective_fps == pytest.approx(30.0)
    np.testing.assert_allclose(window.mean_rgb[0, 0], [120.0, 120.0, 120.0])


def test_coverage_reports_the_valid_fraction():
    buf = RoiRingBuffer(window_s=20.0)
    for i in range(10):
        buf.append(obs(i / 30.0, valid=(i % 2 == 0)))
    assert buf.coverage() == pytest.approx(0.5)


def test_coverage_is_zero_when_empty():
    assert RoiRingBuffer().coverage() == 0.0


def test_rejects_nonsense_configuration():
    with pytest.raises(ValueError):
        RoiRingBuffer(window_s=0)
    with pytest.raises(ValueError):
        RoiRingBuffer(max_gap_s=-1)
