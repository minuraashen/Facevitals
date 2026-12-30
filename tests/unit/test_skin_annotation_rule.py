"""D42 marking rule on synthetic annotation forms (no real annotations)."""

import pandas as pd
import pytest

from facevitals.benchmarks.round1.skin_sampling_audit import score_annotations


def _form(answers: dict[str, list[str]], patches="patch_18"):
    return pd.DataFrame([{"clip_id": c, "panel": i + 1, "mark_overlaps_patch_pixels": a, "patches_affected": patches}
                         for c, aa in answers.items() for i, a in enumerate(aa)])


def test_rule_triggers_only_at_two_of_three_frames_in_three_clips():
    yes2 = ["yes", "yes", "no"]
    r = score_annotations(_form({"a": yes2, "b": yes2, "c": ["yes", "no", "no"], "d": ["no"] * 3}))
    assert r["qualifying_clips"] == ["a", "b"] and not r["experiment_triggered"]
    r = score_annotations(_form({"a": yes2, "b": yes2, "c": ["yes", "uncertain", "yes"]}, "patch_18; patch_04"))
    assert r["experiment_triggered"] and r["affected_patches_in_qualifying_frames"]["patch_18"] == 6


def test_uncertain_never_counts_and_blanks_are_rejected():
    r = score_annotations(_form({c: ["yes", "uncertain", "no"] for c in "abc"}))
    assert not r["experiment_triggered"] and r["clips_qualifying_if_uncertain_counted"] == 3
    with pytest.raises(ValueError):
        score_annotations(_form({"a": ["yes", "", "no"]}))
