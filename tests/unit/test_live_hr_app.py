"""Live HR viewer: panel rendering (no camera, no window)."""

import numpy as np

from facevitals.apps.live_hr import PANEL_W, ViewState, render_panel


def test_panel_renders_empty_and_filled_states():
    empty = render_panel(ViewState())
    assert empty.shape == (720, PANEL_W, 3) and empty.dtype == np.uint8
    st = ViewState(measuring=True, hr=72.0, progress=1.0, fps=30.0, wave=np.sin(np.linspace(0, 20, 300)))
    for i in range(10):
        st.history.append((float(i), None if i == 5 else 70.0 + i))
    st.session_values = [70.0, 72.0]
    full = render_panel(st)
    assert full.shape == empty.shape and not np.array_equal(full, empty)
