"""GUI smoke test on real Windows PyQt6: MainWindow, demo scene, click-preview lock, confirm & undo."""

from __future__ import annotations

import numpy as np

from pclabeler.diagnostics import prepare_windows_dll_environment

prepare_windows_dll_environment()

from PyQt6.QtWidgets import QApplication, QMessageBox

from pclabeler.ui.main_window import MainWindow


def test_mainwindow_click_preview_lock_and_confirm(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    # Suppress modal info dialogs during automated test
    info_calls = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: info_calls.append(a))

    win = MainWindow()
    win.action_load_demo()
    assert win._cloud is not None
    assert win._cloud.num_points > 50_000

    # Turn on click-to-segment mode and simulate clicking a tree trunk point
    win.model_panel.btn_click_mode.setChecked(True)
    agl = win._cloud.xyz[:, 2] - win._cloud.ground_z
    cand = np.flatnonzero((agl >= 1.2) & (agl <= 1.8))
    assert cand.size > 0
    win._on_canvas_point_picked(int(cand[0]), "primary")

    assert win._has_pending_preview()
    assert win.model_panel.btn_confirm.isEnabled()

    # Verify preview lock intercepts delete/export (§6.3)
    prev_info = len(info_calls)
    win.action_export_csv()
    assert len(info_calls) == prev_info + 1  # intercepted!

    # Confirm preview -> assigns instance #1
    win.confirm_preview()
    assert not win._has_pending_preview()
    assert int(win._cloud.instance_id.max()) == 1
    assert win._undo_stack.can_undo

    # Undo -> removes instance #1
    win.action_undo()
    assert int(win._cloud.instance_id.max()) == 0

    win.close()
    app.processEvents()
