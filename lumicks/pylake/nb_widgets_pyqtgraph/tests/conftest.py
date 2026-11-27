import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("pytestqt")

from pyqtgraph.Qt import QtGui, QtCore, QtTest, QtWidgets

from lumicks.pylake.tests.data.mock_confocal import generate_kymo
from lumicks.pylake.nb_widgets_pyqtgraph.detail import qt as qt_detail


@pytest.fixture(autouse=True)
def no_hover_scroll(monkeypatch):
    """Disable Shift + hover scrolling by default.

    Synthetic events don't update the real cursor / keyboard state, which hover scrolling reads
    (offscreen, the cursor sits at (0, 0) and Shift may look held after a Shift + drag). Tests of
    hover scrolling patch `_hover_modifiers` themselves."""
    from lumicks.pylake.nb_widgets_pyqtgraph.detail.plotting import EditViewBox

    monkeypatch.setattr(
        EditViewBox, "_hover_modifiers", staticmethod(lambda: QtCore.Qt.KeyboardModifier.NoModifier)
    )


@pytest.fixture(autouse=True)
def close_windows(qapp):
    yield
    for window in list(qt_detail._open_windows):
        window.close()
    qapp.processEvents()


@pytest.fixture(scope="session")
def kymograph():
    data = np.ones((20, 30))
    data[5, 5:15] = 6
    data[8, 10:25] = 8
    data[12, 5:7] = 10
    data[12, 9:20] = 10
    data[15, 5:7] = 2
    data[15, 9:20] = 2

    pixel_size_um = 0.4
    line_time_seconds = 5
    return generate_kymo(
        "test",
        data,
        pixel_size_nm=1000 * pixel_size_um,
        start=int(4e9),
        dt=int(1e9 / 100) * line_time_seconds,
        samples_per_pixel=3,
        line_padding=20,
    )


class Mouse:
    """Sends real mouse events to a pyqtgraph PlotWidget at data coordinates."""

    def __init__(self, plot_widget):
        self._widget = plot_widget
        self._viewbox = plot_widget.getPlotItem().getViewBox()

    def _to_widget(self, x, y):
        QtWidgets.QApplication.processEvents()  # pyqtgraph applies view range changes lazily
        scene_pos = self._viewbox.mapViewToScene(QtCore.QPointF(x, y))
        return self._widget.mapFromScene(scene_pos).toPointF()

    def _send(self, kind, pos, button, buttons, modifiers):
        global_pos = self._widget.viewport().mapToGlobal(pos.toPoint()).toPointF()
        event = QtGui.QMouseEvent(kind, pos, global_pos, button, buttons, modifiers)
        QtWidgets.QApplication.sendEvent(self._widget.viewport(), event)

    def drag(self, start, stop, modifiers=QtCore.Qt.KeyboardModifier.NoModifier, steps=5):
        left = QtCore.Qt.MouseButton.LeftButton
        none = QtCore.Qt.MouseButton.NoButton
        start_pos, stop_pos = self._to_widget(*start), self._to_widget(*stop)
        self._send(QtCore.QEvent.Type.MouseButtonPress, start_pos, left, left, modifiers)
        for fraction in np.linspace(0, 1, steps + 1)[1:]:
            QtTest.QTest.qWait(15)  # pyqtgraph drops mouse moves above its rate limit (100 / s)
            pos = start_pos + (stop_pos - start_pos) * fraction
            self._send(QtCore.QEvent.Type.MouseMove, pos, none, left, modifiers)
        self._send(QtCore.QEvent.Type.MouseButtonRelease, stop_pos, left, none, modifiers)

    def click(self, point, button=QtCore.Qt.MouseButton.LeftButton, modifiers=QtCore.Qt.KeyboardModifier.NoModifier):
        pos = self._to_widget(*point)
        none = QtCore.Qt.MouseButton.NoButton
        self._send(QtCore.QEvent.Type.MouseButtonPress, pos, button, button, modifiers)
        self._send(QtCore.QEvent.Type.MouseButtonRelease, pos, button, none, modifiers)


def send_wheel(widget, pos, steps, modifiers=QtCore.Qt.KeyboardModifier.NoModifier):
    """Send mouse wheel `steps` (positive = away from the user) at `pos` (widget coordinates).

    For a pyqtgraph widget, pass its viewport as `widget`."""
    pos = QtCore.QPointF(pos)
    global_pos = widget.mapToGlobal(pos.toPoint()).toPointF()
    event = QtGui.QWheelEvent(
        pos,
        global_pos,
        QtCore.QPoint(0, 0),
        QtCore.QPoint(0, 120 * steps),
        QtCore.Qt.MouseButton.NoButton,
        modifiers,
        QtCore.Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QtWidgets.QApplication.sendEvent(widget, event)
    QtWidgets.QApplication.processEvents()


@pytest.fixture
def mouse(qapp):
    def make(plot_widget):
        plot_widget.window().resize(1000, 700)
        qapp.processEvents()
        return Mouse(plot_widget)

    return make


SHIFT = QtCore.Qt.KeyboardModifier.ShiftModifier
