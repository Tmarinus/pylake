import numpy as np
import pytest
from pyqtgraph.Qt import QtCore

from lumicks.pylake.channel import Slice, TimeSeries
from lumicks.pylake.nb_widgets.tests.test_fd_selector import make_mock_fd
from lumicks.pylake.nb_widgets_pyqtgraph import (
    FdRangeSelectorPyQtGraph,
    FdDistanceRangeSelectorPyQtGraph,
    SliceRangeSelectorWidgetPyQtGraph,
    FdTimeRangeSelectorWidgetPyQtGraph,
    FdDistanceRangeSelectorWidgetPyQtGraph,
)

from .conftest import SHIFT

LMB, RMB = 1, 3


def click(selector, x, button):
    selector._handle_click(QtCore.QPointF(x, 1), button)


def test_selector_widget():
    start_point = int(2500e9)
    dt = int(600e9)
    fd_curve = make_mock_fd([0, 1, 2, 3], [0, 1, 2, 3], start=start_point, dt=dt)

    selector = FdTimeRangeSelectorWidgetPyQtGraph(fd_curve, show=False)
    selector._add_point(750)
    assert selector.current_range == [750]
    selector._add_point(450)
    assert selector.current_range == []
    np.testing.assert_allclose(selector.ranges, [[450, 750]])

    selector = FdTimeRangeSelectorWidgetPyQtGraph(fd_curve)

    click(selector, 650, RMB)  # nothing to remove
    assert selector.current_range == []

    click(selector, 650, LMB)
    assert selector.current_range == [start_point + dt]

    click(selector, 950, LMB)
    assert selector.current_range == []
    np.testing.assert_allclose(selector.ranges, [[start_point + dt, start_point + 2 * dt]])
    np.testing.assert_allclose(
        selector.fdcurves[0].f.data, fd_curve[start_point + dt : start_point + 2 * dt].f.data
    )

    click(selector, 150, LMB)
    click(selector, 1000, LMB)
    click(selector, 1300, RMB)  # outside of all ranges
    np.testing.assert_allclose(
        selector.ranges,
        [[start_point + dt, start_point + 2 * dt], [start_point, start_point + 2 * dt]],
    )

    click(selector, 900, RMB)  # smallest segment gets removed first
    np.testing.assert_allclose(selector.ranges, [[start_point, start_point + 2 * dt]])
    click(selector, 900, RMB)
    np.testing.assert_allclose(selector.ranges, [])
    assert selector.fdcurves == []


def test_selector_mouse(mouse):
    channel = Slice(TimeSeries(np.arange(10.0), np.arange(10) * int(1e9) + int(1e9)))
    selector = SliceRangeSelectorWidgetPyQtGraph(channel)
    m = mouse(selector._plot_widget)

    m.click((2, 4), modifiers=SHIFT)
    m.click((3, 4))  # no shift, ignored
    m.click((5, 4), modifiers=SHIFT)
    np.testing.assert_allclose(selector.ranges, [[3e9, 6e9]])
    assert len(selector.slices) == 1

    m.click((4, 4), button=QtCore.Qt.MouseButton.RightButton, modifiers=SHIFT)
    np.testing.assert_allclose(selector.ranges, [])


def test_distance_selector_widget():
    fd_curve = make_mock_fd(np.arange(10), np.arange(10), start=int(2500e9), dt=int(600e9))
    selector = FdDistanceRangeSelectorWidgetPyQtGraph(fd_curve)

    click(selector, 2.2, LMB)
    assert selector.current_range == [2]
    click(selector, 3.9, LMB)
    np.testing.assert_allclose(selector.ranges, [[2, 4]])

    click(selector, 6, LMB)
    click(selector, 9, LMB)
    click(selector, 3, RMB)
    np.testing.assert_allclose(selector.ranges, [[6, 9]])


@pytest.mark.parametrize(
    "selector_type, x1, x2",
    [(FdRangeSelectorPyQtGraph, 0, 1300), (FdDistanceRangeSelectorPyQtGraph, 4, 6)],
)
def test_multi_selector_widget(selector_type, x1, x2):
    fd_curve1 = make_mock_fd(np.arange(10), np.arange(10), start=int(2500e9))
    fd_curve2 = make_mock_fd(np.arange(3, 13), np.arange(3, 13), start=int(2500e9))

    with pytest.raises(ValueError):
        selector_type({})

    selector = selector_type({"fd1": fd_curve1, "fd2": fd_curve2})
    assert selector.active_plot is selector.selectors["fd1"]

    click(selector.active_plot, x1, LMB)
    click(selector.active_plot, x2, LMB)
    assert len(selector.ranges["fd1"]) == 1

    selector.select_curve("fd2")
    assert selector.active_plot is selector.selectors["fd2"]
    vb = selector._plot_widget.getPlotItem().getViewBox()
    assert vb.click_callback == selector.selectors["fd2"]._handle_click

    assert len(selector.ranges["fd2"]) == 0
    assert len(selector.fdcurves["fd1"]) == 1
