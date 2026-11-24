"""pyqtgraph versions of the range selection widgets.

These subclass the widgets in :mod:`lumicks.pylake.nb_widgets.range_selector`, so selected ranges
are stored, removed and converted to slices / F,d curves by the original code. Only plotting and
mouse handling are replaced.
"""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from lumicks.pylake.nb_widgets.range_selector import (
    BaseRangeSelector,
    SliceRangeSelectorWidget,
    FdTimeRangeSelectorWidget,
    FdDistanceRangeSelectorWidget,
)

from .detail.qt import WidgetWindow
from .detail.plotting import view_box, make_plot_widget, label_from_matplotlib

# Passed as `axes` to the matplotlib base classes so they don't create a matplotlib figure.
_NO_AXES = object()

_HELP = "Shift + left-click: add range boundary    Shift + right-click: remove range"


class _RangeSelectorMixin:
    """Replaces the matplotlib plotting / event handling of `BaseRangeSelectorWidget`."""

    _window_title = "Range selector"

    def _setup_pyqtgraph(self, plot_widget, show):
        """Set up plotting. When `plot_widget` is None, the widget creates its own window."""
        self._window = None
        if plot_widget is None:
            self._window = WidgetWindow(self._window_title)
            plot_widget = make_plot_widget()
            central = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(central)
            layout.addWidget(plot_widget, stretch=1)
            layout.addWidget(QtWidgets.QLabel(_HELP))
            self._window.setCentralWidget(central)
            self._window.resize(1000, 600)
            self._window.closed.connect(lambda: self.close(None))

        self._plot_widget = plot_widget
        self._axes = plot_widget.getPlotItem()
        self._view_box = view_box(plot_widget)
        self.open = show

        if show:
            self.update_plot()
            if self._window is not None:
                self._window.present()

    def _x_from_plot(self, x):
        """Convert a plot x-coordinate to the units of `_xdata`."""
        return x

    def _handle_click(self, pos, button):
        x = self._x_from_plot(pos.x())
        if button == 1:
            # Find the data point nearest to the event and determine its timestamp
            point = self._xdata[np.argmin(np.abs(self._xdata - x))]
            if point:
                self._add_point(point)
        elif button == 3:
            # Find whether we clicked an existing range
            self._remove_range(x)
        return True

    def connect_click_callback(self):
        self._view_box.click_callback = self._handle_click

    def disconnect_click_callback(self):
        if self._view_box.click_callback == self._handle_click:
            self._view_box.click_callback = None

    def wait_for_input(self):
        raise NotImplementedError(
            "The pyqtgraph widgets never block. Read `ranges` whenever you are done selecting."
        )

    def _vline(self, x, **kwargs):
        line = pg.InfiniteLine(pos=x, angle=90, movable=False, pen=pg.mkPen("#1f77b4"), **kwargs)
        self._axes.addItem(line)
        return line

    def _add_point(self, point):
        """Adds a point intended to be a range endpoint. Once two points are selected the new
        range selection is committed and the range appended."""
        self.current_range.append(point)

        # We have a range selected. Append it to the list.
        if len(self.current_range) == 2:
            self._ranges.append(np.sort(self.current_range))
            self.current_range = []
            self.update_plot()
        else:
            # Draw a vertical line for some immediate visual feedback
            self._vline(self.range_conversion_fcn(point))

    def update_plot(self):
        self._axes.clear()
        self._plot_data_pyqtgraph()

        for i, (t_start, t_end) in enumerate(self._ranges):
            t_start, t_end = self.range_conversion_fcn(t_start), self.range_conversion_fcn(t_end)
            region = pg.LinearRegionItem(
                (t_start, t_end), movable=False, brush=pg.mkBrush(0, 0, 255, 38)
            )
            self._axes.addItem(region)
            label = pg.TextItem(str(i), anchor=(0.5, 1.0))
            label.setPos((t_start + t_end) / 2, self._view_box.viewRange()[1][0])
            self._axes.addItem(label, ignoreBounds=True)

        for point in self.current_range:
            self._vline(self.range_conversion_fcn(point))

        self.connect_click_callback()

    def _plot_data_pyqtgraph(self):
        raise NotImplementedError

    def show(self):
        """(Re)open the widget window."""
        if self._window is not None:
            self.open = True
            self._window.present()

    @property
    def window(self):
        return self._window

    @property
    def plot_item(self):
        return self._axes


class SliceRangeSelectorWidgetPyQtGraph(_RangeSelectorMixin, SliceRangeSelectorWidget):
    """Widget for selecting data ranges by time, in a pyqtgraph Qt window.

    The timestamps of the selected ranges can be extracted from :attr:`ranges`, while the slices
    can be extracted from :attr:`slices`. The window never blocks.

    Actions
    -------
    left-drag / right-drag / mouse wheel
        Pan / zoom (pyqtgraph defaults).
    shift + left-click
        Define time ranges by clicking the left and then the right boundary of the region you
        wish to select.
    shift + right-click
        Remove previously selected time range.

    Parameters
    ----------
    channel_slice : :class:`~lumicks.pylake.channel.Slice`
        Data slice.
    plot_widget : pyqtgraph.PlotWidget, optional
        If supplied, the plot widget in which to plot (must use an `EditViewBox`). Otherwise a
        new window is opened.
    show : bool, optional
        Show widget. Default is True.
    downsample : int, optional
        Only plot every n-th data point.
    **kwargs
        Arguments forwarded to :meth:`pyqtgraph.PlotItem.plot`.
    """

    def __init__(self, channel_slice, plot_widget=None, show=True, downsample=None, **kwargs):
        SliceRangeSelectorWidget.__init__(
            self, channel_slice, axes=_NO_AXES, show=False, downsample=downsample, **kwargs
        )
        self._setup_pyqtgraph(plot_widget, show)

    def _x_from_plot(self, x):
        return x * 1e9 + self.time[0]  # convert seconds to timestamp

    def _plot_data_pyqtgraph(self):
        step = self.downsample or 1
        self._axes.plot(
            (self.slice.timestamps[::step] - self.time[0]) * 1e-9,
            self.slice.data[::step],
            **self.kwargs,
        )
        labels = self.slice.labels
        self._axes.setLabel("bottom", f"{labels.get('x', 'Time')} (s)")
        self._axes.setLabel("left", label_from_matplotlib(labels.get("y", "y")))
        self._axes.setTitle(labels.get("title", ""))


class FdTimeRangeSelectorWidgetPyQtGraph(SliceRangeSelectorWidgetPyQtGraph, FdTimeRangeSelectorWidget):
    """Widget for selecting F,d curve ranges by time, in a pyqtgraph Qt window.

    Parameters
    ----------
    fd_curve : :class:`~lumicks.pylake.fdcurve.FdCurve`
        A force extension curve.
    plot_widget : pyqtgraph.PlotWidget, optional
        If supplied, the plot widget in which to plot. Otherwise a new window is opened.
    show : bool, optional
        Show widget. Default is True.
    """

    def __init__(self, fd_curve, plot_widget=None, show=True):
        self.fd_curve = fd_curve
        super().__init__(fd_curve.f, plot_widget, show)


class FdDistanceRangeSelectorWidgetPyQtGraph(_RangeSelectorMixin, FdDistanceRangeSelectorWidget):
    """Widget for selecting F,d curve ranges by distance, in a pyqtgraph Qt window.

    Parameters
    ----------
    fd_curve : :class:`~lumicks.pylake.fdcurve.FdCurve`
        A force extension curve.
    plot_widget : pyqtgraph.PlotWidget, optional
        If supplied, the plot widget in which to plot. Otherwise a new window is opened.
    show : bool, optional
        Show widget. Default is True.
    max_gap : int, optional
        Sometimes the distance bounds are exceeded by short sections of data due to noise. The
        max_gap parameter controls how many data points have to exceed the threshold to be
        considered not part of the slice. Default is 0.
    """

    def __init__(self, fd_curve, plot_widget=None, show=True, max_gap=0):
        FdDistanceRangeSelectorWidget.__init__(
            self, fd_curve, axes=_NO_AXES, show=False, max_gap=max_gap
        )
        self._setup_pyqtgraph(plot_widget, show)

    def _plot_data_pyqtgraph(self):
        self._axes.plot(
            self.fd_curve.d.data,
            self.fd_curve.f.data,
            pen=None,
            symbol="o",
            symbolSize=4,
            symbolPen=None,
            symbolBrush="#1f77b4",
        )
        self._axes.setLabel("bottom", label_from_matplotlib(self.fd_curve.d.labels.get("y", "distance")))
        self._axes.setLabel("left", label_from_matplotlib(self.fd_curve.f.labels.get("y", "force")))
        self._axes.setTitle(self.fd_curve.name)


class _BaseRangeSelectorPyQtGraph(BaseRangeSelector):
    _window_title = "F,d range selector"

    def __init__(self, fd_curves):
        if len(fd_curves) == 0:
            raise ValueError(
                "F,d selector widget cannot open without a non-empty dictionary containing F,d "
                "curves."
            )

        self._window = WidgetWindow(self._window_title)
        self._plot_widget = make_plot_widget()
        self._curve_selector = QtWidgets.QComboBox()

        central = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(central)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("curve"))
        top.addWidget(self._curve_selector, stretch=1)
        layout.addLayout(top)
        layout.addWidget(self._plot_widget, stretch=1)
        layout.addWidget(QtWidgets.QLabel(_HELP))
        self._window.setCentralWidget(central)

        self.axes = self._plot_widget.getPlotItem()
        self.active_plot = None
        self.selectors = {key: self._add_widget(curve) for key, curve in fd_curves.items()}

        keys = list(fd_curves.keys())
        self._curve_selector.addItems([str(key) for key in keys])
        self._curve_selector.currentIndexChanged.connect(lambda idx: self.update_plot(keys[idx]))
        self.update_plot(keys[0])

        self._window.resize(1000, 600)
        self._window.present()

    def select_curve(self, curve):
        """Show a different curve."""
        self._curve_selector.setCurrentIndex(list(self.selectors).index(curve))

    def show(self):
        """(Re)open the widget window."""
        self._window.present()

    @property
    def window(self):
        return self._window


class FdRangeSelectorPyQtGraph(_BaseRangeSelectorPyQtGraph):
    """Widget for selecting time ranges in multiple F,d curves, in a pyqtgraph Qt window.

    Select the curve with the drop down menu at the top. Read the results from :attr:`ranges` or
    :attr:`fdcurves`. The window never blocks.

    Actions
    -------
    left-drag / right-drag / mouse wheel
        Pan / zoom (pyqtgraph defaults).
    shift + left-click
        Define time ranges by clicking the left and then the right boundary of the region you
        wish to select.
    shift + right-click
        Remove previously selected time range.

    Parameters
    ----------
    fd_curves : dict
        Dictionary of :class:`~lumicks.pylake.fdcurve.FdCurve`.
    """

    def _add_widget(self, curve):
        return FdTimeRangeSelectorWidgetPyQtGraph(curve, self._plot_widget, show=False)


class FdDistanceRangeSelectorPyQtGraph(_BaseRangeSelectorPyQtGraph):
    """Widget for selecting distance ranges in multiple F,d curves, in a pyqtgraph Qt window.

    Select the curve with the drop down menu at the top. Read the results from :attr:`ranges` or
    :attr:`fdcurves`. The window never blocks.

    Actions
    -------
    left-drag / right-drag / mouse wheel
        Pan / zoom (pyqtgraph defaults).
    shift + left-click
        Define distance ranges by clicking the left and then the right boundary of the region you
        wish to select.
    shift + right-click
        Remove previously selected distance range.

    Parameters
    ----------
    fd_curves : dict
        Dictionary of :class:`~lumicks.pylake.fdcurve.FdCurve`.
    max_gap : int
        Sometimes the distance bounds are exceeded by short sections of data due to noise. The
        max_gap parameter controls how many data points have to exceed the threshold to be
        considered not part of the slice.
    """

    def __init__(self, fd_curves, max_gap=3):
        self._max_gap = max_gap
        super().__init__(fd_curves)

    def _add_widget(self, curve):
        return FdDistanceRangeSelectorWidgetPyQtGraph(
            curve, self._plot_widget, show=False, max_gap=self._max_gap
        )
