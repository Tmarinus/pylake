"""Show the fluorescence check ("fluocheck") recorded before a kymograph, next to it.

Bluelake kymographs are sometimes preceded by a short check recording, saved as a separate file
with the same name plus "fluocheck", e.g.::

    20261120-180304 Kymograph b36 t-1 _23kb nucleo ledgf 1nmL 9nmU_ fluocheck.h5
    20261120-180311 Kymograph b36 t-1 _23kb nucleo ledgf 1nmL 9nmU_.h5

:func:`find_fluocheck` finds that file for a kymograph and :func:`attach_fluocheck` adds a
"Show fluocheck" button to a :class:`KymoWidgetPyQtGraph`. The fluocheck is shown to the left of the
kymograph, with the same position (y) axis: the y range and zoom are linked, the time axis is
separate. Display only; the fluocheck is never used for tracking.

This feature is self-contained. To remove it: delete this file and the lines marked
``# fluocheck`` in ``kymograph_app.py``. The widget only provides generic extension points for it
(``_image_row``, ``_plot_column``, ``_channel_box_layout``, ``_display_listeners``).
"""

import re
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from lumicks.pylake.adjustments import colormaps

from .detail.plotting import (
    PixelPreservingView,
    view_box,
    kymo_extent,
    _lookup_cmap,
    with_scrollbar,
    make_plot_widget,
)

_TIMESTAMP = re.compile(r"^(\d{8}-\d{6})\s+")
_COPY = re.compile(r"\s+\(\d+\)$")
_FLUOCHECK = re.compile(r"\s+fluocheck$", re.IGNORECASE)


def _name_parts(stem):
    """Split a Bluelake file name into (timestamp, name), without the timestamp and copy number.

    "20261120-180311 Kymograph b36 (2)" -> ("20261120-180311", "Kymograph b36")
    """
    match = _TIMESTAMP.match(stem)
    timestamp = match.group(1) if match else ""
    name = _COPY.sub("", stem[match.end() if match else 0 :]).strip()
    return timestamp, name


def find_fluocheck(path):
    """Find the fluocheck file recorded for the kymograph file `path`, or None.

    A fluocheck is an HDF5 file in the same folder whose name (ignoring the timestamp at the
    start and a copy number such as " (2)" at the end) is the kymograph's name plus " fluocheck".
    When there are several, the last one recorded before the kymograph is used (by the
    timestamps in the names); without such timestamps, the last one by name.
    """
    path = Path(path)
    timestamp, name = _name_parts(path.stem)
    if _FLUOCHECK.search(name):
        return None  # this is a fluocheck itself

    candidates = []
    for other in path.parent.glob("*.h5"):
        if other == path:
            continue
        other_timestamp, other_name = _name_parts(other.stem)
        match = _FLUOCHECK.search(other_name)
        if not match or other_name[: match.start()] != name:
            continue
        recorded_before = not timestamp or not other_timestamp or other_timestamp <= timestamp
        candidates.append((recorded_before, other_timestamp, other.name, other))

    return max(candidates)[-1] if candidates else None


def check_alignment(kymo, fluocheck, rtol=1e-6):
    """Raise ValueError if the position (y) axes of the two kymographs don't match exactly."""
    problems = []
    if fluocheck._num_pixels[0] != kymo._num_pixels[0]:
        problems.append(
            f"pixels per line: {fluocheck._num_pixels[0]} (fluocheck) vs {kymo._num_pixels[0]}"
        )
    if not np.allclose(fluocheck.pixelsize[0], kymo.pixelsize[0], rtol=rtol):
        problems.append(f"pixel size: {fluocheck.pixelsize[0]} (fluocheck) vs {kymo.pixelsize[0]}")
    if fluocheck.axis_labels[1] != kymo.axis_labels[1]:
        problems.append(
            f"position unit: {fluocheck.axis_labels[1]!r} (fluocheck) vs {kymo.axis_labels[1]!r}"
        )
    if not problems:
        y_fluocheck, y_kymo = kymo_extent(fluocheck)[2:], kymo_extent(kymo)[2:]
        scale = abs(y_kymo[0] - y_kymo[1])
        if not np.allclose(y_fluocheck, y_kymo, rtol=0, atol=rtol * scale):
            problems.append(f"position range: {y_fluocheck} (fluocheck) vs {y_kymo}")
    if problems:
        raise ValueError(
            "The position axis of the fluocheck does not match the kymograph:\n- "
            + "\n- ".join(problems)
        )


def _render(kymo, display_channel, cmap, low=50, high=99.5):
    """Image of the fluocheck for the displayed colours, with equalized contrast.

    Each colour is scaled from its own photon counts: black at the `low` percentile, white at the
    `high` percentile (same as "Equalize colours"). Returns (image, lookup table or None).
    """
    colours = ("red", "green", "blue")

    def scaled(colour):
        counts = np.asarray(kymo.get_image(colour), dtype=float)
        lower, upper = np.percentile(counts, [low, high])
        if upper <= lower:
            upper = max(np.max(counts), lower + 1)
        return np.clip((counts - lower) / (upper - lower), 0, 1)

    if display_channel in colours:
        cmap = cmap if cmap is not None else colormaps._get_default_colormap(display_channel)
        lut = (_lookup_cmap(cmap)(np.linspace(0, 1, 256)) * 255).astype(np.uint8)
        return scaled(display_channel), lut

    image = np.zeros(kymo.get_image("red").shape + (3,))
    for idx, colour in enumerate(colours):
        if colour[0] in display_channel:
            image[:, :, idx] = scaled(colour)
    return image, None


class FluocheckPanel:
    """Plot of a fluocheck to the left of a kymotracking widget, sharing its position axis."""

    def __init__(self, widget, fluocheck, source=None):
        self._widget = widget
        self.kymo = fluocheck
        self.source = source
        self.error = None
        try:
            check_alignment(widget._kymo, fluocheck)
        except ValueError as error:
            self.error = str(error)

        self.plot_widget = make_plot_widget()
        self._view_box = view_box(self.plot_widget)
        self._view_box.invertY(True)
        plot_item = self.plot_widget.getPlotItem()
        plot_item.setTitle(f"fluocheck: {fluocheck.name}")
        plot_item.setLabel("bottom", fluocheck.axis_labels[0])
        plot_item.setLabel("left", fluocheck.axis_labels[1])

        self._image = pg.ImageItem(axisOrder="row-major")
        plot_item.addItem(self._image)
        extent = kymo_extent(fluocheck)
        left, right, bottom, top = extent
        self._rect = QtCore.QRectF(left, top, right - left, bottom - top)
        self._x_range = (left, right)

        self._view_box.setRange(xRange=(left, right), yRange=(top, bottom), padding=0)
        self._pixel_view = PixelPreservingView(
            self.plot_widget, extent, fluocheck.get_image("red").shape
        )
        self.column = with_scrollbar(self.plot_widget, self._pixel_view.scrollbar)
        self.column.setVisible(False)
        self._linked = False

    @property
    def visible(self):
        return self.column.isVisible()

    def set_visible(self, visible):
        if visible and self.error:
            raise ValueError(self.error)
        if visible:
            self.render()
            if not self._linked:
                # Same position axis as the kymograph: the y range and zoom follow it (both ways)
                self._view_box.setYLink(self._widget._view_box)
                self._linked = True
        self.column.setVisible(visible)

    def render(self):
        """Draw the fluocheck for the colours displayed in the widget."""
        image, lut = _render(self.kymo, self._widget._display_channel, self._widget._cmap)
        self._image.setLookupTable(lut)
        self._image.setImage(image, autoLevels=False, levels=(0.0, 1.0))
        self._image.setRect(self._rect)  # after setImage: the rect is mapped using the image size

    def show_whole_time_range(self):
        """Zoom the time axis out as far as allowed (the whole fluocheck, if it fits)."""
        self._view_box.setXRange(*self._x_range, padding=0)
        self._pixel_view.update_limits()


def attach_fluocheck(widget, fluocheck, source=None):
    """Add a "Show fluocheck" button to `widget` that shows `fluocheck` left of the kymograph.

    Parameters
    ----------
    widget : KymoWidgetPyQtGraph
        Kymotracking widget (created with its controls).
    fluocheck : lumicks.pylake.kymo.Kymo
        The fluocheck kymograph.
    source : str or Path, optional
        File the fluocheck was loaded from (shown in the button's tooltip).

    Returns
    -------
    FluocheckPanel
    """
    panel = FluocheckPanel(widget, fluocheck, source)

    # Put the fluocheck left of the kymograph in a splitter, so its width can be adjusted
    row_layout = widget._image_row.layout()
    plot_column = widget._plot_column
    index = row_layout.indexOf(plot_column)
    row_layout.removeWidget(plot_column)
    splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
    splitter.setChildrenCollapsible(False)
    splitter.addWidget(panel.column)
    splitter.addWidget(plot_column)
    splitter.setStretchFactor(0, 0)
    splitter.setStretchFactor(1, 1)
    row_layout.insertWidget(index, splitter, stretch=1)
    panel.splitter = splitter

    button = QtWidgets.QPushButton("Show fluocheck")
    button.setCheckable(True)
    name = Path(source).name if source else fluocheck.name
    button.setToolTip(
        f"Show the fluorescence check recorded before this kymograph, left of it, with the same "
        f"position axis (display only).\n\n{name}"
    )

    def toggled(checked):
        try:
            panel.set_visible(checked)
        except ValueError as error:
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)
            widget.log("status", str(error))
            QtWidgets.QMessageBox.warning(widget.window, "Fluocheck doesn't match", str(error))
            return
        button.setText("Hide fluocheck" if checked else "Show fluocheck")
        if checked:
            # Wide enough to show the whole fluocheck (one scan line per screen pixel at most)
            axis_width = 80
            lines = fluocheck.get_image("red").shape[1]
            width = min(lines + axis_width, splitter.width() // 3)
            splitter.setSizes([width, max(splitter.width() - width, 1)])
            # Once the panel has its size
            QtCore.QTimer.singleShot(0, panel.show_whole_time_range)

    button.toggled.connect(toggled)
    widget._channel_box_layout.addWidget(button)
    widget._display_listeners.append(lambda: panel.visible and panel.render())
    panel.button = button
    widget._fluocheck = panel
    return panel
