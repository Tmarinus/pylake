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
(``_image_row``, ``_plot_column``, ``_channel_box_layout``, ``_display_listeners``,
``_state_extensions``).
"""

import re
from pathlib import Path

import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets

from lumicks.pylake.adjustments import colormaps

from .detail.plotting import (
    ImageHandle,
    PixelPreservingView,
    view_box,
    kymo_extent,
    with_scrollbar,
    make_plot_widget,
)

COLOURS = ("red", "green", "blue")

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


def _linear_fit(counts, plotted):
    """(scale, offset) such that plotted = scale * counts + offset (pylake's display scaling).

    Only values that weren't clipped to [0, 1] are used. Falls back to (1, 0) when it can't be
    determined (e.g. a colour without any photons)."""
    counts = np.asarray(counts, dtype=float).ravel()
    plotted = np.asarray(plotted, dtype=float).ravel()
    def spread(values):
        return np.ptp(values) if values.size else 0

    inside = (plotted > 0) & (plotted < 1)
    if spread(counts[inside]) == 0:
        inside = np.ones_like(inside)
    if spread(counts[inside]) == 0:
        return 1.0, 0.0
    scale, offset = np.polyfit(counts[inside], plotted[inside], 1)
    return (float(scale), float(offset)) if scale > 0 else (1.0, 0.0)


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
        # No title and no position label (the kymograph next to it has them), only tick labels.
        # An empty title keeps the plot area at the same height as the kymograph's, so both have
        # the same position scale; a real title would also stop the plot from getting narrower
        # than its text.
        plot_item.setTitle(" ")
        plot_item.setLabel("bottom", fluocheck.axis_labels[0])

        # Drawn like the kymograph (same colour handling), with its own contrast and histogram
        # panel ("Equalize colours" / "Reset contrast"), shown left of the plot on request
        self._image = ImageHandle()
        plot_item.addItem(self._image.item)
        self.histogram = self._image.create_histogram(equalize=self.equalize)
        self.histogram.setVisible(False)
        self._contrast_states = {}  # contrast per view (rgb / single colour), like the kymograph
        self._shown_contrast_key = None
        self._rgb_plot_data = None

        # Optionally, the contrast follows the kymograph's (in photon counts, see `_to_fluocheck`)
        self._own_contrast_controls = self.histogram.findChildren(QtWidgets.QPushButton)
        self.link_button = QtWidgets.QPushButton("Link to kymograph")
        self.link_button.setCheckable(True)
        self.link_button.setToolTip(
            "Use the kymograph's contrast for the fluocheck: the same photon count gets the same "
            "colour in both. While linked, the fluocheck's own contrast controls are disabled."
        )
        self.link_button.toggled.connect(self.set_contrast_linked)
        self.histogram.layout().addWidget(self.link_button)
        self._mappings = {}  # per view: photon counts -> plot data, for kymograph and fluocheck
        widget._histogram.item.sigLevelsChanged.connect(self._follow_kymograph)

        extent = kymo_extent(fluocheck)
        self._extent = extent
        left, right, bottom, top = extent
        self._x_range = (left, right)

        self._view_box.setRange(xRange=(left, right), yRange=(top, bottom), padding=0)
        self._pixel_view = PixelPreservingView(
            self.plot_widget, extent, fluocheck.get_image("red").shape
        )
        self.column = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(self.column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.histogram)
        layout.addWidget(with_scrollbar(self.plot_widget, self._pixel_view.scrollbar), stretch=1)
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

    def _plot_data(self, display):
        adjustment = self._widget._adjustment
        if display in COLOURS:
            return self.kymo._get_plot_data(display, adjustment)
        # Colour combinations: scaled using all three colours, hidden colours blanked (as in the
        # kymograph), so toggling a colour doesn't rescale the others
        if self._rgb_plot_data is None:
            self._rgb_plot_data = self.kymo._get_plot_data("rgb", adjustment)
        image = self._rgb_plot_data.copy()
        for idx, colour in enumerate(COLOURS):
            if colour[0] not in display:
                image[:, :, idx] = 0
        return image

    def render(self):
        """Draw the fluocheck for the colours displayed in the widget.

        The contrast is kept per view (all colour combinations share one, each single colour has
        its own). A view is equalized the first time it is shown.
        """
        if self._shown_contrast_key is not None:
            self._contrast_states[self._shown_contrast_key] = self._image.contrast_state()

        display = self._widget._display_channel
        single = display in COLOURS
        cmap = self._widget._cmap
        self._image.set_cmap(
            cmap if cmap is not None and single else colormaps._get_default_colormap(display)
        )
        self._image.reset_contrast()
        self._image.show(
            self._plot_data(display),
            display if single else "rgb",
            self._widget._adjustment,
            self._extent,
        )

        key = display if single else "rgb"
        self._shown_contrast_key = key
        if self.contrast_linked:
            self._follow_kymograph()
        elif key in self._contrast_states:
            self._image.restore_contrast(self._contrast_states[key])
        else:
            self.equalize()

    def equalize(self, low=50, high=99.5):
        """Make all colours of the fluocheck roughly equally visible (display only)."""
        source = None if self._widget._display_channel in COLOURS else self._rgb_plot_data
        self._image.equalize(low, high, source=source)

    def reset_contrast(self):
        """Go back to pylake's default contrast for the fluocheck (display only)."""
        self._image.reset_contrast()

    @property
    def contrast_visible(self):
        return not self.histogram.isHidden()

    def set_contrast_visible(self, visible):
        """Show or hide the histogram panel with the contrast controls of the fluocheck."""
        self.histogram.setVisible(visible)

    @property
    def contrast_linked(self):
        return self.link_button.isChecked()

    def set_contrast_linked(self, linked):
        """Let the fluocheck's contrast follow the kymograph's (display only).

        The kymograph's contrast limits are converted to photon counts and back to the
        fluocheck's display units, so the same photon count looks the same in both (for RGB,
        pylake scales each image by its own maximum, so the raw limits would not match). When
        unlinked, the fluocheck keeps the contrast it had and can be adjusted on its own again.
        """
        if self.link_button.isChecked() != linked:
            self.link_button.setChecked(linked)  # calls this again through the signal
            return
        for control in self._own_contrast_controls:
            control.setEnabled(not linked)
        self.histogram.widget.setEnabled(not linked)
        if linked:
            self._follow_kymograph()

    def _mapping(self, key):
        """Per colour (scale, offset) from photon counts to plot data, for the kymograph and the
        fluocheck, in view `key` ("rgb" or a single colour)."""
        if key not in self._mappings:
            if key in COLOURS:
                identity = [(1.0, 0.0)]  # single colours are shown as photon counts
                self._mappings[key] = identity, identity
            else:
                widget = self._widget
                kymo_rgb = widget._kymo._get_plot_data("rgb", widget._adjustment)
                if self._rgb_plot_data is None:
                    self._rgb_plot_data = self.kymo._get_plot_data("rgb", widget._adjustment)
                self._mappings[key] = (
                    [_linear_fit(widget._kymo.get_image(c), kymo_rgb[..., i]) for i, c in enumerate(COLOURS)],
                    [_linear_fit(self.kymo.get_image(c), self._rgb_plot_data[..., i]) for i, c in enumerate(COLOURS)],
                )
        return self._mappings[key]

    def _to_fluocheck(self, key, levels):
        """Convert contrast limits of the kymograph to those of the fluocheck (same photons)."""
        kymo_map, fluocheck_map = self._mapping(key)
        converted = []
        for (low, high), (a_k, b_k), (a_f, b_f) in zip(levels, kymo_map, fluocheck_map):
            converted.append(tuple(a_f * (value - b_k) / a_k + b_f for value in (low, high)))
        return converted

    def _follow_kymograph(self, *args):
        if not self.contrast_linked or self._shown_contrast_key is None:
            return
        key = self._shown_contrast_key
        levels = self._to_fluocheck(key, self._kymograph_levels())
        if key in COLOURS:
            self._image.restore_contrast({"level_mode": "mono", "levels": levels[0]})
        else:
            self._image.restore_contrast({"level_mode": "rgba", "levels": levels + [(0.0, 1.0)]})

    def _kymograph_levels(self):
        """Contrast limits of the kymograph: one (low, high) for a single colour view, one per
        colour for RGB (also when its histogram uses one range for all colours)."""
        histogram = self._widget._histogram.item
        levels = histogram.getLevels()
        if self._shown_contrast_key in COLOURS:
            return [tuple(levels)]
        if histogram.levelMode == "mono":
            return [tuple(levels)] * 3
        return [tuple(level) for level in levels[:3]]

    def show_whole_time_range(self):
        """Zoom the time axis out as far as allowed (the whole fluocheck, if it fits)."""
        self._view_box.setXRange(*self._x_range, padding=0)
        self._pixel_view.update_limits()

    def _after_shown(self):
        """Once the window has its layout: restore the panel width and time range of a saved
        state, or show the whole fluocheck."""
        width, self._restore_width = getattr(self, "_restore_width", None), None
        if width and self.visible:
            total = sum(self.splitter.sizes())
            self.splitter.setSizes([width, max(total - width, 1)])
        x_range, self._restore_x_range = getattr(self, "_restore_x_range", None), None
        if x_range is None:
            self.show_whole_time_range()
        else:
            self._view_box.setXRange(*x_range, padding=0)
            self._pixel_view.update_limits()

    def get_state(self):
        """Settings of the fluocheck panel, stored in the widget state."""
        contrast = dict(self._contrast_states)
        if self._shown_contrast_key is not None:
            contrast[self._shown_contrast_key] = self._image.contrast_state()
        return {
            "source": str(self.source) if self.source else None,
            "visible": self.visible,
            "contrast_visible": self.contrast_visible,
            "linked": self.contrast_linked,
            "contrast": contrast,
            "x_range": tuple(float(x) for x in self._view_box.viewRange()[0]),
            "width": self.splitter.sizes()[0] if self.visible else None,
        }

    def set_state(self, state):
        """Restore settings returned by :meth:`get_state`."""
        if state.get("source") and self.source and Path(state["source"]).name != Path(self.source).name:
            self._widget.log(
                "status",
                f"The saved fluocheck settings are for {Path(state['source']).name}, not "
                f"{Path(self.source).name}; using the fluocheck's own settings.",
            )
            return

        self._contrast_states = {k: v for k, v in state.get("contrast", {}).items() if v is not None}
        self._shown_contrast_key = None  # don't overwrite the restored contrast
        self.link_button.setChecked(False)  # restored below, after the contrast
        if state.get("x_range") is not None:
            self._restore_x_range = tuple(state["x_range"])
        self._restore_width = state.get("width")

        was_visible = self.visible
        self.button.setChecked(bool(state.get("visible")))  # showing it renders and sets the range
        if was_visible and self.visible:
            self.render()  # with the restored contrast states
            QtCore.QTimer.singleShot(0, self._after_shown)
        self.contrast_button.setChecked(bool(state.get("contrast_visible")))
        self.link_button.setChecked(bool(state.get("linked")))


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
        contrast_button.setEnabled(checked)
        if checked:
            # Wide enough to show the whole fluocheck (one scan line per screen pixel at most)
            axis_width = 80
            lines = fluocheck.get_image("red").shape[1]
            width = lines + axis_width + (histogram_width() if panel.contrast_visible else 0)
            width = min(width, splitter.width() // 2)
            splitter.setSizes([width, max(splitter.width() - width, 1)])
            # Once the panel has its size
            QtCore.QTimer.singleShot(0, panel._after_shown)

    def histogram_width():
        return panel.histogram.sizeHint().width()

    contrast_button = QtWidgets.QPushButton("Fluocheck contrast")
    contrast_button.setCheckable(True)
    contrast_button.setEnabled(False)
    contrast_button.setToolTip(
        "Show the contrast controls of the fluocheck (histogram, \"Equalize colours\", \"Reset "
        "contrast\") left of it. Display only. Available while the fluocheck is shown."
    )

    def contrast_toggled(checked):
        panel.set_contrast_visible(checked)
        # Make room for the panel (or give it back), without squeezing the fluocheck plot
        sizes = splitter.sizes()
        change = histogram_width() if checked else -histogram_width()
        new_width = max(min(sizes[0] + change, splitter.width() // 2), 1)
        splitter.setSizes([new_width, max(sum(sizes) - new_width, 1)])

    button.toggled.connect(toggled)
    contrast_button.toggled.connect(contrast_toggled)
    buttons = QtWidgets.QHBoxLayout()
    buttons.setSpacing(3)
    buttons.addWidget(button)
    buttons.addWidget(contrast_button)
    widget._channel_box_layout.addLayout(buttons)
    widget._display_listeners.append(lambda: panel.visible and panel.render())
    panel.button = button
    panel.contrast_button = contrast_button
    # Stored in (and restored from) the widget state
    widget._state_extensions["fluocheck"] = (panel.get_state, panel.set_state)
    widget._fluocheck = panel
    return panel
