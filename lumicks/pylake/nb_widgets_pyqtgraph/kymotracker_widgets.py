import pickle
import warnings
from copy import copy

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from lumicks.pylake.adjustments import colormaps, no_adjustment
from lumicks.pylake.kymotracker.kymotrack import KymoTrackGroup
from lumicks.pylake.nb_widgets.detail.undostack import UndoStack
from lumicks.pylake.nb_widgets.kymotracker_widgets import (
    KymoWidget,
    KymoWidgetGreedy,
    _get_default_parameters,
)

from .detail.qt import WidgetWindow
from .detail.plotting import (
    COLOR_CYCLE,
    LogPanel,
    ImageHandle,
    EdgeResizableROI,
    RectangleIndicator,
    view_box,
    kymo_extent,
    screen_span,
    make_plot_widget,
    with_scrollbar,
    image_with_histogram,
    label_from_matplotlib,
    PixelPreservingView,
)

MODES = ["Track", "Remove Tracks", "Connect Tracks", "Split Tracks"]
_STATE_FILTER = "Widget state (*.pkl);;All files (*)"
_TRACKS_FILTER = "Tracks (*.csv *.txt);;All files (*)"
COLORS = ("red", "green", "blue")


def _colors_of(channel):
    """Colours in a channel specification, e.g. "rg" -> ("red", "green")."""
    if channel in COLORS:
        return (channel,)
    letters = {"r": "red", "g": "green", "b": "blue"}
    if not channel or not set(channel).issubset(letters):
        raise ValueError(
            f"channel must be 'red', 'green', 'blue' or a combination of 'r', 'g' and/or 'b', "
            f"got '{channel}'."
        )
    return tuple(color for color in COLORS if color[0] in channel)


def _channel_name(colors):
    """Channel specification pylake understands, e.g. ("green", "red") -> "rg"."""
    colors = [color for color in COLORS if color in colors]
    if not colors:
        raise ValueError("At least one colour has to be shown.")
    return colors[0] if len(colors) == 1 else "".join(color[0] for color in colors)


def _brightest_channel(kymo, colors):
    """Colour with the highest signal (98th percentile of the photon counts)."""
    return max(
        colors,
        key=lambda color: (
            np.percentile(image := kymo.get_image(color), 98),
            np.mean(image),
        ),
    )


class _AxesAdapter:
    """Exposes the matplotlib axes methods that :class:`KymoWidget` relies on (limits and labels).

    Limits follow matplotlib's convention for images with ``origin="upper"``, i.e. `get_ylim`
    returns (bottom, top) with bottom > top. This keeps widget states interchangeable with the
    matplotlib widget.
    """

    def __init__(self, plot_item):
        self._plot_item = plot_item
        self._viewbox = plot_item.getViewBox()
        self._labels = {"bottom": "", "left": ""}

    def get_xlim(self):
        return tuple(self._viewbox.viewRange()[0])

    def set_xlim(self, lims):
        self._viewbox.setXRange(*sorted(lims), padding=0)

    def get_ylim(self):
        lower, upper = self._viewbox.viewRange()[1]
        return (upper, lower) if self._viewbox.yInverted() else (lower, upper)

    def set_ylim(self, lims):
        self._viewbox.setYRange(*sorted(lims), padding=0)

    def set_xlabel(self, label):
        self._labels["bottom"] = label
        self._plot_item.setLabel("bottom", label_from_matplotlib(label))

    def set_ylabel(self, label):
        self._labels["left"] = label
        self._plot_item.setLabel("left", label_from_matplotlib(label))

    def get_xlabel(self):
        return self._labels["bottom"]

    def get_ylabel(self):
        return self._labels["left"]


class _Tool:
    """Mouse interaction that can be switched on and off (the equivalent of the matplotlib
    widgets/callbacks used by :class:`KymoWidget`). All coordinates are in data units."""

    def __init__(self):
        self.active = False

    def set_active(self, state):
        self.active = state

    def press(self, x, y):
        """Start of an edit drag. Return True to accept the drag."""
        return False

    def drag(self, x, y):
        pass

    def release(self, x, y):
        pass

    def click(self, x, y):
        """Edit click. Return True when handled."""
        return False


class _RectangleTool(_Tool):
    """Draw a selection box with an edit drag. The box can then be resized by dragging its border
    and moved by dragging its inside. Nothing happens until the box is applied."""

    minimum_span_px = 5  # same as the matplotlib RectangleSelector used in KymoWidget

    def __init__(self, viewbox, on_change=None, on_activate=None):
        super().__init__()
        self._viewbox = viewbox
        self._on_change = on_change
        self._on_activate = on_activate
        self._indicator = RectangleIndicator(viewbox)
        self._start = None
        self.roi = None

    def press(self, x, y):
        self._start = QtCore.QPointF(x, y)
        return True

    def drag(self, x, y):
        if self._start is not None:
            self._indicator.update(self._start, QtCore.QPointF(x, y))

    def release(self, x, y):
        self._indicator.hide()
        start, self._start = self._start, None
        if start is None:
            return

        end = QtCore.QPointF(x, y)
        span_x, span_y = screen_span(self._viewbox, start, end)
        if span_x > self.minimum_span_px and span_y > self.minimum_span_px:
            self.set_rect((start.x(), start.y()), (end.x(), end.y()))

    @property
    def rect(self):
        """Selected rectangle as ((x0, y0), (x1, y1)), or None."""
        if self.roi is None:
            return None
        x0, y0, x1, y1 = self.roi.rect()
        return (x0, y0), (x1, y1)

    def set_rect(self, p1, p2):
        if self.roi is None:
            self.roi = EdgeResizableROI((0, 0), (1, 1))
            self.roi.sigActivated.connect(lambda roi: self._on_activate and self._on_activate())
            self._viewbox.addItem(self.roi, ignoreBounds=True)
        self.roi.set_rect(p1[0], p1[1], p2[0], p2[1])
        if self._on_change:
            self._on_change()

    def clear(self):
        if self.roi is not None:
            self._viewbox.removeItem(self.roi)
            self.roi = None

    def set_pen(self, color):
        if self.roi is not None:
            self.roi.setPen(pg.mkPen(color, width=1.5))


class _TrackConnector(_Tool):
    """Connect two tracks by dragging from a point of one to a point of the other.

    With `from_active_track`, the drag starts at the point of the active track nearest to the
    mouse (wherever the mouse is), if a track is active.
    """

    def __init__(self, widget, from_active_track=False):
        super().__init__()
        self._widget = widget
        self._from_active_track = from_active_track
        self._clicked_track_info = None
        self._line = None

    def press(self, x, y):
        self._clicked_track_info = None
        active = self._widget.active_track if self._from_active_track else None
        hit = self._widget._nearest_node(x, y, track=active, cutoff=active is None)
        if hit is None:
            return False

        track_index, *track_info = hit
        self._clicked_track_info = [self._widget.tracks[int(track_index)], *track_info]
        return True

    def drag(self, x, y):
        if self._clicked_track_info is None:
            return

        track, node_index, *_ = self._clicked_track_info
        xs = [track.seconds[int(node_index)], x]
        ys = [track.position[int(node_index)], y]
        if self._line is None:
            self._line = pg.PlotDataItem(xs, ys, pen=pg.mkPen("r", width=2))
            self._widget._view_box.addItem(self._line, ignoreBounds=True)
        else:
            self._line.setData(xs, ys)

    def release(self, x, y):
        if self._line is not None:
            self._widget._view_box.removeItem(self._line)
            self._line = None

        if self._clicked_track_info is None:
            return

        clicked_track_info, self._clicked_track_info = self._clicked_track_info, None
        hit = self._widget._nearest_node(x, y)
        if hit is None:
            return

        # Explicit copy to make modifications. Current state pushed to undo stack on assignment.
        tracks = copy(self._widget.tracks)
        track_index, *track_info = hit
        released_track_info = [self._widget.tracks[int(track_index)], *track_info]
        clicked = [clicked_track_info, released_track_info]
        tracks._merge_tracks(*clicked[0][:2], *clicked[1][:2])

        # The merged track keeps the name of the first track (or of the second one)
        self._widget._inherit_identity(
            [clicked_track_info[0], released_track_info[0]],
            self._widget._new_tracks(tracks),
        )
        self._widget.tracks = tracks
        self._widget._update_tracks()


class _TrackSplitter(_Tool):
    def __init__(self, widget):
        super().__init__()
        self._widget = widget

    def click(self, x, y, track=None):
        """Split the track nearest to (x, y) there; with `track`, only if (x, y) is on that
        track. Returns True when the click was handled."""
        widget = self._widget
        hit = widget._nearest_node(x, y, track=track)
        if hit is None:
            if track is not None:
                widget.log("Alt + click on the active track to split it there")
            return True

        track_index, node_index, seconds, _ = hit

        # Explicit copy to ensure current state pushed to undo stack on assignment.
        tracks = copy(widget.tracks)

        # If we click _beyond_ the node, cut there! Without adding the check on seconds we get the
        # annoying case where the nearest is on the start of a long gap, but the line gets cut
        # _left_ of the gap.
        cut_point = int(node_index) + int(seconds < x)

        try:
            tracks._split_track(
                tracks[int(track_index)],
                cut_point,
                widget._algorithm_parameters["min_length"].value,
            )
        except ValueError:
            # Gracefully handle the case where we clicked an endpoint
            return True

        delta_count = len(tracks) - len(widget.tracks)
        if delta_count < 1:
            count, verb = ("One track", "was") if delta_count == 0 else ("Two tracks", "were")
            widget.log(
                "warning",
                f"{count} {verb} below the minimum length threshold and {verb} "
                f"filtered. Decrease the minimum length if this was not intended.",
            )

        # The earlier piece keeps the name
        pieces = sorted(widget._new_tracks(tracks), key=lambda track: track.seconds[0])
        widget._inherit_identity([widget.tracks[int(track_index)]], pieces[:1])

        widget.tracks = tracks
        widget._update_tracks()
        return True


class KymoWidgetPyQtGraph(KymoWidget):
    """Kymotracking widget that runs in a separate Qt window and plots with pyqtgraph.

    The window never blocks: in a notebook it stays open and responsive between cells, so you can
    interact with it and read results (e.g. :attr:`tracks`, :attr:`parameters`) from later cells.

    All tracking, refinement, saving/loading, undo and state logic is inherited from
    :class:`~lumicks.pylake.nb_widgets.kymotracker_widgets.KymoWidget`. This class only replaces
    the plotting and the user interface. Use a derived class (e.g.
    :class:`KymoWidgetGreedyPyQtGraph`) to track with a specific algorithm.

    Actions
    -------
    left-drag / right-drag / mouse wheel
        Pan / zoom (pyqtgraph defaults). Right-click opens the pyqtgraph context menu.
    shift + left-drag
        Draw a box (track / remove mode) or connect two tracks (connect mode).
    drag the box border / inside
        Resize / move the box.
    enter
        Track inside the box, in any mode.
    delete
        Remove the tracks completely inside the box, in any mode.
    esc, "Cancel box"
        Remove the box.
    double-click the box, "Apply box"
        Track or remove tracks inside the box, depending on the mode.
    left-click a track
        Make it the active track (:attr:`active_track`). Name it in the controls or with
        :meth:`name_track`; named tracks are available as :attr:`named_tracks`.
    shift + left-click
        Split a track (in split mode).
    ctrl + left-drag
        Connect the active track to the track where the mouse is released, in any mode. The
        connection starts at the point of the active track nearest to where the drag starts
        (without an active track: the track where the drag starts).
    alt + left-click on the active track
        Split the active track there, in any mode.
    histogram panel
        Adjust the contrast. This is display only: tracking always uses the raw photon counts.
        The red line marks the current minimum intensity (`pixel_threshold`).
    """

    _window_title = "Kymotracking widget"
    _cutoff_radius = 0.05  # We use a connection cutoff of 5% of the axis ranges

    # -- Public API ---------------------------------------------------------------------------

    @property
    def tracks(self):
        """Detected tracks.

        Returns
        -------
        KymoTrackGroup:
            Collection of detected tracks.
        """
        return self._tracks_history.state

    @tracks.setter
    def tracks(self, new_tracks):
        self._tracks_history.state = new_tracks
        # Assigning tracks from a notebook cell updates the window once control returns to the
        # event loop. Internal callers redraw immediately, which cancels this pending redraw.
        self._schedule_redraw()

    @property
    def parameters(self):
        """Current values of the algorithm parameters as a dictionary."""
        return {name: parameter.value for name, parameter in self._algorithm_parameters.items()}

    def set_parameter(self, name, value):
        """Set an algorithm parameter and update the controls in the window.

        Parameters
        ----------
        name : str
            Parameter name (see :attr:`parameters` for valid names).
        value : float
            New value.
        """
        if name not in self._algorithm_parameters:
            raise KeyError(
                f"Unknown parameter {name}. Valid parameters are: "
                f"{', '.join(self._algorithm_parameters.keys())}"
            )

        self._algorithm_parameters[name].value = value
        self._sync_parameter(name)

    @property
    def mode(self):
        """Current interaction mode."""
        return self._current_mode

    @mode.setter
    def mode(self, mode):
        if mode not in MODES:
            raise ValueError(f"Invalid mode {mode}. Valid modes are: {', '.join(MODES)}")
        self._set_mode(mode)

    def reset_contrast(self):
        """Reset the contrast of the currently displayed colours to the default (display only)."""
        self._image.reset_contrast()

    def equalize_colors(self, low=50, high=99.5):
        """Make all colours roughly equally visible (display only).

        Sets the contrast of each colour from its own data: the black point at the `low`
        percentile (roughly the background) and the white point at the `high` percentile. Colours
        without signal above their background are left unchanged. The contrast is kept until
        :meth:`reset_contrast` is called.

        Parameters
        ----------
        low, high : float
            Percentiles used for the black and white point of each colour.
        """
        # Use all three colours (also hidden ones), so the levels are right when a colour is
        # switched back on
        source = None if self._display_channel in COLORS else self._rgb_plot_data
        for idx in self._image.equalize(low, high, source=source):
            color = self._display_channel if self._display_channel in COLORS else COLORS[idx]
            self.log(f"{color.capitalize()} has too little signal to equalize; left as is.")

    @property
    def levels(self):
        """Displayed contrast limits (display only, does not affect tracking)."""
        return self._image.levels

    @property
    def histogram(self):
        """The histogram / LUT panel used to adjust the contrast."""
        return self._histogram

    @property
    def display_colors(self):
        """Colours shown in the window, e.g. ("red", "green", "blue"). Display only.

        Can be set with a channel specification ("rgb", "rg", "green", ...) or a list of colours.
        """
        return _colors_of(self._display_channel)

    @display_colors.setter
    def display_colors(self, colors):
        if isinstance(colors, str):
            colors = _colors_of(colors)
        self._set_display_channel(_channel_name(colors))

    @property
    def tracking_channel(self):
        """Colour channel used for tracking.

        It can only be changed while there are no tracks, so tracks never mix channels. Changing
        it resets the minimum intensity to the default for the new channel and clears the undo
        history.
        """
        return self._channel

    @tracking_channel.setter
    def tracking_channel(self, channel):
        self._set_tracking_channel(channel)

    def get_state(self):
        """Return the current widget state as a dictionary."""
        state = super().get_state()
        state["tracking_channel"] = self._channel
        state["display_channel"] = self._display_channel
        state["track_names"] = {
            idx: self._track_names[track]
            for idx, track in enumerate(self.tracks)
            if track in self._track_names
        }
        state["active_track"] = self.active_track_index
        # Display: contrast per view (including the one shown now) and the pending selection box
        contrast = dict(self._contrast_states)
        contrast[self._contrast_key()] = self._image.contrast_state()
        state["contrast"] = contrast
        state["selection"] = self.selection
        if self._source is not None:
            state["source"] = dict(self._source)
        state["extensions"] = {name: get() for name, (get, _) in self._state_extensions.items()}
        return state

    def set_state(self, state):
        """Restore a widget state returned by :meth:`get_state`."""
        if "tracking_channel" in state:
            # All tracks are replaced by the state, so switching channel is safe here
            self._set_tracking_channel(state["tracking_channel"], force=True)
        if "display_channel" in state:
            self._set_display_channel(state["display_channel"])

        super().set_state(state)
        for name in self._algorithm_parameters:
            self._sync_parameter(name)

        # Tracks are restored in the same order, so names can be matched by index
        tracks = list(self.tracks)
        self._track_names = {
            tracks[idx]: name for idx, name in state.get("track_names", {}).items()
        }
        active = state.get("active_track")
        self._active_track = tracks[active] if active is not None else None
        self._update_tracks()
        self._update_active_track_panel()

        if "contrast" in state:
            self._contrast_states = {
                key: value for key, value in state["contrast"].items() if value is not None
            }
            self._shown_contrast_key = None  # don't overwrite the restored contrast
            self._render_display()
        if state.get("selection") is not None:
            self.set_selection(*state["selection"])
        elif "selection" in state:
            self.clear_selection()
        self._sync_filename_fields()
        for name, value in state.get("extensions", {}).items():
            if name in self._state_extensions:
                self._state_extensions[name][1](value)

    # -- Files (with dialogs) -----------------------------------------------------------------

    def save_state_dialog(self, ask=True):
        """Save the full widget state (tracks, names, settings, contrast and view).

        With `ask=False` (Ctrl+S), the state is saved to the file it was last saved to or loaded
        from; only the first time a dialog asks where to save. With `ask=True` (Ctrl+Shift+S,
        "Save" button), a dialog always asks. Returns the filename, or None if cancelled.
        """
        filename = None if ask else self._state_saved_to
        if filename is None:
            filename = self._ask_filename(
                "Save widget state", self._state_filename, _STATE_FILTER, save=True
            )
            if filename is None:
                return None

        self._set_state_filename(filename)
        try:
            self.save_state(filename)
        except (RuntimeError, OSError, pickle.PickleError) as exception:
            self.log("status", f"Could not save the widget state: {exception}")
            return None
        self._state_saved_to = filename
        self.log("status", f"Saved widget state to {filename}")
        return filename

    def load_state_dialog(self):
        """Ask for a widget state file and load it. Returns the filename, or None."""
        filename = self._ask_filename(
            "Load widget state", self._state_filename, _STATE_FILTER, save=False
        )
        if filename is None:
            return None

        self._set_state_filename(filename)
        try:
            self.load_state(filename)
        except (RuntimeError, OSError, pickle.PickleError, EOFError) as exception:
            self.log("status", f"Could not load the widget state: {exception}")
            return None
        # `set_state` restores the filenames stored in the state; keep the file we loaded from
        self._set_state_filename(filename)
        self._state_saved_to = filename
        self.log("status", f"Loaded widget state from {filename}")
        return filename

    def save_tracks_dialog(self):
        """Ask where to save the tracks (csv) and save them. Returns the filename, or None."""
        filename = self._ask_filename("Save tracks", self._output_filename, _TRACKS_FILTER, save=True)
        if filename is None:
            return None
        self._set_tracks_filename(filename)
        self._save_from_ui()
        return filename

    def load_tracks_dialog(self):
        """Ask for a tracks file (csv) and load it. Returns the filename, or None."""
        filename = self._ask_filename("Load tracks", self._output_filename, _TRACKS_FILTER, save=False)
        if filename is None:
            return None
        self._set_tracks_filename(filename)
        self._load_from_ui()
        return filename

    def _ask_filename(self, title, default, file_filter, save):
        dialog = QtWidgets.QFileDialog.getSaveFileName if save else QtWidgets.QFileDialog.getOpenFileName
        filename, _ = dialog(self._window, title, str(default or ""), file_filter)
        return filename or None

    def _set_tracks_filename(self, filename):
        self._output_filename = str(filename)
        self._sync_filename_fields()

    def _set_state_filename(self, filename):
        self._state_filename = str(filename)
        self._sync_filename_fields()

    def _sync_filename_fields(self):
        for edit, value in (
            (getattr(self, "_tracks_file_edit", None), self._output_filename),
            (getattr(self, "_state_file_edit", None), self._state_filename),
        ):
            if edit is not None and edit.text() != value:
                edit.setText(value)

    @property
    def selection(self):
        """Pending selection box as ((t0, x0), (t1, x1)) in data units, or None."""
        return self._area_selector.rect

    def set_selection(self, p1, p2):
        """Draw a selection box with corners p1 and p2 (time, position). Use
        :meth:`apply_selection` to track (or remove tracks) inside it."""
        self._area_selector.set_rect(p1, p2)

    def apply_selection(self):
        """Track (Track mode) or remove tracks (Remove Tracks mode) inside the selection box."""
        rect = self.selection
        if rect is None:
            self.log("Draw a box first (Shift + left-drag)")
            return
        if self._current_mode not in ("Track", "Remove Tracks"):
            self.log("Switch to Track or Remove Tracks mode to use the box")
            return

        self._area_selector.clear()
        self._track_rectangle(*rect)

    def track_in_selection(self):
        """Track inside the selection box, in any mode (shortcut: Enter)."""
        rect = self.selection
        if rect is None:
            self.log("Draw a box first (Shift + left-drag)")
            return

        self._area_selector.clear()
        adding, self._adding = self._adding, True
        try:
            self._track_rectangle(*rect)
        finally:
            self._adding = adding

    def remove_in_selection(self):
        """Remove the tracks inside the selection box, in any mode (shortcut: Delete).

        Like Remove Tracks mode, this removes tracks that are completely inside the box.
        """
        rect = self.selection
        if rect is None:
            self.log("Draw a box first (Shift + left-drag)")
            return

        self._area_selector.clear()
        adding, self._adding = self._adding, False
        try:
            self._track_rectangle(*rect)
        finally:
            self._adding = adding

    def clear_selection(self):
        """Remove the selection box without tracking."""
        self._area_selector.clear()

    @property
    def active_track(self):
        """Track selected in the window (click a track), or None.

        Returns
        -------
        KymoTrack or None
        """
        return self._active_track if self._is_current(self._active_track) else None

    @property
    def active_track_index(self):
        """Index of the active track in :attr:`tracks`, or None."""
        return self._index_of(self.active_track)

    def select_track(self, track):
        """Make a track the active track.

        Parameters
        ----------
        track : KymoTrack, int, str or None
            Track, index in :attr:`tracks` or name. None deselects.
        """
        self._active_track = self._resolve_track(track) if track is not None else None
        self._update_tracks()
        self._update_active_track_panel()

    @property
    def named_tracks(self):
        """Dictionary of the named tracks, {name: KymoTrack}, in the order of :attr:`tracks`."""
        return {
            self._track_names[track]: track for track in self.tracks if track in self._track_names
        }

    def track_name(self, track=None):
        """Name of a track (default: the active track), or None if it has no name."""
        track = self.active_track if track is None else self._resolve_track(track)
        return self._track_names.get(track)

    def name_track(self, name, track=None):
        """Name a track. Names are shown in the window and stored in the widget state.

        Parameters
        ----------
        name : str or None
            New name. Must be unique. An empty string or None removes the name.
        track : KymoTrack, int or str, optional
            Track, index in :attr:`tracks` or current name. Defaults to the active track.
        """
        track = self.active_track if track is None else self._resolve_track(track)
        if track is None:
            raise RuntimeError("No active track; click a track first or pass `track`.")

        name = (name or "").strip()
        if not name:
            self._track_names.pop(track, None)
        else:
            owner = self.named_tracks.get(name)
            if owner is not None and owner is not track:
                raise ValueError(f"The name '{name}' is already used by another track.")
            self._track_names[track] = name

        self._update_tracks()
        self._update_active_track_panel()

    def track_all(self):
        """Track the entire kymograph with the current parameters."""
        self._track_all()

    def remove_all_tracks(self):
        """Remove all tracks."""
        self._remove_all_tracks()

    def refine(self):
        """Refine the tracks using the centroid method (see :func:`refine_tracks_centroid`)."""
        self._refine()

    def undo(self):
        self._tracks_history.undo()
        self._update_tracks()

    def redo(self):
        self._tracks_history.redo()
        self._update_tracks()

    def show(self):
        """(Re)open the widget window."""
        self._window.present()

    def close(self):
        """Close the widget window. The widget and its tracks remain available."""
        self._window.close()

    @property
    def window(self):
        """The Qt main window."""
        return self._window

    @property
    def plot_item(self):
        """The pyqtgraph PlotItem showing the kymograph."""
        return self._plot_widget.getPlotItem()

    @property
    def view_box(self):
        """The pyqtgraph ViewBox showing the kymograph."""
        return self._view_box

    def log(self, *message):
        """Append a message to the widget log.

        Parameters
        ----------
        *message : str
            Message to log. When the first argument is "status" or "warning", it is used as the
            message level.
        """
        level = "status"
        if len(message) > 1 and message[0] in ("status", "warning"):
            level, message = message[0], message[1:]

        text = "\n".join(str(x) for x in message)
        if not text:
            return

        if getattr(self, "_log_panel", None) is None:
            print(text)
            return

        self._log_panel.write(text, level)
        self._window.statusBar().showMessage(text.splitlines()[0], 10000)

    # -- Plotting -----------------------------------------------------------------------------

    def _schedule_redraw(self):
        if getattr(self, "_view_box", None) is not None and not self._redraw_pending:
            self._redraw_pending = True
            QtCore.QTimer.singleShot(0, self._redraw_if_pending)

    def _redraw_if_pending(self):
        if self._redraw_pending:
            self._update_tracks()

    def _update_tracks(self):
        self._redraw_pending = False
        for item in self._plotted_tracks:
            self._view_box.removeItem(item)
        self._plotted_tracks = []

        if self._show_tracks and self.tracks:
            # A single item with all tracks separated by NaN for the black outline
            def join(arrays):
                return np.hstack([np.hstack((a, np.nan)) for a in arrays])

            outline = pg.PlotDataItem(
                join(track.seconds for track in self.tracks),
                join(track.position for track in self.tracks),
                pen=pg.mkPen("k", width=5),
                connect="finite",
            )
            self._plotted_tracks.append(outline)
            self._plotted_tracks.extend(
                pg.PlotDataItem(
                    track.seconds,
                    track.position,
                    pen=pg.mkPen(COLOR_CYCLE[idx % len(COLOR_CYCLE)], width=1.5),
                )
                for idx, track in enumerate(self.tracks)
            )

            active = self.active_track
            if active is not None:
                self._plotted_tracks.append(
                    pg.PlotDataItem(active.seconds, active.position, pen=pg.mkPen("y", width=3))
                )

            for name, track in self.named_tracks.items():
                label = pg.TextItem(
                    name,
                    color="y" if track is active else "w",
                    fill=pg.mkBrush(0, 0, 0, 150),
                    anchor=(0, 1),
                )
                label.setPos(track.seconds[0], track.position[0])
                self._plotted_tracks.append(label)

            for item in self._plotted_tracks:
                self._view_box.addItem(item, ignoreBounds=True)

        self._update_active_track_panel()

    def _show(self, use_widgets, adjustment=no_adjustment, cmap=None, **kwargs):
        if kwargs:
            warnings.warn(
                f"The following arguments are not supported by the pyqtgraph widget and are "
                f"ignored: {', '.join(kwargs)}",
                stacklevel=4,
            )

        self._plotted_tracks = []
        self._track_names = {}  # {KymoTrack: name}; tracks are only compared by identity
        self._active_track = None
        self._active_track_label = None
        self._track_name_edit = None
        self._parameter_controls = {}
        self._redraw_pending = False
        self._current_mode = None
        self._log_panel = None
        self._display_listeners = []  # extension point: called after the display is redrawn
        # Extension point: {name: (get, set)} for add-ons to store their settings in the state
        self._state_extensions = getattr(self, "_state_extensions", {})
        self._channel_box_layout = None  # extension point: layout of the Channels box
        self._controls_layout = None  # extension point: row of control columns (add a column)
        # File the state was last saved to / loaded from (Ctrl+S saves there without asking), and
        # where the kymograph came from (set by the kymograph app; stored in the state)
        self._state_saved_to = getattr(self, "_state_saved_to", None)
        self._source = getattr(self, "_source", None)

        self._window = WidgetWindow(self._window_title)
        self._plot_widget = make_plot_widget()
        self._view_box = view_box(self._plot_widget)
        self._view_box.invertY(True)  # same orientation as matplotlib's imshow
        plot_item = self._plot_widget.getPlotItem()

        # What is displayed (any combination of colours) is separate from the channel used for
        # tracking (`self._channel`, always a single colour).
        self._display_channel = getattr(self, "_display_channel", None) or self._channel
        self._adjustment = adjustment
        self._cmap = cmap
        self._color_buttons = {}
        self._tracking_channel_selector = None
        self._rgb_plot_data = None
        self._contrast_states = {}  # user contrast per view, see `_contrast_key`
        self._shown_contrast_key = None
        if not hasattr(self, "_custom_slider_ranges"):
            self._custom_slider_ranges = {}

        self._image = ImageHandle()
        extent = kymo_extent(self._kymo)
        plot_item.addItem(self._image.item)
        plot_item.setTitle(self._kymo.name)

        # Contrast is display only. Tracking always uses the raw photon counts, which is also what
        # the histogram shows when the tracking channel is displayed alone, so we can mark the
        # tracking threshold there.
        self._histogram = self._image.create_histogram(
            equalize=lambda: self._run_callback(self.equalize_colors)
        )
        self._threshold_line = (
            self._histogram.add_level_marker(
                self._algorithm_parameters["pixel_threshold"].value, "threshold"
            )
            if "pixel_threshold" in self._algorithm_parameters
            else None
        )
        self._render_display()

        self._axes = _AxesAdapter(plot_item)
        self._axes.set_xlabel(self._kymo.axis_labels[0])
        self._axes.set_ylabel(self._kymo.axis_labels[1])
        self._fig = self._window

        left, right, bottom, top = extent
        if self._axis_aspect_ratio:
            right = self._axis_aspect_ratio * (
                self._kymo.pixelsize[0] * self._kymo.get_image(self._channel).shape[0]
            )
            left = 0
        self._axes.set_xlim((left, right))
        self._axes.set_ylim((bottom, top))

        # Never zoom out so far that scan lines or pixels are dropped on screen; scroll instead.
        self._pixel_view = PixelPreservingView(
            self._plot_widget, extent, self._kymo.get_image(self._channel).shape
        )
        self._pixel_view.add_key_bindings(self._plot_widget)

        self._log_panel = LogPanel()
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        # Extension points (used by e.g. fluocheck.py): the row with the plot column and the
        # histogram, and the plot column itself (plot + scrollbar)
        self._plot_column = with_scrollbar(self._plot_widget, self._pixel_view.scrollbar)
        self._image_row = image_with_histogram(self._plot_column, self._histogram)
        splitter.addWidget(self._image_row)
        splitter.addWidget(self._log_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([10000, self._log_panel.sizeHint().height()])
        self._window.setCentralWidget(splitter)

        self._area_selector = _RectangleTool(
            self._view_box,
            on_change=self._selection_changed,
            on_activate=lambda: self._run_callback(self.apply_selection),
        )
        self._track_connector = _TrackConnector(self)
        self._track_splitter = _TrackSplitter(self)
        self._view_box.drag_callback = self._on_edit_drag
        self._view_box.click_callback = self._on_edit_click
        self._view_box.select_callback = self._on_select_click
        # In any mode: Ctrl + drag connects (from the active track), Alt + click splits the active
        # track
        self._quick_connector = _TrackConnector(self, from_active_track=True)
        modifiers = QtCore.Qt.KeyboardModifier
        self._view_box.modifier_drag_callbacks[modifiers.ControlModifier] = self._on_connect_drag
        self._view_box.modifier_click_callbacks[modifiers.AltModifier] = self._on_split_click

        # Enter applies the selection box, Delete removes the tracks in it, Esc removes the box. These only act while the plot area has
        # focus, so Enter still works in the text and number fields of the controls.
        self._plot_widget.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        for keys, callback in (
            (("Return", "Enter"), self.track_in_selection),
            (("Delete",), self.remove_in_selection),
            (("Escape",), self.clear_selection),
            (("Ctrl+Q",), self.close),
        ):
            for key in keys:
                shortcut = pg.QtGui.QShortcut(pg.QtGui.QKeySequence(key), splitter)
                shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
                shortcut.activated.connect(lambda callback=callback: self._run_callback(callback))

        # Saving the state works from anywhere in the window
        for key, callback in (
            ("Ctrl+S", lambda: self.save_state_dialog(ask=False)),
            ("Ctrl+Shift+S", lambda: self.save_state_dialog(ask=True)),
        ):
            shortcut = pg.QtGui.QShortcut(pg.QtGui.QKeySequence(key), self._window)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(lambda callback=callback: self._run_callback(callback))

        if use_widgets:
            self._create_controls()

        self._update_tracks()
        self._set_mode("Track")

        self._window.resize(1400, 800)
        self._window.present()
        self._plot_widget.setFocus()  # keyboard shortcuts (arrows, Enter, ...) work right away

    # -- Active track and names ---------------------------------------------------------------

    def _is_current(self, track):
        return track is not None and any(t is track for t in self.tracks)

    def _index_of(self, track):
        if track is None:
            return None
        return next((idx for idx, t in enumerate(self.tracks) if t is track), None)

    def _resolve_track(self, track):
        """Track from a KymoTrack, an index in `tracks` or a name."""
        if isinstance(track, str):
            try:
                return self.named_tracks[track]
            except KeyError:
                raise KeyError(f"No track named '{track}'") from None
        if isinstance(track, (int, np.integer)):
            return self.tracks[int(track)]
        if not self._is_current(track):
            raise ValueError("This track is not part of the widget's current tracks.")
        return track

    def _new_tracks(self, tracks):
        """Tracks in `tracks` that are not in the current tracks."""
        return [track for track in tracks if not self._is_current(track)]

    def _inherit_identity(self, sources, targets):
        """Give `targets` the name of the first named source, and keep the active selection."""
        if not targets:
            return
        target = targets[0]
        name = next((self._track_names[s] for s in sources if s in self._track_names), None)
        if name is not None:
            self._track_names[target] = name
        if any(source is self._active_track for source in sources):
            self._active_track = target

    def _refine(self):
        old_tracks = list(self.tracks)
        super()._refine()
        new_tracks = list(self.tracks)
        if len(new_tracks) == len(old_tracks):  # refinement maps tracks one to one
            for old, new in zip(old_tracks, new_tracks):
                self._inherit_identity([old], [new])
            self._update_tracks()

    def _on_select_click(self, pos):
        hit = self._nearest_node(pos.x(), pos.y())
        self._active_track = self.tracks[int(hit[0])] if hit is not None else None
        self._update_tracks()
        if self._active_track is not None:
            name = self.track_name()
            self.log(
                f"Active track: {self.active_track_index}" + (f" ({name})" if name else "")
            )
        return hit is not None

    def _update_active_track_panel(self):
        if self._active_track_label is None:
            return

        track = self.active_track
        self._track_name_edit.setEnabled(track is not None)
        if track is None:
            self._active_track_label.setText("Click a track to select it")
            self._track_name_edit.setText("")
            return

        self._active_track_label.setText(
            f"Track {self.active_track_index}: {len(track)} points, "
            f"{track.seconds[0]:.4g} - {track.seconds[-1]:.4g} s"
        )
        if not self._track_name_edit.hasFocus():
            self._track_name_edit.setText(self.track_name() or "")

    def _name_from_ui(self):
        try:
            self.name_track(self._track_name_edit.text())
        except (ValueError, RuntimeError) as exception:
            self.log("warning", str(exception))
            self._track_name_edit.setText(self.track_name() or "")

    # -- Channels -----------------------------------------------------------------------------

    def _contrast_key(self):
        """Views that share a contrast: all colour combinations (scaled RGB) share one, each single
        colour (photon counts) has its own."""
        return self._display_channel if self._display_channel in COLORS else "rgb"

    def _plot_data(self):
        display = self._display_channel
        if display in COLORS:
            return self._kymo._get_plot_data(display, self._adjustment)

        # Colour combinations are scaled using all three colours, and disabled colours are blanked
        # afterwards. This way, toggling a colour doesn't change the scaling of the other colours
        # (pylake scales a combination such as "rg" by the colours it contains).
        if self._rgb_plot_data is None:
            self._rgb_plot_data = self._kymo._get_plot_data("rgb", self._adjustment)
        image = self._rgb_plot_data.copy()
        for idx, color in enumerate(COLORS):
            if color not in self.display_colors:
                image[:, :, idx] = 0
        return image

    def _render_display(self):
        """Draw the kymograph for the currently displayed colours.

        Contrast set by the user is kept when toggling colors; it is only reset with the reset
        button (or :meth:`reset_contrast`).
        """
        if self._shown_contrast_key is not None:
            self._contrast_states[self._shown_contrast_key] = self._image.contrast_state()

        display = self._display_channel
        self._image.set_cmap(
            self._cmap
            if self._cmap is not None and display in COLORS
            else colormaps._get_default_colormap(display)
        )
        self._image.reset_contrast()
        self._image.show(
            self._plot_data(),
            display if display in COLORS else "rgb",
            self._adjustment,
            kymo_extent(self._kymo),
        )

        self._shown_contrast_key = self._contrast_key()
        self._image.restore_contrast(self._contrast_states.get(self._shown_contrast_key))
        self._update_threshold_line()
        for listener in self._display_listeners:
            listener()

    def _update_threshold_line(self):
        if self._threshold_line is not None:
            self._threshold_line.setValue(self._algorithm_parameters["pixel_threshold"].value)
            # The histogram is only in tracking units when the tracking channel is shown alone
            self._threshold_line.setVisible(self._display_channel == self._channel)

    def _set_display_channel(self, channel):
        colors = _colors_of(channel)
        channel = _channel_name(colors)
        for color, button in self._color_buttons.items():
            button.blockSignals(True)
            button.setChecked(color in colors)
            button.blockSignals(False)

        if channel != self._display_channel:
            self._display_channel = channel
            self._render_display()

    def _toggle_color(self, color, checked):
        colors = set(self.display_colors)
        colors = colors | {color} if checked else colors - {color}
        if not colors:
            # Keep at least one colour visible
            self._color_buttons[color].setChecked(True)
            return
        self._set_display_channel(_channel_name(colors))

    def _set_tracking_channel(self, channel, force=False):
        (channel,) = _colors_of(channel) if channel else (None,)
        if channel not in COLORS:
            raise ValueError("The tracking channel must be a single color: red, green or blue.")
        if channel == self._channel:
            return

        if not force and len(self.tracks):
            raise RuntimeError(
                "Remove all tracks before changing the tracking channel, so that tracks never "
                "mix channels."
            )

        self._channel = channel
        # Old states refer to tracks on the previous channel
        self._tracks_history = UndoStack(KymoTrackGroup([]))

        # The minimum intensity default and its range depend on the photon counts of the channel
        if "pixel_threshold" in self._algorithm_parameters:
            default = _get_default_parameters(self._kymo, channel)["pixel_threshold"]
            parameter = self._algorithm_parameters["pixel_threshold"]
            parameter.value = default.value
            if "pixel_threshold" not in self._custom_slider_ranges:
                parameter.lower_bound, parameter.upper_bound = (
                    default.lower_bound,
                    default.upper_bound,
                )
            if "pixel_threshold" in self._parameter_controls:
                self._parameter_controls["pixel_threshold"].update_bounds()
            self._sync_parameter("pixel_threshold")

        if self._tracking_channel_selector is not None:
            self._tracking_channel_selector.blockSignals(True)
            self._tracking_channel_selector.setCurrentText(channel)
            self._tracking_channel_selector.blockSignals(False)

        self._update_threshold_line()
        self._update_tracks()
        self.log(
            f"Tracking channel: {channel} (minimum intensity reset to "
            f"{self._algorithm_parameters['pixel_threshold'].value})"
            if "pixel_threshold" in self._algorithm_parameters
            else f"Tracking channel: {channel}"
        )

    def _tracking_channel_selected(self, channel):
        try:
            self._set_tracking_channel(channel)
        except RuntimeError as exception:
            self.log("warning", str(exception))
            self._tracking_channel_selector.blockSignals(True)
            self._tracking_channel_selector.setCurrentText(self._channel)
            self._tracking_channel_selector.blockSignals(False)

    # -- Mouse interaction --------------------------------------------------------------------

    def _active_tools(self):
        return [
            tool
            for tool in (self._area_selector, self._track_connector, self._track_splitter)
            if tool.active
        ]

    def _on_edit_drag(self, stage, start, pos):
        for tool in self._active_tools():
            if stage == "start":
                if tool.press(start.x(), start.y()):
                    tool.drag(pos.x(), pos.y())
                    return True
            elif stage == "move":
                tool.drag(pos.x(), pos.y())
            else:
                tool.release(pos.x(), pos.y())
        return False

    def _selection_changed(self):
        self._area_selector.set_pen("r" if self._current_mode == "Remove Tracks" else "w")
        self._plot_widget.setFocus()
        action = "remove tracks in it" if self._current_mode == "Remove Tracks" else "track"
        self.log(
            f"Enter: track in the box. Delete: remove the tracks completely inside it. Esc: "
            f"remove the box. (Double-click the box to {action}; drag its border to resize it.)"
        )

    def _on_connect_drag(self, stage, start, pos):
        """Ctrl + drag: connect the active track (or the track where the drag starts) to the
        track where the mouse is released."""
        connector = self._quick_connector
        if stage == "start":
            if not connector.press(start.x(), start.y()):
                self.log("Ctrl + drag from a track (or with a track selected) to another track")
                return False
            connector.drag(pos.x(), pos.y())
            return True
        if stage == "move":
            connector.drag(pos.x(), pos.y())
        else:
            connector.release(pos.x(), pos.y())
        return True

    def _on_split_click(self, pos):
        """Alt + click: split the active track where it was clicked (if the click is on it)."""
        track = self.active_track
        if track is None:
            self.log("Select a track first (click it), then Alt + click on it to split it")
            return True
        return self._track_splitter.click(pos.x(), pos.y(), track=track)

    def _on_edit_click(self, pos, button):
        if button != 1:
            return False
        return any(tool.click(pos.x(), pos.y()) for tool in self._active_tools())

    def _track_rectangle(self, p1, p2):
        """Track or remove tracks in the rectangle spanned by p1 and p2."""

        class Point:
            def __init__(self, x, y):
                self.xdata, self.ydata = x, y

        self._track_kymo(Point(*p1), Point(*p2))

    def _nearest_node(self, x, y, track=None, cutoff=True):
        """Return [track index, node index, seconds, position] of the nearest track node, or None
        if there is no node within the cutoff radius.

        With `track`, only that track is considered; with `cutoff=False`, its nearest node is
        returned however far away it is."""
        if len(self.tracks) == 0:
            return None

        nodes = np.hstack(
            [
                np.vstack(
                    (
                        np.full(len(candidate), j),  # track index
                        np.arange(len(candidate)),  # node index within track
                        candidate.seconds,  # x-coordinate
                        candidate.position,  # y-coordinate
                    )
                )
                for j, candidate in enumerate(self.tracks)
            ]
        ).T
        if track is not None:
            index = self._index_of(track)
            if index is None:
                return None
            nodes = nodes[nodes[:, 0] == index]

        ref_position = np.array([x, y])
        squared_dist = np.sum(((ref_position - nodes[:, -2:]) / self._get_scale()) ** 2, 1)
        idx = np.argmin(squared_dist)
        within = np.sqrt(squared_dist[idx]) < self._cutoff_radius
        return nodes[idx] if within or not cutoff else None

    def _connect_drag_callback(self):
        """Panning is handled by pyqtgraph."""

    def _connect_track_callback(self):
        """Track connection and splitting are handled by the tools created in `_show`."""

    def _select_state(self, value):
        """Select a different state to operate the widget in."""
        for tool in (self._area_selector, self._track_connector, self._track_splitter):
            tool.set_active(False)

        mode = value["new"]
        self._current_mode = mode
        if mode == "Track":
            self.log("Shift + left-drag to draw a box to track in")
            self._area_selector.set_active(True)
            self._adding = True
            self._area_selector.set_pen("w")
        elif mode == "Remove Tracks":
            self.log("Shift + left-drag to draw a box to remove tracks from")
            self._area_selector.set_active(True)
            self._adding = False
            self._area_selector.set_pen("r")
        else:
            self._area_selector.clear()
            if mode == "Connect Tracks":
                self.log("Shift + left-drag from one track to another to connect them")
                self._track_connector.set_active(True)
            elif mode == "Split Tracks":
                self.log("Shift + left-click a track to split it")
                self._track_splitter.set_active(True)

    def _set_mode(self, mode):
        if hasattr(self, "_mode"):
            for button in self._mode.buttons():
                if button.text() == mode:
                    button.setChecked(True)
        self._select_state({"new": mode})

    # -- Controls -----------------------------------------------------------------------------

    def _sync_parameter(self, name):
        """Update the window after a parameter was changed from code."""
        value = self._algorithm_parameters[name].value
        if name in self._parameter_controls:
            self._parameter_controls[name].setValue(value)
        if name == "pixel_threshold":
            self._update_threshold_line()

    def _threshold_warning(self, value):
        min_threshold = np.percentile(self._kymo.get_image(self._channel), 80)
        if value <= min_threshold:
            self.log("warning", f"Tracking with threshold of {value} may be slow.")

    def _create_parameter_control(self, name, parameter):
        control = _ParameterControl(parameter)

        def set_value(value):
            self._algorithm_parameters[name].value = value
            if name == "pixel_threshold":
                self._threshold_warning(value)
                if self._threshold_line is not None:
                    self._threshold_line.setValue(value)

        control.valueChanged.connect(set_value)
        self._parameter_controls[name] = control
        return control

    def _create_controls(self):
        def button(text, callback, tooltip=None):
            widget = QtWidgets.QPushButton(text)
            widget.clicked.connect(lambda checked=False: self._run_callback(callback))
            if tooltip:
                widget.setToolTip(tooltip)
            return widget

        def row(*widgets):
            layout = QtWidgets.QHBoxLayout()
            layout.setSpacing(3)
            for widget in widgets:
                layout.addWidget(widget)
            return layout

        def compact(layout):
            layout.setContentsMargins(4, 4, 4, 4)
            layout.setSpacing(3)
            return layout

        controls = QtWidgets.QWidget()
        controls.setStyleSheet(
            "QPushButton { padding: 2px 6px; }"
            "QGroupBox { margin-top: 1.1em; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 6px; }"
        )
        # Controls sit below the kymograph in columns, leaving the full width for the image.
        layout = compact(QtWidgets.QHBoxLayout(controls))
        layout.setSpacing(8)
        self._controls_layout = layout
        tracking_column, parameter_column, edit_column, file_column = (
            QtWidgets.QVBoxLayout() for _ in range(4)
        )
        for column, stretch in (
            (tracking_column, 0),
            (parameter_column, 1),
            (edit_column, 0),
            (file_column, 1),
        ):
            column.setSpacing(3)
            layout.addLayout(column, stretch)

        # Channels: which colours are displayed and which one is tracked
        channel_box = QtWidgets.QGroupBox("Channels")
        channel_box_layout = compact(QtWidgets.QVBoxLayout(channel_box))
        self._channel_box_layout = channel_box_layout
        channel_layout = QtWidgets.QHBoxLayout()
        channel_layout.setSpacing(3)
        channel_box_layout.addLayout(channel_layout)
        channel_layout.addWidget(QtWidgets.QLabel("Show"))
        for color in COLORS:
            color_button = QtWidgets.QPushButton(color[0].upper())
            color_button.setCheckable(True)
            color_button.setChecked(color in self.display_colors)
            color_button.setFixedWidth(28)
            color_button.setToolTip(f"Show the {color} channel (display only)")
            color_button.setStyleSheet(
                f"QPushButton:checked {{ background-color: {color}; color: white; "
                f"font-weight: bold; }}"
            )
            color_button.toggled.connect(
                lambda checked, color=color: self._run_callback(
                    lambda: self._toggle_color(color, checked)
                )
            )
            channel_layout.addWidget(color_button)
            self._color_buttons[color] = color_button
        channel_layout.addSpacing(8)
        channel_layout.addWidget(QtWidgets.QLabel("Track"))
        self._tracking_channel_selector = QtWidgets.QComboBox()
        self._tracking_channel_selector.addItems(COLORS)
        self._tracking_channel_selector.setCurrentText(self._channel)
        self._tracking_channel_selector.setToolTip(
            "Channel used for tracking. Can only be changed while there are no tracks."
        )
        self._tracking_channel_selector.currentTextChanged.connect(self._tracking_channel_selected)
        channel_layout.addWidget(self._tracking_channel_selector, stretch=1)
        # "Equalize colours" and "Reset contrast" are below the histogram panel
        tracking_column.addWidget(channel_box)

        tracking_column.addLayout(
            row(
                button(
                    "Track All",
                    self._track_all,
                    "Track the entire kymograph with current parameters.",
                ),
                button(
                    "Remove All",
                    self._remove_all_tracks,
                    "Remove all currently detected or loaded tracks.",
                ),
            )
        )

        parameter_box = QtWidgets.QGroupBox("Parameters")
        parameter_layout = QtWidgets.QFormLayout(parameter_box)
        parameter_layout.setContentsMargins(4, 4, 4, 4)
        parameter_layout.setVerticalSpacing(2)
        parameter_layout.setHorizontalSpacing(6)
        for name, parameter in self._algorithm_parameters.items():
            if parameter.ui_visible:
                label = QtWidgets.QLabel(parameter.abridged_name)
                label.setToolTip(f"{parameter.name}\n\n{parameter.extended_description}")
                parameter_layout.addRow(label, self._create_parameter_control(name, parameter))
        parameter_column.addWidget(parameter_box)
        parameter_column.addStretch()

        show_tracks = QtWidgets.QPushButton("Show Tracks")
        show_tracks.setCheckable(True)
        show_tracks.setChecked(self._show_tracks)
        show_tracks.setToolTip("Show Tracks\n\nDisabling this will hide all tracks")

        def set_show_tracks(checked):
            self._show_tracks = checked
            self._update_tracks()

        show_tracks.toggled.connect(set_show_tracks)
        tracking_column.addLayout(row(button("Refine Tracks", self._refine), show_tracks))
        undo_btn, redo_btn = button("Undo", self.undo), button("Redo", self.redo)
        undo_btn.setShortcut("ctrl+z")
        redo_btn.setShortcut("ctrl+shift+z")
        tracking_column.addLayout(row(undo_btn, redo_btn))
        tracking_column.addStretch()

        active_box = QtWidgets.QGroupBox("Active track")
        active_layout = compact(QtWidgets.QVBoxLayout(active_box))
        self._active_track_label = QtWidgets.QLabel()
        self._track_name_edit = QtWidgets.QLineEdit()
        self._track_name_edit.setPlaceholderText("Name (press Enter to set)")
        self._track_name_edit.setToolTip(
            "Name the active track. Use widget.named_tracks in the notebook to get named tracks."
        )
        self._track_name_edit.returnPressed.connect(self._name_from_ui)
        active_layout.addWidget(self._active_track_label)
        active_layout.addWidget(self._track_name_edit)
        edit_column.addWidget(active_box)
        self._update_active_track_panel()

        file_box = QtWidgets.QGroupBox("Files")
        file_layout = compact(QtWidgets.QGridLayout(file_box))
        self._tracks_file_edit = QtWidgets.QLineEdit(self._output_filename)
        self._tracks_file_edit.setToolTip("Tracks file (csv)")
        self._tracks_file_edit.textChanged.connect(
            lambda value: setattr(self, "_output_filename", value)
        )
        self._state_file_edit = QtWidgets.QLineEdit(self._state_filename)
        self._state_file_edit.setToolTip("Widget state file (pickle)")
        self._state_file_edit.textChanged.connect(
            lambda value: setattr(self, "_state_filename", value)
        )
        file_layout.addWidget(QtWidgets.QLabel("Tracks"), 0, 0)
        file_layout.addWidget(self._tracks_file_edit, 0, 1, 1, 2)
        file_layout.addWidget(
            button("Load", self.load_tracks_dialog, "Choose a tracks file (csv) to load."), 1, 1
        )
        file_layout.addWidget(
            button("Save", self.save_tracks_dialog, "Choose where to save the tracks (csv)."), 1, 2
        )
        file_layout.addWidget(QtWidgets.QLabel("State"), 2, 0)
        file_layout.addWidget(self._state_file_edit, 2, 1, 1, 2)
        file_layout.addWidget(
            button(
                "Load",
                self.load_state_dialog,
                "Choose a widget state file (pickle) to load. Restores tracks, names, settings, "
                "contrast and view.",
            ),
            3,
            1,
        )
        file_layout.addWidget(
            button(
                "Save",
                lambda: self.save_state_dialog(ask=True),
                "Choose where to save the full widget state (pickle). Shortcuts: Ctrl+S saves "
                "(asks the first time), Ctrl+Shift+S always asks.",
            ),
            3,
            2,
        )
        file_column.addWidget(file_box)
        file_column.addStretch()

        mode_box = QtWidgets.QGroupBox("Mode")
        mode_layout = compact(QtWidgets.QGridLayout(mode_box))
        self._mode = QtWidgets.QButtonGroup(mode_box)
        for idx, mode in enumerate(MODES):
            radio = QtWidgets.QRadioButton(mode)
            mode_layout.addWidget(radio, idx // 2, idx % 2)
            self._mode.addButton(radio)
        self._mode.buttonClicked.connect(lambda radio: self._select_state({"new": radio.text()}))
        mode_layout.addWidget(
            button(
                "Apply box",
                self.apply_selection,
                "Track (or remove tracks) inside the box. Shortcuts: Enter, double-click the box.",
            ),
            2,
            0,
        )
        mode_layout.addWidget(button("Cancel box", self.clear_selection, "Shortcut: Esc"), 2, 1)
        edit_column.insertWidget(0, mode_box)
        edit_column.addStretch()

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(controls)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)

        dock = QtWidgets.QDockWidget("Controls", self._window)
        dock.setWidget(scroll)
        dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        dock.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
            | QtCore.Qt.DockWidgetArea.TopDockWidgetArea
        )
        self._window.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self._window.resizeDocks(
            [dock], [controls.sizeHint().height() + 30], QtCore.Qt.Orientation.Vertical
        )
        self._controls_dock = dock

        self._threshold_warning(self._algorithm_parameters["pixel_threshold"].value)

    def _run_callback(self, callback):
        """Run a UI callback, showing exceptions in the widget log rather than losing them in the
        Qt event loop."""
        try:
            callback()
        except Exception as exception:
            self._log_exception(exception)


class _ParameterControl(QtWidgets.QWidget):
    """Slider combined with a spin box for exact values."""

    valueChanged = QtCore.Signal(object)

    _float_steps = 1000

    def __init__(self, parameter):
        super().__init__()
        self._parameter = parameter
        self._is_int = parameter.type == "int"

        self._slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._spin = QtWidgets.QSpinBox() if self._is_int else QtWidgets.QDoubleSpinBox()
        self._set_ranges()
        if parameter.display_unit:
            self._spin.setSuffix(f" {parameter.display_unit}")
        self._spin.setKeyboardTracking(False)

        tooltip = f"{parameter.abridged_name}\n{parameter.extended_description}"
        self._slider.setToolTip(tooltip)
        self._spin.setToolTip(tooltip)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._slider, stretch=1)
        layout.addWidget(self._spin)

        self._updating = False
        self.setValue(parameter.value)
        self._slider.valueChanged.connect(self._slider_changed)
        self._spin.valueChanged.connect(self._spin_changed)

    def _set_ranges(self):
        lower, upper = self._parameter.lower_bound, self._parameter.upper_bound
        self._slider.setRange(0, int(upper - lower) if self._is_int else self._float_steps)
        if self._is_int:
            self._spin.setRange(int(lower), int(upper))
        else:
            self._spin.setRange(lower, upper)
            self._spin.setSingleStep(self._parameter.step_size)
            self._spin.setDecimals(
                max(2, int(np.ceil(-np.log10(self._parameter.step_size))) + 1)
            )

    def update_bounds(self):
        """Update the ranges after the parameter bounds changed."""
        self._updating = True
        try:
            self._set_ranges()
        finally:
            self._updating = False
        self.setValue(self._parameter.value)

    def _to_slider(self, value):
        lower, upper = self._parameter.lower_bound, self._parameter.upper_bound
        if self._is_int:
            return int(round(value - lower))
        return int(round((value - lower) / (upper - lower) * self._float_steps))

    def _from_slider(self, position):
        lower, upper = self._parameter.lower_bound, self._parameter.upper_bound
        if self._is_int:
            return int(lower + position)
        return lower + position / self._float_steps * (upper - lower)

    def value(self):
        return self._spin.value()

    def setValue(self, value):
        self._updating = True
        try:
            self._spin.setValue(value)
            self._slider.setValue(self._to_slider(value))
        finally:
            self._updating = False

    def _slider_changed(self, position):
        if self._updating:
            return
        value = self._from_slider(position)
        self._updating = True
        try:
            self._spin.setValue(value)
        finally:
            self._updating = False
        self.valueChanged.emit(value)

    def _spin_changed(self, value):
        if self._updating:
            return
        self._updating = True
        try:
            self._slider.setValue(self._to_slider(value))
        finally:
            self._updating = False
        self.valueChanged.emit(value)


class KymoWidgetGreedyPyQtGraph(KymoWidgetPyQtGraph, KymoWidgetGreedy):
    """Kymotracking widget using the greedy algorithm, in a pyqtgraph Qt window.

    Takes the same arguments as :class:`~lumicks.pylake.KymoWidgetGreedy`, except that `channel`
    only controls what is displayed and defaults to "rgb". Tracking is done on a single colour
    channel, `tracking_channel`. In addition, the keyword arguments `adjustment`
    (:class:`~lumicks.pylake.ColorAdjustment`) and `cmap` control how the kymograph is rendered.

    Parameters
    ----------
    kymo : lumicks.pylake.Kymo
        Kymograph.
    channel : str, optional
        Colours to display: "rgb" (default), any combination such as "rg", or a single colour.
        Colours can be switched on and off in the window. Display only.
    tracking_channel : {"red", "green", "blue"}, optional
        Channel used for tracking. Defaults to the displayed colour when a single colour is shown,
        otherwise to the brightest displayed colour (highest 98th percentile of photon counts).
        Can be changed in the window while there are no tracks.
    **kwargs
        See :class:`~lumicks.pylake.KymoWidgetGreedy`.

    The window never blocks. In a notebook it stays open between cells; read the results with
    :attr:`tracks` and the current settings with :attr:`parameters`. In a plain Python script,
    call :func:`~lumicks.pylake.nb_widgets_pyqtgraph.run_qt_app` to start the Qt event loop.

    Actions
    -------
    left-drag / right-drag / mouse wheel
        Pan / zoom (pyqtgraph defaults). Right-click opens the pyqtgraph context menu.
    shift + left-drag
        Draw a box (track / remove mode) or connect two tracks (connect mode).
    drag the box border / inside
        Resize / move the box.
    enter
        Track inside the box, in any mode.
    delete
        Remove the tracks completely inside the box, in any mode.
    esc, "Cancel box"
        Remove the box.
    double-click the box, "Apply box"
        Track or remove tracks inside the box, depending on the mode.
    left-click a track
        Make it the active track (:attr:`active_track`). Name it in the controls or with
        :meth:`name_track`; named tracks are available as :attr:`named_tracks`.
    shift + left-click
        Split a track (in split mode).
    ctrl + left-drag
        Connect the active track to the track where the mouse is released, in any mode. The
        connection starts at the point of the active track nearest to where the drag starts
        (without an active track: the track where the drag starts).
    alt + left-click on the active track
        Split the active track there, in any mode.
    histogram panel
        Adjust the contrast. This is display only: tracking always uses the raw photon counts.
        The red line marks the current minimum intensity (`pixel_threshold`).

    Examples
    --------
    ::

        import lumicks.pylake as lk

        kymo = lk.File("kymo.h5").kymos["16"]
        widget = lk.KymoWidgetGreedyPyQtGraph(kymo, "green", correct_origin=True)

        # In a later cell
        widget.parameters  # current slider values
        widget.tracks  # tracks made in the window
    """

    def __init__(self, kymo, channel="rgb", *, tracking_channel=None, **kwargs):
        display_colors = _colors_of(channel)
        if tracking_channel is None:
            tracking_channel = (
                display_colors[0]
                if len(display_colors) == 1
                else _brightest_channel(kymo, display_colors)
            )
        (tracking_channel,) = _colors_of(tracking_channel)

        self._display_channel = _channel_name(display_colors)
        self._custom_slider_ranges = kwargs.get("slider_ranges") or {}
        super().__init__(kymo, tracking_channel, **kwargs)
