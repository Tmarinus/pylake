"""Standalone Qt application for tracking a kymograph from a Bluelake HDF5 file.

The file is given on the command line or picked in a file dialog. When the file contains more than
one kymograph, a dialog asks which one to open (or pass ``--kymo``). The kymograph then opens in a
:class:`KymoWidgetGreedyPyQtGraph` window, the same widget as used from a notebook, with the
colours equalized. To work on another kymograph, run the application again.

Instead of an HDF5 file, a widget state file (``.pkl``, saved with Ctrl+S) can be opened. This
reopens the kymograph it was saved from and restores the widget exactly as it was saved.

Shortcuts: Ctrl+S saves the widget state (asks where the first time), Ctrl+Shift+S always asks
where, Ctrl+Shift+Q quits.

Usage::

    python -m lumicks.pylake.nb_widgets_pyqtgraph.kymograph_app [file.h5 | state.pkl] [--kymo NAME]
"""

import sys
import pickle
import argparse
from pathlib import Path

from pyqtgraph.Qt import QtGui, QtCore, QtWidgets

from .detail.qt import ensure_qt_app
from .kymotracker_widgets import KymoWidgetGreedyPyQtGraph
from . import fluocheck as _fluocheck  # fluocheck
from . import cropping as _cropping  # cropping


def _safe_name(text):
    """File name fragment without characters that confuse the widget's file handling.

    The widget derives its state file name by cutting the output filename at the first ".", so
    dots are replaced as well.
    """
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in text).strip("_") or "kymo"


def _error(title, message):
    QtWidgets.QMessageBox.critical(None, title, message)
    print(f"{title}: {message}", file=sys.stderr)


def _ask_file():
    path, _ = QtWidgets.QFileDialog.getOpenFileName(
        None,
        "Open Bluelake file or widget state",
        "",
        "Bluelake files and widget states (*.h5 *.hdf5 *.pkl);;HDF5 files (*.h5 *.hdf5);;"
        "Widget states (*.pkl);;All files (*)",
    )
    return path or None


def _ask_kymo(path, names):
    name, ok = QtWidgets.QInputDialog.getItem(
        None, "Select kymograph", f"Kymographs in {path.name}:", names, 0, False
    )
    return name if ok else None


def open_kymograph(
    path=None,
    kymo_name=None,
    channel="rgb",
    _equalize=True,
    crop=None,
    **widget_kwargs,
):
    """Load a kymograph and open it in a tracking widget.

    `path` is an HDF5 file or a widget state file (.pkl). Missing choices (file, kymograph) are
    asked for with a dialog. `crop` = (first, end) keeps only those pixel rows (see cropping.py).
    Returns the widget, or None if the user cancelled or the file could not be used.
    """
    import lumicks.pylake as lk

    path = path or _ask_file()
    if not path:
        return None
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == ".pkl":
        return _open_state(path, channel, **widget_kwargs)

    try:
        file = lk.File(path)
        kymos = dict(file.kymos)
    except Exception as error:
        _error("Could not open file", f"{path}\n\n{error}")
        return None

    names = list(kymos)
    if not names:
        _error("No kymographs", f"{path} does not contain any kymographs.")
        return None
    if kymo_name is None:
        kymo_name = names[0] if len(names) == 1 else _ask_kymo(path, names)
        if kymo_name is None:
            return None
    elif kymo_name not in kymos:
        _error("Kymograph not found", f"{path.name} has no kymograph {kymo_name!r}.\n"
               f"Available: {', '.join(names)}")
        return None

    # Tracks are saved next to the HDF5 file by default; this can be changed in the window.
    output = path.parent / f"{_safe_name(path.stem)}_{_safe_name(kymo_name)}_tracks.txt"
    widget_kwargs = {"output_filename": str(output), **widget_kwargs}

    full_kymo = kymo = kymos[kymo_name]
    full_rows = kymo.get_image("red").shape[0]
    try:
        if crop:  # cropping
            kymo = _cropping.crop_rows(kymo, crop)  # cropping
        widget = KymoWidgetGreedyPyQtGraph(kymo, channel, **widget_kwargs)
    except Exception as error:
        _error("Could not open kymograph", f"{kymo_name}\n\n{error}")
        return None

    if _equalize:  # a fresh kymograph; a restored state brings its own contrast
        widget._run_callback(widget.equalize_colors)

    widget._source_file = file  # keep the HDF5 file open while the widget is in use
    widget._source = {"file": str(path), "kymo": kymo_name}  # stored in saved states
    if crop:  # cropping
        widget._source["crop"] = [int(crop[0]), int(crop[1])]  # cropping
    widget.window.setWindowTitle(f"{kymo_name} — {path.name}")

    quit_shortcut = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Shift+Q"), widget.window)
    quit_shortcut.setContext(QtCore.Qt.ShortcutContext.WindowShortcut)
    quit_shortcut.activated.connect(QtWidgets.QApplication.quit)
    _attach_fluocheck(widget, path, crop)  # fluocheck
    _attach_crop_controls(widget, path, kymo_name, channel, crop, full_kymo, widget_kwargs)  # cropping
    return widget


def _attach_crop_controls(widget, path, kymo_name, channel, crop, full_kymo, kwargs):  # cropping
    """Crop / Uncrop / bead detection controls (see cropping.py). Cropping reopens the
    kymograph."""

    def detect(bead_diameter):
        # On the full kymograph in microns (pylake's bead detection needs microns); the tracking
        # channel first, the other colours if that fails
        colours = [widget._channel] + [c for c in ("green", "red", "blue") if c != widget._channel]
        return _cropping.detect_bead_rows(full_kymo, bead_diameter, colours)

    widget._crop_controls = _cropping.CropControls(
        widget,
        crop,
        full_kymo.get_image("red").shape[0],
        on_crop=lambda rows: _recrop(widget, path, kymo_name, channel, crop, rows, kwargs),
        detect=detect,
    )


def _recrop(widget, path, kymo_name, channel, old_crop, new_crop, kwargs):  # cropping
    """Replace `widget` by one showing rows `new_crop` (None: all rows) of the same kymograph,
    with the same settings. Tracks are moved along; tracks outside the new rows are removed (after
    asking). Returns the new widget, or None if cancelled."""
    state = widget.get_state()
    old_threshold = widget.parameters["pixel_threshold"]
    rows = (new_crop[1] - new_crop[0]) if new_crop else widget._crop_controls._full_rows
    shift = (old_crop[0] if old_crop else 0) - (new_crop[0] if new_crop else 0)
    n_tracks = len(state.get("tracks", []))
    removed = _cropping.shift_tracks_in_state(state, shift, rows)
    if removed:
        answer = QtWidgets.QMessageBox.question(
            widget.window,
            "Remove tracks?",
            f"{removed} of {n_tracks} tracks lie (partly) outside the new region and will be "
            f"removed. Continue?",
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return None

    # The view of the position axis, the selection box and the contrast (scaled to the data,
    # which changes with the crop) start fresh; the rest is kept
    for key in ("ylim", "contrast"):
        state.pop(key, None)
    state["selection"] = None
    for extension in state.get("extensions", {}).values():
        if isinstance(extension, dict):
            extension.pop("contrast", None)
    # Min intensity is recalculated from the new data (pylake's default: the 98th percentile of
    # the photon counts), instead of keeping a value that was based on e.g. the bright beads
    state.get("algorithm_parameters", {}).pop("pixel_threshold", None)

    new = open_kymograph(path, kymo_name, channel, crop=new_crop, **kwargs)
    if new is None:
        return None
    new.window.setGeometry(widget.window.geometry())
    new._run_callback(lambda: new.set_state(state))
    new._state_saved_to = widget._state_saved_to
    kept = len(state["tracks"])
    new.log(
        "status",
        (f"Cropped to rows {new_crop[0]}–{new_crop[1] - 1}" if new_crop else "Uncropped")
        + (f"; kept {kept} track(s)" if n_tracks else "")
        + (f", removed {removed}" if removed else "")
        + f". Min intensity recalculated: {old_threshold:g} -> "
        + f"{new.parameters['pixel_threshold']:g}.",
    )
    widget.close()
    return new


def _attach_fluocheck(widget, path, crop=None):  # fluocheck
    """Offer the fluocheck recorded before this kymograph, if there is one (see fluocheck.py)."""
    import lumicks.pylake as lk

    fluocheck_path = _fluocheck.find_fluocheck(path)
    if fluocheck_path is None:
        return None
    try:
        file = lk.File(fluocheck_path)
        kymo = next(iter(file.kymos.values()))
    except Exception as error:
        widget.log("status", f"Found fluocheck {fluocheck_path.name}, but could not open it: {error}")
        return None
    if crop:  # cropping: the same rows as the kymograph
        try:
            kymo = _cropping.crop_rows(kymo, crop)
        except Exception as error:
            widget.log("status", f"Could not crop the fluocheck: {error}")
    panel = _fluocheck.attach_fluocheck(widget, kymo, fluocheck_path)
    panel.file = file  # keep the HDF5 file open while the widget is in use
    widget.log("status", f"Fluocheck available: {fluocheck_path.name}")
    return panel


def _open_state(state_path, channel="rgb", **widget_kwargs):
    """Open the kymograph a widget state was saved from, and restore that state."""
    try:
        with open(state_path, "rb") as state_file:
            state = pickle.load(state_file)
        source = state["source"]
    except KeyError:
        _error(
            "Unknown kymograph",
            f"{state_path.name} doesn't say which kymograph it belongs to (it was not saved from "
            f"this application). Open the HDF5 file and load the state with the Load button.",
        )
        return None
    except Exception as error:
        _error("Could not open widget state", f"{state_path}\n\n{error}")
        return None

    # Look for the HDF5 file where it was, or next to the state file if it was moved since
    h5_path = Path(source["file"])
    if not h5_path.exists() and (state_path.parent / h5_path.name).exists():
        h5_path = state_path.parent / h5_path.name

    widget = open_kymograph(
        h5_path,
        source["kymo"],
        channel,
        _equalize=False,
        crop=source.get("crop"),
        **widget_kwargs,
    )
    if widget is None:
        return None
    widget._set_state_filename(state_path)
    widget._run_callback(lambda: widget.load_state(str(state_path)))
    widget._set_state_filename(state_path)  # the state stores the filename it was saved as
    widget._state_saved_to = str(state_path)
    widget.log("status", f"Loaded widget state from {state_path}")
    return widget


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Open a kymograph from a Bluelake HDF5 file in the kymotracking widget."
    )
    parser.add_argument(
        "file",
        nargs="?",
        help="HDF5 file, or a widget state file (.pkl) to continue from (a file dialog opens when "
        "omitted)",
    )
    parser.add_argument(
        "--kymo", metavar="NAME", help="kymograph to open (a dialog asks when there are several)"
    )
    parser.add_argument(
        "--channel", default="rgb", help="colours to display, e.g. 'rgb' (default), 'rg', 'green'"
    )
    parser.add_argument(
        "--aspect", type=float, default=None, metavar="RATIO",
        help="axis aspect ratio of the tracking window (physical units)",
    )
    args = parser.parse_args(argv)

    app = ensure_qt_app()
    widget_kwargs = {} if args.aspect is None else {"axis_aspect_ratio": args.aspect}
    widget = open_kymograph(args.file, args.kymo, args.channel, **widget_kwargs)
    if widget is None:
        return 1
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
