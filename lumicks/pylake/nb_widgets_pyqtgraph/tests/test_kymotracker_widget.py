import re

import numpy as np
import pytest

from lumicks.pylake import ColorAdjustment
from lumicks.pylake.kymotracker.kymotrack import KymoTrack, KymoTrackGroup
from lumicks.pylake.nb_widgets_pyqtgraph import KymoWidgetGreedyPyQtGraph

from pyqtgraph.Qt import QtCore, QtTest

from lumicks.pylake.nb_widgets_pyqtgraph.detail.plotting import kymo_extent

from .conftest import SHIFT, send_wheel


def calibrate_to_kymo(kymo):
    return (
        lambda coord_idx: kymo.pixelsize_um[0] * coord_idx,
        lambda time_idx: kymo.line_time_seconds * time_idx,
    )


def make_widget(kymograph, **kwargs):
    return KymoWidgetGreedyPyQtGraph(
        kymograph, "red", **{"axis_aspect_ratio": 1, "use_widgets": False, **kwargs}
    )


def log_text(widget):
    return widget._log_panel.toPlainText()


def press_key(widget, key):
    """Press a key with the plot focused (window shortcuts only fire in the active window)."""
    from pyqtgraph.Qt import QtTest, QtWidgets

    widget.window.activateWindow()
    widget._plot_widget.setFocus()
    QtWidgets.QApplication.processEvents()  # apply the focus change
    QtTest.QTest.keyClick(widget._plot_widget, key)


@pytest.mark.parametrize("use_widgets", [False, True])
def test_widget_open(kymograph, use_widgets):
    widget = make_widget(kymograph, use_widgets=use_widgets)
    assert widget.window.isVisible()
    assert hasattr(widget, "_controls_dock") == use_widgets


def test_image_matches_pylake(kymograph):
    widget = make_widget(kymograph)
    np.testing.assert_equal(widget._image.item.image, kymograph.get_image("red"))
    np.testing.assert_allclose(widget._image.item.getLevels(), [1, 10])

    adjustment = ColorAdjustment(2, 8, mode="absolute")
    widget = make_widget(kymograph, adjustment=adjustment)
    np.testing.assert_allclose(widget._image.item.getLevels(), [2, 8])

    rect = widget._image.item.mapRectToParent(widget._image.item.boundingRect())
    np.testing.assert_allclose(
        [rect.left(), rect.right(), rect.top(), rect.bottom()],
        [-2.5, kymograph.duration - 2.5, -0.2, 0.4 * 19.5],
    )


def test_unsupported_kwargs(kymograph):
    with pytest.warns(UserWarning, match="ignored: interpolation"):
        make_widget(kymograph, interpolation="nearest")


def test_parameters_kymo(kymograph):
    widget = make_widget(kymograph)
    widget.set_parameter("pixel_threshold", 30)
    widget.track_all()
    assert len(widget.tracks) == 0

    widget.set_parameter("pixel_threshold", 7)
    widget.track_all()
    assert len(widget.tracks) == 1

    widget.set_parameter("pixel_threshold", 2)
    widget.track_all()
    assert len(widget.tracks) == 3
    assert widget.parameters["pixel_threshold"] == 2

    with pytest.raises(KeyError, match="Unknown parameter bob"):
        widget.set_parameter("bob", 5)


def test_parameter_controls(kymograph):
    widget = make_widget(kymograph, use_widgets=True)
    control = widget._parameter_controls["pixel_threshold"]

    # Setting from code updates the UI
    widget.set_parameter("pixel_threshold", 4)
    assert control.value() == 4

    # Changing the UI updates the parameter
    control._spin.setValue(7)
    assert widget.parameters["pixel_threshold"] == 7

    control._slider.setValue(control._slider.maximum())
    assert widget.parameters["pixel_threshold"] == widget._algorithm_parameters[
        "pixel_threshold"
    ].upper_bound

    window = widget._parameter_controls["window"]
    window._slider.setValue(2)
    assert widget.parameters["window"] == 3
    assert isinstance(widget.parameters["window"], int)


def test_aspect_ratio(kymograph):
    for requested_aspect in (2, 3, 5):
        widget = make_widget(kymograph, axis_aspect_ratio=requested_aspect)
        ax = widget._axes
        aspect = ax.get_xlim()[1] / ax.get_ylim()[0]
        np.testing.assert_allclose(aspect, requested_aspect, rtol=0.05)


def test_track_kymo(kymograph):
    widget = make_widget(kymograph)
    in_um, in_s = calibrate_to_kymo(kymograph)

    widget.set_parameter("pixel_threshold", 4)
    widget._track_rectangle((in_s(10), in_um(8)), (in_s(20), in_um(9)))
    np.testing.assert_allclose(widget.tracks[0].time_idx, np.arange(10, 20))
    np.testing.assert_allclose(widget.tracks[0].coordinate_idx, [8] * 10)
    assert len(widget.tracks) == 1

    widget._track_rectangle((in_s(15), in_um(8)), (in_s(20), in_um(9)))
    np.testing.assert_allclose(widget.tracks[0].time_idx, np.arange(15, 20))
    assert len(widget.tracks) == 1

    widget.track_all()
    assert len(widget.tracks) == 3

    widget.mode = "Remove Tracks"
    widget._track_rectangle((in_s(12), in_um(8)), (in_s(15), in_um(9)))
    assert len(widget.tracks) == 3

    widget._track_rectangle((in_s(10), in_um(8)), (in_s(15), in_um(9)))
    assert len(widget.tracks) == 2


def test_track_with_mouse(kymograph, mouse):
    widget = make_widget(kymograph, axis_aspect_ratio=None)
    widget.set_parameter("pixel_threshold", 4)
    in_um, in_s = calibrate_to_kymo(kymograph)
    m = mouse(widget._plot_widget)

    # Plain drag pans, it doesn't track. Zoom in first: the view can't move outside the kymograph.
    xlim = widget._axes.get_xlim()
    widget._axes.set_xlim((in_s(9.5), in_s(29.5)))
    zoomed_xlim = widget._axes.get_xlim()
    m.drag((in_s(10), in_um(7.5)), (in_s(20), in_um(9.5)))
    assert len(widget.tracks) == 0
    assert widget._axes.get_xlim() != zoomed_xlim

    widget._axes.set_xlim(xlim)
    widget._axes.set_ylim((in_um(19.5), in_um(-0.5)))
    m.drag((in_s(9.5), in_um(7.5)), (in_s(20.5), in_um(9.5)), modifiers=SHIFT)
    assert len(widget.tracks) == 0  # Drawing the box doesn't track yet
    assert widget.selection is not None
    widget.apply_selection()
    assert widget.selection is None
    assert len(widget.tracks) == 1
    np.testing.assert_allclose(widget.tracks[0].time_idx, np.arange(10, 20))
    assert widget._axes.get_xlim() == xlim

    # Undo / redo
    widget.undo()
    assert len(widget.tracks) == 0
    widget.redo()
    assert len(widget.tracks) == 1

    # Shift + click in split mode
    widget.mode = "Split Tracks"
    m.click((in_s(15.2), in_um(8)), modifiers=SHIFT)
    assert len(widget.tracks) == 2

    # Connect them again with a shift + drag
    widget.mode = "Connect Tracks"
    m.drag((in_s(15), in_um(8)), (in_s(16), in_um(8)), modifiers=SHIFT)
    assert len(widget.tracks) == 1


def test_save_load_from_ui(kymograph, tmp_path):
    testfile = str(tmp_path / "kymo.csv")

    widget = make_widget(kymograph)
    widget.set_parameter("pixel_threshold", 4)
    widget.track_all()
    widget._output_filename = testfile

    with pytest.warns(RuntimeWarning, match=re.escape("Prior to version 1.1.0")):
        widget._save_from_ui()

    assert "Sampled intensities are using the wrong pixel origin." in log_text(widget)
    assert f"Saved {testfile}" in log_text(widget)
    tracks = widget.tracks

    widget = make_widget(kymograph, correct_origin=True)
    widget._output_filename = testfile
    widget._load_from_ui()
    assert len(widget.tracks) == len(tracks)
    for l1, l2 in zip(tracks, widget.tracks):
        np.testing.assert_allclose(l1.time_idx, l2.time_idx)
        np.testing.assert_allclose(l1.coordinate_idx, l2.coordinate_idx)


def test_state_roundtrip(kymograph, tmp_path):
    state_file = str(tmp_path / "state.pkl")
    widget = make_widget(kymograph, use_widgets=True)
    widget.set_parameter("pixel_threshold", 4)
    widget.track_all()
    widget.mode = "Split Tracks"
    widget._axes.set_xlim((10, 50))
    widget.save_state(state_file)

    other = make_widget(kymograph, use_widgets=True)
    other.load_state(state_file)
    assert other.parameters == widget.parameters
    assert len(other.tracks) == len(widget.tracks)
    assert other.mode == "Split Tracks"
    assert other._track_splitter.active
    assert other._mode.checkedButton().text() == "Split Tracks"
    np.testing.assert_allclose(other._axes.get_xlim(), (10, 50))


def test_refine_from_widget(kymograph):
    widget = make_widget(kymograph)
    in_um, in_s = calibrate_to_kymo(kymograph)

    widget.refine()
    assert "You need to track this kymograph or load tracks before you can refine them" in (
        log_text(widget)
    )

    widget.set_parameter("pixel_threshold", 4)
    widget._track_rectangle((in_s(5), in_um(12)), (in_s(20), in_um(13)))
    np.testing.assert_allclose(widget.tracks[0].time_idx, np.hstack(([5, 6], np.arange(9, 20))))

    widget.refine()
    np.testing.assert_allclose(widget.tracks[0].time_idx, np.arange(5, 20))
    np.testing.assert_allclose(widget.tracks[0].coordinate_idx, [12] * 15)


def make_tracks(kymograph, *tracks):
    return KymoTrackGroup(
        [
            KymoTrack(np.array(t), np.array(c), kymograph, "red", kymograph.line_time_seconds)
            for t, c in tracks
        ]
    )


def test_stitch(kymograph):
    widget = make_widget(kymograph)
    widget.tracks = make_tracks(kymograph, ([1, 2, 3], [1, 1, 1]), ([6, 7, 8], [3, 3, 3]))
    widget.mode = "Connect Tracks"
    in_um, in_s = calibrate_to_kymo(kymograph)
    connector = widget._track_connector

    # Drag but stop too early (not leading to a connected track)
    assert connector.press(in_s(3), in_um(1))
    connector.drag(in_s(4), in_um(2))
    connector.release(in_s(4), in_um(3))
    assert len(widget.tracks) == 2

    # Not near a track
    assert not connector.press(in_s(20), in_um(15))

    # Drag all the way (stitch the two)
    connector.press(in_s(3), in_um(1))
    connector.release(in_s(6), in_um(3))
    np.testing.assert_allclose(widget.tracks[0].time_idx, [1, 2, 3, 6, 7, 8])
    np.testing.assert_allclose(widget.tracks[0].coordinate_idx, [1, 1, 1, 3, 3, 3])
    assert len(widget.tracks) == 1


@pytest.mark.parametrize(
    "start,stop,same_track", [(2, 7, False), (3, 7, False), (2, 6, False), (2, 5, True)]
)
def test_stitch_anywhere(start, stop, same_track, kymograph):
    widget = make_widget(kymograph)
    widget.tracks = make_tracks(
        kymograph, ([1, 2, 3, 4, 5], [1, 1, 1, 3, 3]), ([6, 7, 8], [3, 3, 3])
    )
    widget.mode = "Connect Tracks"
    in_um, in_s = calibrate_to_kymo(kymograph)

    widget._track_connector.press(in_s(start), in_um(1))
    widget._track_connector.release(in_s(stop), in_um(3))

    end = 6 if same_track else 9
    time_result = np.hstack((np.arange(start) + 1, np.arange(stop, end)))
    coord_result = np.hstack((np.full(start, 1), np.full(end - stop, 3)))
    np.testing.assert_allclose(widget.tracks[0].time_idx, time_result)
    np.testing.assert_allclose(widget.tracks[0].coordinate_idx, coord_result)
    assert len(widget.tracks) == (2 if same_track else 1)


def test_split(kymograph):
    widget = make_widget(kymograph)
    widget.tracks = make_tracks(kymograph, ([0, 1, 2, 3, 6, 7, 8, 9, 10], [1] * 9))
    widget.mode = "Split Tracks"
    in_um, in_s = calibrate_to_kymo(kymograph)
    splitter = widget._track_splitter

    # Click too far from the line to split
    splitter.click(in_s(3), in_um(5))
    assert len(widget.tracks) == 1

    splitter.click(in_s(3), in_um(1))
    assert len(widget.tracks) == 2

    splitter.click(in_s(7), in_um(1))
    assert len(widget.tracks) == 2
    assert (
        "One track was below the minimum length threshold and was filtered. "
        "Decrease the minimum length if this was not intended."
    ) in log_text(widget)

    splitter.click(in_s(9), in_um(1))
    assert len(widget.tracks) == 1
    assert (
        "Two tracks were below the minimum length threshold and were filtered. "
        "Decrease the minimum length if this was not intended."
    ) in log_text(widget)


def test_tracks_assignment_redraws(kymograph, qapp):
    widget = make_widget(kymograph)
    assert widget._plotted_tracks == []

    widget.tracks = make_tracks(kymograph, ([1, 2, 3], [1, 1, 1]), ([6, 7, 8], [3, 3, 3]))
    qapp.processEvents()
    assert len(widget._plotted_tracks) == 3  # one outline item + one item per track


def test_close_and_reopen(kymograph):
    widget = make_widget(kymograph)
    widget.close()
    assert not widget.window.isVisible()
    widget.show()
    assert widget.window.isVisible()


def test_widget_with_calibration(kymograph):
    widget = make_widget(kymograph)
    np.testing.assert_allclose(widget._algorithm_parameters["track_width"].value, 1.6)
    assert widget._axes.get_ylabel() == r"position (μm)"

    widget = make_widget(kymograph.calibrate_to_kbp(10.000))
    np.testing.assert_allclose(widget._algorithm_parameters["track_width"].value, 2.0)
    assert widget._axes.get_ylabel() == "position (kbp)"


def test_invalid_range_overrides(kymograph):
    with pytest.raises(KeyError, match="Slider range provided for parameter that does not exist"):
        make_widget(kymograph, slider_ranges={"wrong_par": (1, 5)})


def test_keyword_args(kymograph):
    with pytest.raises(TypeError):
        KymoWidgetGreedyPyQtGraph(kymograph, "red", 1, use_widgets=False)


def test_contrast_is_display_only(kymograph):
    widget = make_widget(kymograph)
    np.testing.assert_allclose(widget.levels, [1, 10])

    widget.set_parameter("pixel_threshold", 2)
    widget.track_all()
    reference = [track.time_idx for track in widget.tracks]

    # Changing the contrast in the panel changes the display ...
    widget.histogram.item.setLevels(3, 5)
    np.testing.assert_allclose(widget.levels, [3, 5])
    np.testing.assert_allclose(widget._image.item.getLevels(), [3, 5])

    # ... but not the tracking
    widget.track_all()
    for time_idx, track in zip(reference, widget.tracks, strict=True):
        np.testing.assert_equal(track.time_idx, time_idx)

    widget.reset_contrast()
    np.testing.assert_allclose(widget.levels, [1, 10])


def test_contrast_with_adjustment(kymograph):
    widget = make_widget(kymograph, adjustment=ColorAdjustment(2, 8, mode="absolute", gamma=2))
    np.testing.assert_allclose(widget.levels, [2, 8])
    widget.histogram.item.setLevels(1, 4)
    widget.reset_contrast()
    np.testing.assert_allclose(widget.levels, [2, 8])


def test_threshold_marker(kymograph, tmp_path):
    widget = make_widget(kymograph, use_widgets=True)
    line = widget._threshold_line
    assert line.value() == widget.parameters["pixel_threshold"]

    widget.set_parameter("pixel_threshold", 4)
    assert line.value() == 4

    widget._parameter_controls["pixel_threshold"]._spin.setValue(7)
    assert line.value() == 7

    # Loading a state updates both the marker and the controls
    state_file = str(tmp_path / "state.pkl")
    widget.set_parameter("pixel_threshold", 3)
    widget.save_state(state_file)
    widget.set_parameter("pixel_threshold", 9)
    widget.load_state(state_file)
    assert line.value() == 3
    assert widget._parameter_controls["pixel_threshold"].value() == 3


def test_rgb_histogram(kymograph):
    widget = KymoWidgetGreedyPyQtGraph(kymograph, "rgb", use_widgets=False)
    assert not widget._threshold_line.isVisible()
    assert widget.histogram.item.levelMode == "rgba"


def test_default_channels(kymograph):
    # Defaults to showing rgb, tracking the brightest channel (the mock only has red signal)
    widget = KymoWidgetGreedyPyQtGraph(kymograph, use_widgets=False)
    assert widget.display_colors == ("red", "green", "blue")
    assert widget.tracking_channel == "red"
    assert widget._image.is_rgb

    widget = KymoWidgetGreedyPyQtGraph(kymograph, "gb", use_widgets=False)
    assert widget.display_colors == ("green", "blue")
    assert widget.tracking_channel in ("green", "blue")

    widget = KymoWidgetGreedyPyQtGraph(kymograph, tracking_channel="b", use_widgets=False)
    assert widget.tracking_channel == "blue"

    with pytest.raises(ValueError, match="channel must be"):
        KymoWidgetGreedyPyQtGraph(kymograph, "purple", use_widgets=False)


def test_brightest_channel():
    from lumicks.pylake.kymo import _kymo_from_array

    image = np.ones((10, 20, 3))
    image[:, :, 2] = 5
    kymo = _kymo_from_array(image, "rgb", line_time_seconds=1, pixel_size_um=0.1)
    widget = KymoWidgetGreedyPyQtGraph(kymo, use_widgets=False)
    assert widget.tracking_channel == "blue"


def test_display_colors(kymograph):
    widget = KymoWidgetGreedyPyQtGraph(kymograph, use_widgets=True)
    buttons = widget._color_buttons

    buttons["blue"].setChecked(False)
    assert widget.display_colors == ("red", "green")
    assert widget._display_channel == "rg"
    assert widget._image.is_rgb

    buttons["green"].setChecked(False)
    assert widget.display_colors == ("red",)
    assert not widget._image.is_rgb
    np.testing.assert_equal(widget._image.item.image, kymograph.get_image("red"))
    # Red is the tracking channel and is shown alone, so the threshold is in the right units
    assert widget._threshold_line.isVisible()

    # The last colour can't be switched off
    buttons["red"].setChecked(False)
    assert widget.display_colors == ("red",)
    assert buttons["red"].isChecked()

    widget.display_colors = "gb"
    assert buttons["green"].isChecked() and buttons["blue"].isChecked()
    assert not buttons["red"].isChecked()
    assert not widget._threshold_line.isVisible()

    with pytest.raises(ValueError, match="At least one colour"):
        widget.display_colors = []

    # Tracking is unaffected by what is displayed
    widget.set_parameter("pixel_threshold", 2)
    widget.track_all()
    assert len(widget.tracks) == 3


def test_tracking_channel_locked_with_tracks(kymograph):
    widget = KymoWidgetGreedyPyQtGraph(kymograph, tracking_channel="red", use_widgets=True)
    widget.set_parameter("pixel_threshold", 2)
    widget.track_all()

    with pytest.raises(RuntimeError, match="Remove all tracks before changing"):
        widget.tracking_channel = "green"

    # Through the UI, the selection is refused and reverted
    widget._tracking_channel_selector.setCurrentText("green")
    assert widget.tracking_channel == "red"
    assert widget._tracking_channel_selector.currentText() == "red"
    assert "Remove all tracks before changing" in log_text(widget)

    widget.remove_all_tracks()
    widget._tracking_channel_selector.setCurrentText("green")
    assert widget.tracking_channel == "green"

    # Undo can't bring back tracks from the previous channel
    widget.undo()
    assert len(widget.tracks) == 0

    # The threshold is reset to the default for the new channel (green is empty in the mock)
    assert widget.parameters["pixel_threshold"] == 1
    assert widget._algorithm_parameters["pixel_threshold"].upper_bound == 2
    assert widget._parameter_controls["pixel_threshold"]._spin.maximum() == 2


def test_tracking_channel_keeps_custom_range(kymograph):
    widget = KymoWidgetGreedyPyQtGraph(
        kymograph, tracking_channel="red", slider_ranges={"pixel_threshold": (1, 50)}
    )
    widget.tracking_channel = "green"
    assert widget._algorithm_parameters["pixel_threshold"].upper_bound == 50


def test_channel_state_roundtrip(kymograph, tmp_path):
    state_file = str(tmp_path / "state.pkl")
    widget = KymoWidgetGreedyPyQtGraph(kymograph, "rg", tracking_channel="green")
    widget.save_state(state_file)

    other = KymoWidgetGreedyPyQtGraph(kymograph, tracking_channel="red")
    other.set_parameter("pixel_threshold", 2)
    other.track_all()
    other.load_state(state_file)
    assert other.tracking_channel == "green"
    assert other.display_colors == ("red", "green")
    assert len(other.tracks) == 0


def test_toggling_colors_keeps_contrast():
    from lumicks.pylake.kymo import _kymo_from_array

    image = np.ones((10, 20, 3))
    image[:, :, 0] = np.arange(20)
    image[:, :, 2] = 50  # bright "beads" in blue
    kymo = _kymo_from_array(image, "rgb", line_time_seconds=1, pixel_size_um=0.1)
    widget = KymoWidgetGreedyPyQtGraph(kymo, tracking_channel="red")

    # Switching off the brightest colour doesn't rescale the other colours
    red_before = widget._image.item.image[:, :, 0].copy()
    widget.display_colors = "rg"
    np.testing.assert_equal(widget._image.item.image[:, :, 0], red_before)
    np.testing.assert_equal(widget._image.item.image[:, :, 2], 0)

    # User contrast in the RGB view is kept when toggling colours
    rgb_levels = [(0.1, 0.5), (0.2, 0.6), (0.0, 1.0)]  # one pair per colour
    widget.histogram.item.setLevels(rgba=rgb_levels + [(0.0, 1.0)])
    widget.display_colors = "rgb"
    np.testing.assert_allclose(widget.levels, rgb_levels)

    # Single colours (photon counts) have their own contrast, which is remembered too
    widget.display_colors = "r"
    np.testing.assert_allclose(widget.levels, [0, 19])
    widget.histogram.item.setLevels(2, 8)
    widget.display_colors = "rb"
    np.testing.assert_allclose(widget.levels, rgb_levels)
    widget.display_colors = "r"
    np.testing.assert_allclose(widget.levels, [2, 8])

    # Only the reset button resets, and only the current view
    widget.reset_contrast()
    np.testing.assert_allclose(widget.levels, [0, 19])
    widget.display_colors = "rgb"
    np.testing.assert_allclose(widget.levels, rgb_levels)


def test_selection_box(kymograph, mouse, qapp):
    from pyqtgraph.Qt import QtCore, QtTest

    widget = make_widget(kymograph, axis_aspect_ratio=None, use_widgets=True)
    widget.set_parameter("pixel_threshold", 4)
    in_um, in_s = calibrate_to_kymo(kymograph)
    m = mouse(widget._plot_widget)

    # Box covering only the start of the track at row 8 (columns 10 - 24)
    m.drag((in_s(9.5), in_um(7.5)), (in_s(15.5), in_um(9.5)), modifiers=SHIFT)
    (t0, x0), (t1, x1) = widget.selection
    np.testing.assert_allclose([t0, t1], [in_s(9.5), in_s(15.5)], atol=0.5)

    # Drag the right border (no modifier) to make the box larger
    m.drag((t1, in_um(8.5)), (in_s(20.5), in_um(8.5)))
    (t0_resized, x0_resized), (t1, x1_resized) = widget.selection
    np.testing.assert_allclose(t1, in_s(20.5), atol=0.5)
    np.testing.assert_allclose([t0_resized, x0_resized, x1_resized], [t0, x0, x1])  # only right
    assert len(widget.tracks) == 0

    # Dragging the inside moves the box
    m.drag((in_s(15), in_um(8.5)), (in_s(15), in_um(9.5)))
    (_, x0_moved), _ = widget.selection
    np.testing.assert_allclose(x0_moved - x0, in_um(1), atol=0.05)
    m.drag((in_s(15), in_um(9.5)), (in_s(15), in_um(8.5)))

    # Esc removes the box
    press_key(widget, QtCore.Qt.Key.Key_Escape)
    assert widget.selection is None

    # Enter applies it
    widget.set_selection((in_s(9.5), in_um(7.5)), (in_s(20.5), in_um(9.5)))
    press_key(widget, QtCore.Qt.Key.Key_Return)
    assert len(widget.tracks) == 1
    assert widget.selection is None

    # Double-click applies too (here in remove mode)
    widget.mode = "Remove Tracks"
    widget.set_selection((in_s(9.5), in_um(7.5)), (in_s(20.5), in_um(9.5)))
    widget._area_selector.roi.sigActivated.emit(widget._area_selector.roi)
    assert len(widget.tracks) == 0

    # Switching to a mode that doesn't use the box removes it
    widget.set_selection((in_s(9.5), in_um(7.5)), (in_s(20.5), in_um(9.5)))
    widget.mode = "Track"
    assert widget.selection is not None
    widget.mode = "Split Tracks"
    assert widget.selection is None


def test_delete_key_removes_tracks_in_box(kymograph, qapp):
    from pyqtgraph.Qt import QtCore, QtTest

    widget = make_widget(kymograph)
    widget.set_parameter("pixel_threshold", 2)
    widget.track_all()
    assert len(widget.tracks) == 3
    in_um, in_s = calibrate_to_kymo(kymograph)

    # Works in Track mode; a track only partially inside the box is kept
    widget.set_selection((in_s(12), in_um(7.5)), (in_s(15), in_um(8.5)))
    press_key(widget, QtCore.Qt.Key.Key_Delete)
    assert len(widget.tracks) == 3
    assert widget.selection is None

    widget.set_selection((in_s(9.5), in_um(7.5)), (in_s(25), in_um(8.5)))
    press_key(widget, QtCore.Qt.Key.Key_Delete)
    assert len(widget.tracks) == 2
    assert widget.mode == "Track"
    assert widget._adding  # still tracking mode afterwards

    widget.undo()
    assert len(widget.tracks) == 3


def test_active_track_by_click(kymograph, mouse):
    widget = make_widget(kymograph, axis_aspect_ratio=None, use_widgets=True)
    widget.tracks = make_tracks(kymograph, ([10, 11, 12, 13], [8] * 4), ([5, 6, 7], [12] * 3))
    widget._update_tracks()
    in_um, in_s = calibrate_to_kymo(kymograph)
    m = mouse(widget._plot_widget)
    assert widget.active_track is None

    m.click((in_s(11), in_um(8)))
    assert widget.active_track is widget.tracks[0]
    assert widget.active_track_index == 0
    assert widget._active_track_label.text().startswith("Track 0: 4 points")

    m.click((in_s(6), in_um(12)))
    assert widget.active_track_index == 1

    # Clicking empty space deselects
    m.click((in_s(25), in_um(2)))
    assert widget.active_track is None


def test_name_tracks(kymograph):
    widget = make_widget(kymograph, use_widgets=True)
    widget.tracks = make_tracks(kymograph, ([10, 11, 12, 13], [8] * 4), ([5, 6, 7], [12] * 3))

    with pytest.raises(RuntimeError, match="No active track"):
        widget.name_track("pol1")

    widget.select_track(0)
    widget.name_track("pol1")
    widget.name_track("other", track=1)
    assert widget.named_tracks == {"pol1": widget.tracks[0], "other": widget.tracks[1]}
    assert widget.track_name() == "pol1"
    assert widget.track_name("other") == "other"

    # Labels are drawn next to the tracks
    import pyqtgraph as pg

    labels = [item for item in widget._plotted_tracks if isinstance(item, pg.TextItem)]
    assert sorted(label.toPlainText() for label in labels) == ["other", "pol1"]

    with pytest.raises(ValueError, match="already used"):
        widget.name_track("other")

    # Select by name, rename, and remove a name
    widget.select_track("other")
    assert widget.active_track_index == 1
    widget.name_track("pol2")
    assert list(widget.named_tracks) == ["pol1", "pol2"]
    widget.name_track("")
    assert list(widget.named_tracks) == ["pol1"]

    # Naming from the UI
    widget._track_name_edit.setText("pol3")
    widget._name_from_ui()
    assert widget.track_name() == "pol3"
    widget._track_name_edit.setText("pol1")  # duplicate is refused
    widget._name_from_ui()
    assert widget.track_name() == "pol3"
    assert "already used" in log_text(widget)


def test_names_follow_edits(kymograph):
    widget = make_widget(kymograph)
    widget.set_parameter("pixel_threshold", 4)
    in_um, in_s = calibrate_to_kymo(kymograph)
    widget._track_rectangle((in_s(5), in_um(12)), (in_s(20), in_um(13)))
    widget.select_track(0)
    widget.name_track("pol1")

    # Refining keeps the name and the selection
    widget.refine()
    assert widget.track_name(0) == "pol1"
    assert widget.active_track is widget.tracks[0]

    # Splitting: the earlier piece keeps the name
    widget.mode = "Split Tracks"
    widget._track_splitter.click(in_s(12) + 0.2, in_um(12))
    assert len(widget.tracks) == 2
    named = widget.named_tracks["pol1"]
    assert named.seconds[0] == in_s(5)
    assert widget.active_track is named

    # Connecting keeps the name
    widget.mode = "Connect Tracks"
    widget._track_connector.press(in_s(12), in_um(12))
    widget._track_connector.release(in_s(13), in_um(12))
    assert len(widget.tracks) == 1
    assert widget.track_name(0) == "pol1"

    # Undo restores the earlier tracks with their names
    widget.undo()
    assert widget.named_tracks["pol1"].seconds[0] == in_s(5)

    # Re-tracking the region creates new tracks without names
    widget.redo()
    widget._track_rectangle((in_s(5), in_um(12)), (in_s(20), in_um(13)))
    assert widget.named_tracks == {}
    assert widget.active_track is None


def test_names_in_state(kymograph, tmp_path):
    state_file = str(tmp_path / "state.pkl")
    widget = make_widget(kymograph)
    widget.set_parameter("pixel_threshold", 2)
    widget.track_all()
    widget.name_track("a", track=0)
    widget.name_track("c", track=2)
    widget.select_track(2)
    widget.save_state(state_file)

    other = make_widget(kymograph)
    other.load_state(state_file)
    assert list(other.named_tracks) == ["a", "c"]
    assert other.active_track_index == 2
    np.testing.assert_equal(other.named_tracks["c"].time_idx, widget.named_tracks["c"].time_idx)


def test_equalize_colors():
    from lumicks.pylake.kymo import _kymo_from_array

    rng = np.random.default_rng(1)
    image = np.zeros((40, 60, 3))
    image[:, :, 0] = rng.poisson(1, (40, 60))
    image[10, :, 0] = 10  # weak red line
    image[:, :, 1] = rng.poisson(1, (40, 60))
    image[20, :, 1] = 30  # medium green line
    image[[5, 30], :, 2] = 500  # very bright blue "beads"
    kymo = _kymo_from_array(image, "rgb", line_time_seconds=1, pixel_size_um=0.1)
    widget = KymoWidgetGreedyPyQtGraph(kymo, tracking_channel="green")
    default = np.asarray(widget.levels)

    widget.equalize_colors()
    levels = np.asarray(widget.levels)
    data = widget._rgb_plot_data
    for idx in range(3):
        np.testing.assert_allclose(levels[idx], np.percentile(data[:, :, idx], [50, 99.5]))
    # The weak channels get a much smaller white point than the bright one
    assert levels[0][1] < 0.1 * levels[2][1]

    # Kept when toggling colours, until reset
    widget.display_colors = "rg"
    np.testing.assert_allclose(widget.levels, levels)
    widget.display_colors = "rgb"
    widget.reset_contrast()
    np.testing.assert_allclose(widget.levels, default)

    # Single colour view: auto contrast on the photon counts
    widget.display_colors = "g"
    widget.equalize_colors()
    np.testing.assert_allclose(widget.levels, np.percentile(image[:, :, 1], [50, 99.5]))


def test_equalize_ignores_empty_channel(kymograph):
    # The mock kymograph only has signal in red
    widget = KymoWidgetGreedyPyQtGraph(kymograph, use_widgets=False)
    widget.equalize_colors()
    assert "too little signal" in log_text(widget)


def long_kymo(lines=3000):
    """Kymograph with many more scan lines than fit on screen."""
    from lumicks.pylake.tests.data.mock_confocal import generate_kymo

    return generate_kymo(
        "long",
        np.random.default_rng(0).poisson(1, size=(20, lines)),
        pixel_size_nm=400,
        start=int(4e9),
        dt=int(1e7),
        samples_per_pixel=3,
        line_padding=20,
    )


def test_zoom_keeps_every_pixel_on_screen(qapp):
    """Zooming out never shows more scan lines / pixels than there are screen pixels."""
    kymo = long_kymo()
    widget = make_widget(kymo, axis_aspect_ratio=None)
    widget.window.resize(800, 500)
    qapp.processEvents()
    view, pixel_view = widget._view_box, widget._pixel_view

    def shown_pixels():
        (x0, x1), (y0, y1) = view.viewRange()
        return (x1 - x0) / pixel_view._dx, (y1 - y0) / pixel_view._dy

    def check():
        ratio = pixel_view._device_pixel_ratio()
        lines, pixels = shown_pixels()
        assert lines <= view.width() * ratio + 1e-6
        y_room = (pixel_view._y_bounds[1] - pixel_view._y_bounds[0]) / pixel_view._dy
        assert pixels <= min(y_room, view.height() * ratio) + 1e-6

    # Initially zoomed out as far as allowed, starting at the beginning of the kymograph (with a
    # small margin before it)
    check()
    assert shown_pixels()[0] == pytest.approx(np.floor(view.width() * pixel_view._device_pixel_ratio()))
    start = -0.5 * kymo.line_time_seconds
    assert view.viewRange()[0][0] == pytest.approx(start - 30 * kymo.line_time_seconds)

    for action in (lambda: view.scaleBy((50, 50)), view.autoRange):
        action()
        qapp.processEvents()
        check()

    # The scrollbar moves through the kymograph, up to its end
    bar = pixel_view.scrollbar
    assert bar.isEnabled()
    bar.setValue(bar.maximum())
    end = kymo.duration - 0.5 * kymo.line_time_seconds
    assert view.viewRange()[0][1] == pytest.approx(end + 30 * kymo.line_time_seconds)

    # Shrinking the window shrinks the view
    widget.window.resize(500, 400)
    qapp.processEvents()
    check()


def test_wheel_and_arrow_keys(qapp):
    from pyqtgraph.Qt import QtCore, QtTest

    widget = make_widget(long_kymo(), axis_aspect_ratio=None)
    widget.window.resize(800, 500)
    QtTest.QTest.qWait(50)  # let the layout (axis label widths) settle
    view, bar = widget._view_box, widget._pixel_view.scrollbar
    viewport = widget._plot_widget.viewport()
    center = QtCore.QPointF(viewport.width() / 2, viewport.height() / 2)

    def x_range():
        return tuple(view.viewRange()[0])

    # Zoomed out as far as allowed: zooming out further does nothing (in particular, no panning)
    start = x_range()
    send_wheel(viewport, center, -3)
    assert x_range() == pytest.approx(start)

    # Zoom in and out again with the wheel over the plot
    send_wheel(viewport, center, 3)
    zoomed = x_range()
    assert zoomed[1] - zoomed[0] < start[1] - start[0]
    send_wheel(viewport, center, -1)
    assert x_range()[1] - x_range()[0] > zoomed[1] - zoomed[0]

    # The wheel over the scrollbar scrolls without zooming
    before = x_range()
    send_wheel(bar, QtCore.QPointF(bar.width() / 2, bar.height() / 2), -2)
    after = x_range()
    assert after[0] > before[0]
    assert after[1] - after[0] == pytest.approx(before[1] - before[0])

    # Arrow keys scroll while the plot has focus; Shift scrolls a full view
    widget._plot_widget.setFocus()
    for key, modifier, direction, step in (
        (QtCore.Qt.Key.Key_Right, QtCore.Qt.KeyboardModifier.NoModifier, 1, bar.singleStep()),
        (QtCore.Qt.Key.Key_Left, QtCore.Qt.KeyboardModifier.NoModifier, -1, bar.singleStep()),
        (QtCore.Qt.Key.Key_Right, QtCore.Qt.KeyboardModifier.ShiftModifier, 1, bar.pageStep()),
    ):
        value = bar.value()
        QtTest.QTest.keyClick(widget._plot_widget, key, modifier)
        qapp.processEvents()
        assert bar.value() == value + direction * step


def test_margin_around_small_kymograph(kymograph, qapp):
    """A kymograph that fits on screen is shown with a little room around it."""
    widget = make_widget(kymograph, axis_aspect_ratio=None)
    widget.window.resize(800, 500)
    QtTest.QTest.qWait(50)
    (x0, x1), (y0, y1) = widget._view_box.viewRange()
    left, right, bottom, top = kymo_extent(kymograph)
    assert x0 < left and x1 > right
    assert y0 < min(top, bottom) and y1 > max(top, bottom)
    # The margin is small: 3% of the size along each axis
    assert (left - x0) == pytest.approx(0.03 * (right - left))


def shift_drag_and_hold(m, start, stop, hold_ms=300):
    """Shift + drag from `start` to `stop` (data coordinates), keep the mouse button down there
    for `hold_ms`, then release."""
    left = QtCore.Qt.MouseButton.LeftButton
    none = QtCore.Qt.MouseButton.NoButton
    start_pos, stop_pos = m._to_widget(*start), m._to_widget(*stop)
    m._send(QtCore.QEvent.Type.MouseButtonPress, start_pos, left, left, SHIFT)
    for fraction in np.linspace(0, 1, 6)[1:]:
        QtTest.QTest.qWait(15)  # pyqtgraph drops mouse moves above its rate limit
        pos = start_pos + (stop_pos - start_pos) * fraction
        m._send(QtCore.QEvent.Type.MouseMove, pos, none, left, SHIFT)
    QtTest.QTest.qWait(hold_ms)
    m._send(QtCore.QEvent.Type.MouseButtonRelease, stop_pos, left, none, SHIFT)


def test_autoscroll_while_drawing_box(qapp, mouse):
    widget = make_widget(long_kymo(), axis_aspect_ratio=None)
    m = mouse(widget._plot_widget)
    QtTest.QTest.qWait(50)
    view = widget._view_box
    (x0, x1), (y0, y1) = view.viewRange()
    ya, yb, box_start = y0 + 0.3 * (y1 - y0), y0 + 0.7 * (y1 - y0), x0 + 0.5 * (x1 - x0)

    # Shift + drag a box to the right edge of the plot and hold the mouse there
    shift_drag_and_hold(m, (box_start, ya), (x1, yb))
    scrolled = view.viewRange()[0]
    assert scrolled[0] > x0  # the view scrolled to the right
    assert scrolled[1] - scrolled[0] == pytest.approx(x1 - x0)  # without zooming

    # The box starts where the drag started and follows the mouse into the newly shown part
    (bx0, _), (bx1, _) = widget._area_selector.rect
    assert bx0 == pytest.approx(box_start, abs=2 * widget._pixel_view._dx)
    assert bx1 > x1

    # Holding the mouse in the middle of the plot doesn't scroll
    widget.clear_selection()
    before = view.viewRange()[0]
    middle = (before[0] + before[1]) / 2
    shift_drag_and_hold(m, (middle, ya), (middle + 0.1 * (before[1] - before[0]), yb))
    assert view.viewRange()[0] == pytest.approx(before)


def plain_drag_and_hold(m, start, stop, hold_ms=300):
    """Left-drag (no modifier) from `start` to `stop`, hold there for `hold_ms`, then release."""
    left = QtCore.Qt.MouseButton.LeftButton
    none = QtCore.Qt.MouseButton.NoButton
    no_mod = QtCore.Qt.KeyboardModifier.NoModifier
    start_pos, stop_pos = m._to_widget(*start), m._to_widget(*stop)
    m._send(QtCore.QEvent.Type.MouseButtonPress, start_pos, left, left, no_mod)
    for fraction in np.linspace(0, 1, 6)[1:]:
        QtTest.QTest.qWait(15)
        pos = start_pos + (stop_pos - start_pos) * fraction
        m._send(QtCore.QEvent.Type.MouseMove, pos, none, left, no_mod)
    QtTest.QTest.qWait(hold_ms)
    m._send(QtCore.QEvent.Type.MouseButtonRelease, stop_pos, left, none, no_mod)


@pytest.mark.parametrize("grab", ["right edge", "inside"])
def test_autoscroll_while_editing_box(qapp, mouse, grab):
    widget = make_widget(long_kymo(), axis_aspect_ratio=None)
    m = mouse(widget._plot_widget)
    QtTest.QTest.qWait(50)
    view = widget._view_box
    (x0, x1), (y0, y1) = view.viewRange()
    bx0, bx1 = x0 + 0.3 * (x1 - x0), x0 + 0.5 * (x1 - x0)
    by0, by1 = y0 + 0.3 * (y1 - y0), y0 + 0.7 * (y1 - y0)
    widget.set_selection((bx0, by0), (bx1, by1))
    qapp.processEvents()

    grab_x = bx1 if grab == "right edge" else (bx0 + bx1) / 2
    plain_drag_and_hold(m, (grab_x, (by0 + by1) / 2), (x1, (by0 + by1) / 2))
    scrolled = view.viewRange()[0]
    assert scrolled[0] > x0  # the view scrolled to the right
    assert scrolled[1] - scrolled[0] == pytest.approx(x1 - x0)

    (nx0, _), (nx1, _) = widget._area_selector.rect
    assert nx1 > x1  # the box followed the mouse into the newly shown part
    if grab == "right edge":
        assert nx0 == pytest.approx(bx0)  # resizing keeps the other side
    else:
        assert nx1 - nx0 == pytest.approx(bx1 - bx0)  # moving keeps the size


def test_hover_scroll_with_modifier(qapp, monkeypatch):
    """Holding Shift with the mouse near an edge of the plot scrolls (no button needed)."""
    from lumicks.pylake.nb_widgets_pyqtgraph.detail.plotting import EditViewBox

    widget = make_widget(long_kymo(), axis_aspect_ratio=None)
    widget.window.resize(800, 500)
    QtTest.QTest.qWait(50)
    view = widget._view_box
    rect = view.sceneBoundingRect()
    near_right = QtCore.QPointF(rect.right() - 5, rect.center().y())
    middle = rect.center()

    # Without the modifier (or with the mouse in the middle), nothing scrolls
    for modifiers, pos in (
        (QtCore.Qt.KeyboardModifier.NoModifier, near_right),
        (QtCore.Qt.KeyboardModifier.ShiftModifier, middle),
    ):
        monkeypatch.setattr(EditViewBox, "_hover_modifiers", staticmethod(lambda m=modifiers: m))
        monkeypatch.setattr(view, "_graphics_view", lambda: widget._plot_widget)
        monkeypatch.setattr(widget._plot_widget, "underMouse", lambda: True)
        monkeypatch.setattr(
            widget._plot_widget, "mapToScene", lambda *args, pos=pos: QtCore.QPointF(pos)
        )
        before = view.viewRange()[0]
        view._autoscroll_timer.start()
        QtTest.QTest.qWait(150)
        assert view.viewRange()[0] == pytest.approx(before)

    # With Shift held near the right edge, the view scrolls right without zooming
    monkeypatch.setattr(
        EditViewBox, "_hover_modifiers", staticmethod(lambda: QtCore.Qt.KeyboardModifier.ShiftModifier)
    )
    monkeypatch.setattr(widget._plot_widget, "mapToScene", lambda *args: QtCore.QPointF(near_right))
    before = view.viewRange()[0]
    view._autoscroll_timer.start()
    QtTest.QTest.qWait(200)
    after = view.viewRange()[0]
    assert after[0] > before[0]
    assert after[1] - after[0] == pytest.approx(before[1] - before[0])

    # With Shift still held, moving the mouse past the plot (out of the window) keeps scrolling,
    # at full speed
    far_right = QtCore.QPointF(rect.right() + 500, rect.center().y())
    monkeypatch.setattr(widget._plot_widget, "underMouse", lambda: False)
    monkeypatch.setattr(widget._plot_widget, "mapToScene", lambda *args: QtCore.QPointF(far_right))
    before = view.viewRange()[0]
    QtTest.QTest.qWait(200)
    after = view.viewRange()[0]
    assert after[0] > before[0]
    steps_x = (after[0] - before[0]) / (before[1] - before[0]) * rect.width()
    assert steps_x / view.AUTOSCROLL_MAX_SPEED == pytest.approx(round(steps_x / view.AUTOSCROLL_MAX_SPEED))

    # Releasing Shift stops it, and the timer stops since the mouse is away from the plot
    no_shift = staticmethod(lambda: QtCore.Qt.KeyboardModifier.NoModifier)
    monkeypatch.setattr(EditViewBox, "_hover_modifiers", no_shift)
    QtTest.QTest.qWait(100)
    assert not view._autoscroll_timer.isActive()

    # Pressing Shift while the mouse is outside the plot doesn't start scrolling
    shift = staticmethod(lambda: QtCore.Qt.KeyboardModifier.ShiftModifier)
    monkeypatch.setattr(EditViewBox, "_hover_modifiers", shift)
    before = view.viewRange()[0]
    view._autoscroll_timer.start()
    QtTest.QTest.qWait(150)
    assert view.viewRange()[0] == pytest.approx(before)
    assert not view._autoscroll_timer.isActive()


@pytest.fixture
def file_dialogs(monkeypatch):
    """Replace the file dialogs: answers are taken from `answers` (None = cancel); each call is
    recorded in `asked` as (kind, title, default)."""
    from pyqtgraph.Qt import QtWidgets

    class Dialogs:
        answers = []
        asked = []

    def make(kind):
        def dialog(parent, title, default, file_filter):
            Dialogs.asked.append((kind, title, default))
            answer = Dialogs.answers.pop(0)
            return (str(answer) if answer else "", file_filter)

        return staticmethod(dialog)

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", make("save"))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", make("open"))
    return Dialogs


def press(widget, key, modifiers):
    widget.window.activateWindow()
    QtTest.QTest.qWaitForWindowActive(widget.window)
    QtTest.QTest.keyClick(widget.window, key, modifiers)


def test_save_state_shortcuts(kymograph, tmp_path, file_dialogs):
    ctrl = QtCore.Qt.KeyboardModifier.ControlModifier
    shift = QtCore.Qt.KeyboardModifier.ShiftModifier
    widget = make_widget(kymograph, use_widgets=True)
    widget.set_parameter("pixel_threshold", 4)
    widget.track_all()

    # Ctrl+S asks where to save the first time (cancelling saves nothing)
    file_dialogs.answers = [None, tmp_path / "first.pkl"]
    press(widget, QtCore.Qt.Key.Key_S, ctrl)
    assert not (tmp_path / "first.pkl").exists()
    press(widget, QtCore.Qt.Key.Key_S, ctrl)
    assert (tmp_path / "first.pkl").exists()
    assert len(file_dialogs.asked) == 2
    assert file_dialogs.asked[0][2] == widget.get_state()["output_filename"].split(".")[0] + ".pkl"

    # ... after that, Ctrl+S saves to the same file without asking
    (tmp_path / "first.pkl").unlink()
    press(widget, QtCore.Qt.Key.Key_S, ctrl)
    assert (tmp_path / "first.pkl").exists()
    assert len(file_dialogs.asked) == 2

    # Ctrl+Shift+S always asks, and later Ctrl+S saves to the new file
    file_dialogs.answers = [tmp_path / "second.pkl"]
    press(widget, QtCore.Qt.Key.Key_S, ctrl | shift)
    assert len(file_dialogs.asked) == 3 and (tmp_path / "second.pkl").exists()
    (tmp_path / "second.pkl").unlink()
    press(widget, QtCore.Qt.Key.Key_S, ctrl)
    assert (tmp_path / "second.pkl").exists()
    assert widget._state_file_edit.text() == str(tmp_path / "second.pkl")


def test_state_round_trip(kymograph, tmp_path, file_dialogs):
    """A saved state brings back an identical widget."""
    widget = make_widget(kymograph, use_widgets=True)
    widget.set_parameter("pixel_threshold", 4)
    widget.track_all()
    widget.select_track(0)
    widget.name_track("first")
    widget.display_colors = "rg"
    widget.equalize_colors()
    widget._image.restore_contrast(
        {"level_mode": "rgba", "levels": [(0.1, 0.5), (0.2, 0.6), (0.0, 1.0), (0.0, 1.0)]}
    )
    widget._axes.set_xlim((10, 60))
    widget.set_selection((15, 1), (40, 3))
    widget.mode = "Split Tracks"
    widget._source = {"file": "data.h5", "kymo": "test"}

    file_dialogs.answers = [tmp_path / "state.pkl"]
    assert widget.save_state_dialog() == str(tmp_path / "state.pkl")
    saved = widget.get_state()

    restored = make_widget(kymograph, use_widgets=True)
    file_dialogs.answers = [tmp_path / "state.pkl"]
    assert restored.load_state_dialog() == str(tmp_path / "state.pkl")
    state = restored.get_state()

    assert len(restored.tracks) == len(widget.tracks)
    for a, b in zip(restored.tracks, widget.tracks):
        np.testing.assert_equal(a.time_idx, b.time_idx)
        np.testing.assert_equal(a.coordinate_idx, b.coordinate_idx)
    assert restored.named_tracks.keys() == {"first"}
    assert restored.active_track_index == widget.active_track_index
    assert restored.display_colors == ("red", "green")
    assert restored.parameters == widget.parameters
    np.testing.assert_allclose(restored.levels, widget.levels)
    assert restored.selection == pytest.approx(widget.selection)
    assert restored._axes.get_xlim() == pytest.approx(widget._axes.get_xlim())
    assert restored.mode == "Split Tracks"
    for key in ("contrast", "track_names", "tracking_channel", "display_channel", "state_filename"):
        assert str(state[key]) == str(saved[key]), key
    # Ctrl+S now saves back to the loaded file without asking
    assert restored._state_saved_to == str(tmp_path / "state.pkl")


def test_track_file_dialogs(kymograph, tmp_path, file_dialogs):
    widget = make_widget(kymograph, use_widgets=True, correct_origin=True)
    widget.set_parameter("pixel_threshold", 4)
    widget.track_all()
    n_tracks = len(widget.tracks)

    # Cancelling does nothing
    file_dialogs.answers = [None]
    assert widget.save_tracks_dialog() is None
    assert not list(tmp_path.iterdir())

    file_dialogs.answers = [tmp_path / "tracks.csv"]
    assert widget.save_tracks_dialog() == str(tmp_path / "tracks.csv")
    assert (tmp_path / "tracks.csv").exists()
    assert widget._tracks_file_edit.text() == str(tmp_path / "tracks.csv")

    widget.remove_all_tracks()
    file_dialogs.answers = [tmp_path / "tracks.csv"]
    assert widget.load_tracks_dialog() == str(tmp_path / "tracks.csv")
    assert len(widget.tracks) == n_tracks

    # The Load / Save buttons open the dialogs
    from pyqtgraph.Qt import QtWidgets

    buttons = [
        b for b in widget._controls_dock.findChildren(QtWidgets.QPushButton) if b.text() in ("Load", "Save")
    ]
    file_dialogs.answers = [None] * len(buttons)
    for b in buttons:
        b.click()
    assert [kind for kind, *_ in file_dialogs.asked[-4:]] == ["open", "save", "open", "save"]


def test_shift_wheel_scrolls_sideways(qapp):
    widget = make_widget(long_kymo(), axis_aspect_ratio=None)
    widget.window.resize(800, 500)
    QtTest.QTest.qWait(50)
    view = widget._view_box
    viewport = widget._plot_widget.viewport()
    center = QtCore.QPointF(viewport.width() / 2, viewport.height() / 2)
    shift = QtCore.Qt.KeyboardModifier.ShiftModifier

    (x0, x1), y_range = view.viewRange()
    width = x1 - x0
    # Wheel towards the user: later times, 10% of the view per notch, no zoom
    send_wheel(viewport, center, -2, shift)
    (a0, a1), y_after = view.viewRange()
    assert a0 - x0 == pytest.approx(0.2 * width)
    assert a1 - a0 == pytest.approx(width)
    assert y_after == pytest.approx(y_range)
    # ... and back
    send_wheel(viewport, center, 2, shift)
    assert view.viewRange()[0][0] == pytest.approx(x0)
    # It stops at the start of the kymograph
    send_wheel(viewport, center, 50, shift)
    assert view.viewRange()[0][0] == pytest.approx(widget._pixel_view._x_bounds[0])


def test_scrollbar_only_when_there_is_something_to_scroll(kymograph, qapp):
    # The small kymograph fits on screen: no scrollbar
    small = make_widget(kymograph, axis_aspect_ratio=None)
    small.window.resize(800, 500)
    QtTest.QTest.qWait(50)
    assert small._pixel_view.scrollbar.isHidden()
    # ... until zoomed in
    small._view_box.scaleBy((0.5, 1))
    QtTest.QTest.qWait(50)
    assert not small._pixel_view.scrollbar.isHidden()

    # A long kymograph doesn't fit
    long = make_widget(long_kymo(), axis_aspect_ratio=None)
    long.window.resize(800, 500)
    QtTest.QTest.qWait(50)
    assert not long._pixel_view.scrollbar.isHidden()


CTRL = QtCore.Qt.KeyboardModifier.ControlModifier
ALT = QtCore.Qt.KeyboardModifier.AltModifier


def test_box_keys_in_any_mode(kymograph, mouse):
    """Enter tracks in the box, Delete removes the tracks completely inside it, Esc removes it."""
    widget = make_widget(kymograph, axis_aspect_ratio=None)
    widget.set_parameter("pixel_threshold", 4)
    in_um, in_s = calibrate_to_kymo(kymograph)
    m = mouse(widget._plot_widget)
    widget.mode = "Remove Tracks"  # Enter still tracks

    def press(key):
        widget._plot_widget.setFocus()
        QtTest.QTest.keyClick(widget._plot_widget, key)
        QtTest.QTest.qWait(10)

    m.drag((in_s(4.5), in_um(4.5)), (in_s(25.5), in_um(16.5)), modifiers=SHIFT)
    assert widget.selection is not None
    press(QtCore.Qt.Key.Key_Return)
    assert widget.selection is None
    tracked = len(widget.tracks)
    assert tracked > 0

    # Delete only removes the tracks that are completely inside the box
    rows = [np.mean(track.position) for track in widget.tracks]
    m.drag((in_s(4.5), in_um(7.5)), (in_s(25.5), in_um(8.5)), modifiers=SHIFT)  # around row 8
    press(QtCore.Qt.Key.Key_Delete)
    assert len(widget.tracks) == tracked - sum(1 for row in rows if abs(row - in_um(8)) < in_um(0.5))
    assert widget.selection is None

    m.drag((in_s(4.5), in_um(4.5)), (in_s(25.5), in_um(16.5)), modifiers=SHIFT)
    remaining = len(widget.tracks)
    press(QtCore.Qt.Key.Key_Escape)
    assert widget.selection is None
    assert len(widget.tracks) == remaining


def test_ctrl_drag_connects_from_active_track(kymograph, mouse):
    widget = make_widget(kymograph, axis_aspect_ratio=None)
    in_um, in_s = calibrate_to_kymo(kymograph)
    m = mouse(widget._plot_widget)
    widget.mode = "Track"  # works in any mode

    # Without an active track, the drag has to start on a track
    widget.tracks = make_tracks(kymograph, ([1, 2, 3], [1, 1, 1]), ([6, 7, 8], [3, 3, 3]))
    m.drag((in_s(4), in_um(9)), (in_s(6), in_um(3)), modifiers=CTRL)
    assert len(widget.tracks) == 2

    # With an active track, the connection starts at its nearest point, wherever the drag starts
    widget.select_track(0)
    m.drag((in_s(4), in_um(9)), (in_s(6), in_um(3)), modifiers=CTRL)
    assert len(widget.tracks) == 1
    np.testing.assert_allclose(widget.tracks[0].time_idx, [1, 2, 3, 6, 7, 8])
    np.testing.assert_allclose(widget.tracks[0].coordinate_idx, [1, 1, 1, 3, 3, 3])
    assert widget.active_track is widget.tracks[0]  # the connected track stays active

    widget.undo()
    assert len(widget.tracks) == 2


def test_alt_click_splits_active_track(kymograph, mouse):
    widget = make_widget(kymograph, axis_aspect_ratio=None)
    in_um, in_s = calibrate_to_kymo(kymograph)
    m = mouse(widget._plot_widget)
    widget.mode = "Track"  # works in any mode
    widget.tracks = make_tracks(
        kymograph, ([0, 1, 2, 3, 6, 7, 8, 9, 10], [1] * 9), ([0, 1, 2, 3, 4, 5], [10] * 6)
    )

    # Nothing happens without an active track
    m.click((in_s(3), in_um(1)), modifiers=ALT)
    assert len(widget.tracks) == 2

    widget.select_track(0)
    # ... or when clicking another track
    m.click((in_s(2), in_um(10)), modifiers=ALT)
    assert len(widget.tracks) == 2

    m.click((in_s(3), in_um(1)), modifiers=ALT)
    assert len(widget.tracks) == 3
    assert sorted(len(track) for track in widget.tracks) == [4, 5, 6]
