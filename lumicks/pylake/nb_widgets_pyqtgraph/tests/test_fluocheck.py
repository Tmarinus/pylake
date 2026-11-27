import numpy as np
import pytest
from pyqtgraph.Qt import QtTest, QtWidgets

from lumicks.pylake.tests.data.mock_confocal import generate_kymo
from lumicks.pylake.nb_widgets_pyqtgraph import KymoWidgetGreedyPyQtGraph
from lumicks.pylake.nb_widgets_pyqtgraph.fluocheck import (
    find_fluocheck,
    check_alignment,
    attach_fluocheck,
)


def make_kymo(lines, pixels=20, pixel_size_nm=400, seed=0, brightness=1):
    return generate_kymo(
        "fluocheck",
        np.random.default_rng(seed).poisson(brightness, size=(pixels, lines)),
        pixel_size_nm=pixel_size_nm,
        start=int(4e9),
        dt=int(1e7),
        samples_per_pixel=3,
        line_padding=20,
    )


def touch(folder, *names):
    for name in names:
        (folder / name).write_bytes(b"")
    return folder


def test_find_fluocheck(tmp_path):
    touch(
        tmp_path,
        "20261120-180304 Kymograph b36 t-1 _23kb_ fluocheck.h5",
        "20261120-180311 Kymograph b36 t-1 _23kb_.h5",
        "20261120-180624 Marker b36 t-1 _23kb_.h5",
        "20261120-181000 Kymograph b36 t-1 _23kb_ other fluocheck.h5",
    )
    main = tmp_path / "20261120-180311 Kymograph b36 t-1 _23kb_.h5"
    assert find_fluocheck(main).name == "20261120-180304 Kymograph b36 t-1 _23kb_ fluocheck.h5"
    # A fluocheck has no fluocheck itself
    assert find_fluocheck(tmp_path / "20261120-180304 Kymograph b36 t-1 _23kb_ fluocheck.h5") is None
    # Other names don't match
    assert find_fluocheck(tmp_path / "20261120-180624 Marker b36 t-1 _23kb_.h5") is None


def test_find_fluocheck_takes_last_one_before_the_kymograph(tmp_path):
    # Copy numbers ("(2)") don't need to match; the recording order decides
    touch(
        tmp_path,
        "20261120-201846 Kymograph b55 _x_ fluocheck (2).h5",
        "20261120-201853 Kymograph b55 _x_.h5",
        "20261120-202255 Kymograph b55 _x_ fluocheck (3).h5",
        "20261120-202302 Kymograph b55 _x_ (2).h5",
    )
    first = find_fluocheck(tmp_path / "20261120-201853 Kymograph b55 _x_.h5")
    second = find_fluocheck(tmp_path / "20261120-202302 Kymograph b55 _x_ (2).h5")
    assert first.name == "20261120-201846 Kymograph b55 _x_ fluocheck (2).h5"
    assert second.name == "20261120-202255 Kymograph b55 _x_ fluocheck (3).h5"


def test_check_alignment():
    check_alignment(make_kymo(300), make_kymo(30, seed=1))
    with pytest.raises(ValueError, match="pixels per line"):
        check_alignment(make_kymo(300), make_kymo(30, pixels=25))
    with pytest.raises(ValueError, match="pixel size"):
        check_alignment(make_kymo(300), make_kymo(30, pixel_size_nm=500))


def make_widget(kymo):
    return KymoWidgetGreedyPyQtGraph(kymo, "red", axis_aspect_ratio=None)


def test_show_fluocheck(qapp):
    widget = make_widget(make_kymo(3000))
    widget.window.resize(1000, 600)
    panel = attach_fluocheck(widget, make_kymo(60, seed=1), "check.h5")
    QtTest.QTest.qWait(50)
    assert not panel.visible
    assert panel.button.text() == "Show fluocheck"

    panel.button.click()
    QtTest.QTest.qWait(100)
    assert panel.visible and panel.button.text() == "Hide fluocheck"
    main, check = widget._view_box, panel._view_box

    # Same position axis: same range and same height on screen (so the same scale), also though
    # only the kymograph needs a scrollbar (a hidden scrollbar keeps its space)
    assert check.viewRange()[1] == pytest.approx(main.viewRange()[1], abs=0.01)
    assert check.height() == pytest.approx(main.height())
    assert panel._pixel_view.scrollbar.isHidden()
    assert not widget._pixel_view.scrollbar.isHidden()
    # The whole fluocheck is shown along time, independent of the kymograph
    left, right = panel._x_range
    assert check.viewRange()[0][0] <= left + 1e-9 and check.viewRange()[0][1] >= right - 1e-9
    assert check.viewRange()[0] != pytest.approx(main.viewRange()[0])

    # Zooming the position axis on either plot zooms both; time stays separate
    for source, other in ((main, check), (check, main)):
        other_x = other.viewRange()[0]
        source.scaleBy((0.8, 0.5))
        QtTest.QTest.qWait(50)
        assert other.viewRange()[1] == pytest.approx(source.viewRange()[1], abs=0.01)
        assert other.viewRange()[0] == pytest.approx(other_x)

    # Follows the displayed colours
    widget.display_colors = "g"
    assert panel._image.item.image.ndim == 2
    widget.display_colors = "rgb"
    assert panel._image.item.image.ndim == 3

    panel.button.click()
    assert not panel.visible and panel.button.text() == "Show fluocheck"


def test_fluocheck_that_does_not_match(qapp, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", staticmethod(lambda *args: warnings.append(args[2]))
    )
    widget = make_widget(make_kymo(300))
    panel = attach_fluocheck(widget, make_kymo(30, pixels=25))

    panel.button.click()
    assert not panel.visible
    assert not panel.button.isChecked()
    assert len(warnings) == 1 and "pixels per line" in warnings[0]


def test_narrow_fluocheck_scrolls_to_the_end(qapp):
    widget = make_widget(make_kymo(3000))
    widget.window.resize(1000, 600)
    panel = attach_fluocheck(widget, make_kymo(400, seed=1))
    QtTest.QTest.qWait(50)
    panel.button.click()
    QtTest.QTest.qWait(100)

    # Only tick labels: no title text and no position label
    plot_item = panel.plot_widget.getPlotItem()
    assert plot_item.titleLabel.text.strip() == ""
    assert not plot_item.getAxis("left").label.toPlainText().strip()

    panel.splitter.setSizes([120, panel.splitter.width() - 120])
    QtTest.QTest.qWait(100)
    view, bar = panel._view_box, panel._pixel_view.scrollbar
    # The plot area follows the panel width, and the scrollbar reaches the end
    assert view.width() < 120
    bar.setValue(bar.maximum())
    assert view.viewRange()[0][1] == pytest.approx(panel._pixel_view._x_bounds[1])
    bar.setValue(0)
    assert view.viewRange()[0][0] == pytest.approx(panel._pixel_view._x_bounds[0])
    # Same position scale as the kymograph
    assert view.height() == pytest.approx(widget._view_box.height())


def test_fluocheck_contrast_controls(qapp):
    widget = make_widget(make_kymo(3000))
    widget.display_colors = "rgb"
    widget.window.resize(1000, 600)
    panel = attach_fluocheck(widget, make_kymo(60, seed=1))
    QtTest.QTest.qWait(50)

    # Only available while the fluocheck is shown
    assert not panel.contrast_button.isEnabled()
    panel.button.click()
    QtTest.QTest.qWait(50)
    assert panel.contrast_button.isEnabled()
    assert not panel.contrast_visible

    # Shows the histogram panel left of the fluocheck, making room for it
    width = panel.splitter.sizes()[0]
    panel.contrast_button.click()
    QtTest.QTest.qWait(50)
    assert panel.contrast_visible
    assert panel.splitter.sizes()[0] > width
    assert panel.histogram.mapTo(panel.column, panel.histogram.rect().topLeft()).x() < (
        panel.plot_widget.mapTo(panel.column, panel.plot_widget.rect().topLeft()).x()
    )
    buttons = {b.text() for b in panel.histogram.findChildren(QtWidgets.QPushButton)}
    assert {"Equalize colours", "Reset contrast"} <= buttons

    # The fluocheck starts equalized; its contrast is separate from the kymograph's
    equalized = panel._image.levels
    kymo_levels = widget.levels
    panel.reset_contrast()
    assert not np.allclose(np.asarray(panel._image.levels), np.asarray(equalized))
    np.testing.assert_allclose(np.asarray(widget.levels), np.asarray(kymo_levels))
    panel.equalize()
    np.testing.assert_allclose(np.asarray(panel._image.levels), np.asarray(equalized))

    # The contrast is kept when switching colours, per view
    panel._image.restore_contrast(
        {"level_mode": "rgba", "levels": [(0.1, 0.5), (0.2, 0.6), (0.0, 1.0), (0.0, 1.0)]}
    )
    widget.display_colors = "r"
    widget.display_colors = "rgb"
    np.testing.assert_allclose(
        np.asarray(panel._image.levels)[:3], [(0.1, 0.5), (0.2, 0.6), (0.0, 1.0)]
    )

    # Hiding the fluocheck disables the button
    panel.button.click()
    assert not panel.contrast_button.isEnabled()


@pytest.mark.parametrize("display", ["rgb", "red"])
def test_link_fluocheck_contrast_to_kymograph(qapp, display):
    widget = make_widget(make_kymo(3000))
    widget.display_colors = display
    # A brighter fluocheck: pylake scales its RGB image differently from the kymograph's
    panel = attach_fluocheck(widget, make_kymo(60, seed=1, brightness=4))
    panel.button.click()
    panel.contrast_button.click()
    QtTest.QTest.qWait(50)
    own = panel._image.levels

    assert not panel.contrast_linked  # off by default
    panel.link_button.click()
    assert panel.contrast_linked
    assert not any(b.isEnabled() for b in panel._own_contrast_controls)
    assert not panel.histogram.widget.isEnabled()

    def photons(levels, mapping):
        return [[(v - b) / a for v in pair] for pair, (a, b) in zip(levels, mapping)]

    def check():
        kymo_map, fluocheck_map = panel._mapping(panel._shown_contrast_key)
        shown = panel._image.levels
        shown = [shown] if display != "rgb" else shown[:3]
        np.testing.assert_allclose(
            photons(shown, fluocheck_map),
            photons(panel._kymograph_levels(), kymo_map),
            rtol=1e-6,
            atol=1e-9,
        )

    # The same photon counts get the same colour in both
    check()
    if display == "rgb":
        # (pylake scales each RGB image by its own maximum, so the raw limits differ)
        assert not np.allclose(
            np.asarray(panel._image.levels)[:3], np.asarray(panel._kymograph_levels())
        )
    # ... also after changing the kymograph's contrast
    widget.equalize_colors()
    check()
    widget.reset_contrast()
    check()

    # Unlinking keeps the current contrast and enables the controls again
    linked = panel._image.levels
    panel.link_button.click()
    assert all(b.isEnabled() for b in panel._own_contrast_controls)
    np.testing.assert_allclose(np.asarray(panel._image.levels), np.asarray(linked))
    widget.equalize_colors()
    np.testing.assert_allclose(np.asarray(panel._image.levels), np.asarray(linked))
    assert own is not None


@pytest.mark.parametrize("linked", [False, True])
def test_fluocheck_settings_in_saved_state(qapp, tmp_path, linked):
    """Everything comes back from a saved state: tracks and the fluocheck settings."""

    def make():
        widget = KymoWidgetGreedyPyQtGraph(
            make_kymo(3000, brightness=3), "rgb", axis_aspect_ratio=None, use_widgets=True
        )
        widget.window.resize(1200, 700)
        panel = attach_fluocheck(widget, make_kymo(300, seed=1, brightness=5), "check.h5")
        QtTest.QTest.qWait(50)
        return widget, panel

    widget, panel = make()
    widget.set_parameter("pixel_threshold", 4)
    widget.track_all()
    assert len(widget.tracks) > 0
    widget.select_track(0)
    widget.name_track("first")
    panel.button.click()
    panel.contrast_button.click()
    QtTest.QTest.qWait(50)
    panel._image.restore_contrast(
        {"level_mode": "rgba", "levels": [(0.1, 0.7), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]}
    )
    if linked:
        panel.link_button.click()
    panel._view_box.setXRange(0.5, 1.5, padding=0)
    panel.splitter.setSizes([350, sum(panel.splitter.sizes()) - 350])
    QtTest.QTest.qWait(50)
    widget.save_state(str(tmp_path / "state.pkl"))
    saved = widget.get_state()

    restored, restored_panel = make()
    restored.load_state(str(tmp_path / "state.pkl"))
    QtTest.QTest.qWait(100)
    state = restored.get_state()

    assert len(restored.tracks) == len(widget.tracks)
    for a, b in zip(restored.tracks, widget.tracks):
        np.testing.assert_equal(a.time_idx, b.time_idx)
        np.testing.assert_equal(a.coordinate_idx, b.coordinate_idx)
    assert list(restored.named_tracks) == ["first"]

    assert restored_panel.visible and restored_panel.contrast_visible
    assert restored_panel.contrast_linked == linked
    assert restored_panel.splitter.sizes()[0] == 350
    assert restored_panel._view_box.viewRange()[0] == pytest.approx((0.5, 1.5))
    np.testing.assert_allclose(
        np.asarray(restored_panel._image.levels), np.asarray(panel._image.levels)
    )
    assert str(state["extensions"]) == str(saved["extensions"])

    # A hidden fluocheck stays hidden
    restored_panel.button.click()
    restored.save_state(str(tmp_path / "hidden.pkl"))
    again, again_panel = make()
    again.load_state(str(tmp_path / "hidden.pkl"))
    assert not again_panel.visible
