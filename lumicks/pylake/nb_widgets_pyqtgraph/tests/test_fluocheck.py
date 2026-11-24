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


def make_kymo(lines, pixels=20, pixel_size_nm=400, seed=0):
    return generate_kymo(
        "fluocheck",
        np.random.default_rng(seed).poisson(1, size=(pixels, lines)),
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

    # Same position axis: same range and same height on screen (so the same scale)
    assert check.viewRange()[1] == pytest.approx(main.viewRange()[1], abs=0.01)
    assert check.height() == pytest.approx(main.height())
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
    assert panel._image.image.ndim == 2
    widget.display_colors = "rgb"
    assert panel._image.image.ndim == 3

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
