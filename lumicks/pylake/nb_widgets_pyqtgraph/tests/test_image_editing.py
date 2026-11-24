import numpy as np

from lumicks.pylake.kymo import PositionUnit
from lumicks.pylake.nb_widgets.tests.test_image_editing import make_mock_stack
from lumicks.pylake.nb_widgets_pyqtgraph import (
    ImageEditorWidgetPyQtGraph,
    KymoEditorWidgetPyQtGraph,
)

from .conftest import SHIFT


def test_editor_frames():
    stack = make_mock_stack()
    w = ImageEditorWidgetPyQtGraph(stack)
    assert w.current_frame == 0

    w.set_frame(2)
    assert w.current_frame == 2
    assert w._frame_slider.value() == 2

    w._frame_slider.setValue(1)
    assert w.current_frame == 1

    w = ImageEditorWidgetPyQtGraph(stack, frame=2)
    assert w.current_frame == 2


def test_editor_clicks():
    stack = make_mock_stack()
    w = ImageEditorWidgetPyQtGraph(stack)
    assert id(w.image) == id(stack)
    assert len(w.current_points) == 0

    w.add_point(50, 50)
    assert len(w.current_points) == 1
    assert id(w.image) == id(stack)

    w.add_point(50, 75)
    assert id(w.image) != id(stack)  # stack was rotated
    assert len(w.current_points) == 0


def test_editor_mouse(mouse):
    stack = make_mock_stack()
    w = ImageEditorWidgetPyQtGraph(stack)
    m = mouse(w._plot_widget)

    m.click((50, 50), modifiers=SHIFT)
    assert len(w.current_points) == 1

    # Clicking without shift doesn't define the tether
    m.click((60, 60))
    assert len(w.current_points) == 1

    m.drag((50, 25), (150, 75), modifiers=SHIFT)
    np.testing.assert_allclose(w.roi_limits, (50, 150, 25, 75), atol=1.5)


def test_cropping():
    stack = make_mock_stack()
    w = ImageEditorWidgetPyQtGraph(stack)
    w._crop_selector.set_rectangle((150, 75), (50, 25))
    np.testing.assert_equal(w.roi_limits, (50, 150, 25, 75))
    np.testing.assert_equal(w.image._src._shape, (50, 100))

    # Moving the ROI updates the crop
    w._crop_selector.roi.setPos((60, 25))
    np.testing.assert_equal(w.roi_limits, (60, 160, 25, 75))


def test_kymo_cropping(kymograph):
    w = KymoEditorWidgetPyQtGraph(kymograph, "red")
    assert w.kymo is kymograph

    w._crop_selector.set_rectangle((20, 1), (80, 7))
    np.testing.assert_equal(w.time_limits, (20, 80))
    np.testing.assert_equal(w.position_limits, (1, 7))

    new_kymo = w.kymo
    assert new_kymo._calibration.unit == PositionUnit.um
    np.testing.assert_equal(new_kymo.get_image("red").shape, (16, 12))

    w = KymoEditorWidgetPyQtGraph(kymograph, "red", tether_length_kbp=0.3)
    w._crop_selector.set_rectangle((20, 1), (80, 7))
    new_kymo = w.kymo
    assert new_kymo._calibration.unit == PositionUnit.kbp
    np.testing.assert_equal(new_kymo.get_image("red").shape, (16, 12))


def test_editor_contrast_persists_across_frames():
    w = ImageEditorWidgetPyQtGraph(make_mock_stack(), channel="red")
    default = w.levels
    w.histogram.item.setLevels(10, 20)
    w.set_frame(1)
    np.testing.assert_allclose(w.levels, [10, 20])
    w.reset_contrast()
    np.testing.assert_allclose(w.levels, default)


def test_kymo_editor_contrast(kymograph):
    w = KymoEditorWidgetPyQtGraph(kymograph, "red")
    np.testing.assert_allclose(w.levels, [1, 10])
    w.histogram.item.setLevels(2, 3)
    w._crop_selector.set_rectangle((20, 1), (80, 7))
    np.testing.assert_equal(w.kymo.get_image("red").shape, (16, 12))  # cropping unaffected


def test_editor_equalize(kymograph):
    stack = make_mock_stack()
    w = ImageEditorWidgetPyQtGraph(stack)  # rgb
    w.equalize_colors()
    data = w._image._image
    for idx, level in enumerate(w.levels):
        expected = np.percentile(data[:, :, idx], [50, 99.5])
        if expected[1] > expected[0]:
            np.testing.assert_allclose(level, expected)
    levels = w.levels
    w.set_frame(1)  # kept across frames
    np.testing.assert_allclose(w.levels, levels)

    k = KymoEditorWidgetPyQtGraph(kymograph, "red")
    k.equalize_colors()
    np.testing.assert_allclose(k.levels, np.percentile(kymograph.get_image("red"), [50, 99.5]))

    # The button in the histogram panel does the same
    from pyqtgraph.Qt import QtWidgets

    k.reset_contrast()
    (button,) = [
        b for b in k.histogram.findChildren(QtWidgets.QPushButton) if b.text() == "Equalize colours"
    ]
    button.click()
    np.testing.assert_allclose(k.levels, np.percentile(kymograph.get_image("red"), [50, 99.5]))
