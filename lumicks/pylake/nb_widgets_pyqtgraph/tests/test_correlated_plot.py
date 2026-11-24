import numpy as np
import pytest

from lumicks.pylake.channel import Slice, Continuous
from lumicks.pylake.tests.data.mock_confocal import generate_scan
from lumicks.pylake.nb_widgets_pyqtgraph import plot_correlated_image_pyqtgraph


@pytest.fixture
def scan_and_channel():
    start = 1592916040906356300
    dt = int(1e9)
    cc = Slice(Continuous(np.arange(0, 1000, 2), start, dt), {"y": "mock", "title": "mock"})
    img = np.array([np.ones((5, 4)) * idx for idx in np.arange(3)])
    scan = generate_scan(
        "test", img, [1, 1], start=start, dt=dt, samples_per_pixel=4, line_padding=4
    )
    return scan, cc


def test_plot_correlated(scan_and_channel, qapp):
    scan, cc = scan_and_channel

    plot = plot_correlated_image_pyqtgraph(scan, cc, channel="red")
    assert plot.window.isVisible()
    assert plot.frame == 0

    plot(1)
    assert plot.frame == 1
    assert plot._slider.value() == 1

    plot._slider.setValue(2)
    assert plot.frame == 2

    plot = plot_correlated_image_pyqtgraph(scan, cc, channel="red", frame=1)
    assert plot.frame == 1

    with pytest.raises(RuntimeError, match="No overlap between range and selected channel"):
        plot_correlated_image_pyqtgraph(scan, cc["500s":], channel="red", frame=1)


def test_image_data(scan_and_channel):
    scan, cc = scan_and_channel
    from lumicks.pylake.nb_widgets_pyqtgraph import correlated_plot

    images = []

    def get_plot_data(frame):
        data = scan._get_plot_data("red", frame=frame)
        images.append(data)
        return data

    plot = correlated_plot.plot_correlated_pyqtgraph(
        cc, scan.frame_timestamp_ranges(), get_plot_data, lambda frame: f"frame {frame}"
    )
    np.testing.assert_allclose(images[-1], np.zeros((5, 4)))
    plot(2)
    np.testing.assert_allclose(images[-1], np.full((5, 4), 2))
    assert len(images) == 2  # no redundant redraws


def test_correlated_contrast(scan_and_channel):
    scan, cc = scan_and_channel
    plot = plot_correlated_image_pyqtgraph(scan, cc, channel="red", frame=1)
    plot._image._histogram.item.setLevels(0.2, 0.4)
    plot(2)
    np.testing.assert_allclose(plot.levels, [0.2, 0.4])
    plot.reset_contrast()
    assert plot.levels[0] != 0.2


def test_correlated_equalize(scan_and_channel):
    scan, cc = scan_and_channel
    plot = plot_correlated_image_pyqtgraph(scan, cc, channel="red", frame=1)
    plot.equalize_colors()
    assert plot._image._user_adjusted
    plot.reset_contrast()
    assert not plot._image._user_adjusted
