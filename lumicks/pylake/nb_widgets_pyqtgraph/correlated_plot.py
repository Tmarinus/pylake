import warnings

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from lumicks.pylake.adjustments import colormaps, no_adjustment
from lumicks.pylake.detail.image import make_image_title

from .detail.qt import WidgetWindow
from .detail.plotting import ImageHandle, image_with_histogram, label_from_matplotlib


class CorrelatedPlotPyQtGraph:
    """Window with a channel trace and an image, linked by frame.

    Created by :func:`plot_correlated_pyqtgraph`. Click the trace to show the corresponding frame,
    or use the slider. Call the object (or :meth:`set_frame`) with a frame index to change the
    frame from code.
    """

    def __init__(self, window, set_frame, slider, image_handle):
        self.window = window
        self._set_frame = set_frame
        self._slider = slider
        self._image = image_handle
        self.frame = None

    def reset_contrast(self):
        """Reset the image contrast to the default (display only)."""
        self._image.reset_contrast()

    def equalize_colors(self, low=50, high=99.5):
        """Make all colours of the image roughly equally visible (display only). Kept when
        changing frames, until :meth:`reset_contrast` is called."""
        self._image.equalize(low, high)

    @property
    def levels(self):
        """Displayed contrast limits of the image (display only)."""
        return self._image.levels

    def set_frame(self, frame):
        self._set_frame(frame)

    def __call__(self, frame):
        self.set_frame(frame)

    def show(self):
        self.window.present()

    def close(self):
        self.window.close()


def plot_correlated_pyqtgraph(
    channel_slice,
    frame_timestamps,
    get_plot_data,
    title_factory,
    frame=0,
    reduce=np.mean,
    colormap="gray",
    figure_scale=None,
    post_update=None,
    *,
    vertical=False,
    downsample_to_frames=True,
):
    """Downsample channel on a frame by frame basis and plot the results in a pyqtgraph window.

    Same arguments as :func:`lumicks.pylake.nb_widgets.correlated_plot.plot_correlated`. The
    window never blocks.

    Parameters
    ----------
    channel_slice : pylake.channel.Slice
        Data slice that we with to downsample.
    frame_timestamps : list of tuple
        List of tuples with start and stop timestamps of each frame.
    get_plot_data : callable
        Function that will return the plotdata for a frame.
    title_factory : callable
        Function to generate title for the image plot.
    frame : int
        Frame to show.
    reduce : callable
        The function which is going to reduce multiple samples into one. The default is
        :func:`numpy.mean`, but :func:`numpy.sum` could also be appropriate for some cases
        e.g. photon counts.
    colormap : str or Colormap
        Colormap used for plotting.
    figure_scale : None
        Unused, present for compatibility with the matplotlib version.
    post_update : callable
        Function that will be called with the image handle and image data after the image data has
        been updated. The image handle supports `set_norm` and `set_clim`.
    vertical : bool
        Whether plots should be aligned vertically.
    downsample_to_frames : bool
        Downsample the channel data over frame timestamp ranges (default: True).

    Returns
    -------
    CorrelatedPlotPyQtGraph
        Callable that sets the frame, e.g. `plot(5)`.
    """
    processed_channel = (
        channel_slice.downsampled_over(frame_timestamps, where="left", reduce=reduce)
        if downsample_to_frames
        else channel_slice[frame_timestamps[0][0] : frame_timestamps[-1][-1]]
    )

    if len(processed_channel) < 2:
        raise ValueError("Channel slice must contain at least two data points.")

    if len(processed_channel.timestamps) < len(frame_timestamps):
        warnings.warn("Only subset of time range available for selected channel")

    t0 = processed_channel.timestamps[0]
    t, y = processed_channel.seconds, processed_channel.data

    # We explicitly append the last frame time to make sure that it still shows up
    last_dt = (
        np.diff(
            [
                frame_range
                for frame_range in frame_timestamps
                if frame_range[0] >= channel_slice.start and frame_range[1] <= channel_slice.stop
            ][-1]
        )
        if downsample_to_frames
        else (processed_channel.timestamps[-1] - processed_channel.timestamps[-2])
    )
    t = np.hstack((t, t[-1] + last_dt * 1e-9))
    y = np.hstack((y, y[-1]))

    window = WidgetWindow("Correlated plot")
    layout_widget = pg.GraphicsLayoutWidget()

    channel_plot = pg.PlotItem()
    # Step plot equivalent to matplotlib's `step(where="post")`
    channel_plot.plot(np.repeat(t, 2)[1:], np.repeat(y, 2)[:-1])
    channel_plot.setLabel("bottom", "Time [s]")
    channel_plot.setLabel("left", label_from_matplotlib(processed_channel.labels["y"]))
    channel_plot.setTitle(processed_channel.labels["title"])
    channel_plot.setXRange(np.min(t), np.max(t), padding=0)

    image_box = pg.ViewBox(invertY=True, lockAspect=True)
    image_handle = ImageHandle(colormap)
    image_box.addItem(image_handle.item)
    image_title = pg.LabelItem()

    if vertical:
        layout_widget.addItem(image_title, row=0, col=0)
        layout_widget.addItem(image_box, row=1, col=0)
        layout_widget.addItem(channel_plot, row=2, col=0)
    else:
        layout_widget.addItem(channel_plot, row=0, col=0, rowspan=2)
        layout_widget.addItem(image_title, row=0, col=1)
        layout_widget.addItem(image_box, row=1, col=1)

    indicator = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(255, 0, 0, 178))
    indicator.setZValue(-10)
    channel_plot.addItem(indicator, ignoreBounds=True)

    # For clicking, we want the region between the start of this frame and the start of the next
    # rather than the actual frame ranges.
    frame_change_positions = np.hstack((np.asarray(frame_timestamps)[:, 0], np.inf))
    frame_change_ranges = np.stack((frame_change_positions[:-1], frame_change_positions[1:])).T

    slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
    slider.setRange(0, len(frame_timestamps) - 1)

    central = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(central)
    layout.addWidget(image_with_histogram(layout_widget, image_handle.create_histogram()), stretch=1)
    layout.addWidget(slider)
    window.setCentralWidget(central)

    def update_frame(img_idx):
        handle.frame = img_idx
        image_title.setText(label_from_matplotlib(title_factory(img_idx)))
        img_data = get_plot_data(img_idx)
        image_handle.set_data(img_data)
        if post_update:
            post_update(image_handle, img_data)

        start, stop = frame_timestamps[img_idx]
        indicator.setRegion(((start - t0) / 1e9, (stop - t0) / 1e9))
        if slider.value() != img_idx:
            slider.setValue(img_idx)

    def select_frame(ev):
        if ev.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        if not channel_plot.sceneBoundingRect().contains(ev.scenePos()):
            return

        time = channel_plot.getViewBox().mapSceneToView(ev.scenePos()).x() * 1e9 + t0
        for img_idx, (start, stop) in enumerate(frame_change_ranges):
            if start <= time < stop:
                update_frame(img_idx)
                return

    handle = CorrelatedPlotPyQtGraph(window, update_frame, slider, image_handle)

    layout_widget.scene().sigMouseClicked.connect(select_frame)
    slider.valueChanged.connect(lambda idx: handle.frame != idx and update_frame(idx))
    update_frame(frame)
    image_box.autoRange(padding=0)

    window.resize(1200, 600)
    window.present()
    return handle


def plot_correlated_image_pyqtgraph(
    image,
    channel_slice,
    frame=0,
    reduce=np.mean,
    channel="rgb",
    adjustment=no_adjustment,
    *,
    vertical=False,
    include_dead_time=False,
    downsample_to_frames=True,
):
    """pyqtgraph version of :meth:`ImageStack.plot_correlated` and :meth:`Scan.plot_correlated`.

    Parameters
    ----------
    image : lumicks.pylake.ImageStack or lumicks.pylake.scan.Scan
        Image stack or confocal scan.
    channel_slice : pylake.channel.Slice
        Data slice that we with to downsample.
    frame : int
        Frame to show.
    reduce : callable
        The function which is going to reduce multiple samples into one.
    channel : 'rgb', 'red', 'green', 'blue', None; optional
        Channel to plot for RGB images (None defaults to 'rgb'). Not used for grayscale images.
    adjustment : lk.ColorAdjustment
        Colour adjustments to apply to the output image.
    vertical : bool, optional
        Align plots vertically, default: False.
    include_dead_time : bool, optional
        Include dead time between frames, default: False.
    downsample_to_frames : bool, optional
        Downsample the channel data over frame timestamp ranges (default: True).

    Returns
    -------
    CorrelatedPlotPyQtGraph
        Callable that sets the frame, e.g. `plot(5)`.
    """
    if hasattr(image, "_get_frame"):
        # Image stack (see `ImageStack.plot_correlated`)
        colormap = "gray"

        def get_plot_data(frame_idx):
            return image._get_frame(frame_idx)._get_plot_data(channel, adjustment=adjustment)

    else:
        # Confocal scan (see `Scan.plot_correlated`)
        colormap = colormaps._get_default_colormap(channel)

        def get_plot_data(frame_idx):
            try:
                return image._get_plot_data(channel, frame=frame_idx, adjustment=adjustment)
            except ValueError:
                raise RuntimeError("Invalid channel selected")

    def post_update(image_handle, image_data):
        return adjustment._update_limits(image_handle, image_data, channel)

    return plot_correlated_pyqtgraph(
        channel_slice=channel_slice,
        frame_timestamps=image.frame_timestamp_ranges(include_dead_time=include_dead_time),
        get_plot_data=get_plot_data,
        title_factory=lambda frame: make_image_title(image, frame, show_name=False),
        frame=frame,
        reduce=reduce,
        colormap=colormap,
        post_update=post_update,
        vertical=vertical,
        downsample_to_frames=downsample_to_frames,
    )
