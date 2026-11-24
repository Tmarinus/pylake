"""pyqtgraph versions of the image editing widgets.

The editing logic (defining the tether, cropping, slicing kymographs) is taken directly from
:mod:`lumicks.pylake.nb_widgets.image_editing`. Those classes are matplotlib `Axes` subclasses,
so we can't subclass them here; instead the widgets below provide the attributes those methods
operate on and call them as plain functions. This keeps a single implementation of the logic.
"""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from lumicks.pylake.adjustments import colormaps, no_adjustment
from lumicks.pylake.detail.image import make_image_title

from .detail.qt import WidgetWindow
from .detail.plotting import (
    ImageHandle,
    EdgeResizableROI,
    RectangleIndicator,
    view_box,
    kymo_extent,
    make_plot_widget,
    image_stack_extent,
    image_with_histogram,
    label_from_matplotlib,
)


class _Point:
    """Minimal stand-in for the matplotlib mouse events used by the original widgets."""

    def __init__(self, x, y):
        self.xdata, self.ydata = x, y


class _CropSelector:
    """Shift + left-drag draws a crop rectangle. Drag its border to resize it, or its inside to
    move it.

    Parameters
    ----------
    viewbox : EditViewBox
    callback : callable
        Called as `callback(p1, p2)` with two opposite corners (data coordinates) whenever the
        selection changes.
    """

    def __init__(self, viewbox, callback):
        self._viewbox = viewbox
        self._callback = callback
        self._indicator = RectangleIndicator(viewbox)
        self.roi = None
        viewbox.drag_callback = self._on_drag

    def _on_drag(self, stage, start, pos):
        if stage == "finish":
            self._indicator.hide()
            self.set_rectangle((start.x(), start.y()), (pos.x(), pos.y()))
        else:
            self._indicator.update(start, pos)
        return True

    def set_rectangle(self, p1, p2):
        (x1, x2), (y1, y2) = np.sort([p1[0], p2[0]]), np.sort([p1[1], p2[1]])
        if self.roi is None:
            self.roi = EdgeResizableROI((x1, y1), (x2 - x1, y2 - y1))
            self.roi.sigRegionChangeFinished.connect(self._roi_changed)
            self._viewbox.addItem(self.roi, ignoreBounds=True)
        else:
            self.roi.set_rect(x1, y1, x2, y2, finish=False)
        self._roi_changed()

    def _roi_changed(self, *args):
        x0, y0, x1, y1 = self.roi.rect()
        self._callback((x0, y0), (x1, y1))


class _EditorBase:
    _window_title = ""

    def _create_window(self):
        self._window = WidgetWindow(self._window_title)
        self._plot_widget = make_plot_widget()
        self._view_box = view_box(self._plot_widget)
        self._view_box.invertY(True)  # same orientation as matplotlib's imshow
        self._view_box.setAspectLocked(False)
        self._plot_item = self._plot_widget.getPlotItem()

        central = QtWidgets.QWidget()
        self._layout = QtWidgets.QVBoxLayout(central)
        self._help = QtWidgets.QLabel()
        self._layout.addWidget(self._help)
        self._window.setCentralWidget(central)

    def _add_image(self, image_handle):
        """Show the image with a histogram / LUT panel for adjusting the contrast."""
        self._image = image_handle
        self._plot_item.addItem(image_handle.item)
        self._histogram = image_handle.create_histogram()
        self._layout.insertWidget(
            0, image_with_histogram(self._plot_widget, self._histogram), stretch=1
        )

    def reset_contrast(self):
        """Reset the contrast to the default (display only)."""
        self._image.reset_contrast()

    def equalize_colors(self, low=50, high=99.5):
        """Make all colours roughly equally visible (display only); see
        :meth:`ImageHandle.equalize <lumicks.pylake.nb_widgets_pyqtgraph.detail.plotting.ImageHandle.equalize>`.
        Kept until :meth:`reset_contrast` is called."""
        self._image.equalize(low, high)

    @property
    def levels(self):
        """Displayed contrast limits (display only)."""
        return self._image.levels

    @property
    def histogram(self):
        """The histogram / LUT panel used to adjust the contrast."""
        return self._histogram

    def show(self):
        """(Re)open the widget window."""
        self._window.present()

    def close(self):
        """Close the widget window. Results remain available."""
        self._window.close()

    @property
    def window(self):
        return self._window

    @property
    def plot_item(self):
        return self._plot_item

    @property
    def view_box(self):
        return self._view_box


class ImageEditorWidgetPyQtGraph(_EditorBase):
    """Open a window to interactively edit an image stack using a tether.

    The window never blocks; read the result from :attr:`image` at any time.

    Actions
    -------
    left-drag / right-drag / mouse wheel
        Pan / zoom (pyqtgraph defaults).
    frame slider, page up / page down
        Scroll through frames of the stack.
    shift + left-click
        Define the location of the tether. First click defines the start of the tether
        and second click defines the end. Subsequent clicks will cycle back to re-defining
        the start, etc.
    shift + left-drag
        Define the ROI to be cropped. Drag its border to resize it, or its inside to move it.
    histogram panel
        Adjust the contrast (display only). "Equalize colours" makes all colours roughly equally
        visible.

    Parameters
    ----------
    image : lumicks.pylake.ImageStack
        Image stack object
    frame : int, optional
        Frame index. Default is 0.
    channel : str, optional
        Channel. Default is "rgb".
    show_title : bool, optional
        Show title above the plot. Default is True.
    adjustment : lk.ColorAdjustment, optional
        Colour adjustments to apply to the image.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap for single channel images. Default is "gray".
    """

    _window_title = "Image editor"

    def __init__(
        self,
        image,
        frame=0,
        channel="rgb",
        show_title=True,
        adjustment=no_adjustment,
        cmap="gray",
    ):
        # Attributes used by the `ImageEditorAxes` methods we reuse
        self._current_image = image
        self.channel = channel
        self.current_frame = frame
        self.num_frames = image.num_frames
        self.current_points = []
        self.roi_limits = None

        self._show_title = show_title
        self._adjustment = adjustment

        self._create_window()
        self._add_image(ImageHandle(cmap))
        positional_unit = "px" if not image.pixelsize_um else "μm"
        self._plot_item.setLabel("bottom", f"x ({positional_unit})")
        self._plot_item.setLabel("left", f"y ({positional_unit})")

        self._tether_line = pg.PlotDataItem(
            [],
            [],
            pen=pg.mkPen("w", width=1, style=QtCore.Qt.PenStyle.DashLine),
            symbol="o",
            symbolPen="w",
            symbolBrush=None,
        )
        self._view_box.addItem(self._tether_line, ignoreBounds=True)

        self._frame_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._frame_slider.setRange(0, max(0, self.num_frames - 1))
        self._frame_slider.setValue(frame)
        self._frame_slider.setPageStep(1)
        self._frame_slider.valueChanged.connect(self.set_frame)
        self._frame_slider.setVisible(bool(self.num_frames > 1))
        self._layout.insertWidget(1, self._frame_slider)

        for key, step in ((QtCore.Qt.Key.Key_PageUp, 1), (QtCore.Qt.Key.Key_PageDown, -1)):
            shortcut = pg.QtGui.QShortcut(pg.QtGui.QKeySequence(key), self._window)
            shortcut.activated.connect(
                lambda step=step: self.set_frame(
                    int(np.clip(self.current_frame + step, 0, self.num_frames - 1))
                )
            )

        self._help.setText(
            "Shift + click: define tether ends    Shift + drag: crop ROI    "
            "Slider / PgUp / PgDn: change frame"
        )

        self._crop_selector = _CropSelector(self._view_box, self._handle_crop)
        self._view_box.click_callback = self._on_click

        self.update_image()
        self._view_box.autoRange(padding=0)
        self._window.resize(900, 800)
        self._window.present()

    @property
    def image(self):
        """Return the edited image object."""
        return self.get_edited_image()

    def set_frame(self, frame):
        """Show a different frame."""
        self.current_frame = int(frame)
        if self._frame_slider.value() != self.current_frame:
            self._frame_slider.setValue(self.current_frame)
        self.update_image()

    def add_point(self, x, y):
        """Add a point to the tether coordinates; if both ends are defined, rotate the image."""
        from lumicks.pylake.nb_widgets.image_editing import ImageEditorAxes

        ImageEditorAxes.add_point(self, x, y)

    def get_edited_image(self):
        from lumicks.pylake.nb_widgets.image_editing import ImageEditorAxes

        return ImageEditorAxes.get_edited_image(self)

    def _handle_crop(self, p1, p2):
        from lumicks.pylake.nb_widgets.image_editing import ImageEditorAxes

        ImageEditorAxes.handle_crop(self, _Point(*p1), _Point(*p2))

    def _on_click(self, pos, button):
        if button == 1:
            self.add_point(pos.x(), pos.y())
            return True
        return False

    def get_frame_data(self):
        return self._current_image._get_frame(self.current_frame)._get_plot_data(
            self.channel, adjustment=self._adjustment
        )

    def update_image(self):
        data = self.get_frame_data()
        self._image.show(
            data, self.channel, self._adjustment, image_stack_extent(self._current_image, data)
        )
        title = (
            make_image_title(self._current_image, self.current_frame, show_name=False)
            if self._show_title
            else ""
        )
        self._plot_item.setTitle(label_from_matplotlib(title))

    def update_plot(self, tether_coordinates):
        """Update plot data and re-draw (called by `add_point`)."""
        self.update_image()
        self._tether_line.setData(tether_coordinates[:, 0], tether_coordinates[:, 1])


class KymoEditorWidgetPyQtGraph(_EditorBase):
    """Open a window to interactively crop a kymograph.

    The window never blocks; read the result from :attr:`kymo` at any time.

    Actions
    -------
    left-drag / right-drag / mouse wheel
        Pan / zoom (pyqtgraph defaults).
    shift + left-drag
        Define the ROI to be cropped. Drag its border to resize it, or its inside to move it.
    histogram panel
        Adjust the contrast (display only). "Equalize colours" makes all colours roughly equally
        visible.

    Parameters
    ----------
    kymo : lumicks.pylake.kymo.Kymo
        Kymograph object
    channel : {'rgb', 'red', 'green', 'blue'}
        Colour channel to plot
    tether_length_kbp : float
        Length of the tether in the cropped region in kilobase pairs.
        If provided, the kymo returned from the `kymo` property will be automatically
        calibrated to this tether length.
    adjustment : lk.ColorAdjustment, optional
        Colour adjustments to apply to the image.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap for single channel images. Defaults to the pylake colormap for the channel.
    """

    _window_title = "Kymograph editor"

    def __init__(
        self, kymo, channel="rgb", tether_length_kbp=None, adjustment=no_adjustment, cmap=None
    ):
        kymo._check_is_sliceable()

        # Attributes used by the `KymoEditorAxes` methods we reuse
        self._kymo = kymo
        self.time_limits = None
        self.position_limits = None
        self._tether_length_kbp = tether_length_kbp

        self._create_window()
        self._add_image(
            ImageHandle(cmap if cmap is not None else colormaps._get_default_colormap(channel))
        )
        self._image.show(
            kymo._get_plot_data(channel, adjustment), channel, adjustment, kymo_extent(kymo)
        )
        self._plot_item.setTitle(kymo.name)
        self._plot_item.setLabel("bottom", label_from_matplotlib(kymo.axis_labels[0]))
        self._plot_item.setLabel("left", label_from_matplotlib(kymo.axis_labels[1]))
        self._help.setText("Shift + drag: select the region to crop (move / resize afterwards)")

        self._crop_selector = _CropSelector(self._view_box, self._handle_crop)

        self._view_box.autoRange(padding=0)
        self._window.resize(1200, 600)
        self._window.present()

    def _handle_crop(self, p1, p2):
        from lumicks.pylake.nb_widgets.image_editing import KymoEditorAxes

        KymoEditorAxes.handle_crop(self, _Point(*p1), _Point(*p2))

    def get_edited_kymo(self):
        from lumicks.pylake.nb_widgets.image_editing import KymoEditorAxes

        return KymoEditorAxes.get_edited_kymo(self)

    @property
    def kymo(self):
        """Return the cropped kymo object."""
        new_kymo = self.get_edited_kymo()
        if self._tether_length_kbp is not None:
            new_kymo = new_kymo.calibrate_to_kbp(self._tether_length_kbp)
        return new_kymo
