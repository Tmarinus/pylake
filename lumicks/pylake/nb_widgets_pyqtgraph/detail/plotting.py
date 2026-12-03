"""Shared pyqtgraph building blocks for the widgets.

Mouse handling follows pyqtgraph defaults (left-drag pans, right-drag / wheel zooms, right-click
opens the context menu). Widget specific edit actions are performed while holding the edit
modifier (Shift by default) so they never collide with navigation.
"""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtGui, QtCore, QtWidgets

EDIT_MODIFIER = QtCore.Qt.KeyboardModifier.ShiftModifier

# Matplotlib's default colour cycle (tab10), so track colours look familiar
COLOR_CYCLE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


class EditViewBox(pg.ViewBox):
    """ViewBox that forwards edit-modifier mouse actions to callbacks.

    Attributes
    ----------
    drag_callback : callable or None
        Called as ``drag_callback(stage, start, pos)`` during an edit drag with the left mouse
        button. ``stage`` is one of ``"start"``, ``"move"`` or ``"finish"`` and ``start`` / ``pos``
        are :class:`QtCore.QPointF` in data coordinates. When it returns a falsy value on
        ``"start"``, the drag is handed back to pyqtgraph.
    click_callback : callable or None
        Called as ``click_callback(pos, button)`` for an edit click, where ``button`` is 1 (left)
        or 3 (right). When it returns a falsy value the click is handled by pyqtgraph.
    select_callback : callable or None
        Called as ``select_callback(pos)`` for a plain left click (no modifier). When it returns a
        falsy value the click is handled by pyqtgraph.
    edit_modifier : Qt.KeyboardModifier
        Modifier that needs to be held for edit actions.
    modifier_drag_callbacks : dict
        {Qt.KeyboardModifier: callable} for left-drags with another modifier held (e.g. Ctrl).
        Called like `drag_callback`; checked before `drag_callback`.
    modifier_click_callbacks : dict
        {Qt.KeyboardModifier: callable} for left-clicks with another modifier held (e.g. Alt).
        Called as ``callback(pos)``; when it returns a falsy value the click is handled as usual.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.drag_callback = None
        self.click_callback = None
        self.select_callback = None
        self.edit_modifier = EDIT_MODIFIER
        self.modifier_drag_callbacks = {}
        self.modifier_click_callbacks = {}
        self._edit_dragging = False
        self._drag_handler = None

    def _is_edit(self, ev):
        return bool(ev.modifiers() & self.edit_modifier)

    HORIZONTAL_WHEEL_MODIFIER = QtCore.Qt.KeyboardModifier.ShiftModifier
    WHEEL_SCROLL_FRACTION = 0.1  # of the visible width, per wheel notch

    def wheelEvent(self, ev, axis=None):
        """Zoom with the mouse wheel (pyqtgraph default), but stop zooming out at the maximum
        range set with :meth:`setLimits`.

        pyqtgraph itself clamps the range after scaling around the mouse position, which turns a
        zoom out at the limit into a sideways pan. Here, an axis that is already as large as
        allowed is not scaled at all, and one that is close is scaled exactly to the limit.

        With `HORIZONTAL_WHEEL_MODIFIER` (Shift) held, or for a horizontal wheel / touchpad
        swipe, the wheel scrolls left and right instead of zooming.
        """
        horizontal = ev.orientation() == QtCore.Qt.Orientation.Horizontal
        if axis is None and (horizontal or ev.modifiers() & self.HORIZONTAL_WHEEL_MODIFIER):
            start, stop = self.viewRange()[0]
            notches = ev.delta() / 120
            # Wheel towards the user (or swipe right) scrolls to later times
            self.translateBy(x=-notches * self.WHEEL_SCROLL_FRACTION * (stop - start))
            ev.accept()
            return

        if axis in (0, 1):
            mask = [False, False]
            mask[axis] = self.state["mouseEnabled"][axis]
        else:
            mask = list(self.state["mouseEnabled"])

        if not any(mask):
            ev.ignore()
            return

        scale = 1.02 ** (ev.delta() * self.state["wheelScaleFactor"])
        limits = self.state["limits"]
        ranges = self.viewRange()
        factors = []
        for idx, (enabled, name, bounds) in enumerate(
            zip(mask, ("xRange", "yRange"), ("xLimits", "yLimits"))
        ):
            if not enabled:
                factors.append(None)
                continue
            factor = scale
            if factor > 1:
                size = ranges[idx][1] - ranges[idx][0]
                max_size = limits[name][1]
                low, high = limits[bounds]
                if low is not None and high is not None and np.isfinite(high - low):
                    max_size = min(max_size, high - low) if max_size is not None else high - low
                if max_size is not None and size > 0:
                    factor = min(factor, max_size / size)
                if factor <= 1 + 1e-9:
                    factor = None
            factors.append(factor)

        if any(f is not None for f in factors):
            center = pg.Point(pg.functions.invertQTransform(self.childGroup.transform()).map(ev.pos()))
            self._resetTarget()
            self.scaleBy([f if f is not None else 1.0 for f in factors], center)
            self.sigRangeChangedManually.emit(mask)
        ev.accept()

    # Auto-scroll when the mouse is within this many pixels of (or beyond) the edge of the plot,
    # while dragging (drawing / editing a box, connecting tracks) or while holding
    # `HOVER_SCROLL_MODIFIER` without a mouse button. The speed grows with the distance into the
    # zone.
    AUTOSCROLL_ZONE = 30
    AUTOSCROLL_INTERVAL_MS = 30
    AUTOSCROLL_MAX_SPEED = 40  # screen pixels per step
    HOVER_SCROLL_MODIFIER = QtCore.Qt.KeyboardModifier.ShiftModifier

    def mouseDragEvent(self, ev, axis=None):
        if ev.isStart():
            self._edit_start = self.mapSceneToView(ev.buttonDownScenePos())
            handler = self._drag_handler_for(ev) if axis is None else None
            if handler is not None and not handler(
                "start", self._edit_start, self.mapSceneToView(ev.scenePos())
            ):
                handler = None
            self._drag_handler = handler
            self._edit_dragging = handler is not None

        if not self._edit_dragging:
            return super().mouseDragEvent(ev, axis)

        handler = self._drag_handler
        ev.accept()
        if not ev.isStart():
            # The start is kept in data coordinates, so it stays put when the view scrolls
            pos = self.mapSceneToView(ev.scenePos())
            handler("finish" if ev.isFinish() else "move", self._edit_start, pos)

        if ev.isFinish():
            self._edit_dragging = False
            self._drag_handler = None
            self.stop_autoscroll()
        else:
            self.autoscroll(
                ev.scenePos(),
                lambda scene_pos: handler("move", self._edit_start, self.mapSceneToView(scene_pos)),
            )

    def _drag_handler_for(self, ev):
        """Drag callback for the modifiers held at the start of a left-drag, or None."""
        if ev.button() != QtCore.Qt.MouseButton.LeftButton:
            return None
        for modifier, callback in self.modifier_drag_callbacks.items():
            if ev.modifiers() & modifier:
                return callback
        return self.drag_callback if self._is_edit(ev) else None

    def autoscroll(self, scene_pos, on_scroll=None):
        """Scroll while `scene_pos` (the mouse during a drag) is near or past an edge of the plot.

        Call this on every move of the drag; `on_scroll(scene_pos)` is called after each scroll
        step, so the dragged item can follow the mouse. Call :meth:`stop_autoscroll` when the drag
        ends.
        """
        self._autoscroll_target = (scene_pos, on_scroll)
        if not self._autoscroll_timer.isActive():
            self._autoscroll_timer.start()

    def stop_autoscroll(self):
        self._autoscroll_target = None

    def hoverEvent(self, ev):
        # Watch the mouse for hover scrolling while it is over the plot (see `_hover_scene_pos`)
        if not ev.isExit() and not self._autoscroll_timer.isActive():
            self._autoscroll_timer.start()

    @property
    def _autoscroll_timer(self):
        if not hasattr(self, "_timer"):
            self._timer = QtCore.QTimer()
            self._timer.setInterval(self.AUTOSCROLL_INTERVAL_MS)
            self._timer.timeout.connect(self._autoscroll_step)
            self._autoscroll_target = None
        return self._timer

    def _graphics_view(self):
        scene = self.scene()
        views = scene.views() if scene is not None else []
        return views[0] if views else None

    @staticmethod
    def _hover_modifiers():
        return QtWidgets.QApplication.queryKeyboardModifiers()

    def _hover_scene_pos(self):
        """Mouse position (scene coordinates) for hover scrolling.

        Hover scrolling starts while the mouse is over the plot with the modifier held and no
        button down. It then continues while the modifier stays held, also when the mouse moves
        past the plot or out of the window (the further out, the faster, up to the maximum
        speed). Returns None when nothing should scroll right now, and False when the timer can
        stop (the mouse is away from the plot and no hover scroll is going on).
        """
        view = self._graphics_view()
        if view is None or not view.isVisible():
            self._hover_scrolling = False
            return False

        over_plot = view.underMouse()
        held = bool(self._hover_modifiers() & self.HOVER_SCROLL_MODIFIER)
        no_buttons = QtWidgets.QApplication.mouseButtons() == QtCore.Qt.MouseButton.NoButton
        if not held or not no_buttons:
            self._hover_scrolling = False
            return None if over_plot else False
        if over_plot:
            self._hover_scrolling = True
        elif not getattr(self, "_hover_scrolling", False):
            return False  # the modifier was pressed outside the plot: not ours
        return view.mapToScene(view.mapFromGlobal(QtGui.QCursor.pos()))

    def _autoscroll_speed(self, pos, low, high):
        """Signed scroll speed (screen pixels per step) for a mouse position along one axis."""
        zone = self.AUTOSCROLL_ZONE
        if pos < low + zone:
            return -min(low + zone - pos, self.AUTOSCROLL_MAX_SPEED)
        if pos > high - zone:
            return min(pos - (high - zone), self.AUTOSCROLL_MAX_SPEED)
        return 0

    def _autoscroll_step(self):
        """Scroll the view while the mouse is near or past an edge of the plot."""
        if self._autoscroll_target is not None:
            pos, on_scroll = self._autoscroll_target
        else:
            pos, on_scroll = self._hover_scene_pos(), None
            if pos is False:
                self._autoscroll_timer.stop()
            if pos is None or pos is False:
                return

        rect = self.sceneBoundingRect()
        speed_x = self._autoscroll_speed(pos.x(), rect.left(), rect.right())
        speed_y = self._autoscroll_speed(pos.y(), rect.top(), rect.bottom())
        if not speed_x and not speed_y:
            return

        (x0, x1), (y0, y1) = self.viewRange()
        dx = speed_x * (x1 - x0) / rect.width()
        dy = speed_y * (y1 - y0) / rect.height()
        if self.state["yInverted"]:
            dy = -dy
        before = self.viewRange()
        # Scene y points down, view y up. Only move the axes that need to scroll.
        self.translateBy(x=dx if speed_x else None, y=-dy if speed_y else None)
        if self.viewRange() != before and on_scroll is not None:
            on_scroll(pos)

    def mouseClickEvent(self, ev):
        buttons = {QtCore.Qt.MouseButton.LeftButton: 1, QtCore.Qt.MouseButton.RightButton: 3}
        button = buttons.get(ev.button())
        if button == 1:
            for modifier, callback in self.modifier_click_callbacks.items():
                if ev.modifiers() & modifier and callback(self.mapSceneToView(ev.scenePos())):
                    ev.accept()
                    return
        if self.click_callback and button and self._is_edit(ev):
            if self.click_callback(self.mapSceneToView(ev.scenePos()), button):
                ev.accept()
                return
        no_modifier = ev.modifiers() == QtCore.Qt.KeyboardModifier.NoModifier
        if self.select_callback and button == 1 and no_modifier:
            if self.select_callback(self.mapSceneToView(ev.scenePos())):
                ev.accept()
                return
        super().mouseClickEvent(ev)


def make_plot_widget(**kwargs):
    """Create a PlotWidget that uses an :class:`EditViewBox`."""
    return pg.PlotWidget(viewBox=EditViewBox(), **kwargs)


def view_box(plot_widget):
    return plot_widget.getPlotItem().getViewBox()


def label_from_matplotlib(text):
    """Axis labels in pylake use matplotlib mathtext in places; strip the dollar signs."""
    return text.replace("$", "") if text else text


class RectangleIndicator:
    """Rubber band rectangle drawn while edit-dragging."""

    def __init__(self, viewbox):
        self._viewbox = viewbox
        self._item = QtWidgets.QGraphicsRectItem()
        pen = pg.mkPen("w", style=QtCore.Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        self._item.setPen(pen)
        self._item.setZValue(1e6)
        self._item.hide()
        viewbox.addItem(self._item, ignoreBounds=True)

    def update(self, start, pos):
        self._item.setRect(QtCore.QRectF(start, pos).normalized())
        self._item.show()

    def hide(self):
        self._item.hide()


class EdgeResizableROI(pg.ROI):
    """Rectangle that is resized by dragging its border and moved by dragging its inside.

    Corners resize two sides at once. Drags with the edit modifier held are passed on, so a new
    rectangle can be drawn on top of an existing one.

    Signals
    -------
    sigActivated : emitted on a double-click inside the rectangle.
    """

    sigActivated = QtCore.Signal(object)

    edge_tolerance_px = 6

    _cursors = {
        frozenset(["left"]): QtCore.Qt.CursorShape.SizeHorCursor,
        frozenset(["right"]): QtCore.Qt.CursorShape.SizeHorCursor,
        frozenset(["top"]): QtCore.Qt.CursorShape.SizeVerCursor,
        frozenset(["bottom"]): QtCore.Qt.CursorShape.SizeVerCursor,
    }

    def __init__(self, pos, size, edit_modifier=EDIT_MODIFIER, **kwargs):
        pen = pg.mkPen("w", width=1.5)
        super().__init__(
            pos,
            size,
            pen=pen,
            hoverPen=pg.mkPen("y", width=2),
            movable=True,
            rotatable=False,
            resizable=False,
            removable=False,
            **kwargs,
        )
        self._edit_modifier = edit_modifier
        self._resize_edges = None
        self._start_rect = None

    def rect(self):
        """Current rectangle as (x0, y0, x1, y1) with x0 <= x1 and y0 <= y1."""
        (x, y), (w, h) = self.pos(), self.size()
        return min(x, x + w), min(y, y + h), max(x, x + w), max(y, y + h)

    def set_rect(self, x0, y0, x1, y1, finish=True):
        (x0, x1), (y0, y1) = sorted((x0, x1)), sorted((y0, y1))
        self.setPos((x0, y0), update=False, finish=False)
        self.setSize((x1 - x0, y1 - y0), update=True, finish=finish)

    def _tolerance(self):
        """Edge tolerance in local coordinates (x, y)."""
        px = self.pixelLength(QtCore.QPointF(1, 0))
        py = self.pixelLength(QtCore.QPointF(0, 1))
        return (px or 0) * self.edge_tolerance_px, (py or 0) * self.edge_tolerance_px

    def boundingRect(self):
        tx, ty = self._tolerance()
        w, h = self.state["size"]
        return QtCore.QRectF(0, 0, w, h).normalized().adjusted(-tx, -ty, tx, ty)

    def shape(self):
        path = QtGui.QPainterPath()
        path.addRect(self.boundingRect())
        return path

    def viewTransformChanged(self):
        # The edge tolerance is in screen pixels, so the bounding rect depends on the zoom level
        self.prepareGeometryChange()
        super().viewTransformChanged()

    def _edges_at(self, pos):
        tx, ty = self._tolerance()
        w, h = self.state["size"]
        x, y = pos.x(), pos.y()
        edges = set()
        if abs(x) <= tx:
            edges.add("left")
        elif abs(x - w) <= tx:
            edges.add("right")
        if abs(y) <= ty:
            edges.add("top")
        elif abs(y - h) <= ty:
            edges.add("bottom")
        return frozenset(edges)

    def hoverEvent(self, ev):
        super().hoverEvent(ev)
        if ev.isExit():
            self.unsetCursor()
            return

        edges = self._edges_at(ev.pos())
        if len(edges) == 2:
            diagonal = edges in (frozenset(["left", "top"]), frozenset(["right", "bottom"]))
            # The y-axis of the view may be inverted, so check the corner on screen
            if self.getViewBox() is not None and self.getViewBox().yInverted():
                diagonal = not diagonal
            self.setCursor(
                QtCore.Qt.CursorShape.SizeBDiagCursor
                if diagonal
                else QtCore.Qt.CursorShape.SizeFDiagCursor
            )
        elif edges:
            self.setCursor(self._cursors[edges])
        else:
            self.setCursor(QtCore.Qt.CursorShape.SizeAllCursor)

    def mouseDragEvent(self, ev):
        if ev.isStart():
            passed_on = (
                self._edit_modifier
                | QtCore.Qt.KeyboardModifier.ControlModifier
                | QtCore.Qt.KeyboardModifier.AltModifier
            )
            if ev.modifiers() & passed_on:
                ev.ignore()  # Let the view handle it (e.g. draw a new box, connect tracks)
                return
            if ev.button() == QtCore.Qt.MouseButton.LeftButton:
                # Resize when grabbed at the border, otherwise move
                self._resize_edges = self._edges_at(ev.buttonDownPos())
                self._start_rect = self.rect()
                self._drag_origin = self.mapToParent(ev.buttonDownPos())

        if self._resize_edges is None:
            return super().mouseDragEvent(ev)

        ev.accept()
        view_box = self.getViewBox()
        self._drag_to(ev.scenePos(), finish=ev.isFinish())
        if ev.isFinish():
            self._resize_edges = None
            if view_box is not None:
                view_box.stop_autoscroll()
        elif isinstance(view_box, EditViewBox):
            # Keep scrolling (and following the mouse) when dragged to an edge of the plot
            view_box.autoscroll(ev.scenePos(), self._drag_to)

    def _drag_to(self, scene_pos, finish=False):
        """Resize / move the rectangle for a drag that is at `scene_pos`.

        Positions are taken in data coordinates at the time of the call, so the rectangle follows
        the mouse when the view scrolls during the drag."""
        pos = self.getViewBox().mapSceneToView(scene_pos)
        x0, y0, x1, y1 = self._start_rect
        if self._resize_edges:
            if "left" in self._resize_edges:
                x0 = pos.x()
            if "right" in self._resize_edges:
                x1 = pos.x()
            if "top" in self._resize_edges:
                y0 = pos.y()
            if "bottom" in self._resize_edges:
                y1 = pos.y()
        else:
            shift_x, shift_y = pos.x() - self._drag_origin.x(), pos.y() - self._drag_origin.y()
            x0, x1, y0, y1 = x0 + shift_x, x1 + shift_x, y0 + shift_y, y1 + shift_y
        self.set_rect(x0, y0, x1, y1, finish=finish)

    def mouseClickEvent(self, ev):
        if ev.button() == QtCore.Qt.MouseButton.LeftButton and ev.double():
            ev.accept()
            self.sigActivated.emit(self)
            return
        super().mouseClickEvent(ev)


def screen_span(viewbox, start, pos):
    """Span (in screen pixels) of a rectangle defined in data coordinates."""
    p1, p2 = viewbox.mapViewToScene(start), viewbox.mapViewToScene(pos)
    return abs(p2.x() - p1.x()), abs(p2.y() - p1.y())


def _lookup_cmap(cmap):
    import matplotlib

    # pylake has no colormap for colour combinations (e.g. "rgb"); those images don't use one
    cmap = cmap if cmap is not None else "gray"
    return matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap


class ImageHandle:
    """pyqtgraph image that mimics the parts of a matplotlib `AxesImage` that pylake uses.

    This allows us to reuse pylake's own colour handling (e.g.
    :meth:`ColorAdjustment._update_limits`, which calls ``set_norm`` on an image handle) so that
    images look the same as they do with matplotlib.

    Contrast is display only: it never changes the data that is analyzed. When a histogram panel
    is attached (see :meth:`create_histogram`), the user can change the contrast interactively.
    From then on, new image data (e.g. a different frame) keeps the user's contrast until
    :meth:`reset_contrast` is called.

    Parameters
    ----------
    cmap : str or matplotlib.colors.Colormap
        Colormap for single channel images. RGB images are shown as is.
    """

    _gradient_stops = 64

    def __init__(self, cmap="gray"):
        # When zoomed out, an image has more pixels than the screen. Without downsampling, Qt
        # draws only every n-th row / column, which can hide sparse features (e.g. single photon
        # counts in a long kymograph). `autoDownsample` averages pixels instead, so all data
        # contributes to what is shown. Display only.
        self.item = pg.ImageItem(axisOrder="row-major", autoDownsample=True)
        self._cmap = _lookup_cmap(cmap)
        self._image = None
        self._norm = (0.0, 1.0, 1.0)  # contrast pylake would use for the current image
        self._histogram = None
        self._user_adjusted = False
        self._updating = False

    def set_cmap(self, cmap):
        """Set the colormap for single channel images; used from the next data update."""
        self._cmap = _lookup_cmap(cmap)

    @property
    def is_rgb(self):
        return self._image is not None and self._image.ndim == 3

    @property
    def levels(self):
        """Displayed contrast limits (vmin, vmax); for RGB images, one pair per channel."""
        if self._histogram is not None:
            return self._histogram.item.getLevels()
        return self.item.getLevels()

    def _colormap(self, gamma):
        pos = np.linspace(0.0, 1.0, self._gradient_stops)
        return pg.ColorMap(pos, (self._cmap(pos**gamma) * 255).astype(np.uint8))

    def _apply(self):
        """Apply the pylake contrast, unless the user changed the contrast in the panel."""
        if self._image is None or self._user_adjusted:
            return

        vmin, vmax, gamma = self._norm
        self._updating = True
        try:
            if self._histogram is None:
                if self.is_rgb:
                    self.item.setLookupTable(None)
                    self.item.setLevels((0.0, 1.0))
                else:
                    lut = self._cmap(np.linspace(0.0, 1.0, 256) ** gamma)
                    self.item.setLookupTable((lut * 255).astype(np.uint8))
                    self.item.setLevels((vmin, vmax))
            else:
                histogram = self._histogram.item
                if self.is_rgb:
                    # RGB data from pylake is already scaled to [0, 1]
                    histogram.setLevelMode("rgba")
                    histogram.setLevels(rgba=[(0.0, 1.0)] * 4)
                else:
                    histogram.setLevelMode("mono")
                    histogram.gradient.setColorMap(self._colormap(gamma))
                    histogram.gradient.showTicks(False)
                    histogram.setLevels(vmin, vmax)
        finally:
            self._updating = False

    def _set_norm(self, vmin, vmax, gamma=1.0):
        self._norm = (vmin, vmax, gamma)
        self._apply()

    def set_data(self, image):
        """Set new image data. Single channel images get matplotlib's default autoscaling."""
        self._image = np.asarray(image)
        self.item.setImage(self._image, autoLevels=False)
        if self.is_rgb:
            self._set_norm(0.0, 1.0)
        else:
            finite = self._image[np.isfinite(self._image)]
            self._set_norm(*((np.min(finite), np.max(finite)) if finite.size else (0.0, 1.0)))

    def set_norm(self, norm):
        """Mimics `AxesImage.set_norm`; supports `Normalize` and `PowerNorm`."""
        self._set_norm(norm.vmin, norm.vmax, getattr(norm, "gamma", 1.0))

    def set_clim(self, vmin, vmax):
        self._set_norm(vmin, vmax)

    def reset_contrast(self):
        """Go back to the contrast pylake would use (colormap and `adjustment`)."""
        self._user_adjusted = False
        self._apply()

    def contrast_state(self):
        """Contrast set by the user in the histogram panel, or None if it wasn't changed."""
        if self._histogram is None or not self._user_adjusted:
            return None
        return {"level_mode": self._histogram.item.levelMode, "levels": self.levels}

    def restore_contrast(self, state):
        """Restore a contrast returned by :meth:`contrast_state` (None means default)."""
        if state is None:
            self.reset_contrast()
            return

        histogram = self._histogram.item
        self._updating = True
        try:
            histogram.setLevelMode(state["level_mode"])
            if state["level_mode"] == "rgba":
                histogram.setLevels(rgba=state["levels"])
            else:
                histogram.setLevels(*state["levels"])
        finally:
            self._updating = False
        self._user_adjusted = True

    def _user_changed(self, *args):
        if not self._updating:
            self._user_adjusted = True

    def equalize(self, low=50, high=99.5, source=None):
        """Make all colours roughly equally visible (display only).

        Sets the contrast of each colour from its own data: the black point at the `low`
        percentile (roughly the background) and the white point at the `high` percentile. Colours
        without signal above their background keep their current contrast. Single channel images
        get the same automatic contrast.

        Parameters
        ----------
        low, high : float
            Percentiles used for the black and white point.
        source : np.ndarray, optional
            Data to compute the levels from, when it differs from the displayed data (e.g. when
            colours are hidden). Defaults to the displayed image.

        Returns
        -------
        list of int
            Indices of the colours that were left unchanged because they have too little signal.
        """
        data = self._image if source is None else np.asarray(source)
        if data is None or self._histogram is None:
            return []

        if data.ndim == 2:
            lower, upper = np.percentile(data, [low, high])
            if upper <= lower:
                upper = np.max(data)
            if upper > lower:
                self.restore_contrast({"level_mode": "mono", "levels": (float(lower), float(upper))})
                return []
            return [0]

        levels = [tuple(level) for level in self.levels] if self.is_rgb else [(0.0, 1.0)] * 3
        ignored = []
        for idx in range(3):
            lower, upper = np.percentile(data[:, :, idx], [low, high])
            if upper > lower:
                levels[idx] = (float(lower), float(upper))
            else:
                ignored.append(idx)
        self.restore_contrast({"level_mode": "rgba", "levels": levels[:3] + [(0.0, 1.0)]})
        return ignored

    def create_histogram(self, equalize=None):
        """Create a histogram / LUT panel to adjust the contrast of this image.

        Parameters
        ----------
        equalize : callable, optional
            Called by the "Equalize colours" button. Defaults to :meth:`equalize`.

        Returns
        -------
        HistogramPanel
        """
        self._histogram = HistogramPanel(self, equalize or self.equalize)
        self._histogram.item.sigLevelsChanged.connect(self._user_changed)
        self._histogram.item.sigLookupTableChanged.connect(self._user_changed)
        self._apply()
        return self._histogram

    def set_extent(self, extent):
        """Set the image extent using matplotlib's convention for ``origin="upper"``.

        Parameters
        ----------
        extent : array_like
            (left, right, bottom, top), where `top` is the coordinate of the first image row.
        """
        left, right, bottom, top = extent
        self.item.setRect(QtCore.QRectF(left, top, right - left, bottom - top))

    def show(self, image, channel, adjustment, extent=None):
        """Plot image data the same way pylake's `show_image` does."""
        self.set_data(image)
        adjustment._update_limits(self, image, channel)
        if extent is not None:
            self.set_extent(extent)


class HistogramPanel(QtWidgets.QWidget):
    """Histogram / LUT panel with buttons to equalize and reset the contrast. Display only."""

    def __init__(self, image_handle, equalize):
        super().__init__()
        self.widget = pg.HistogramLUTWidget(image=image_handle.item)
        self.item = self.widget.item
        equalize_button = QtWidgets.QPushButton("Equalize colours")
        equalize_button.setToolTip("Make all colours roughly equally visible (display only).")
        equalize_button.clicked.connect(lambda checked=False: equalize())
        reset = QtWidgets.QPushButton("Reset contrast")
        reset.setToolTip("Go back to the default contrast. Contrast does not affect tracking.")
        reset.clicked.connect(lambda checked=False: image_handle.reset_contrast())

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(self.widget, stretch=1)
        layout.addWidget(equalize_button)
        layout.addWidget(reset)
        self.setMaximumWidth(180)

    def add_level_marker(self, value, label, color="r"):
        """Draw a horizontal marker at `value` (in image units) on the histogram."""
        line = pg.InfiniteLine(
            pos=value,
            angle=0,
            movable=False,
            pen=pg.mkPen(color, width=1.5, style=QtCore.Qt.PenStyle.DashLine),
            label=label,
            labelOpts={"position": 0.05, "color": color, "anchors": [(0, 1), (0, 1)]},
        )
        self.item.vb.addItem(line, ignoreBounds=True)
        return line


class PixelPreservingView:
    """Limit zooming out on an image so that every data pixel keeps at least one screen pixel.

    When an image is drawn smaller than its number of pixels, rows / columns are dropped (or,
    with downsampling, averaged) on screen, which can hide sparse features. This sets the view
    box limits so that cannot happen, keeps the view inside the image, and provides a horizontal
    scrollbar for scrolling through long images (e.g. kymographs). Display only.

    Parameters
    ----------
    plot_widget : pg.PlotWidget
        Plot showing the image.
    extent : list of float
        Image extent [left, right, bottom, top] in data coordinates.
    shape : tuple of int
        Image shape (rows, columns).
    margin : float
        Empty room allowed around the image, as a fraction of its size along each axis (but at
        most `max_margin_pixels` image pixels), so the image edges are not glued to the axes.
    max_margin_pixels : int
        Upper limit of the margin, in image pixels.
    """

    def __init__(self, plot_widget, extent, shape, margin=0.03, max_margin_pixels=30):
        left, right, bottom, top = extent
        rows, columns = shape[:2]
        x_data = (min(left, right), max(left, right))
        y_data = (min(bottom, top), max(bottom, top))
        self._dx = (x_data[1] - x_data[0]) / columns
        self._dy = (y_data[1] - y_data[0]) / rows

        def pad(bounds, pixels, size):
            room = min(margin * pixels, max_margin_pixels) * size
            return bounds[0] - room, bounds[1] + room

        self._x_data = x_data
        self._x_bounds = pad(x_data, columns, self._dx)
        self._y_bounds = pad(y_data, rows, self._dy)
        self._columns = int(round((self._x_bounds[1] - self._x_bounds[0]) / self._dx))
        self._view_box = view_box(plot_widget)
        self._max_ranges = (np.inf, np.inf)

        # A requested view that covers the whole image along an axis includes the margins
        (x0, x1), (y0, y1) = self._view_box.viewRange()
        tol_x, tol_y = 0.01 * self._dx, 0.01 * self._dy
        x_whole = x0 <= x_data[0] + tol_x and x1 >= x_data[1] - tol_x
        y_whole = y0 <= y_data[0] + tol_y and y1 >= y_data[1] - tol_y
        x_view = self._x_bounds if x_whole else (x0, x1)
        y_view = self._y_bounds if y_whole else (y0, y1)
        self._view_box.setRange(xRange=x_view, yRange=y_view, padding=0)

        self.scrollbar = QtWidgets.QScrollBar(QtCore.Qt.Orientation.Horizontal)
        self.scrollbar.setToolTip("Scroll through the image")
        # Hidden when all data is visible, but it keeps its space: plots next to each other (e.g. a
        # kymograph and its fluocheck) then keep the same height, and so the same y scale
        policy = self.scrollbar.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.scrollbar.setSizePolicy(policy)
        self.scrollbar.valueChanged.connect(self._scrolled)

        self._view_box.sigResized.connect(self.update_limits)
        self._view_box.sigXRangeChanged.connect(self._sync_scrollbar)
        self.update_limits()

    def _device_pixel_ratio(self):
        scene = self._view_box.scene()
        views = scene.views() if scene is not None else []
        return views[0].devicePixelRatioF() if views else 1.0

    def max_ranges(self):
        """Largest (x, y) ranges that still show every data pixel on screen."""
        ratio = self._device_pixel_ratio()
        width = np.floor(self._view_box.width() * ratio)
        height = np.floor(self._view_box.height() * ratio)
        return width * self._dx, height * self._dy

    @staticmethod
    def _fit(view, max_range, bounds):
        """Shrink `view` to `max_range` (keeping its start) and move it inside `bounds`."""
        start, stop = view
        size = min(stop - start, max_range, bounds[1] - bounds[0])
        start = min(max(start, bounds[0]), bounds[1] - size)
        return start, start + size

    def update_limits(self):
        if self._view_box.width() <= 0 or self._view_box.height() <= 0:
            return

        max_x, max_y = self.max_ranges()
        x_view, y_view = self._view_box.viewRange()

        # A view that was zoomed out as far as allowed stays that way when the window grows
        # (this also applies to the initial view, which is limited before the window is shown).
        old_max_x, old_max_y = self._max_ranges
        if x_view[1] - x_view[0] >= old_max_x - 0.5 * self._dx:
            x_view = (x_view[0], x_view[0] + max_x)
        if y_view[1] - y_view[0] >= old_max_y - 0.5 * self._dy:
            y_view = (y_view[0], y_view[0] + max_y)
        self._max_ranges = (max_x, max_y)

        x_view = self._fit(x_view, max_x, self._x_bounds)
        y_view = self._fit(y_view, max_y, self._y_bounds)
        self._view_box.setLimits(
            xMin=self._x_bounds[0],
            xMax=self._x_bounds[1],
            yMin=self._y_bounds[0],
            yMax=self._y_bounds[1],
            maxXRange=max_x,
            maxYRange=max_y,
        )
        self._view_box.setRange(xRange=x_view, yRange=y_view, padding=0)
        self._sync_scrollbar()

    def _sync_scrollbar(self, *args):
        start, stop = self._view_box.viewRange()[0]
        visible = max(1, int(round((stop - start) / self._dx)))
        position = int(round((start - self._x_bounds[0]) / self._dx))
        self.scrollbar.blockSignals(True)
        try:
            self.scrollbar.setRange(0, max(0, self._columns - visible))
            self.scrollbar.setPageStep(visible)
            self.scrollbar.setSingleStep(max(1, visible // 20))
            self.scrollbar.setValue(position)
            tolerance = 0.01 * self._dx
            all_visible = (
                start <= self._x_data[0] + tolerance and stop >= self._x_data[1] - tolerance
            )
            self.scrollbar.setVisible(not all_visible)
        finally:
            self.scrollbar.blockSignals(False)

    def add_key_bindings(self, widget):
        """Scroll with the arrow keys while `widget` (or a child) has focus.

        Left / Right move by a small step, Shift + Left / Right by a full view.
        """
        action = QtWidgets.QAbstractSlider.SliderAction
        for key, step in (
            ("Left", action.SliderSingleStepSub),
            ("Right", action.SliderSingleStepAdd),
            ("Shift+Left", action.SliderPageStepSub),
            ("Shift+Right", action.SliderPageStepAdd),
        ):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), widget)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda step=step: self.scrollbar.triggerAction(step))

    def _scrolled(self, position):
        start, stop = self._view_box.viewRange()[0]
        new_start = self._x_bounds[0] + position * self._dx
        self._view_box.setXRange(new_start, new_start + (stop - start), padding=0)


def with_scrollbar(plot_widget, scrollbar):
    """Put a horizontal scrollbar below a plot."""
    container = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    layout.addWidget(plot_widget, stretch=1)
    layout.addWidget(scrollbar)
    return container


def image_with_histogram(plot_widget, histogram):
    """Put a plot and its histogram panel side by side."""
    container = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(plot_widget, stretch=1)
    layout.addWidget(histogram)
    return container


def kymo_extent(kymo):
    """Extent of a kymograph (same as :meth:`Kymo.plot`)."""
    return [
        -0.5 * kymo.line_time_seconds,
        kymo.duration - 0.5 * kymo.line_time_seconds,
        kymo._calibration.from_pixels(kymo._num_pixels[0] - 0.5),
        kymo._calibration.from_pixels(-0.5),
    ]


def image_stack_extent(stack, image):
    """Extent of an image stack frame (same as :meth:`ImageStack.plot`)."""
    if stack.pixelsize_um:
        x_um, y_um = stack.size_um
        pixel_size_x, pixel_size_y = stack.pixelsize_um
        return [-pixel_size_x, x_um - pixel_size_x, y_um - pixel_size_y, -pixel_size_y]

    rows, cols = image.shape[:2]
    return [-0.5, cols - 0.5, rows - 0.5, -0.5]


class LogPanel(QtWidgets.QPlainTextEdit):
    """Read-only log shown at the bottom of a widget window."""

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setMaximumBlockCount(1000)
        self.setMinimumHeight(30)
        font = self.font()
        font.setPointSizeF(font.pointSizeF() * 0.85)
        self.setFont(font)

    def sizeHint(self):
        # About four lines of text by default; the splitter allows making it larger
        hint = super().sizeHint()
        hint.setHeight(self.fontMetrics().lineSpacing() * 4 + 10)
        return hint

    def write(self, message, level="status"):
        if level == "warning":
            self.appendHtml(f"<span style='color:#e03030'>{_escape(message)}</span>")
        else:
            self.appendPlainText(message)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


def _escape(text):
    import html

    return html.escape(text).replace("\n", "<br>")
