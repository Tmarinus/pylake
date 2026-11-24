"""Qt application and event loop handling.

The widgets in this package never block. In a Jupyter / IPython session the Qt event loop is
integrated into the kernel (equivalent to running ``%gui qt``), so a window stays open and
responsive between cell executions and notebook cells can read from and write to it. In a plain
Python script there is no such integration, so call :func:`run_qt_app` at the end of the script to
start the event loop.
"""

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

# Windows that are open are kept alive here, so they do not disappear when the user does not keep
# a reference to the widget (e.g. calling a widget constructor without assigning the result).
_open_windows = set()


def _ipython_shell():
    try:
        from IPython import get_ipython
    except ImportError:
        return None
    return get_ipython()


def _enable_ipython_event_loop(shell):
    """Integrate the Qt event loop with IPython (same as ``%gui qt``) if it isn't already."""
    if shell is None:
        return False

    active = getattr(shell, "active_eventloop", None)
    if active is None or "qt" not in str(active):
        shell.enable_gui("qt")
    return True


def ensure_qt_app():
    """Return the running QApplication, creating it and hooking it into IPython when needed."""
    app = pg.mkQApp()
    _enable_ipython_event_loop(_ipython_shell())
    return app


def run_qt_app():
    """Start the Qt event loop when running from a plain Python script.

    Inside IPython / Jupyter this returns immediately, since the event loop is already integrated
    with the kernel. In a script, this blocks until all windows are closed.
    """
    app = ensure_qt_app()
    if _ipython_shell() is None:
        app.exec()


class WidgetWindow(QtWidgets.QMainWindow):
    """Main window used by all widgets. Keeps itself alive while it is open."""

    closed = QtCore.Signal()

    def __init__(self, title):
        ensure_qt_app()
        super().__init__()
        self.setWindowTitle(title)

    def showEvent(self, event):
        _open_windows.add(self)
        super().showEvent(event)

    def closeEvent(self, event):
        _open_windows.discard(self)
        self.closed.emit()
        super().closeEvent(event)

    def present(self):
        """Show the window and bring it to the front."""
        self.show()
        self.raise_()
        self.activateWindow()
