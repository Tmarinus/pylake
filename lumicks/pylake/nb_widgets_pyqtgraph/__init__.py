"""Interactive widgets that open in a separate Qt window and plot with pyqtgraph.

These are counterparts of the widgets in :mod:`lumicks.pylake.nb_widgets`. The analysis code is
shared with those widgets; only plotting and interaction are different. Windows never block: in
Jupyter / IPython the Qt event loop is integrated with the kernel automatically (like ``%gui qt``)
so the window stays responsive between cells, and cells can read from and write to the widget. In
a plain Python script, call :func:`run_qt_app` to start the event loop.

Navigation uses pyqtgraph's defaults. Editing actions use Shift + mouse. Images come with a
histogram / LUT panel for adjusting the contrast; this is display only and never affects analysis.
"""

from .detail.qt import run_qt_app, ensure_qt_app
from .image_editing import ImageEditorWidgetPyQtGraph, KymoEditorWidgetPyQtGraph
from .range_selector import (
    FdRangeSelectorPyQtGraph,
    FdDistanceRangeSelectorPyQtGraph,
    SliceRangeSelectorWidgetPyQtGraph,
    FdTimeRangeSelectorWidgetPyQtGraph,
    FdDistanceRangeSelectorWidgetPyQtGraph,
)
from .correlated_plot import (
    CorrelatedPlotPyQtGraph,
    plot_correlated_pyqtgraph,
    plot_correlated_image_pyqtgraph,
)
from .kymotracker_widgets import KymoWidgetPyQtGraph, KymoWidgetGreedyPyQtGraph
