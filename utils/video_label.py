from PyQt6.QtWidgets import QLabel, QSizePolicy
from PyQt6.QtGui import QPixmap
from PyQt6.QtCore import Qt, QSize


class VideoLabel(QLabel):
    """
    QLabel that fits its pixmap to available area while preserving aspect ratio.

    Key overrides that prevent layout explosion:
    - sizeHint()        → fixed 640×480 (preferred size, not driven by pixmap)
    - minimumSizeHint() → fixed 160×120 (prevents layout from enforcing pixmap size as minimum)
    - setSizePolicy(Expanding, Expanding) → widget can be resized freely by layout
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._source: QPixmap = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def setPixmap(self, pixmap: QPixmap) -> None:
        self._source = pixmap
        self._repaint()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._repaint()

    def sizeHint(self) -> QSize:
        return QSize(640, 480)

    def minimumSizeHint(self) -> QSize:
        return QSize(160, 120)

    def _repaint(self) -> None:
        if self._source.isNull():
            return
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return
        super().setPixmap(
            self._source.scaled(
                QSize(w, h),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
