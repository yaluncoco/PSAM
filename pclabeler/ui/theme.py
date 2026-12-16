"""Low-chroma desktop UI. Only scene data and signed interactions carry hue."""

WORKSTATION_STYLE = """
QWidget {
    color: #302f2d; font-family: 'Segoe UI','Microsoft YaHei UI'; font-size: 13px;
    selection-background-color: #e2e2df; selection-color: #191918;
}
QMainWindow, QDialog, QStatusBar { background: #fdfdfc; }
QWidget#side { background: #f9f9f8; }
QFrame#popup { background:white; border:1px solid #dededb; border-radius:12px; }
QToolBar { background:#fdfdfc; border:none; border-bottom:1px solid #e8e8e5; padding:8px 14px; spacing:5px; }
QToolBar::separator { background:#e7e7e4; width:1px; margin:7px; }
QToolButton, QPushButton {
    background:#fff; border:1px solid #e1e1dd; padding:5px 9px; min-height:19px;
    border-radius:10px; color:#373734; font-weight:500;
}
QToolButton { background:transparent; border-color:transparent; padding:5px 8px; }
QToolButton::menu-indicator { image:none; }
QToolButton:hover, QPushButton:hover { background:#f0f0ee; color:#141413; border-color:#dededb; }
QToolButton:checked, QPushButton:checked, QToolButton:pressed, QPushButton:pressed {color:#161615; background:#eaeae7;border-color:#e4e4e1;}
QToolButton:disabled, QPushButton:disabled {color:#a5a5a0; border-color:#eeeeeb; background:#f5f5f3;}
QToolButton:disabled { border:1px solid transparent;background:transparent;}
QToolButton#primary, QPushButton#primary {background:#232322; border-color:#232322; color:white; font-weight:600; border-radius:15px;}
QToolButton#primary:hover, QPushButton#primary:hover {background:#414140;}
QPushButton#primary:pressed {background:#111110;}
QPushButton#primary:disabled {background:#e7e7e4; border-color:#e7e7e4;color:#969692;}
QPushButton#danger:enabled {color:#b23934;border-color:#e8dad8;}
QPushButton#danger:hover {background:#fff0ed;}
QPushButton#plain, QPushButton#link {border:none;background:transparent;padding:4px 3px;color:#5a5956;}
QPushButton#link:hover, QPushButton#plain:hover {background:#ecece9;color:#222220;}
QPushButton#plain:disabled {color:#acaca7;}
QFrame#tabs { background:#ededea;border-radius:13px; }
QPushButton#tab {background:transparent;border:1px solid transparent;color:#666560;padding:6px 2px;border-radius:10px;}
QPushButton#tab:checked {background:#fff;border-color:#e1e1de;color:#1c1c1a;font-weight:600;}
QPushButton#tab:hover:!checked {background:#e6e6e2;}
QPushButton#addPrompt, QPushButton#cutPrompt {padding:8px 3px;font-weight:600;}
QPushButton#addPrompt:checked { background:#e9f6ef; border-color:#9ccdb6; color:#146443; }
QPushButton#cutPrompt:checked { background:#fff1ec; border-color:#eab2a5; color:#a33b30; }
QPushButton#reach {padding:4px 1px;font-size:12px;}
QPushButton#reach:checked { background:#333331;color:white;border-color:#333331; }
QFrame#proposal {background:#fff;border:1px solid #e5e5e1;border-radius:14px;}
QFrame#proposal[active="true"] {background:#fffaf3; border-color:#ebdac8;}
QLabel#previewNumber {font-family:'Segoe UI','Microsoft YaHei UI';font-size:20px;font-weight:600;color:#412e1a;}
QLabel#previewDelta {font-size:12px;font-weight:600;color:#96511e;}
QLabel#hint {font-size:12px;color:#5f5e5b;}
QFrame#hairline {background:#e7e7e3; border:none;}
QLabel#brand {color:#242422;font-size:18px;font-weight:600;padding:0 13px 0 3px;}
QLabel#heading {font-size:14px;color:#272725;font-weight:600;}
QLabel#subtle, QLabel#details, QLabel#field, QStatusBar QLabel {color:#73736f;font-size:12px;}
QLabel#details {padding:2px;}
QLabel#count,QLabel#key {color:#62625e;background:#eeefeb;font-size:12px;border-radius:8px;padding:3px 7px;}
QLabel#value {color:#343430;font-weight:600;}
QLabel#hudBanner, QLabel#hudPreview { background:rgba(32,32,31,225);color:#eeeeea;border:1px solid #474744;border-radius:14px; padding:6px 13px;font-size:12px; }
QLabel#hudPreview {color:#ffe4bf;}
QSplitter::handle { background:#e6e6e3; }
QSplitter::handle:hover {background:#a6a6a2;}
QSplitter::handle:vertical {margin:2px 0;}
QScrollArea, QScrollArea > QWidget, QScrollArea > QWidget > QWidget, QStackedWidget {border:none;background:transparent;}
QComboBox,QSpinBox,QDoubleSpinBox,QLineEdit,QPlainTextEdit,QTextEdit {
    background:#fff;color:#373734;border:1px solid #e2e2df;padding:5px 8px;min-height:20px;border-radius:9px;
}
QComboBox {padding:4px 24px 4px 7px;min-height:23px;border-radius:16px;}
QSpinBox::up-button,QDoubleSpinBox::up-button,QSpinBox::down-button,QDoubleSpinBox::down-button {width:20px;background:#f0f0ee;border:none;}
QSpinBox::up-button:hover,QDoubleSpinBox::up-button:hover,QSpinBox::down-button:hover,QDoubleSpinBox::down-button:hover {background:#dededb;}
QSpinBox::up-arrow,QDoubleSpinBox::up-arrow,QSpinBox::down-arrow,QDoubleSpinBox::down-arrow {image:none;}
QComboBox::drop-down {border:none;width:0;}
QComboBox:hover,QLineEdit:hover,QSpinBox:hover,QDoubleSpinBox:hover {border-color:#cacac7;}
QComboBox:focus,QLineEdit:focus,QSpinBox:focus,QDoubleSpinBox:focus {border-color:#9e9e98;}
QComboBox:disabled,QLineEdit:disabled,QCheckBox:disabled {color:#949490;}
QListView,QTableWidget {border:none;background:transparent;color:#42423e;outline:none;}
QMenu,QComboBox QAbstractItemView {background:#fff;color:#343431;border:1px solid #e1e1dd;padding:5px;outline:none;selection-background-color:#eee;selection-color:#21211f;}
QMenu::item,QComboBox QAbstractItemView::item {padding:7px 14px 7px 10px;border-radius:7px;}
QMenu::item:selected,QComboBox QAbstractItemView::item:selected {background:#f0f0ed;color:#1d1d1b;}
QMenu::item:disabled {color:#a7a7a3;}
QMenu::separator {height:1px;background:#e8e8e4;margin:5px;}
QListWidget#categories::item {min-height:28px;padding:0 6px;border-radius:8px;}
QListWidget#categories::item:hover,QTableWidget::item:hover {background:#f0f0ee;}
QListWidget#categories::item:selected,QTableWidget::item:selected {background:#e9e9e6;color:#20201f;}
QTableWidget {border:none;border-radius:8px;}
QTableWidget::item {padding:2px;border-bottom:1px solid #efefec;}
QHeaderView::section {background:#f4f4f2;color:#73736e;border:none;border-bottom:1px solid #e6e6e3;min-height:25px;font-size:12px;padding:2px 4px;}
QCheckBox,QRadioButton {spacing:7px;}
QCheckBox::indicator {width:15px;height:15px;}
QSlider {min-height:20px;}
QSlider::groove:horizontal {background:#e0e0dd;height:4px;border-radius:2px;}
QSlider::sub-page:horizontal {background:#3c3c39;border-radius:2px;}
QSlider::handle:horizontal {background:#fff;width:10px;height:10px;border:2px solid #383835;border-radius:7px;margin:-5px 0;}
QScrollBar:vertical {background:transparent;width:7px;margin:0;}
QScrollBar::handle:vertical {background:#d3d3ce;min-height:32px;border-radius:3px;}
QScrollBar::handle:vertical:hover {background:#aaa;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent;}
QStatusBar {border-top:1px solid #e7e7e4;padding:3px 9px;}
QStatusBar::item {border:none;}
QStatusBar QLabel {padding:2px 6px;}
QProgressBar {background:#ecece9;border:none;border-radius:4px;color:#333;min-height:8px;}
QProgressBar::chunk {background:#444440;border-radius:4px;}
QFrame#viewbar {background:#fdfdfc;border:none;}
QFrame#viewbar QToolButton {padding:5px;}
QFrame#viewbar QToolButton:checked,QFrame#viewbar QPushButton:checked {background:#eeefec;border-color:#e9e9e6;color:#2b2b28;}
QToolTip {color:#fff;background:#323231;border:none;padding:6px;}
QLabel#heroTitle {color:#292928;font-size:24px;font-weight:600;}
QLabel#heroSub {color:#7b7a75;font-size:13px;}
QPushButton#heroDemo {background:#fff;border-color:#dededb;color:#393936;border-radius:15px;}
QPushButton#heroDemo:hover {background:#f1f1ef;}
"""

DARK_STYLESHEET = WORKSTATION_STYLE
