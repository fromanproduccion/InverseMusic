"""Tema visual Precision Studio Dark (Obsidian/Graphite + Warm Amber & Studio Teal) para macOS y Windows."""

STUDIO_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #0F1115;
    color: #F3F4F6;
    font-family: "Inter", "SF Pro Display", "Segoe UI", -apple-system, sans-serif;
    font-size: 13px;
}

QWidget {
    color: #E5E7EB;
}

QFrame#StudioCard {
    background-color: #161A22;
    border: 1px solid #262C38;
    border-radius: 10px;
}

QFrame#HeaderBar {
    background-color: #13161D;
    border-bottom: 1px solid #242A36;
}

QLabel#AppTitle {
    color: #F9FAFB;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

QLabel#AppSubtitle {
    color: #9CA3AF;
    font-size: 12px;
}

QLabel#SectionTitle {
    color: #F3F4F6;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

QLabel#MetricValue {
    color: #F9FAFB;
    font-size: 16px;
    font-weight: 700;
}

QLabel#MetricLabel {
    color: #9CA3AF;
    font-size: 11px;
}

QPushButton {
    background-color: #1F2532;
    color: #F3F4F6;
    border: 1px solid #30384A;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #283042;
    border-color: #445069;
}

QPushButton:pressed {
    background-color: #191E29;
}

QPushButton:disabled {
    background-color: #151820;
    color: #6B7280;
    border-color: #202530;
}

QPushButton#PrimaryButton {
    background-color: #0D9488;
    color: #FFFFFF;
    border: 1px solid #14B8A6;
    font-weight: 700;
    padding: 9px 18px;
}

QPushButton#PrimaryButton:hover {
    background-color: #14B8A6;
}

QPushButton#PrimaryButton:disabled {
    background-color: #1A3A38;
    color: #6E9E9A;
    border-color: #1E4946;
}

QPushButton#AmberButton {
    background-color: #B45309;
    color: #FFFBEB;
    border: 1px solid #F59E0B;
    font-weight: 600;
}

QPushButton#AmberButton:hover {
    background-color: #D97706;
}

QPushButton#DangerButton {
    background-color: #7F1D1D;
    color: #FEE2E2;
    border: 1px solid #DC2626;
}

QPushButton#ToggleAB {
    background-color: #191E28;
    border: 1px solid #2D3545;
    padding: 6px 14px;
}

QPushButton#ToggleAB:checked {
    background-color: #0F766E;
    border-color: #14B8A6;
    color: #FFFFFF;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit {
    background-color: #101319;
    color: #F3F4F6;
    border: 1px solid #2A3140;
    border-radius: 6px;
    padding: 6px 9px;
}

QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {
    border-color: #3F4A61;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #232A37;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: #14B8A6;
    border: 2px solid #0F1115;
}

QSlider::sub-page:horizontal {
    background: #0D9488;
    border-radius: 2px;
}

QProgressBar {
    background-color: #101319;
    border: 1px solid #262C38;
    border-radius: 5px;
    height: 12px;
    text-align: center;
    font-size: 10px;
    color: #E5E7EB;
}

QProgressBar::chunk {
    background-color: #14B8A6;
    border-radius: 4px;
}

QTabWidget::pane {
    border: 1px solid #262C38;
    border-radius: 8px;
    background-color: #141820;
}

QTabBar::tab {
    background-color: #12151C;
    color: #9CA3AF;
    border: 1px solid #242A36;
    border-bottom: none;
    padding: 7px 14px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #1A202B;
    color: #F9FAFB;
    border-color: #323B4E;
}

QCheckBox {
    spacing: 8px;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #3A4356;
    background-color: #101319;
}

QCheckBox::indicator:checked {
    background-color: #0D9488;
    border-color: #14B8A6;
}

QScrollBar:vertical, QScrollBar:horizontal {
    background: #11141B;
    width: 8px;
    height: 8px;
    border-radius: 4px;
}

QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: #2D3546;
    border-radius: 4px;
}
"""
