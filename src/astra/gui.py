"""Optional Qt front end; jobs run in a child process so the window stays responsive."""

import sys


def main():
    from PyQt5.QtCore import QProcess
    from PyQt5.QtWidgets import (
        QApplication,
        QComboBox,
        QFileDialog,
        QFormLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QPlainTextEdit,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    app = QApplication.instance() or QApplication(sys.argv)
    window = QWidget()
    window.setWindowTitle("Astra — music-chart research")
    window.resize(900, 640)
    layout = QVBoxLayout(window)
    layout.addWidget(
        QLabel("Run a research workflow. Dates are YYYY-MM-DD; forecasts target the next day.")
    )
    form = QFormLayout()
    command = QComboBox()
    command.addItems(["validate", "train", "predict", "backtest", "benchmark"])
    form.addRow("Action", command)
    fields = {}
    for key, label in (
        ("data", "Chart CSV"),
        ("model", "Model directory"),
        ("output", "Output file / new run directory"),
        ("train-through", "Training cutoff"),
        ("validation-through", "Benchmark validation target cutoff"),
        ("test-through", "Benchmark test target cutoff"),
        ("start", "Backtest first origin"),
        ("end", "Backtest last origin"),
        ("config", "Optional training config"),
        ("top-k", "Top K (default 5)"),
    ):
        edit = QLineEdit()
        fields[key] = edit
        form.addRow(label, edit)
    layout.addLayout(form)
    controls = QHBoxLayout()
    choose = QPushButton("Choose CSV")
    run = QPushButton("Run")
    stop = QPushButton("Stop job")
    stop.setEnabled(False)
    for button in (choose, run, stop):
        controls.addWidget(button)
    layout.addLayout(controls)
    log = QPlainTextEdit()
    log.setReadOnly(True)
    layout.addWidget(log)
    process = QProcess(window)
    process.setProcessChannelMode(QProcess.MergedChannels)

    def choose_file():
        path, _ = QFileDialog.getOpenFileName(window, "Choose chart CSV", "", "CSV files (*.csv)")
        if path:
            fields["data"].setText(path)

    def launch():
        action = command.currentText()
        arguments = ["-u", "-m", "astra", action, "--data", fields["data"].text()]
        keys = {
            "validate": [],
            "train": ["train-through", "output", "config"],
            "predict": ["model", "output", "top-k"],
            "backtest": ["model", "output", "start", "end", "top-k"],
            "benchmark": ["train-through", "validation-through", "test-through", "output", "top-k"],
        }[action]
        for key in keys:
            if fields[key].text().strip():
                arguments.extend(["--" + key, fields[key].text().strip()])
        run.setEnabled(False)
        stop.setEnabled(True)
        log.appendPlainText(f"Starting {action}…")
        process.start(sys.executable, arguments)

    def finished(*_):
        log.appendPlainText(f"Job ended (exit code {process.exitCode()}).")
        run.setEnabled(True)
        stop.setEnabled(False)

    choose.clicked.connect(choose_file)
    run.clicked.connect(launch)
    stop.clicked.connect(process.terminate)
    process.readyReadStandardOutput.connect(
        lambda: log.appendPlainText(
            bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        )
    )
    process.finished.connect(finished)
    process.errorOccurred.connect(finished)
    app.aboutToQuit.connect(process.kill)
    window.show()
    return app.exec_()
