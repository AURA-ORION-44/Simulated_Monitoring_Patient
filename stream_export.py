'''
Stream export of the simulated curves.

When "Start export" is clicked, the curve is "played" in real time:
every TICK_MS milliseconds, the samples whose time has passed are
added at the end of the file. So the file grows over time, like the stream
of a monitor, until "Stop export" is clicked.

Format: JSON Lines (.jsonl), that is one JSON object per line. Each line
is a valid JSON on its own, so the file can be read while it is
still being written (unlike one big JSON array).

Example lines:
    {"type": "ecg", "time": "2026-12-01T10:35:12.345", "value": 0.8312, "hr": 74.8, "mark": "R"}
    {"type": "ecg", "time": "2026-12-01T10:35:12.349", "value": 0.7911, "hr": 74.8, "mark": null}

    type  : "ecg", "spo2", "capnography" or "pression_arterielle"
    time  : real date and time of the sample (ISO 8601, to the millisecond) =
            time of the click on "Start export" + time elapsed on the curve
    value : value of the curve at this moment (mV, mmHg, % ...)
    monitor readings (hr, etco2, rr, sys, dia, map, ppv, spo2, pr, pi...):
            measured on the last seconds of curve (never on the future),
            updated at each beat / breathing cycle and constant
            between two updates; null as long as no measure is possible
    mark  : name of the control point (P/Q/R/S/T peak, phase...), null otherwise

If the simulator gives info_fn (the ECG does), the file also contains
"parameters" lines, written at the start of the export and at each change of parameters
(slider, preset...), just before the first sample generated with these parameters:
    {"type": "ecg", "time": "...", "record": "parameters", "preset": "Healthy heart", ...}
    record : "parameters" (the sample lines do not have this field)
    time   : moment from which these parameters apply
    other fields : all the parameters used to generate the rest of the curve

The curve is generated in pieces of CHUNK_SECONDS seconds, each with a
new random seed. If a slider is moved during the export, the rest of the
stream is generated again at once with the new parameters; the time keeps
increasing normally.
'''

import glob
import json
import os
import time
from datetime import datetime, timedelta

import numpy as np

CHUNK_SECONDS = 20.0   # length of a piece of curve generated at once
TICK_MS = 100          # interval between two writes to the file


# Value "not measured yet in this piece": when writing, it is replaced by the
# last value written (start of a piece, change of parameters), like a monitor
# that keeps the previous display until it has a new measure.
NOT_YET = object()


def make_chunk(t, columns, marks, mark_labels, hold=()):
    '''
    Puts a piece of curve in the format expected by StreamExporter:
        t           : time (s) starting at 0
        columns     : {"value": [...], other possible columns: [...]}
        marks       : index of the marker of each sample (-1 = none)
        mark_labels : names of the markers
        hold        : columns whose None at the start (before the 1st value) mean
                      "not measured yet" (e.g. spo2 before the first beat)
    '''
    columns = {name: list(values) for name, values in columns.items()}
    for name in hold:
        col = columns[name]
        for i, v in enumerate(col):
            if v is not None:
                break
            col[i] = NOT_YET
    return {
        "t": np.asarray(t, dtype=float),
        "columns": columns,
        "marks": [mark_labels[m] if m >= 0 else None for m in np.asarray(marks, dtype=int)],
    }


def causal_readings(t, update_idx, measure, window, decimals):
    '''
    Monitor readings for each sample, like on a real monitor:
    at each index of update_idx (e.g. each R peak, each end of breath out),
    we measure on the last `window` seconds (up to this moment included),
    then the value stays shown until the next update.

    measure(a, b) : dictionary of readings measured on the samples a..b-1;
                    a reading missing from the dictionary (not enough data yet)
                    keeps its previous value
    decimals      : {reading name: number of decimals}
                    (None = non-numeric value, e.g. text, copied as it is)
    Returns {name: list of one value per sample} (NOT_YET before the 1st measure;
    None = measure impossible, e.g. missing wave).
    '''
    t = np.asarray(t, dtype=float)
    n = len(t)
    out = {name: [NOT_YET] * n for name in decimals}
    current = dict.fromkeys(decimals, NOT_YET)
    upd = sorted(int(i) for i in update_idx)
    for a, b in zip(upd, upd[1:] + [n]):
        lo = int(np.searchsorted(t, t[a] - window))
        r = measure(lo, a + 1)
        for name, d in decimals.items():
            if name in r:
                v = r[name]
                if d is not None:
                    v = None if v is None or not np.isfinite(v) else round(float(v), d)
                current[name] = v
            out[name][a:b] = [current[name]] * (b - a)
    return out


def measured_only(readings):
    '''Removes the None readings (not enough beats / cycles yet to measure them)'''
    return {k: v for k, v in readings.items() if v is not None}


class StreamExporter:
    '''
    Writes a curve in real time to a JSON Lines file.

    signal_type : value of the "type" field of each line
    chunk_fn    : chunk_fn(duration, k) -> dict returned by make_chunk(),
                  the k-th piece of `duration` seconds (k is used as seed)
    info_fn     : (optional) info_fn() -> dict of all the parameters used,
                  written in a "parameters" line at the start and at each change
    '''

    def __init__(self, signal_type, chunk_fn, folder="exports",
                 chunk_seconds=CHUNK_SECONDS, info_fn=None):
        self.signal_type = signal_type
        self.chunk_fn = chunk_fn
        self.info_fn = info_fn
        self.folder = folder
        self.chunk_seconds = chunk_seconds
        self.file = None
        self.path = None

    @property
    def running(self):
        return self.file is not None

    def start(self):
        '''
        Deletes the old stream files of the same type, opens a new
        timestamped file and sets the time back to 0; returns its path.
        The files of the other types (ecg, spo2...) are not touched.
        '''
        os.makedirs(self.folder, exist_ok=True)
        for old in glob.glob(os.path.join(self.folder, f"{self.signal_type}_stream_*.jsonl")):
            os.remove(old)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(self.folder, f"{self.signal_type}_stream_{stamp}.jsonl")
        self.file = open(self.path, "w", encoding="utf-8", newline="\n")
        self.t0 = time.monotonic()
        self.start_datetime = datetime.now()   # real date and time of the start of the export
        self.chunk = None        # piece being written
        self.pos = 0             # next sample to write in this piece
        self.next_offset = 0.0   # time of the first sample of the next piece
        self.k = 0               # number of the piece (seed)
        self.lines_written = 0
        self.last = {}           # last readings written ("hold" columns)
        self.info_pending = self.info_fn is not None   # "parameters" line to write
        return self.path

    def stop(self):
        if self.file is not None:
            self.file.close()
            self.file = None

    def invalidate(self):
        '''The parameters changed: the rest of the stream will be generated again'''
        if self.running and self.chunk is not None:
            if self.pos < len(self.chunk["t"]):
                self.next_offset = float(self.chunk["t"][self.pos])
            self.chunk = None
        if self.running and self.info_fn is not None:
            self.info_pending = True

    def _load_chunk(self):
        c = self.chunk_fn(self.chunk_seconds, self.k)
        self.k += 1
        if len(c["t"]) < 2:
            raise ValueError("morceau de courbe vide")
        dt = c["t"][1] - c["t"][0]
        c["t"] = self.next_offset + c["t"]
        self.next_offset = float(c["t"][-1] + dt)
        self.chunk, self.pos = c, 0

    def _info_line(self):
        '''"parameters" line: parameters used from next_offset'''
        stamp = self.start_datetime + timedelta(seconds=self.next_offset)
        row = {"type": self.signal_type, "time": stamp.isoformat(timespec="milliseconds"),
               "record": "parameters", **self.info_fn()}
        return json.dumps(row, ensure_ascii=False)

    def _lines(self, start, end):
        c = self.chunk
        names = list(c["columns"])
        for i in range(start, end):
            stamp = self.start_datetime + timedelta(seconds=float(c["t"][i]))
            row = {"type": self.signal_type, "time": stamp.isoformat(timespec="milliseconds")}
            for name in names:
                v = c["columns"][name][i]
                if v is NOT_YET:
                    v = self.last.get(name)     # keep the previous display
                else:
                    self.last[name] = v
                row[name] = v
            row["mark"] = c["marks"][i]
            yield json.dumps(row, ensure_ascii=False)

    def tick(self):
        '''Writes all the samples whose time has passed since start()'''
        if not self.running:
            return
        elapsed = time.monotonic() - self.t0
        lines = []
        while True:
            if self.chunk is None or self.pos >= len(self.chunk["t"]):
                if self.info_pending:
                    lines.append(self._info_line())
                    self.info_pending = False
                self._load_chunk()
            end = int(np.searchsorted(self.chunk["t"], elapsed, side="right"))
            if end > self.pos:
                lines.extend(self._lines(self.pos, end))
                self.pos = end
            if end < len(self.chunk["t"]):
                break
        if lines:
            self.file.write("\n".join(lines) + "\n")
            self.file.flush()
            self.lines_written += len(lines)

    def elapsed(self):
        '''Time (s) elapsed since start(), 0 if the export is stopped'''
        return time.monotonic() - self.t0 if self.running else 0.0


def add_stream_button(fig, exporter, button_rect, msg_xy):
    '''
    Adds to a matplotlib window the "Start export / Stop export" button
    and the status text, and connects the timer that writes the stream.

    The export never stops on its own: it runs until the click on
    "Stop export" (red button) or until the window is closed.
    While recording, the status text shows every second the length
    recorded and the number of lines written.
    Returns the button (keep it in a variable so that it stays active).
    '''
    from matplotlib.widgets import Button

    IDLE = ("#D9EAD3", "#B6D7A8")        # green: ready to start
    RECORDING = ("#E06666", "#CC4125")   # red: recording

    button = Button(fig.add_axes(button_rect), "Start export",
                    color=IDLE[0], hovercolor=IDLE[1])
    msg = fig.text(msg_xy[0], msg_xy[1], "", fontsize=9, color="#2CA02C")
    timer = fig.canvas.new_timer(interval=TICK_MS)
    last_shown = [-1]   # last second shown (text refreshed once per second)

    def set_button(text, colors):
        button.label.set_text(text)
        button.color, button.hovercolor = colors
        button.ax.set_facecolor(colors[0])

    def show(text, color):
        msg.set_color(color)
        msg.set_text(text)
        fig.canvas.draw_idle()

    def stop(error=None):
        timer.stop()
        duration, lines = exporter.elapsed(), exporter.lines_written
        exporter.stop()
        set_button("Start export", IDLE)
        if error is None:
            show(f"Export stopped after {duration:.0f} s ({lines} lines): {exporter.path}", "#555555")
        else:
            show(f"Export error: {error}", "#D62728")

    def tick():
        try:
            exporter.tick()
        except Exception as e:
            stop(e)
            return
        seconds = int(exporter.elapsed())
        if seconds != last_shown[0]:
            last_shown[0] = seconds
            show(f"● REC {seconds // 60:02d}:{seconds % 60:02d}  "
                 f"({exporter.lines_written} lines)  -  click 'Stop export' to finish",
                 "#D62728")

    timer.add_callback(tick)

    def on_click(event):
        if exporter.running:
            stop()
            return
        try:
            exporter.start()
        except Exception as e:
            show(f"Export error: {e}", "#D62728")
            return
        last_shown[0] = -1
        set_button("Stop export", RECORDING)
        timer.start()
        tick()

    button.on_clicked(on_click)
    fig.canvas.mpl_connect("close_event", lambda event: (timer.stop(), exporter.stop()))
    return button
