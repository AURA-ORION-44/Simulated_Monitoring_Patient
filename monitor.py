'''
Multi-parameter monitor: one window, five buttons (ECG, SpO2, ABP, CO2, and the
four curves of the same patient together, see moniteur.py).

Each button shows, in the same window, the full matplotlib interface of the
chosen simulator (sliders, presets, Reset, export, Hide points...).
Only one interface is shown at a time.

Run:
    uv run python monitor.py
'''

import tkinter as tk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backend_bases import CloseEvent
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from capnography import interactive_capno
from ecg import interactive_ecg
from moniteur import interactive_monitor
from pression_arterielle import interactive_abp
from spo2 import interactive_spo2

# button text -> function that draws the interface in a figure
INTERFACES = {
    "Scope": interactive_monitor,
    "ECG": interactive_ecg,
    "SpO2": interactive_spo2,
    "Arterial blood pressure": interactive_abp,
    "CO2": interactive_capno,
    
}


class Monitor:
    '''Main window: button bar at the top, chosen interface below'''

    def __init__(self, root):
        self.root = root
        self.current = None      # name of the interface shown
        self.fig = None
        self.canvas = None
        self.toolbar = None

        bar = tk.Frame(root)
        bar.pack(side=tk.TOP, fill=tk.X, padx=10, pady=8)
        self.buttons = {}
        for name in INTERFACES:
            b = tk.Button(bar, text=name, width=22, command=lambda n=name: self.show(n))
            b.pack(side=tk.LEFT, padx=4)
            self.buttons[name] = b

        self.area = tk.Frame(root)
        self.area.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        root.protocol("WM_DELETE_WINDOW", self.quit)

    def show(self, name):
        '''Replaces the interface shown by the one of `name`'''
        if name == self.current:
            return
        self.clear()

        self.fig = Figure()
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.area)
        # matplotlib toolbar (zoom, pan, save), like in the original window
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.area, pack_toolbar=False)
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        INTERFACES[name](self.fig)
        self.canvas.draw()

        self.current = name
        for n, b in self.buttons.items():
            b.config(relief=tk.SUNKEN if n == name else tk.RAISED)

    def clear(self):
        '''Closes the interface shown (also stops a running export)'''
        if self.fig is None:
            return
        # same event as closing a matplotlib window: stops the stream export
        self.canvas.callbacks.process("close_event", CloseEvent("close_event", self.canvas))
        self.toolbar.destroy()
        self.canvas.get_tk_widget().destroy()
        self.fig = self.canvas = self.toolbar = None
        self.current = None

    def quit(self):
        self.clear()
        self.root.quit()
        self.root.destroy()


def main():
    root = tk.Tk()
    root.title("Moniteur multi-paramètres")
    root.geometry("1500x950")
    try:
        root.state("zoomed")     # full screen (maximized window) on Windows
    except tk.TclError:
        pass
    monitor = Monitor(root)
    monitor.show("ECG")
    root.mainloop()


if __name__ == "__main__":
    main()
