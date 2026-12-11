#encoding:utf-8
'''
Moniteur multi-paramètres : une fenêtre, cinq boutons (ECG, SpO2, ABP, CO2, et les
quatre courbes du même patient ensemble, voir moniteur.py).

Chaque bouton affiche, dans la même fenêtre, l'interface matplotlib complète du
simulateur choisi (curseurs, presets, Reset, export, Hide points...).
Une seule interface est affichée à la fois.

Lancer :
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
from scope import interactive_monitor
from pression_arterielle import interactive_abp
from spo2 import interactive_spo2
import patient

# texte du bouton -> fonction qui dessine l'interface dans une figure
INTERFACES = {
    "Scope": interactive_monitor,
    "ECG": interactive_ecg,
    "SpO2": interactive_spo2,
    "Arterial blood pressure": interactive_abp,
    "CO2": interactive_capno,
    
}


class Monitor:
    '''Fenêtre principale : barre de boutons en haut, interface choisie en dessous'''

    def __init__(self, root):
        self.root = root
        self.current = None      # nom de l'interface affichée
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
        '''Remplace l'interface affichée par celle de `name`'''
        #if name == self.current:
        #    return
        self.clear()

        self.fig = Figure()
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.area)
        # barre d'outils matplotlib (zoom, déplacement, enregistrer), comme dans la fenêtre d'origine
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.area, pack_toolbar=False)
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        INTERFACES[name](self.fig)
        self.canvas.draw()

        self.current = name
        for n, b in self.buttons.items():
            b.config(relief=tk.SUNKEN if n == name else tk.RAISED)

    def clear(self):
        '''Ferme l'interface affichée (arrête aussi un export en cours)'''
        if self.fig is None:
            return
        # même événement que la fermeture d'une fenêtre matplotlib : arrête l'export en flux
        self.canvas.callbacks.process("close_event", CloseEvent("close_event", self.canvas))
        self.toolbar.destroy()
        self.canvas.get_tk_widget().destroy()
        self.fig = self.canvas = self.toolbar = None
        self.current = None

    def quit(self):
        self.clear()
        self.root.quit()
        self.root.destroy()

    def undo(self,event=None):
        patient.Patient_history.undo(event)
        self.show(self.current)

    def redo(self,event=None):
        patient.Patient_history.redo(event)
        self.show(self.current)


def main():
    root = tk.Tk()
    root.title("Moniteur multi-paramètres")
    root.geometry("1500x950")
    
    try:
        root.state("zoomed")     # plein écran (fenêtre maximisée) sous Windows
    except tk.TclError:
        pass
    monitor = Monitor(root)
    monitor.show("Scope")
    root.bind('<Control-z>',monitor.undo)
    root.bind('<Control-y>',monitor.redo)
    root.mainloop()


if __name__ == "__main__":
    main()
