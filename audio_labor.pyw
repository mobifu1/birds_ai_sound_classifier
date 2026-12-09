# -*- coding: utf-8 -*-
"""
Direktstarter ohne Konsolenfenster für das Vogel-Audio-Labor.
Einfach per Doppelklick unter Windows starten.
"""

import os
import sys

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from audio_labor import main

if __name__ == "__main__":
    main()
