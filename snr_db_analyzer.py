import os
import sys
import json
import math
import struct
import sqlite3
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np

try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.ticker import MaxNLocator
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False


APP_TITLE = "Birds Audio Stats - SNR- & Entfernungs-Analyse"
APP_VERSION = "V1.1"
APP_DIR = (
    os.path.dirname(os.path.abspath(sys.executable))
    if getattr(sys, "frozen", False)
    else os.path.dirname(os.path.abspath(__file__))
)
DEFAULT_DB_NAME = "birds_audio_stats.db"
SETTINGS_FILE_NAME = "settings.json"

# Konstanten für die SNR-Entfernungsberechnung (analog zu birds_ai_sound_classifier.py)
REFERENCE_MAX_SNR_DB = 60.0
DEFAULT_REF_DISTANCE_M = 1.9
DEFAULT_AIR_ABSORPTION_DB_PER_KM = 7.0
MIN_AIR_ABSORPTION_DB_PER_KM = 0.0
MAX_AIR_ABSORPTION_DB_PER_KM = 7.0
MAX_RADAR_ESTIMATED_DISTANCE_M = 3000.0


def calculate_distance(
    snr: float,
    max_snr: float = REFERENCE_MAX_SNR_DB,
    reference_distance: float = DEFAULT_REF_DISTANCE_M,
    air_absorption_db_per_km: float = DEFAULT_AIR_ABSORPTION_DB_PER_KM,
):
    """
    Berechnet die geschätzte Entfernung (in Metern) aus dem gemessenen SNR-Wert.
    Identische physikalische Methode wie in 'birds_ai_sound_classifier.py':
      delta_L = max_snr - snr = 20 * log10(d / d_ref) + (alpha / 1000) * (d - d_ref)
    """
    try:
        snr_val = float(snr)
        max_snr_val = float(max_snr)
        ref_dist_val = float(reference_distance)
        if not math.isfinite(ref_dist_val) or ref_dist_val <= 0:
            ref_dist_val = DEFAULT_REF_DISTANCE_M
        if not math.isfinite(snr_val) or not math.isfinite(max_snr_val):
            return None

        try:
            alpha = (
                float(air_absorption_db_per_km)
                if air_absorption_db_per_km is not None
                else DEFAULT_AIR_ABSORPTION_DB_PER_KM
            )
            if not math.isfinite(alpha) or alpha < 0.0:
                alpha = DEFAULT_AIR_ABSORPTION_DB_PER_KM
        except (ValueError, TypeError):
            alpha = DEFAULT_AIR_ABSORPTION_DB_PER_KM

        delta_l = max_snr_val - snr_val

        # Ohne Luftabsorption (alpha == 0): Exakt Kugelwellen-Abstandsgesetz
        if alpha == 0.0:
            exponent = delta_l / 20.0
            if exponent > 20.0:
                return MAX_RADAR_ESTIMATED_DISTANCE_M
            dist = ref_dist_val * (10.0 ** exponent)
            if not math.isfinite(dist):
                return MAX_RADAR_ESTIMATED_DISTANCE_M
            return min(dist, MAX_RADAR_ESTIMATED_DISTANCE_M)

        # Mit Luftabsorption: delta_l = 20 * log10(d / d_ref) + (alpha / 1000) * (d - d_ref)
        alpha_per_m = alpha / 1000.0

        def loss_at(d: float) -> float:
            return 20.0 * math.log10(d / ref_dist_val) + alpha_per_m * (d - ref_dist_val)

        # Obergrenze 3000 m vorab prüfen (f(d) ist streng monoton steigend für d > 0)
        if loss_at(MAX_RADAR_ESTIMATED_DISTANCE_M) <= delta_l:
            return MAX_RADAR_ESTIMATED_DISTANCE_M

        if delta_l == 0.0:
            return min(ref_dist_val, MAX_RADAR_ESTIMATED_DISTANCE_M)

        if delta_l > 0.0:
            lo = ref_dist_val
            hi = MAX_RADAR_ESTIMATED_DISTANCE_M
            exponent = delta_l / 20.0
            if exponent < 20.0:
                spherical_hi = ref_dist_val * (10.0 ** exponent)
                if math.isfinite(spherical_hi) and spherical_hi > lo:
                    hi = min(hi, spherical_hi)
        else:
            hi = min(ref_dist_val, MAX_RADAR_ESTIMATED_DISTANCE_M)
            min_d = 1e-6
            if loss_at(min_d) >= delta_l:
                return min_d
            lo = min_d
            exponent = delta_l / 20.0
            if exponent > -20.0:
                spherical_lo = ref_dist_val * (10.0 ** exponent)
                if (
                    math.isfinite(spherical_lo)
                    and min_d < spherical_lo < hi
                    and loss_at(spherical_lo) <= delta_l
                ):
                    lo = spherical_lo

        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if loss_at(mid) < delta_l:
                lo = mid
            else:
                hi = mid

        return min(0.5 * (lo + hi), MAX_RADAR_ESTIMATED_DISTANCE_M)
    except OverflowError:
        return MAX_RADAR_ESTIMATED_DISTANCE_M
    except (ValueError, TypeError):
        return None


def format_distance_m(dist_m, prefix: str = "~", compact: bool = False) -> str:
    """Formatiert eine Entfernung in Metern analog zur Hauptanwendung (< 10 m mit Kommastelle, >= 10 m ganzzahlig)."""
    if dist_m is None or not math.isfinite(dist_m):
        return "—"
    val = min(MAX_RADAR_ESTIMATED_DISTANCE_M, max(0.0, float(dist_m)))
    unit = "m" if compact else " m"
    if val < 1.0:
        num_str = f"{val:.2f}".replace(".", ",")
    elif val < 10.0:
        num_str = f"{val:.1f}".replace(".", ",")
    else:
        num_str = f"{int(round(val)):,}".replace(",", ".")
    return f"{prefix}{num_str}{unit}"


def connect_sqlite_readonly(db_path: str) -> sqlite3.Connection:
    """Öffnet eine SQLite-Datenbank bevorzugt im Read-Only-Modus, um laufende Prozesse nicht zu sperren."""
    abs_path = os.path.abspath(db_path)
    try:
        uri_path = abs_path.replace("\\", "/")
        conn = sqlite3.connect(f"file:{uri_path}?mode=ro", uri=True, timeout=10)
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1")
        return conn
    except Exception:
        return sqlite3.connect(abs_path, timeout=10)


def detect_species_snr_table(conn: sqlite3.Connection):
    """Sucht eine passende Tabelle mit Vogelart- und SNR-Spalte (Standard: 'detections')."""
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cur.fetchall() if row and row[0]]

    if not tables:
        raise ValueError("Die Datenbank enthält keine Tabellen.")

    # Bevorzuge 'detections', falls vorhanden
    ordered_tables = []
    if "detections" in tables:
        ordered_tables.append("detections")
    ordered_tables.extend(t for t in tables if t != "detections")

    species_candidates = ("species", "vogelart", "bird", "common_name", "name")
    snr_candidates = ("snr", "snr_db", "snr_value")

    for table in ordered_tables:
        cur.execute(f'PRAGMA table_info("{table}")')
        cols = [row[1] for row in cur.fetchall()]
        col_map = {c.lower(): c for c in cols}

        species_col = next((col_map[c] for c in species_candidates if c in col_map), None)
        snr_col = next((col_map[c] for c in snr_candidates if c in col_map), None)

        if species_col and snr_col:
            return table, species_col, snr_col

    raise ValueError(
        "Keine Tabelle mit passenden Spalten für Vogelart (z. B. 'species') "
        "und SNR (z. B. 'snr') gefunden."
    )


def compute_snr_statistics(snr_values: np.ndarray, bin_mode: str = "Automatisch"):
    """Berechnet alle gewünschten SNR-Kennzahlen inkl. Häufigkeitsverteilung."""
    count = int(snr_values.size)
    if count == 0:
        return None

    min_snr = float(np.min(snr_values))
    max_snr = float(np.max(snr_values))
    mean_snr = float(np.mean(snr_values))
    std_snr = float(np.std(snr_values, ddof=0))
    std_sample_snr = float(np.std(snr_values, ddof=1)) if count > 1 else 0.0
    median_snr = float(np.median(snr_values))

    # Bin-Grenzen für Häufigkeitsverteilung_SNR berechnen
    if math.isclose(min_snr, max_snr):
        bin_edges = np.array([min_snr - 0.5, max_snr + 0.5], dtype=float)
    else:
        step = None
        if bin_mode == "1 dB":
            step = 1.0
        elif bin_mode == "2 dB":
            step = 2.0
        elif bin_mode == "5 dB":
            step = 5.0

        if step is not None:
            start = math.floor(min_snr / step) * step
            end = math.ceil(max_snr / step) * step
            if math.isclose(end, max_snr):
                end += step
            num_steps = max(1, min(200, int(round((end - start) / step))))
            bin_edges = np.linspace(start, start + num_steps * step, num_steps + 1)
        else:
            # Automatische Klassenanzahl (Sturges / Freedman-Diaconis begrenzt auf 5..20 Klassen)
            auto_edges = np.histogram_bin_edges(snr_values, bins="auto")
            num_bins = max(5, min(20, len(auto_edges) - 1))
            if count < 5:
                num_bins = max(1, count)
            bin_edges = np.linspace(min_snr, max_snr, num_bins + 1)

    hist_counts, hist_edges = np.histogram(snr_values, bins=bin_edges)

    distribution = []
    for i, c in enumerate(hist_counts):
        low = float(hist_edges[i])
        high = float(hist_edges[i + 1])
        center = 0.5 * (low + high)
        is_last = i == len(hist_counts) - 1
        bracket_right = "]" if is_last else ")"
        label = f"[{low:.2f}, {high:.2f}{bracket_right} dB"
        short_label = f"{low:.1f} – {high:.1f}"
        pct = (int(c) / count * 100.0) if count > 0 else 0.0
        distribution.append(
            {
                "low": low,
                "high": high,
                "center": center,
                "label": label,
                "short_label": short_label,
                "count": int(c),
                "percent": pct,
            }
        )

    return {
        "Anzahl_Vogelart": count,
        "Min_SNR": min_snr,
        "MAX_SNR": max_snr,
        "Mittelwert_SNR": mean_snr,
        "Standardabweichung_SNR": std_snr,
        "Standardabweichung_Stichprobe_SNR": std_sample_snr,
        "Median_SNR": median_snr,
        "Häufigkeitsverteilung_SNR": distribution,
        "bin_edges": hist_edges,
        "hist_counts": hist_counts,
    }


class SNRAnalyzerGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"{APP_TITLE} ({APP_VERSION})")
        self.root.geometry("1240x800")
        self.root.minsize(980, 660)
        self.root.configure(bg="#f3f5f8")

        icon_path = os.path.join(APP_DIR, "static", "feather.ico")
        if os.path.exists(icon_path):
            try:
                self.root.iconbitmap(icon_path)
            except Exception:
                pass

        self.db_path = None
        self.table_name = None
        self.species_col = None
        self.snr_col = None
        self.all_species = []
        self.species_counts = {}
        self.last_result = None
        self.last_species = None
        self.last_total_rows = 0

        # Parameter der SNR-Entfernungsberechnung:
        # wert1 = Referenzentfernung (in Metern) bei 60 dB
        # wert2 = Luftdämpfung (0 bis 7 dB/km)
        self.ref_distance_m = DEFAULT_REF_DISTANCE_M
        self.air_absorption_db_km = DEFAULT_AIR_ABSORPTION_DB_PER_KM
        self._syncing_distance_controls = False
        self._pending_refresh_after_id = None

        # Für interaktiven Hover-Tooltip auf den Barcharts
        self._bar_hover_items = []
        self._hover_annot = None

        self._setup_styles()
        self._build_ui()

    def _setup_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("TFrame", background="#f3f5f8")
        style.configure("Card.TFrame", background="#ffffff", relief="solid", borderwidth=1)
        style.configure("TLabel", background="#f3f5f8", foreground="#1f2937", font=("Segoe UI", 10))
        style.configure("Header.TLabel", background="#f3f5f8", foreground="#111827", font=("Segoe UI", 15, "bold"))
        style.configure("SubHeader.TLabel", background="#f3f5f8", foreground="#4b5563", font=("Segoe UI", 9))
        style.configure("CardTitle.TLabel", background="#ffffff", foreground="#6b7280", font=("Segoe UI", 9, "bold"))
        style.configure("CardValue.TLabel", background="#ffffff", foreground="#0f172a", font=("Segoe UI", 15, "bold"))
        style.configure("Section.TLabel", background="#ffffff", foreground="#111827", font=("Segoe UI", 11, "bold"))
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(12, 6))
        style.configure("TButton", font=("Segoe UI", 10), padding=(10, 5))
        style.configure("Small.TButton", font=("Segoe UI", 8), padding=(7, 3))
        style.configure("White.Horizontal.TScale", background="#ffffff")
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=25)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_ui(self):
        # Kopfbereich
        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=18, pady=(14, 8))

        title_box = ttk.Frame(header)
        title_box.pack(side="left", fill="x", expand=True)
        ttk.Label(
            title_box,
            text="SNR-Datenbank-Analyse & Entfernungsberechnung nach Vogelart",
            style="Header.TLabel",
        ).pack(anchor="w")
        self.db_status_label = ttk.Label(
            title_box,
            text="Keine Datenbank geladen – bitte eine .db-Datei auswählen.",
            style="SubHeader.TLabel",
        )
        self.db_status_label.pack(anchor="w", pady=(2, 0))

        btn_box = ttk.Frame(header)
        btn_box.pack(side="right")

        default_db_path = os.path.join(APP_DIR, DEFAULT_DB_NAME)
        if os.path.isfile(default_db_path):
            ttk.Button(
                btn_box,
                text=f'"{DEFAULT_DB_NAME}" laden',
                command=lambda: self.load_database(default_db_path),
            ).pack(side="left", padx=(0, 8))

        ttk.Button(
            btn_box,
            text="Datenbank öffnen...",
            style="Primary.TButton",
            command=self.choose_database,
        ).pack(side="left")

        # Steuerleiste: Zeile 1 (Vogelart + SNR-Optionen) & Zeile 2 (Entfernungsparameter wert1 & wert2)
        controls_card = tk.Frame(self.root, bg="#ffffff", highlightbackground="#dce1e8", highlightthickness=1)
        controls_card.pack(fill="x", padx=18, pady=(0, 10))

        controls_row1 = tk.Frame(controls_card, bg="#ffffff")
        controls_row1.pack(fill="x", padx=14, pady=(10, 6))

        tk.Label(
            controls_row1,
            text="Vogelart auswählen / filtern:",
            bg="#ffffff",
            fg="#1f2937",
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left", padx=(0, 8))

        self.species_var = tk.StringVar()
        self.species_combo = ttk.Combobox(
            controls_row1,
            textvariable=self.species_var,
            width=34,
            state="disabled",
            font=("Segoe UI", 10),
        )
        self.species_combo.pack(side="left", padx=(0, 12))
        self.species_combo.bind("<<ComboboxSelected>>", lambda _e: self.analyze_selected_species())
        self.species_combo.bind("<KeyRelease>", self._on_species_filter_key)
        self.species_combo.bind("<Return>", lambda _e: self.analyze_selected_species())

        tk.Label(
            controls_row1,
            text="Klassenbreite:",
            bg="#ffffff",
            fg="#374151",
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(4, 6))

        self.bin_mode_var = tk.StringVar(value="Automatisch")
        self.bin_combo = ttk.Combobox(
            controls_row1,
            textvariable=self.bin_mode_var,
            values=["Automatisch", "1 dB", "2 dB", "5 dB"],
            width=12,
            state="readonly",
            font=("Segoe UI", 9),
        )
        self.bin_combo.pack(side="left", padx=(0, 12))
        self.bin_combo.bind("<<ComboboxSelected>>", lambda _e: self.analyze_selected_species(silent_if_empty=True))

        self.exclude_zero_var = tk.BooleanVar(value=False)
        self.exclude_zero_cb = tk.Checkbutton(
            controls_row1,
            text="SNR = 0.0 ausschließen",
            variable=self.exclude_zero_var,
            bg="#ffffff",
            fg="#374151",
            activebackground="#ffffff",
            font=("Segoe UI", 9),
            command=lambda: self.analyze_selected_species(silent_if_empty=True),
        )
        self.exclude_zero_cb.pack(side="left", padx=(0, 12))

        self.analyze_btn = ttk.Button(
            controls_row1,
            text="Auswerten",
            command=self.analyze_selected_species,
            state="disabled",
        )
        self.analyze_btn.pack(side="left", padx=(0, 8))

        self.copy_btn = ttk.Button(
            controls_row1,
            text="Werte kopieren",
            command=self.copy_results_to_clipboard,
            state="disabled",
        )
        self.copy_btn.pack(side="right")

        # Dezente Trennlinie innerhalb der Steuerkarte
        tk.Frame(controls_card, bg="#eef2f6", height=1).pack(fill="x", padx=14)

        # Zeile 2: SNR-Entfernungsberechnungs-Parameter (wert1 & wert2)
        dist_row = tk.Frame(controls_card, bg="#ffffff")
        dist_row.pack(fill="x", padx=14, pady=(7, 10))

        tk.Label(
            dist_row,
            text="Entfernungsberechnung:",
            bg="#ffffff",
            fg="#0f766e",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 12))

        # --- Parameter 1: wert1 = x Meter bei 60 dB ---
        tk.Label(
            dist_row,
            text="Wert 1 (Meter bei 60 dB):",
            bg="#ffffff",
            fg="#1f2937",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 6))

        self.wert1_var = tk.StringVar(value=f"{self.ref_distance_m:.1f}")
        self.wert1_spin = ttk.Spinbox(
            dist_row,
            from_=0.1,
            to=500.0,
            increment=0.1,
            textvariable=self.wert1_var,
            width=7,
            font=("Segoe UI", 9),
            command=self._on_wert1_spin_or_edit,
        )
        self.wert1_spin.pack(side="left", padx=(0, 6))
        self.wert1_spin.bind("<KeyRelease>", lambda _e: self._on_wert1_spin_or_edit())
        self.wert1_spin.bind("<Return>", lambda _e: self._commit_wert1_entry())
        self.wert1_spin.bind("<FocusOut>", lambda _e: self._commit_wert1_entry())

        self.wert1_scale_var = tk.DoubleVar(value=min(30.0, self.ref_distance_m))
        self.wert1_scale = ttk.Scale(
            dist_row,
            from_=0.1,
            to=30.0,
            orient="horizontal",
            variable=self.wert1_scale_var,
            length=125,
            style="White.Horizontal.TScale",
            command=self._on_wert1_scale_move,
        )
        self.wert1_scale.pack(side="left", padx=(0, 4))

        tk.Label(
            dist_row,
            text="m",
            bg="#ffffff",
            fg="#4b5563",
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(0, 18))

        # --- Parameter 2: wert2 = 0 bis 7 für die Luftdämpfung (dB/km) ---
        tk.Label(
            dist_row,
            text="Wert 2 (Luftdämpfung 0–7):",
            bg="#ffffff",
            fg="#1f2937",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 6))

        self.wert2_var = tk.StringVar(value=f"{self.air_absorption_db_km:.1f}")
        self.wert2_spin = ttk.Spinbox(
            dist_row,
            from_=MIN_AIR_ABSORPTION_DB_PER_KM,
            to=MAX_AIR_ABSORPTION_DB_PER_KM,
            increment=0.1,
            textvariable=self.wert2_var,
            width=6,
            font=("Segoe UI", 9),
            command=self._on_wert2_spin_or_edit,
        )
        self.wert2_spin.pack(side="left", padx=(0, 6))
        self.wert2_spin.bind("<KeyRelease>", lambda _e: self._on_wert2_spin_or_edit())
        self.wert2_spin.bind("<Return>", lambda _e: self._commit_wert2_entry())
        self.wert2_spin.bind("<FocusOut>", lambda _e: self._commit_wert2_entry())

        self.wert2_scale_var = tk.DoubleVar(value=self.air_absorption_db_km)
        self.wert2_scale = ttk.Scale(
            dist_row,
            from_=MIN_AIR_ABSORPTION_DB_PER_KM,
            to=MAX_AIR_ABSORPTION_DB_PER_KM,
            orient="horizontal",
            variable=self.wert2_scale_var,
            length=135,
            style="White.Horizontal.TScale",
            command=self._on_wert2_scale_move,
        )
        self.wert2_scale.pack(side="left", padx=(0, 4))

        tk.Label(
            dist_row,
            text="dB/km",
            bg="#ffffff",
            fg="#4b5563",
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(0, 14))

        ttk.Button(
            dist_row,
            text="Standard (1,9 m / 7,0)",
            style="Small.TButton",
            command=self._reset_distance_defaults,
        ).pack(side="right")

        settings_path = os.path.join(APP_DIR, SETTINGS_FILE_NAME)
        if os.path.isfile(settings_path):
            ttk.Button(
                dist_row,
                text="Aus settings.json",
                style="Small.TButton",
                command=lambda: self._load_distance_params_from_settings(settings_path),
            ).pack(side="right", padx=(0, 6))

        # Kennzahlen-Karten (6 Einzelwerte + zugehörige Entfernungsschätzung)
        kpi_frame = ttk.Frame(self.root)
        kpi_frame.pack(fill="x", padx=18, pady=(0, 10))
        for col_idx in range(6):
            kpi_frame.columnconfigure(col_idx, weight=1, uniform="kpi")

        self.kpi_vars = {}
        self.kpi_sub_vars = {}
        kpi_defs = [
            ("Anzahl_Vogelart", "Anzahl_Vogelart"),
            ("Min_SNR", "Min_SNR"),
            ("MAX_SNR", "MAX_SNR"),
            ("Mittelwert_SNR", "Mittelwert_SNR"),
            ("Standardabweichung_SNR", "Standardabweichung_SNR"),
            ("Median_SNR", "Median_SNR"),
        ]

        for idx, (key, title) in enumerate(kpi_defs):
            card = tk.Frame(kpi_frame, bg="#ffffff", highlightbackground="#dce1e8", highlightthickness=1)
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 5, 0 if idx == 5 else 5))

            tk.Label(
                card,
                text=title,
                bg="#ffffff",
                fg="#64748b",
                font=("Segoe UI", 8, "bold"),
            ).pack(anchor="w", padx=10, pady=(8, 2))

            val_var = tk.StringVar(value="—")
            self.kpi_vars[key] = val_var
            tk.Label(
                card,
                textvariable=val_var,
                bg="#ffffff",
                fg="#0f172a",
                font=("Segoe UI", 14, "bold"),
            ).pack(anchor="w", padx=10, pady=(0, 1))

            sub_var = tk.StringVar(value="")
            self.kpi_sub_vars[key] = sub_var
            tk.Label(
                card,
                textvariable=sub_var,
                bg="#ffffff",
                fg="#0f766e",
                font=("Segoe UI", 8, "bold"),
            ).pack(anchor="w", padx=10, pady=(0, 7))

        # Hauptbereich: Häufigkeitsverteilung_SNR (Diagramm + Tabelle)
        content_pane = tk.PanedWindow(
            self.root,
            orient=tk.HORIZONTAL,
            bg="#f3f5f8",
            sashwidth=6,
            bd=0,
        )
        content_pane.pack(fill="both", expand=True, padx=18, pady=(0, 14))

        # Linke Seite: Histogramm mit Entfernungsangaben an jedem Balken
        chart_card = tk.Frame(content_pane, bg="#ffffff", highlightbackground="#dce1e8", highlightthickness=1)
        chart_header = tk.Frame(chart_card, bg="#ffffff")
        chart_header.pack(fill="x", padx=14, pady=(10, 4))
        tk.Label(
            chart_header,
            text="Häufigkeitsverteilung_SNR & Entfernung je Balken",
            bg="#ffffff",
            fg="#111827",
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left")

        self.info_note_var = tk.StringVar(value="")
        tk.Label(
            chart_header,
            textvariable=self.info_note_var,
            bg="#ffffff",
            fg="#6b7280",
            font=("Segoe UI", 9),
        ).pack(side="right")

        self.chart_container = tk.Frame(chart_card, bg="#ffffff")
        self.chart_container.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        if HAS_MATPLOTLIB:
            self.fig = Figure(figsize=(6.8, 4.5), dpi=100, facecolor="#ffffff")
            self.ax = self.fig.add_subplot(111)
            self.canvas = FigureCanvasTkAgg(self.fig, master=self.chart_container)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
            self.canvas.mpl_connect("motion_notify_event", self._on_chart_hover)
            self._draw_empty_chart("Bitte Datenbank öffnen und eine Vogelart auswählen.")
        else:
            tk.Label(
                self.chart_container,
                text="Matplotlib ist nicht installiert. Die Häufigkeitsverteilung inkl. Entfernungen wird rechts als Tabelle angezeigt.",
                bg="#ffffff",
                fg="#6b7280",
                font=("Segoe UI", 10),
                wraplength=420,
            ).pack(expand=True)

        # Rechte Seite: Tabelle Häufigkeitsverteilung_SNR + Entfernung
        table_card = tk.Frame(content_pane, bg="#ffffff", highlightbackground="#dce1e8", highlightthickness=1)
        table_header = tk.Frame(table_card, bg="#ffffff")
        table_header.pack(fill="x", padx=14, pady=(10, 6))
        tk.Label(
            table_header,
            text="Häufigkeitsverteilung_SNR & Entfernung (Tabelle)",
            bg="#ffffff",
            fg="#111827",
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left")

        tree_frame = tk.Frame(table_card, bg="#ffffff")
        tree_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        columns = ("range", "distance", "count", "percent", "bar")
        self.dist_tree = ttk.Treeview(tree_frame, columns=columns, show="headings", selectmode="browse")
        self.dist_tree.heading("range", text="SNR-Bereich (dB)")
        self.dist_tree.heading("distance", text="Entfernung (Mitte / Bereich)")
        self.dist_tree.heading("count", text="Anzahl")
        self.dist_tree.heading("percent", text="Anteil")
        self.dist_tree.heading("bar", text="Verteilung")

        self.dist_tree.column("range", width=135, anchor="w")
        self.dist_tree.column("distance", width=165, anchor="w")
        self.dist_tree.column("count", width=62, anchor="e")
        self.dist_tree.column("percent", width=65, anchor="e")
        self.dist_tree.column("bar", width=95, anchor="w")

        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.dist_tree.yview)
        self.dist_tree.configure(yscrollcommand=scrollbar.set)
        self.dist_tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        content_pane.add(chart_card, minsize=520, stretch="always")
        content_pane.add(table_card, minsize=460)

    # --- Handler für Entfernungsparameter (wert1 & wert2) ---

    def _calc_dist(self, snr_db: float):
        return calculate_distance(
            snr=snr_db,
            max_snr=REFERENCE_MAX_SNR_DB,
            reference_distance=self.ref_distance_m,
            air_absorption_db_per_km=self.air_absorption_db_km,
        )

    @staticmethod
    def _parse_float_input(raw_text: str):
        cleaned = str(raw_text).strip().replace(",", ".")
        if not cleaned or cleaned in ("-", "+", ".", "-.", "+."):
            return None
        try:
            val = float(cleaned)
            return val if math.isfinite(val) else None
        except ValueError:
            return None

    def _on_wert1_spin_or_edit(self):
        if self._syncing_distance_controls:
            return
        val = self._parse_float_input(self.wert1_var.get())
        if val is None or val <= 0.0:
            return
        self.ref_distance_m = min(10000.0, val)
        self._syncing_distance_controls = True
        try:
            self.wert1_scale_var.set(min(30.0, max(0.1, self.ref_distance_m)))
        finally:
            self._syncing_distance_controls = False
        self._schedule_distance_refresh()

    def _commit_wert1_entry(self):
        val = self._parse_float_input(self.wert1_var.get())
        if val is None or val <= 0.0:
            val = self.ref_distance_m if self.ref_distance_m > 0 else DEFAULT_REF_DISTANCE_M
        val = min(10000.0, max(0.05, val))
        self.ref_distance_m = val
        self._syncing_distance_controls = True
        try:
            fmt = f"{val:.2f}".rstrip("0").rstrip(".")
            if "." not in fmt:
                fmt = f"{val:.1f}"
            self.wert1_var.set(fmt)
            self.wert1_scale_var.set(min(30.0, max(0.1, val)))
        finally:
            self._syncing_distance_controls = False
        self._schedule_distance_refresh()

    def _on_wert1_scale_move(self, raw_val):
        if self._syncing_distance_controls:
            return
        try:
            val = round(float(raw_val), 1)
        except (ValueError, TypeError):
            return
        val = max(0.1, val)
        self.ref_distance_m = val
        self._syncing_distance_controls = True
        try:
            self.wert1_var.set(f"{val:.1f}")
        finally:
            self._syncing_distance_controls = False
        self._schedule_distance_refresh()

    def _on_wert2_spin_or_edit(self):
        if self._syncing_distance_controls:
            return
        val = self._parse_float_input(self.wert2_var.get())
        if val is None:
            return
        clamped = min(MAX_AIR_ABSORPTION_DB_PER_KM, max(MIN_AIR_ABSORPTION_DB_PER_KM, val))
        self.air_absorption_db_km = clamped
        self._syncing_distance_controls = True
        try:
            self.wert2_scale_var.set(clamped)
        finally:
            self._syncing_distance_controls = False
        self._schedule_distance_refresh()

    def _commit_wert2_entry(self):
        val = self._parse_float_input(self.wert2_var.get())
        if val is None:
            val = self.air_absorption_db_km
        clamped = min(MAX_AIR_ABSORPTION_DB_PER_KM, max(MIN_AIR_ABSORPTION_DB_PER_KM, val))
        self.air_absorption_db_km = clamped
        self._syncing_distance_controls = True
        try:
            self.wert2_var.set(f"{clamped:.1f}")
            self.wert2_scale_var.set(clamped)
        finally:
            self._syncing_distance_controls = False
        self._schedule_distance_refresh()

    def _on_wert2_scale_move(self, raw_val):
        if self._syncing_distance_controls:
            return
        try:
            val = round(float(raw_val), 1)
        except (ValueError, TypeError):
            return
        clamped = min(MAX_AIR_ABSORPTION_DB_PER_KM, max(MIN_AIR_ABSORPTION_DB_PER_KM, val))
        self.air_absorption_db_km = clamped
        self._syncing_distance_controls = True
        try:
            self.wert2_var.set(f"{clamped:.1f}")
        finally:
            self._syncing_distance_controls = False
        self._schedule_distance_refresh()

    def _set_distance_parameters(self, ref_dist_m: float, air_abs_db_km: float):
        self.ref_distance_m = max(0.05, float(ref_dist_m))
        self.air_absorption_db_km = min(
            MAX_AIR_ABSORPTION_DB_PER_KM,
            max(MIN_AIR_ABSORPTION_DB_PER_KM, float(air_abs_db_km)),
        )
        self._syncing_distance_controls = True
        try:
            self.wert1_var.set(f"{self.ref_distance_m:.1f}")
            self.wert1_scale_var.set(min(30.0, max(0.1, self.ref_distance_m)))
            self.wert2_var.set(f"{self.air_absorption_db_km:.1f}")
            self.wert2_scale_var.set(self.air_absorption_db_km)
        finally:
            self._syncing_distance_controls = False
        self._refresh_distance_views()

    def _reset_distance_defaults(self):
        self._set_distance_parameters(DEFAULT_REF_DISTANCE_M, DEFAULT_AIR_ABSORPTION_DB_PER_KM)

    def _load_distance_params_from_settings(self, settings_path: str):
        try:
            with open(settings_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw_d = float(data.get("radar_snr_max_distance", DEFAULT_REF_DISTANCE_M))
            if not math.isfinite(raw_d) or raw_d <= 0:
                raw_d = DEFAULT_REF_DISTANCE_M
            raw_a = float(data.get("radar_air_absorption", DEFAULT_AIR_ABSORPTION_DB_PER_KM))
            if not math.isfinite(raw_a):
                raw_a = DEFAULT_AIR_ABSORPTION_DB_PER_KM
            self._set_distance_parameters(raw_d, raw_a)
        except Exception as exc:
            messagebox.showwarning(
                "Einstellungen lesen",
                f"Konnte Parameter nicht aus settings.json laden:\n{exc}",
            )

    def _schedule_distance_refresh(self):
        if self._pending_refresh_after_id is not None:
            try:
                self.root.after_cancel(self._pending_refresh_after_id)
            except Exception:
                pass
        self._pending_refresh_after_id = self.root.after(15, self._refresh_distance_views)

    def _refresh_distance_views(self):
        self._pending_refresh_after_id = None
        if not self.last_result or not self.last_species:
            return
        self._update_kpi_distances(self.last_result)
        self._update_distribution_table(self.last_result["Häufigkeitsverteilung_SNR"])
        self._update_chart(self.last_species, self.last_result)

    # --- Datenbank- und Arten-Logik ---

    def choose_database(self):
        file_path = filedialog.askopenfilename(
            parent=self.root,
            title="SQLite-Datenbank auswählen",
            initialdir=APP_DIR,
            filetypes=[
                ("SQLite-Datenbank", "*.db *.sqlite *.sqlite3"),
                ("Alle Dateien", "*.*"),
            ],
        )
        if file_path:
            self.load_database(file_path)

    def load_database(self, file_path: str):
        if not os.path.isfile(file_path):
            messagebox.showerror("Fehler", f"Datei wurde nicht gefunden:\n{file_path}")
            return

        try:
            conn = connect_sqlite_readonly(file_path)
            try:
                table, sp_col, snr_col = detect_species_snr_table(conn)
                cur = conn.cursor()
                cur.execute(
                    f'SELECT "{sp_col}", COUNT(*) FROM "{table}" '
                    f'WHERE "{sp_col}" IS NOT NULL AND TRIM("{sp_col}") != "" '
                    f'GROUP BY "{sp_col}"'
                )
                rows = cur.fetchall()
            finally:
                conn.close()
        except Exception as exc:
            messagebox.showerror("Datenbank-Fehler", f"Datenbank konnte nicht gelesen werden:\n{exc}")
            return

        self.db_path = file_path
        self.table_name = table
        self.species_col = sp_col
        self.snr_col = snr_col

        self.species_counts = {str(sp): int(cnt) for sp, cnt in rows}
        self.all_species = sorted(self.species_counts.keys(), key=lambda s: s.lower())
        total_entries = sum(self.species_counts.values())

        db_name = os.path.basename(file_path)
        self.db_status_label.config(
            text=(
                f"Geladen: {db_name}  |  Tabelle: {table}  |  "
                f"{len(self.all_species)} Vogelarten ({total_entries:,} Einträge)".replace(",", ".")
            )
        )

        if not self.all_species:
            self.species_combo.configure(values=[], state="disabled")
            self.species_var.set("")
            self.analyze_btn.configure(state="disabled")
            self._reset_results("Die gewählte Datenbank enthält keine Vogelart-Einträge.")
            return

        self.species_combo.configure(values=self.all_species, state="normal")
        self.analyze_btn.configure(state="normal")

        # Erste Vogelart vorauswählen und direkt auswerten
        self.species_var.set(self.all_species[0])
        self.analyze_selected_species()

    def _on_species_filter_key(self, event):
        """Ermöglicht schnelles Filtern der Vogelarten-Liste beim Tippen in der Combobox."""
        if event.keysym in ("Up", "Down", "Left", "Right", "Return", "Escape", "Tab"):
            return
        typed = self.species_var.get().strip().lower()
        if not typed:
            self.species_combo["values"] = self.all_species
        else:
            filtered = [sp for sp in self.all_species if typed in sp.lower()]
            self.species_combo["values"] = filtered if filtered else self.all_species

    def _resolve_species_input(self, raw_text: str):
        text = raw_text.strip()
        if not text:
            return None
        if text in self.species_counts:
            return text
        lower_map = {sp.lower(): sp for sp in self.all_species}
        return lower_map.get(text.lower())

    @staticmethod
    def _decode_raw_snr(val):
        if val is None:
            return None
        if isinstance(val, bytes):
            try:
                if len(val) == 8:
                    return struct.unpack("d", val)[0]
                if len(val) == 4:
                    return struct.unpack("f", val)[0]
            except Exception:
                return None
            return None
        try:
            return float(val)
        except (ValueError, TypeError):
            return None

    def analyze_selected_species(self, silent_if_empty: bool = False):
        if not self.db_path or not self.table_name:
            if not silent_if_empty:
                messagebox.showinfo("Hinweis", "Bitte zuerst eine Datenbankdatei öffnen.")
            return

        selected = self._resolve_species_input(self.species_var.get())
        if not selected:
            if not silent_if_empty:
                messagebox.showwarning(
                    "Vogelart nicht gefunden",
                    "Bitte eine gültige Vogelart aus der Liste auswählen.",
                )
            return

        self.species_var.set(selected)
        self.species_combo["values"] = self.all_species

        try:
            conn = connect_sqlite_readonly(self.db_path)
            try:
                cur = conn.cursor()
                cur.execute(
                    f'SELECT "{self.snr_col}" FROM "{self.table_name}" WHERE "{self.species_col}" = ?',
                    (selected,),
                )
                raw_rows = cur.fetchall()
            finally:
                conn.close()
        except Exception as exc:
            messagebox.showerror("Abfragefehler", f"Fehler beim Lesen der SNR-Werte:\n{exc}")
            return

        total_species_rows = len(raw_rows)
        valid_snr = []
        null_or_invalid = 0
        excluded_zeros = 0
        exclude_zero = bool(self.exclude_zero_var.get())

        for (val,) in raw_rows:
            f_val = self._decode_raw_snr(val)
            if f_val is None or math.isnan(f_val) or math.isinf(f_val):
                null_or_invalid += 1
                continue
            if exclude_zero and f_val == 0.0:
                excluded_zeros += 1
                continue
            valid_snr.append(f_val)

        snr_array = np.array(valid_snr, dtype=float)
        stats = compute_snr_statistics(snr_array, bin_mode=self.bin_mode_var.get())

        if stats is None:
            note = f"Keine auswertbaren SNR-Werte für '{selected}' gefunden."
            if excluded_zeros > 0:
                note += f" ({excluded_zeros} Einträge mit SNR = 0.0 wurden ausgeschlossen.)"
            self._reset_results(note)
            self.kpi_vars["Anzahl_Vogelart"].set(str(total_species_rows if not exclude_zero else 0))
            return

        self.last_result = stats
        self.last_species = selected
        self.last_total_rows = total_species_rows
        self.copy_btn.configure(state="normal")

        # KPIs aktualisieren
        self.kpi_vars["Anzahl_Vogelart"].set(f"{stats['Anzahl_Vogelart']:,}".replace(",", "."))
        self.kpi_vars["Min_SNR"].set(f"{stats['Min_SNR']:.2f} dB")
        self.kpi_vars["MAX_SNR"].set(f"{stats['MAX_SNR']:.2f} dB")
        self.kpi_vars["Mittelwert_SNR"].set(f"{stats['Mittelwert_SNR']:.2f} dB")
        self.kpi_vars["Standardabweichung_SNR"].set(f"{stats['Standardabweichung_SNR']:.2f} dB")
        self.kpi_vars["Median_SNR"].set(f"{stats['Median_SNR']:.2f} dB")
        self._update_kpi_distances(stats)

        notes = []
        if null_or_invalid > 0:
            notes.append(f"{null_or_invalid} ohne gültigen SNR")
        if excluded_zeros > 0:
            notes.append(f"{excluded_zeros}× SNR=0.0 ausgeschlossen")
        self.info_note_var.set(" | ".join(notes))

        self._update_distribution_table(stats["Häufigkeitsverteilung_SNR"])
        self._update_chart(selected, stats)

    def _update_kpi_distances(self, stats: dict):
        ref_str = f"{self.ref_distance_m:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        abs_str = f"{self.air_absorption_db_km:.1f}".replace(".", ",")
        self.kpi_sub_vars["Anzahl_Vogelart"].set(f"60 dB = {ref_str} m")
        self.kpi_sub_vars["Min_SNR"].set(f"Entf. max: {format_distance_m(self._calc_dist(stats['Min_SNR']))}")
        self.kpi_sub_vars["MAX_SNR"].set(f"Entf. min: {format_distance_m(self._calc_dist(stats['MAX_SNR']))}")
        self.kpi_sub_vars["Mittelwert_SNR"].set(f"Entf.: {format_distance_m(self._calc_dist(stats['Mittelwert_SNR']))}")
        self.kpi_sub_vars["Standardabweichung_SNR"].set(f"Dämpfung: {abs_str} dB/km")
        self.kpi_sub_vars["Median_SNR"].set(f"Entf.: {format_distance_m(self._calc_dist(stats['Median_SNR']))}")

    def _reset_results(self, message: str):
        self.last_result = None
        self._bar_hover_items = []
        self.copy_btn.configure(state="disabled")
        for var in self.kpi_vars.values():
            var.set("—")
        for sub_var in self.kpi_sub_vars.values():
            sub_var.set("")
        self.info_note_var.set("")
        for item in self.dist_tree.get_children():
            self.dist_tree.delete(item)
        if HAS_MATPLOTLIB:
            self._draw_empty_chart(message)

    def _update_distribution_table(self, distribution: list):
        for item in self.dist_tree.get_children():
            self.dist_tree.delete(item)

        max_count = max((row["count"] for row in distribution), default=1)
        max_count = max(max_count, 1)

        for row in distribution:
            d_mid = self._calc_dist(row["center"])
            d_near = self._calc_dist(row["high"])
            d_far = self._calc_dist(row["low"])
            dist_col_str = (
                f"{format_distance_m(d_mid)} "
                f"({format_distance_m(d_near, prefix='')} – {format_distance_m(d_far, prefix='')})"
            )

            bar_blocks = int(round((row["count"] / max_count) * 14)) if row["count"] > 0 else 0
            if row["count"] > 0 and bar_blocks == 0:
                bar_blocks = 1
            bar_str = "█" * bar_blocks
            self.dist_tree.insert(
                "",
                "end",
                values=(
                    row["label"],
                    dist_col_str,
                    f"{row['count']:,}".replace(",", "."),
                    f"{row['percent']:.1f} %",
                    bar_str,
                ),
            )

    def _draw_empty_chart(self, message: str):
        self._bar_hover_items = []
        self._hover_annot = None
        self.ax.clear()
        self.ax.set_facecolor("#f8fafc")
        self.ax.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            fontsize=10,
            color="#64748b",
            transform=self.ax.transAxes,
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for spine in self.ax.spines.values():
            spine.set_color("#e2e8f0")
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _update_chart(self, species_name: str, stats: dict):
        if not HAS_MATPLOTLIB:
            return

        self.ax.clear()
        self.ax.set_facecolor("#f8fafc")
        self._bar_hover_items = []

        edges = stats["bin_edges"]
        counts = stats["hist_counts"]
        distribution = stats["Häufigkeitsverteilung_SNR"]
        widths = np.diff(edges)
        centers = edges[:-1] + widths / 2.0

        bars = self.ax.bar(
            centers,
            counts,
            width=widths * 0.88,
            color="#3b82f6",
            edgecolor="#1d4ed8",
            alpha=0.86,
            label="Anzahl Einträge",
        )

        # Mittelwert und Median inkl. berechneter Entfernung einzeichnen
        mean_val = stats["Mittelwert_SNR"]
        median_val = stats["Median_SNR"]
        mean_dist_str = format_distance_m(self._calc_dist(mean_val))
        median_dist_str = format_distance_m(self._calc_dist(median_val))

        self.ax.axvline(
            mean_val,
            color="#dc2626",
            linestyle="--",
            linewidth=1.8,
            label=f"Mittelwert ({mean_val:.2f} dB | {mean_dist_str})",
        )
        self.ax.axvline(
            median_val,
            color="#16a34a",
            linestyle="-.",
            linewidth=1.8,
            label=f"Median ({median_val:.2f} dB | {median_dist_str})",
        )

        # Entfernungs- und Anzahl-Beschriftung an den einzelnen Balken des Barcharts
        num_bars = len(bars)
        max_h = float(max(counts)) if len(counts) > 0 else 1.0
        max_h = max(max_h, 1.0)

        for idx, (bar, cnt) in enumerate(zip(bars, counts)):
            bucket = distribution[idx]
            d_mid = self._calc_dist(bucket["center"])
            d_near = self._calc_dist(bucket["high"])
            d_far = self._calc_dist(bucket["low"])
            self._bar_hover_items.append((bar, bucket, d_mid, d_near, d_far))

            x_center = bar.get_x() + bar.get_width() / 2.0
            bar_top = bar.get_height()

            if cnt > 0:
                dist_compact = format_distance_m(d_mid, prefix="~", compact=(num_bars > 10))
                if num_bars <= 9:
                    # Wenige breite Balken: Zweizeilig horizontal (Anzahl + Entfernung farblich hervorgehoben)
                    self.ax.text(
                        x_center,
                        bar_top + max_h * 0.015,
                        str(int(cnt)),
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        fontweight="bold",
                        color="#1e293b",
                    )
                    self.ax.text(
                        x_center,
                        bar_top + max_h * 0.072,
                        dist_compact,
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        fontweight="bold",
                        color="#0f766e",
                    )
                elif num_bars <= 22:
                    # Mittlere Balkenanzahl: Anzahl horizontal am Balken, Entfernung vertikal darüber
                    self.ax.text(
                        x_center,
                        bar_top + max_h * 0.012,
                        str(int(cnt)),
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        fontweight="bold",
                        color="#1e293b",
                    )
                    self.ax.text(
                        x_center,
                        bar_top + max_h * 0.068,
                        dist_compact,
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=7.8,
                        fontweight="bold",
                        color="#0f766e",
                    )
                elif num_bars <= 65:
                    # Viele schmale Balken (z. B. 1-dB-Raster): Kompakt vertikal rotiert
                    self.ax.text(
                        x_center,
                        bar_top + max_h * 0.015,
                        f"{int(cnt)} ({dist_compact})",
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=7.0,
                        color="#0f766e",
                        fontweight="bold",
                    )
            elif num_bars <= 18:
                # Auch für leere Klassen (0 Treffer) optional dezent die Entfernung an der Basis anzeigen
                dist_compact = format_distance_m(d_mid, prefix="~", compact=True)
                self.ax.text(
                    x_center,
                    max_h * 0.012,
                    dist_compact,
                    ha="center",
                    va="bottom",
                    rotation=90 if num_bars > 9 else 0,
                    fontsize=7.0,
                    color="#94a3b8",
                )

        if num_bars <= 9:
            self.ax.set_ylim(0, max_h * 1.24)
        else:
            self.ax.set_ylim(0, max_h * 1.34)

        ref_str = f"{self.ref_distance_m:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        abs_str = f"{self.air_absorption_db_km:.1f}".replace(".", ",")
        n_str = f"{stats['Anzahl_Vogelart']:,}".replace(",", ".")
        self.ax.set_title(
            f"{species_name}  (n = {n_str})   |   60 dB = {ref_str} m, Luftdämpfung = {abs_str} dB/km",
            fontsize=10.5,
            fontweight="bold",
            color="#0f172a",
            pad=10,
        )
        self.ax.set_xlabel("SNR (dB)  —  Balkenbeschriftung: Anzahl & geschätzte Entfernung (m)", fontsize=9.2, color="#334155")
        self.ax.set_ylabel("Häufigkeit (Anzahl)", fontsize=9.5, color="#334155")
        self.ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        self.ax.grid(axis="y", linestyle="--", alpha=0.5, color="#cbd5e1")
        for spine in ("top", "right"):
            self.ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            self.ax.spines[spine].set_color("#cbd5e1")

        self.ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

        # Interaktives Hover-Tooltip-Objekt vorbereiten
        self._hover_annot = self.ax.annotate(
            "",
            xy=(0, 0),
            xytext=(12, 14),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.45", fc="#0f172a", ec="#334155", alpha=0.93),
            color="#f8fafc",
            fontsize=8.3,
            zorder=20,
        )
        self._hover_annot.set_visible(False)

        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _on_chart_hover(self, event):
        if not HAS_MATPLOTLIB or self._hover_annot is None or not self._bar_hover_items:
            return
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            if self._hover_annot.get_visible():
                self._hover_annot.set_visible(False)
                self.canvas.draw_idle()
            return

        for bar, bucket, d_mid, d_near, d_far in self._bar_hover_items:
            x0 = bar.get_x()
            x1 = x0 + bar.get_width()
            if x0 <= event.xdata <= x1:
                y_anchor = max(bar.get_height(), 0.0)
                self._hover_annot.xy = (x0 + bar.get_width() / 2.0, y_anchor)
                # Bei Balken auf der rechten Diagrammhälfte Tooltip nach links versetzen
                xlim = self.ax.get_xlim()
                rel_x = (event.xdata - xlim[0]) / max(1e-9, (xlim[1] - xlim[0]))
                self._hover_annot.set_position((-155, 14) if rel_x > 0.68 else (12, 14))

                tooltip_text = (
                    f"SNR: {bucket['label']}\n"
                    f"Anzahl: {bucket['count']} ({bucket['percent']:.1f} %)\n"
                    f"Entfernung (Mitte): {format_distance_m(d_mid)}\n"
                    f"Bereich: {format_distance_m(d_near, prefix='')} – {format_distance_m(d_far, prefix='')}"
                )
                self._hover_annot.set_text(tooltip_text)
                self._hover_annot.set_visible(True)
                self.canvas.draw_idle()
                return

        if self._hover_annot.get_visible():
            self._hover_annot.set_visible(False)
            self.canvas.draw_idle()

    def copy_results_to_clipboard(self):
        if not self.last_result or not self.last_species:
            return

        r = self.last_result
        ref_str = f"{self.ref_distance_m:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        abs_str = f"{self.air_absorption_db_km:.1f}".replace(".", ",")
        lines = [
            f"Datenbank: {self.db_path}",
            f"Vogelart: {self.last_species}",
            f"Entfernungsparameter: Wert1 (60 dB) = {ref_str} m | Wert2 (Luftdämpfung) = {abs_str} dB/km",
            f"Anzahl_Vogelart: {r['Anzahl_Vogelart']}",
            f"Min_SNR: {r['Min_SNR']:.2f} dB (Entf. max: {format_distance_m(self._calc_dist(r['Min_SNR']))})",
            f"MAX_SNR: {r['MAX_SNR']:.2f} dB (Entf. min: {format_distance_m(self._calc_dist(r['MAX_SNR']))})",
            f"Mittelwert_SNR: {r['Mittelwert_SNR']:.2f} dB (Entf.: {format_distance_m(self._calc_dist(r['Mittelwert_SNR']))})",
            f"Standardabweichung_SNR: {r['Standardabweichung_SNR']:.2f} dB",
            f"Median_SNR: {r['Median_SNR']:.2f} dB (Entf.: {format_distance_m(self._calc_dist(r['Median_SNR']))})",
            "Häufigkeitsverteilung_SNR & Entfernungen:",
        ]
        for bucket in r["Häufigkeitsverteilung_SNR"]:
            d_mid = self._calc_dist(bucket["center"])
            d_near = self._calc_dist(bucket["high"])
            d_far = self._calc_dist(bucket["low"])
            lines.append(
                f"  {bucket['label']}: {bucket['count']} ({bucket['percent']:.1f} %) | "
                f"Entf.: {format_distance_m(d_mid)} "
                f"[{format_distance_m(d_near, prefix='')} – {format_distance_m(d_far, prefix='')}]"
            )

        text = "\n".join(lines)
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()
        messagebox.showinfo("Kopiert", "Die Auswertung inkl. Entfernungsberechnungen wurde in die Zwischenablage kopiert.")


def main():
    root = tk.Tk()
    app = SNRAnalyzerGUI(root)
    # Optional: Falls beim Start ein DB-Pfad als Kommandozeilenargument übergeben wurde, direkt laden
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        app.load_database(sys.argv[1])
    root.mainloop()


if __name__ == "__main__":
    main()
