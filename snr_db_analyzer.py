import os
import sys
import math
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


APP_TITLE = "Birds Audio Stats - SNR-Analyse"
APP_VERSION = "V1.0"
APP_DIR = (
    os.path.dirname(os.path.abspath(sys.executable))
    if getattr(sys, "frozen", False)
    else os.path.dirname(os.path.abspath(__file__))
)
DEFAULT_DB_NAME = "birds_audio_stats.db"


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
        is_last = i == len(hist_counts) - 1
        bracket_right = "]" if is_last else ")"
        label = f"[{low:.2f}, {high:.2f}{bracket_right} dB"
        short_label = f"{low:.1f} – {high:.1f}"
        pct = (int(c) / count * 100.0) if count > 0 else 0.0
        distribution.append(
            {
                "low": low,
                "high": high,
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
        self.root.geometry("1120x740")
        self.root.minsize(920, 620)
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
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=25)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_ui(self):
        # Kopfbereich
        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=18, pady=(14, 8))

        title_box = ttk.Frame(header)
        title_box.pack(side="left", fill="x", expand=True)
        ttk.Label(title_box, text="SNR-Datenbank-Analyse nach Vogelart", style="Header.TLabel").pack(anchor="w")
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

        # Steuerleiste: Vogelart + Optionen
        controls_card = tk.Frame(self.root, bg="#ffffff", highlightbackground="#dce1e8", highlightthickness=1)
        controls_card.pack(fill="x", padx=18, pady=(0, 10))

        controls_inner = tk.Frame(controls_card, bg="#ffffff")
        controls_inner.pack(fill="x", padx=14, pady=10)

        tk.Label(
            controls_inner,
            text="Vogelart auswählen / filtern:",
            bg="#ffffff",
            fg="#1f2937",
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left", padx=(0, 8))

        self.species_var = tk.StringVar()
        self.species_combo = ttk.Combobox(
            controls_inner,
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
            controls_inner,
            text="Klassenbreite:",
            bg="#ffffff",
            fg="#374151",
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(4, 6))

        self.bin_mode_var = tk.StringVar(value="Automatisch")
        self.bin_combo = ttk.Combobox(
            controls_inner,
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
            controls_inner,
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
            controls_inner,
            text="Auswerten",
            command=self.analyze_selected_species,
            state="disabled",
        )
        self.analyze_btn.pack(side="left", padx=(0, 8))

        self.copy_btn = ttk.Button(
            controls_inner,
            text="Werte kopieren",
            command=self.copy_results_to_clipboard,
            state="disabled",
        )
        self.copy_btn.pack(side="right")

        # Kennzahlen-Karten (6 Einzelwerte)
        kpi_frame = ttk.Frame(self.root)
        kpi_frame.pack(fill="x", padx=18, pady=(0, 10))
        for col_idx in range(6):
            kpi_frame.columnconfigure(col_idx, weight=1, uniform="kpi")

        self.kpi_vars = {}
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
            ).pack(anchor="w", padx=10, pady=(0, 8))

        # Hauptbereich: Häufigkeitsverteilung_SNR (Diagramm + Tabelle)
        content_pane = tk.PanedWindow(
            self.root,
            orient=tk.HORIZONTAL,
            bg="#f3f5f8",
            sashwidth=6,
            bd=0,
        )
        content_pane.pack(fill="both", expand=True, padx=18, pady=(0, 14))

        # Linke Seite: Histogramm
        chart_card = tk.Frame(content_pane, bg="#ffffff", highlightbackground="#dce1e8", highlightthickness=1)
        chart_header = tk.Frame(chart_card, bg="#ffffff")
        chart_header.pack(fill="x", padx=14, pady=(10, 4))
        tk.Label(
            chart_header,
            text="Häufigkeitsverteilung_SNR (Histogramm)",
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
            self.fig = Figure(figsize=(6.2, 4.2), dpi=100, facecolor="#ffffff")
            self.ax = self.fig.add_subplot(111)
            self.canvas = FigureCanvasTkAgg(self.fig, master=self.chart_container)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
            self._draw_empty_chart("Bitte Datenbank öffnen und eine Vogelart auswählen.")
        else:
            tk.Label(
                self.chart_container,
                text="Matplotlib ist nicht installiert. Die Häufigkeitsverteilung wird rechts als Tabelle angezeigt.",
                bg="#ffffff",
                fg="#6b7280",
                font=("Segoe UI", 10),
                wraplength=420,
            ).pack(expand=True)

        # Rechte Seite: Tabelle Häufigkeitsverteilung_SNR
        table_card = tk.Frame(content_pane, bg="#ffffff", highlightbackground="#dce1e8", highlightthickness=1)
        table_header = tk.Frame(table_card, bg="#ffffff")
        table_header.pack(fill="x", padx=14, pady=(10, 6))
        tk.Label(
            table_header,
            text="Häufigkeitsverteilung_SNR (Tabelle)",
            bg="#ffffff",
            fg="#111827",
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left")

        tree_frame = tk.Frame(table_card, bg="#ffffff")
        tree_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        columns = ("range", "count", "percent", "bar")
        self.dist_tree = ttk.Treeview(tree_frame, columns=columns, show="headings", selectmode="browse")
        self.dist_tree.heading("range", text="SNR-Bereich (dB)")
        self.dist_tree.heading("count", text="Anzahl")
        self.dist_tree.heading("percent", text="Anteil")
        self.dist_tree.heading("bar", text="Verteilung")

        self.dist_tree.column("range", width=145, anchor="w")
        self.dist_tree.column("count", width=70, anchor="e")
        self.dist_tree.column("percent", width=75, anchor="e")
        self.dist_tree.column("bar", width=110, anchor="w")

        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.dist_tree.yview)
        self.dist_tree.configure(yscrollcommand=scrollbar.set)
        self.dist_tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        content_pane.add(chart_card, minsize=460, stretch="always")
        content_pane.add(table_card, minsize=380)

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
            if val is None:
                null_or_invalid += 1
                continue
            try:
                f_val = float(val)
                if math.isnan(f_val) or math.isinf(f_val):
                    null_or_invalid += 1
                    continue
                if exclude_zero and f_val == 0.0:
                    excluded_zeros += 1
                    continue
                valid_snr.append(f_val)
            except (ValueError, TypeError):
                null_or_invalid += 1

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

        notes = []
        if null_or_invalid > 0:
            notes.append(f"{null_or_invalid} ohne gültigen SNR")
        if excluded_zeros > 0:
            notes.append(f"{excluded_zeros}× SNR=0.0 ausgeschlossen")
        self.info_note_var.set(" | ".join(notes))

        self._update_distribution_table(stats["Häufigkeitsverteilung_SNR"])
        self._update_chart(selected, stats)

    def _reset_results(self, message: str):
        self.last_result = None
        self.copy_btn.configure(state="disabled")
        for var in self.kpi_vars.values():
            var.set("—")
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
            bar_blocks = int(round((row["count"] / max_count) * 14)) if row["count"] > 0 else 0
            if row["count"] > 0 and bar_blocks == 0:
                bar_blocks = 1
            bar_str = "█" * bar_blocks
            self.dist_tree.insert(
                "",
                "end",
                values=(
                    row["label"],
                    f"{row['count']:,}".replace(",", "."),
                    f"{row['percent']:.1f} %",
                    bar_str,
                ),
            )

    def _draw_empty_chart(self, message: str):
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

        edges = stats["bin_edges"]
        counts = stats["hist_counts"]
        widths = np.diff(edges)
        centers = edges[:-1] + widths / 2.0

        bars = self.ax.bar(
            centers,
            counts,
            width=widths * 0.9,
            color="#3b82f6",
            edgecolor="#1d4ed8",
            alpha=0.85,
            label="Anzahl Einträge",
        )

        # Mittelwert und Median einzeichnen
        mean_val = stats["Mittelwert_SNR"]
        median_val = stats["Median_SNR"]
        self.ax.axvline(
            mean_val,
            color="#dc2626",
            linestyle="--",
            linewidth=1.8,
            label=f"Mittelwert_SNR ({mean_val:.2f} dB)",
        )
        self.ax.axvline(
            median_val,
            color="#16a34a",
            linestyle="-.",
            linewidth=1.8,
            label=f"Median_SNR ({median_val:.2f} dB)",
        )

        # Balkenbeschriftung bei überschaubarer Klassenanzahl
        if len(bars) <= 25:
            max_h = max(counts) if len(counts) > 0 else 1
            for bar, cnt in zip(bars, counts):
                if cnt > 0:
                    self.ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        bar.get_height() + max_h * 0.015,
                        str(int(cnt)),
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color="#1e293b",
                    )
            self.ax.set_ylim(0, max(1, max_h * 1.14))

        self.ax.set_title(
            f"{species_name}  (n = {stats['Anzahl_Vogelart']:,})".replace(",", "."),
            fontsize=11,
            fontweight="bold",
            color="#0f172a",
            pad=10,
        )
        self.ax.set_xlabel("SNR (dB)", fontsize=9.5, color="#334155")
        self.ax.set_ylabel("Häufigkeit (Anzahl)", fontsize=9.5, color="#334155")
        self.ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        self.ax.grid(axis="y", linestyle="--", alpha=0.5, color="#cbd5e1")
        for spine in ("top", "right"):
            self.ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            self.ax.spines[spine].set_color("#cbd5e1")

        self.ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def copy_results_to_clipboard(self):
        if not self.last_result or not self.last_species:
            return

        r = self.last_result
        lines = [
            f"Datenbank: {self.db_path}",
            f"Vogelart: {self.last_species}",
            f"Anzahl_Vogelart: {r['Anzahl_Vogelart']}",
            f"Min_SNR: {r['Min_SNR']:.2f} dB",
            f"MAX_SNR: {r['MAX_SNR']:.2f} dB",
            f"Mittelwert_SNR: {r['Mittelwert_SNR']:.2f} dB",
            f"Standardabweichung_SNR: {r['Standardabweichung_SNR']:.2f} dB",
            f"Median_SNR: {r['Median_SNR']:.2f} dB",
            "Häufigkeitsverteilung_SNR:",
        ]
        for bucket in r["Häufigkeitsverteilung_SNR"]:
            lines.append(
                f"  {bucket['label']}: {bucket['count']} ({bucket['percent']:.1f} %)"
            )

        text = "\n".join(lines)
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()
        messagebox.showinfo("Kopiert", "Die Auswertung wurde in die Zwischenablage kopiert.")


def main():
    root = tk.Tk()
    app = SNRAnalyzerGUI(root)
    # Optional: Falls beim Start ein DB-Pfad als Kommandozeilenargument übergeben wurde, direkt laden
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        app.load_database(sys.argv[1])
    root.mainloop()


if __name__ == "__main__":
    main()
