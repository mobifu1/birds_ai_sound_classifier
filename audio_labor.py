# -*- coding: utf-8 -*-
"""
Vogel-Audio-Labor (Eigenständige Desktop-App)
=============================================
Analysiert Vogelstimmen aus Büchern, dem Internet oder Live-Mikrofonaufnahmen
komplett unabhängig von einer BirdNET-Klassifizierung.

Erzeugt exakt im Stil von birds_ai_sound_classifier.py:
  1. Mel-Spektrogramm (bis 20 kHz, inkl. interaktiver 2-Punkt-Messung für Hz & Δt)
  2. Amplitudenspektrum (Wellenform in dB, zeitsynchron zum Spektrogramm)
  3. Fourier-Analyse (normiert 0–100 %, automatische Top-5-Frequenzpeaks)

Berührt weder Datenbank noch Einstellungen oder Prozesse des Hauptsystems.
"""

import os
import re
import sys

# Schutz für Start ohne Konsole (pythonw.exe / .pyw unter Windows)
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")
import time
import wave
import math
import queue
import tempfile
import datetime
import threading
from collections import deque

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from scipy import signal
from scipy.signal import find_peaks
import soundfile as sf
import pyaudio
import winsound

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap
from matplotlib.widgets import SpanSelector
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# Librosa wird nach dem Öffnen des Fensters geladen, damit die GUI sofort erscheint
librosa = None
librosa_display = None

APP_TITLE = "Vogel-Audio-Labor – Spektrogramm & Fourier-Analyse"
APP_VERSION = "V1.0"
DEFAULT_RATE = 48000
CHUNK_SIZE = 1024
MAX_RECORD_SECONDS = 180
PRE_ROLL_SECONDS = 0.35

APP_DIR = (
    os.path.dirname(os.path.abspath(sys.executable))
    if getattr(sys, "frozen", False)
    else os.path.dirname(os.path.abspath(__file__))
)
EXPORT_DIR = os.path.join(APP_DIR, "audio_labor_export")


# ==============================================================================
# HILFSFUNKTIONEN FÜR AUDIO-ANALYSE & EXPORT (KOMPATIBEL ZUM HAUPTSYSTEM)
# ==============================================================================

def calculate_snr_db(y_float, sr):
    """Berechnet das Ereignis-SNR (95. Perzentil der 100-ms-Fenster gegen 10. Perzentil Grundrauschen) analog zum Hauptsystem."""
    if y_float is None or len(y_float) == 0:
        return 0.0
    peak = float(np.max(np.abs(y_float)))
    if peak <= 1e-9:
        return 0.0
    scaled = y_float.astype(np.float32) * 32767.0
    window_size = max(1, int(sr // 10))
    windows = [scaled[i:i + window_size] for i in range(0, len(scaled), window_size)]
    rms_windows = [float(np.sqrt(np.mean(np.square(w)))) for w in windows if len(w) > 0]
    if rms_windows:
        rms_signal = float(np.percentile(rms_windows, 95))
        noise_floor = max(float(np.percentile(rms_windows, 10)), 1.0)
    else:
        rms_signal = float(np.sqrt(np.mean(np.square(scaled))))
        noise_floor = 1.0
    if rms_signal <= 0.0:
        return 0.0
    return max(0.0, float(20.0 * np.log10(rms_signal / noise_floor)))


def compute_fourier_spectrum(y_seg, sr):
    """
    Berechnet das normierte Fourier-Spektrum (0–100 %) und die Top-5-Frequenzpeaks
    mit mindestens 100 Hz Abstand – exakt wie in birds_ai_sound_classifier.py.
    """
    if y_seg is None or len(y_seg) == 0:
        y_centered = np.zeros(1024, dtype=np.float32)
    else:
        y_centered = y_seg.astype(np.float64) - float(np.mean(y_seg))

    if len(y_centered) < 16:
        y_centered = np.pad(y_centered, (0, 16 - len(y_centered)))

    window = np.hanning(len(y_centered))
    fft_vals = np.fft.rfft(y_centered * window)
    freqs = np.fft.rfftfreq(len(y_centered), d=1.0 / float(sr))
    magnitudes = np.abs(fft_vals)

    nyquist = float(sr) / 2.0
    fmax_limit = min(20000.0, nyquist)
    valid_mask = (freqs >= 80.0) & (freqs <= fmax_limit)
    if not np.any(valid_mask):
        valid_mask = freqs <= fmax_limit

    max_mag = float(np.max(magnitudes[valid_mask])) if np.any(valid_mask) else 0.0
    if max_mag > 0:
        norm_mag = (magnitudes / max_mag) * 100.0
    else:
        norm_mag = np.zeros_like(magnitudes)

    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    min_dist_bins = max(1, int(round(100.0 / df)))

    search_mag = np.where(valid_mask, norm_mag, 0.0)
    peaks, _ = find_peaks(search_mag, distance=min_dist_bins)
    top_peaks_idx = sorted(peaks, key=lambda idx: search_mag[idx], reverse=True)[:5]

    if len(top_peaks_idx) < 5:
        sorted_all = np.argsort(search_mag)[::-1]
        for idx in sorted_all:
            if search_mag[idx] <= 0:
                break
            if all(abs(int(idx) - int(p)) >= min_dist_bins for p in top_peaks_idx):
                top_peaks_idx.append(int(idx))
                if len(top_peaks_idx) == 5:
                    break

    max_peak_freq = max((float(freqs[p]) for p in top_peaks_idx), default=8000.0)
    plot_fmax = min(
        fmax_limit,
        max(10000.0, float(np.ceil((max_peak_freq + 1000.0) / 1000.0) * 1000.0))
    )
    if plot_fmax <= 0:
        plot_fmax = fmax_limit if fmax_limit > 0 else 10000.0

    plot_mask = freqs <= plot_fmax
    freqs_plot = freqs[plot_mask]
    mag_plot = norm_mag[plot_mask]

    top_peaks = [
        (rank, float(freqs[p_idx]), float(norm_mag[p_idx]))
        for rank, p_idx in enumerate(top_peaks_idx, start=1)
    ]

    return {
        "freqs_plot": freqs_plot,
        "mag_plot": mag_plot,
        "top_peaks": top_peaks,
        "plot_fmax": plot_fmax,
    }


def draw_fourier_on_axes(ax, fourier_data, title_text, dark_theme=False):
    """Zeichnet die Fourier-Analyse inklusive Top-5-Annotierungen auf ein Matplotlib-Axes."""
    freqs_plot = fourier_data["freqs_plot"]
    mag_plot = fourier_data["mag_plot"]
    top_peaks = fourier_data["top_peaks"]
    plot_fmax = fourier_data["plot_fmax"]

    line_color = "#42a5f5" if dark_theme else "#1565c0"
    fill_color = "#42a5f5"
    ax.plot(freqs_plot, mag_plot, color=line_color, linewidth=0.95, alpha=0.9, zorder=2)
    ax.fill_between(freqs_plot, mag_plot, color=fill_color, alpha=0.25, zorder=1)

    marker_colors = ["#ef5350", "#ffa726", "#66bb6a", "#ab47bc", "#26a69a"] if dark_theme else [
        "#d32f2f", "#f57c00", "#388e3c", "#7b1fa2", "#00796b"
    ]
    box_bg = "#1e272c" if dark_theme else "white"

    for rank, pfreq, pval in top_peaks:
        color = marker_colors[(rank - 1) % len(marker_colors)]
        ax.vlines(pfreq, 0, pval, color=color, linestyle="--", linewidth=0.9, alpha=0.8, zorder=3)
        ax.plot(
            pfreq, pval,
            marker="o", color=color, markersize=6,
            markeredgecolor="white", markeredgewidth=1.0, zorder=5,
            label=f"#{rank}: {pfreq:.1f} Hz ({pval:.1f}%)"
        )
        y_offset = 4.0 if (rank % 2 == 1) else 9.5
        ax.annotate(
            f"#{rank}: {pfreq:.0f} Hz",
            xy=(pfreq, pval),
            xytext=(pfreq, min(113.0, pval + y_offset)),
            ha="center", va="bottom",
            fontsize=8, fontweight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.2", facecolor=box_bg, edgecolor=color, alpha=0.88),
            arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
            zorder=6
        )

    title_col = "#81d4fa" if dark_theme else "black"
    label_col = "#eceff1" if dark_theme else "black"
    ax.set_xlim(0, plot_fmax)
    ax.set_ylim(0, 118)
    ax.set_title(title_text, fontsize=10, fontweight="bold", color=title_col)
    ax.set_xlabel("Frequenz (Hz)", color=label_col)
    ax.set_ylabel("Signalstärke (%)", color=label_col)
    ax.grid(True, linestyle="--", alpha=0.35)
    if top_peaks:
        leg = ax.legend(
            loc="upper right", fontsize=8, framealpha=0.9,
            title="Top 5 Frequenzen", title_fontsize=8
        )
        if dark_theme and leg:
            leg.get_frame().set_facecolor("#263238")
            leg.get_frame().set_edgecolor("#546e7a")
            leg.get_title().set_color("white")
            for txt in leg.get_texts():
                txt.set_color("white")


def save_publication_exports(y_data, sr, base_filepath, display_name):
    """
    Speichert WAV, Spektrogramm-PNG, Fourieranalyse-PNG und Amplitudenspektrum-PNG
    im exakt gleichen 8x4 / 8x2.5 Layout wie birds_ai_sound_classifier.py.
    """
    wav_path = f"{base_filepath}.wav"
    spec_path = f"{base_filepath}_Spektrogramm.png"
    fourier_path = f"{base_filepath}_Fourieranalyse.png"
    wave_path = f"{base_filepath}_Amplitudenspektrum.png"

    # 1. WAV speichern (16-Bit PCM)
    y_clipped = np.clip(y_data, -1.0, 1.0)
    sf.write(wav_path, y_clipped, sr, subtype="PCM_16")

    fmax_spec = min(20000.0, float(sr) / 2.0)

    # 2. Mel-Spektrogramm speichern
    fig_s = Figure(figsize=(8, 4), dpi=120, facecolor="white")
    FigureCanvasAgg(fig_s)
    ax_s = fig_s.add_axes([0.12, 0.15, 0.75, 0.75])
    S = librosa.feature.melspectrogram(y=y_clipped, sr=sr, n_mels=128, fmax=fmax_spec)
    S_dB = librosa.power_to_db(S, ref=np.max)
    img = librosa_display.specshow(S_dB, x_axis="time", y_axis="mel", sr=sr, fmax=fmax_spec, ax=ax_s)
    ax_s.set_title(f"Spectrogram: {display_name}")
    cax_s = fig_s.add_axes([0.88, 0.15, 0.02, 0.75])
    fig_s.colorbar(img, cax=cax_s, format="%+2.0f dB")
    fig_s.savefig(spec_path, format="png")

    # 3. Fourier-Analyse speichern
    fourier_data = compute_fourier_spectrum(y_clipped, sr)
    fig_f = Figure(figsize=(8, 4), dpi=120, facecolor="white")
    FigureCanvasAgg(fig_f)
    ax_f = fig_f.add_axes([0.12, 0.15, 0.75, 0.75])
    draw_fourier_on_axes(ax_f, fourier_data, f"Fourier Analyse: {display_name}", dark_theme=False)
    fig_f.savefig(fourier_path, format="png")

    # 4. Amplitudenspektrum speichern
    fig_w = Figure(figsize=(8, 2.5), dpi=120, facecolor="white")
    FigureCanvasAgg(fig_w)
    ax_w = fig_w.add_axes([0.12, 0.25, 0.75, 0.65])
    librosa_display.waveshow(y_clipped, sr=sr, ax=ax_w, color="b")
    ax_w.set_title(f"Amplitudenspektrum: {display_name}")
    ax_w.set_ylabel("Amplitude (dB)")
    ax_w.set_xlabel("Zeit (s)")

    def lin_to_db(x, pos):
        val = abs(x)
        if val < 1e-10:
            return "-inf"
        return f"{20.0 * np.log10(val):.0f}"

    ax_w.yaxis.set_major_formatter(ticker.FuncFormatter(lin_to_db))
    duration = len(y_clipped) / float(sr) if sr else 0.0
    ax_w.set_xlim(0, max(0.01, duration))
    fig_w.savefig(wave_path, format="png")

    return wav_path, spec_path, fourier_path, wave_path


# ==============================================================================
# AKUSTISCHE ÄHNLICHKEITSANALYSE (COSINE SIMILARITY & SUBSEQUENCE-DTW)
# ==============================================================================

SIMILARITY_SR = 48000
SIMILARITY_FMAX = 20000.0
SIMILARITY_N_FFT = 2048
SIMILARITY_HOP_LENGTH = 512
SIMILARITY_N_MELS = 128

SIMILARITY_SCALE = [
    (95.0, "Sehr hohe Ähnlichkeit", "Nahezu identische Rufstruktur", "#4caf50"),
    (85.0, "Hohe Ähnlichkeit", "Sehr gute Übereinstimmung", "#8bc34a"),
    (70.0, "Mittlere Ähnlichkeit", "Deutliche Gemeinsamkeiten", "#ffeb3b"),
    (50.0, "Geringe Ähnlichkeit", "Erhebliche Unterschiede", "#fb8c00"),
    (0.0, "Sehr geringe Ähnlichkeit", "Keine überzeugende Übereinstimmung", "#e53935"),
]


def classify_similarity_score(score):
    """Ordnet einen Ähnlichkeitsindex (0–100) der Bewertungsskala zu."""
    for threshold, rating, interpretation, color in SIMILARITY_SCALE:
        if score >= threshold:
            return rating, interpretation, color
    return SIMILARITY_SCALE[-1][1], SIMILARITY_SCALE[-1][2], SIMILARITY_SCALE[-1][3]


def prepare_audio_for_similarity(y_data, orig_sr, target_sr=SIMILARITY_SR):
    """
    Vereinheitlicht Abtastrate (48 kHz), Kanäle (Mono) und Lautstärke (Peak-Normalisierung).
    """
    y = np.asarray(y_data, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1 if y.shape[1] < y.shape[0] else 0).astype(np.float32)

    if int(orig_sr) != int(target_sr) and len(y) > 0:
        y = librosa.resample(y, orig_sr=int(orig_sr), target_sr=int(target_sr)).astype(np.float32)

    peak = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
    if peak > 1e-8:
        y = (y / peak).astype(np.float32)

    if len(y) < SIMILARITY_N_FFT:
        y = np.pad(y, (0, SIMILARITY_N_FFT - len(y))).astype(np.float32)

    return y


def _cosine_distance_matrix(X, Y):
    """
    Berechnet die paarweise Cosine-Distanz-Matrix zwischen Spalten von X (D x Tx)
    und Spalten von Y (D x Ty) ohne scikit-learn und sicher gegen Nullvektoren.
    """
    X_norm = np.linalg.norm(X, axis=0, keepdims=True)
    Y_norm = np.linalg.norm(Y, axis=0, keepdims=True)
    X_unit = np.divide(X, X_norm, out=np.zeros_like(X, dtype=np.float64), where=X_norm > 1e-12)
    Y_unit = np.divide(Y, Y_norm, out=np.zeros_like(Y, dtype=np.float64), where=Y_norm > 1e-12)

    sim = X_unit.T @ Y_unit
    dist = np.clip(1.0 - sim, 0.0, 2.0)

    # Wenn genau einer von beiden Vektoren stumm ist, maximale Distanz (1.0 bei >=0);
    # wenn beide stumm sind, Distanz 0.0.
    zero_x = (X_norm[0] <= 1e-12)[:, None]
    zero_y = (Y_norm[0] <= 1e-12)[None, :]
    dist = np.where(zero_x & zero_y, 0.0, np.where(zero_x ^ zero_y, 1.0, dist))
    return dist


def _slice_audio_range(y_data, sr, time_range):
    """Schneidet ein Audiosignal auf den angegebenen Zeitbereich (t0, t1) in Sekunden zu."""
    y = np.asarray(y_data, dtype=np.float32)
    if time_range is None or len(y) == 0:
        return y, None
    dur = len(y) / float(sr)
    t0 = max(0.0, min(dur, float(min(time_range))))
    t1 = max(0.0, min(dur, float(max(time_range))))
    if t1 - t0 < 0.01:
        return y, None
    i0 = int(round(t0 * float(sr)))
    i1 = int(round(t1 * float(sr)))
    i0 = max(0, min(len(y) - 1, i0))
    i1 = max(i0 + 1, min(len(y), i1))
    return y[i0:i1], (i0 / float(sr), i1 / float(sr))


def _compute_full_mel_db(y_raw, sr):
    """Berechnet das vollständige Mel-Spektrogramm (dB) für die Anzeige im Vergleichsfenster."""
    y_full = prepare_audio_for_similarity(y_raw, sr, SIMILARITY_SR)
    fmax = min(SIMILARITY_FMAX, SIMILARITY_SR / 2.0)
    S = librosa.feature.melspectrogram(
        y=y_full, sr=SIMILARITY_SR, n_fft=SIMILARITY_N_FFT,
        hop_length=SIMILARITY_HOP_LENGTH, n_mels=SIMILARITY_N_MELS, fmax=fmax,
    )
    S_dB = librosa.power_to_db(S, ref=np.max)
    dur_full = len(y_raw) / float(sr) if len(y_raw) > 0 and sr > 0 else len(y_full) / float(SIMILARITY_SR)
    return S_dB, dur_full, fmax


def compute_audio_similarity(y_a_raw, sr_a, y_b_raw, sr_b, range_a=None, range_b=None, full_specs=None):
    """
    Führt die 1:1-Ähnlichkeitsanalyse mittels Cosine Similarity (CS) und
    Subsequence-DTW (mit Cosine Distance) auf wurzelkomprimierten Amplituden-Mel-
    Spektrogrammen samt Zeit-Ableitung (Delta-Mel) bei 48 kHz durch.
    Optional können Zeitbereiche range_a / range_b = (t0, t1) übergeben werden.
    """
    if full_specs is not None:
        S_a_dB, dur_a_full, S_b_dB, dur_b_full, fmax = full_specs
    else:
        S_a_dB, dur_a_full, fmax = _compute_full_mel_db(y_a_raw, sr_a)
        S_b_dB, dur_b_full, _ = _compute_full_mel_db(y_b_raw, sr_b)

    y_a_seg, norm_range_a = _slice_audio_range(y_a_raw, sr_a, range_a)
    y_b_seg, norm_range_b = _slice_audio_range(y_b_raw, sr_b, range_b)

    y_a = prepare_audio_for_similarity(y_a_seg, sr_a, SIMILARITY_SR)
    y_b = prepare_audio_for_similarity(y_b_seg, sr_b, SIMILARITY_SR)

    S_a = librosa.feature.melspectrogram(
        y=y_a, sr=SIMILARITY_SR, n_fft=SIMILARITY_N_FFT,
        hop_length=SIMILARITY_HOP_LENGTH, n_mels=SIMILARITY_N_MELS, fmax=fmax,
    )
    S_b = librosa.feature.melspectrogram(
        y=y_b, sr=SIMILARITY_SR, n_fft=SIMILARITY_N_FFT,
        hop_length=SIMILARITY_HOP_LENGTH, n_mels=SIMILARITY_N_MELS, fmax=fmax,
    )

    # Wurzelkomprimiertes Amplituden-Mel-Spektrum ohne +80-dB-Grundsockel:
    # Leises Rauschen liegt nahe 0 statt bei ~0,2, wodurch die Cosine-Metrik
    # nicht durch einen positiven Gleichanteil künstlich auf >90 % gehoben wird.
    max_sa = max(float(np.max(S_a)), 1e-12)
    max_sb = max(float(np.max(S_b)), 1e-12)
    feat_a = np.sqrt(np.maximum(S_a, 0.0) / max_sa)
    feat_b = np.sqrt(np.maximum(S_b, 0.0) / max_sb)

    # Zeitliche Dynamik (Delta-Mel) zur Unterscheidung gehaltener Töne vs. scharfer Impulse
    delta_a = np.diff(feat_a, axis=1, prepend=feat_a[:, :1])
    delta_b = np.diff(feat_b, axis=1, prepend=feat_b[:, :1])

    # 1. Cosine Similarity auf zeitlich aggregierten Spektral- & Dynamikvektoren
    vec_a = np.concatenate([
        np.mean(feat_a, axis=1), np.std(feat_a, axis=1), np.mean(np.abs(delta_a), axis=1)
    ])
    vec_b = np.concatenate([
        np.mean(feat_b, axis=1), np.std(feat_b, axis=1), np.mean(np.abs(delta_b), axis=1)
    ])
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    cos_sim = float(np.dot(vec_a, vec_b) / denom) if denom > 1e-12 else 0.0
    score_cs = float(np.clip(cos_sim * 100.0, 0.0, 100.0))

    # 2. Subsequence-DTW auf [Amplituden-Mel; Delta-Mel] (kürzere Sequenz in längerer)
    seq_a = np.vstack([feat_a, delta_a])
    seq_b = np.vstack([feat_b, delta_b])
    energy_a = np.linalg.norm(feat_a, axis=0)
    energy_b = np.linalg.norm(feat_b, axis=0)

    if seq_a.shape[1] <= seq_b.shape[1]:
        C = _cosine_distance_matrix(seq_a, seq_b)
        _D, wp = librosa.sequence.dtw(C=C, subseq=True)
        match_target = "B"
        e_short, e_long = energy_a, energy_b
        j_start = int(wp[-1, 1])
        j_end = int(wp[0, 1])
    else:
        C = _cosine_distance_matrix(seq_b, seq_a)
        _D, wp = librosa.sequence.dtw(C=C, subseq=True)
        match_target = "A"
        e_short, e_long = energy_b, energy_a
        j_start = int(wp[-1, 1])
        j_end = int(wp[0, 1])

    path_dists = C[wp[:, 0], wp[:, 1]]
    if len(path_dists) > 0:
        # Energiegewichtetes Mittel entlang des DTW-Pfads, damit Stille-Frames
        # vor/nach einem kurzen Ruf das Ergebnis nicht künstlich anheben.
        path_weights = np.maximum(e_short[wp[:, 0]], e_long[wp[:, 1]]) + 1e-6
        mean_dtw_dist = float(np.sum(path_dists * path_weights) / np.sum(path_weights))
    else:
        mean_dtw_dist = 1.0
    score_dtw = float(np.clip((1.0 - mean_dtw_dist) * 100.0, 0.0, 100.0))

    # 3. Kombinierter Ähnlichkeitsindex (40 % CS + 60 % DTW)
    score_total = float(np.clip(0.4 * score_cs + 0.6 * score_dtw, 0.0, 100.0))
    rating, interpretation, color = classify_similarity_score(score_total)

    frame_dt = float(SIMILARITY_HOP_LENGTH) / float(SIMILARITY_SR)
    dur_a = len(y_a) / float(SIMILARITY_SR)
    dur_b = len(y_b) / float(SIMILARITY_SR)
    host_dur = dur_b if match_target == "B" else dur_a
    host_offset = norm_range_b[0] if (match_target == "B" and norm_range_b is not None) else (
        norm_range_a[0] if (match_target == "A" and norm_range_a is not None) else 0.0
    )
    match_t0 = host_offset + max(0.0, min(host_dur, j_start * frame_dt))
    match_t1 = host_offset + max(0.0, min(host_dur, (j_end + 1) * frame_dt))
    if match_t1 < match_t0:
        match_t1 = match_t0

    return {
        "score_cs": score_cs,
        "score_dtw": score_dtw,
        "score_total": score_total,
        "rating": rating,
        "interpretation": interpretation,
        "color": color,
        "match_target": match_target,
        "match_t0": match_t0,
        "match_t1": match_t1,
        "dur_a": dur_a,
        "dur_b": dur_b,
        "dur_a_full": dur_a_full,
        "dur_b_full": dur_b_full,
        "range_a": norm_range_a,
        "range_b": norm_range_b,
        "S_a_dB": S_a_dB,
        "S_b_dB": S_b_dB,
        "sr": SIMILARITY_SR,
        "fmax": fmax,
    }


# ==============================================================================
# HAUPTANWENDUNG (GUI)
# ==============================================================================

class VogelAudioLaborApp:
    BG_MAIN = "#182024"
    BG_PANEL = "#263238"
    BG_INPUT = "#37474f"
    FG_TEXT = "#eceff1"
    FG_MUTED = "#b0bec5"
    ACCENT_CYAN = "#81d4fa"
    ACCENT_GREEN = "#4caf50"
    ACCENT_RED = "#e53935"
    ACCENT_ORANGE = "#fb8c00"
    ACCENT_BLUE = "#0288d1"

    def __init__(self, root):
        self.root = root
        self.root.title(f"{APP_TITLE} ({APP_VERSION})")
        self.root.geometry("1340x920")
        self.root.minsize(1020, 720)
        self.root.configure(bg=self.BG_MAIN)

        icon_path = os.path.join(APP_DIR, "static", "feather.ico")
        if os.path.exists(icon_path):
            try:
                self.root.iconbitmap(icon_path)
            except Exception:
                pass

        # Audio-Zustand
        self.raw_y = None           # Ungefiltertes Original-Audio (float32, -1..1)
        self.undo_crop_y = None     # Backup vor Zuschneiden
        self.proc_y = None          # Gefiltertes Audio für Anzeige/Export
        self.sr = DEFAULT_RATE
        self.source_label = "Keine Aufnahme"

        # Auswahlfenster [t_start, t_end] in Sekunden (None = gesamte Aufnahme)
        self.selection_range = None

        # Aufnahme-Threads & Flags
        self.is_recording = False
        self.is_monitoring_level = False
        self.record_stop_event = threading.Event()
        self.record_thread = None
        self.ui_queue = queue.Queue()

        # Wiedergabe-Zustand
        self.is_playing = False
        self.play_start_perf = 0.0
        self.play_offset_sec = 0.0
        self.play_duration_sec = 0.0
        self.temp_play_wav = os.path.join(tempfile.gettempdir(), "audio_labor_preview.wav")
        self.playhead_lines = []

        # Librosa-Ladezustand
        self.librosa_ready = threading.Event()
        self.librosa_error = None

        # Mess-Zustand (2-Punkt-Klick im Spektrogramm)
        self.measure_click_state = 0
        self.measure_p1 = None  # (time_s, freq_hz)
        self.measure_p2 = None
        self.measure_artists = []

        # Matplotlib Referenzen
        self.ax_spec = None
        self.ax_wave = None
        self.ax_fourier = None
        self.span_selector = None

        # Mikrofonliste
        self.mic_devices = []

        self._configure_styles()
        self._build_ui()
        self._refresh_microphones()
        self._draw_placeholder_figure("Audio-Engine wird geladen – einen kleinen Moment...")

        # Hintergrund-Start für Librosa & UI-Queue-Polling
        threading.Thread(target=self._warmup_librosa, daemon=True).start()
        self.root.after(40, self._process_ui_queue)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # --------------------------------------------------------------------------
    # INITIALISIERUNG & STYLING
    # --------------------------------------------------------------------------

    def _warmup_librosa(self):
        global librosa, librosa_display
        try:
            import librosa as _lr
            import librosa.display as _lrd
            # Kurzer Dummy-Aufruf, damit Numba/Mel-Filterbank direkt initialisiert ist
            dummy = np.zeros(4096, dtype=np.float32)
            _S = _lr.feature.melspectrogram(y=dummy, sr=DEFAULT_RATE, n_mels=128, fmax=20000)
            _ = _lr.power_to_db(_S, ref=np.max)
            librosa = _lr
            librosa_display = _lrd
            self.librosa_ready.set()
            self.ui_queue.put(("librosa_ready", None))
        except Exception as e:
            self.librosa_error = str(e)
            self.librosa_ready.set()
            self.ui_queue.put(("librosa_error", str(e)))

    def _configure_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Dark.TCombobox", fieldbackground=self.BG_INPUT, background=self.BG_INPUT, foreground="white")

    def _make_btn(self, parent, text, command, bg=None, fg="white", width=None, font_bold=True):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg or self.BG_INPUT,
            fg=fg,
            activebackground=bg or "#455a64",
            activeforeground="white",
            relief="flat",
            bd=0,
            padx=10,
            pady=6,
            cursor="hand2",
            font=("Segoe UI", 9, "bold" if font_bold else "normal"),
        )
        if width:
            btn.configure(width=width)
        return btn

    def _build_ui(self):
        # ================= 1. OBERE STEUERLEISTE (AUFNAHME & MIKROFON) =================
        top_panel = tk.Frame(self.root, bg=self.BG_PANEL, padx=12, pady=8, highlightbackground="#37474f", highlightthickness=1)
        top_panel.pack(fill="x", padx=10, pady=(8, 4))

        # Zeile 1: Titel + Mikrofon + Live-Pegel + Datei öffnen
        row1 = tk.Frame(top_panel, bg=self.BG_PANEL)
        row1.pack(fill="x", pady=(0, 6))

        tk.Label(
            row1, text="🦉 Vogel-Audio-Labor", bg=self.BG_PANEL, fg=self.ACCENT_CYAN,
            font=("Segoe UI", 13, "bold")
        ).pack(side="left", padx=(0, 14))

        tk.Label(row1, text="Mikrofon:", bg=self.BG_PANEL, fg=self.FG_TEXT, font=("Segoe UI", 9, "bold")).pack(side="left")
        self.mic_var = tk.StringVar()
        self.mic_combo = ttk.Combobox(row1, textvariable=self.mic_var, state="readonly", width=36)
        self.mic_combo.pack(side="left", padx=(6, 4))

        self._make_btn(row1, "🔄", self._refresh_microphones, bg="#455a64", font_bold=False).pack(side="left", padx=(0, 8))

        self.btn_monitor = self._make_btn(row1, "🎙 Pegel testen", self._toggle_level_monitor, bg="#455a64")
        self.btn_monitor.pack(side="left", padx=(0, 10))

        # VU-Meter Canvas
        tk.Label(row1, text="Pegel:", bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Segoe UI", 9)).pack(side="left")
        self.vu_canvas = tk.Canvas(row1, width=180, height=18, bg="#11171a", highlightthickness=1, highlightbackground="#546e7a")
        self.vu_canvas.pack(side="left", padx=(5, 6))
        self.vu_label = tk.Label(row1, text="0 %", bg=self.BG_PANEL, fg=self.FG_MUTED, width=6, anchor="w", font=("Consolas", 9))
        self.vu_label.pack(side="left")

        # Rechts: Audiodatei öffnen & Ähnlichkeitsvergleich
        self._make_btn(row1, "📂 Audiodatei öffnen...", self._open_audio_file, bg="#546e7a").pack(side="right")
        self.btn_similarity = self._make_btn(
            row1, "🔍 Ähnlichkeit vergleichen...", self._open_similarity_comparison, bg="#7b1fa2"
        )
        self.btn_similarity.pack(side="right", padx=(0, 6))

        # Zeile 2: Die 3 Aufnahmemodi + Auto-Trigger-Parameter
        row2 = tk.Frame(top_panel, bg=self.BG_PANEL)
        row2.pack(fill="x")

        self.btn_rec_manual = self._make_btn(row2, "🔴 Manuell Start", self._start_manual_recording, bg=self.ACCENT_RED)
        self.btn_rec_manual.pack(side="left", padx=(0, 6))

        self.btn_rec_auto = self._make_btn(row2, "⚡ Auto-Trigger (Warten auf Ton)", self._start_auto_trigger_recording, bg=self.ACCENT_ORANGE)
        self.btn_rec_auto.pack(side="left", padx=(0, 6))

        self.btn_rec_3s = self._make_btn(row2, "⏱ 3 Sek.", lambda: self._start_fixed_recording(3.0), bg="#00897b")
        self.btn_rec_3s.pack(side="left", padx=(0, 4))

        self.btn_rec_5s = self._make_btn(row2, "⏱ 5 Sek.", lambda: self._start_fixed_recording(5.0), bg="#00897b")
        self.btn_rec_5s.pack(side="left", padx=(0, 8))

        self.btn_rec_stop = self._make_btn(row2, "⏹ Aufnahme Stop", self._stop_recording, bg="#546e7a")
        self.btn_rec_stop.configure(state="disabled")
        self.btn_rec_stop.pack(side="left", padx=(0, 16))

        # Auto-Trigger Schwellwert & Stille-Nachlauf
        tk.Label(row2, text="Trigger-Schwelle:", bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Segoe UI", 9)).pack(side="left")
        self.trigger_thresh_var = tk.IntVar(value=8)
        self.trigger_scale = tk.Scale(
            row2, from_=1, to=60, orient="horizontal", variable=self.trigger_thresh_var,
            bg=self.BG_PANEL, fg=self.FG_TEXT, troughcolor="#11171a", highlightthickness=0,
            showvalue=False, length=95, command=lambda _v: self._on_trigger_slider_change()
        )
        self.trigger_scale.pack(side="left", padx=(4, 4))
        self.trigger_val_lbl = tk.Label(row2, text="8 %", bg=self.BG_PANEL, fg=self.ACCENT_ORANGE, font=("Consolas", 9, "bold"), width=5)
        self.trigger_val_lbl.pack(side="left", padx=(0, 10))

        tk.Label(row2, text="Stille-Stopp:", bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Segoe UI", 9)).pack(side="left")
        self.silence_sec_var = tk.DoubleVar(value=1.2)
        silence_spin = tk.Spinbox(
            row2, from_=0.4, to=5.0, increment=0.2, textvariable=self.silence_sec_var,
            width=4, bg=self.BG_INPUT, fg="white", buttonbackground=self.BG_INPUT,
            insertbackground="white", relief="flat", font=("Segoe UI", 9)
        )
        silence_spin.pack(side="left", padx=(4, 2))
        tk.Label(row2, text="s", bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Segoe UI", 9)).pack(side="left", padx=(0, 12))

        self.rec_status_lbl = tk.Label(
            row2, text="Status: Initialisiere...", bg=self.BG_PANEL, fg=self.ACCENT_CYAN,
            font=("Segoe UI", 9, "bold")
        )
        self.rec_status_lbl.pack(side="right")

        # ================= 2. WERKZEUG-, FILTER- & EXPORT-LEISTE =================
        mid_panel = tk.Frame(self.root, bg=self.BG_PANEL, padx=12, pady=6, highlightbackground="#37474f", highlightthickness=1)
        mid_panel.pack(fill="x", padx=10, pady=(0, 4))

        # Zeile A: Wiedergabe + Maus-Werkzeug + Diagramm-Ansicht
        row_tools = tk.Frame(mid_panel, bg=self.BG_PANEL)
        row_tools.pack(fill="x", pady=(0, 5))

        self.btn_play_all = self._make_btn(row_tools, "▶ Abspielen", lambda: self._play_audio(selection_only=False), bg=self.ACCENT_GREEN)
        self.btn_play_all.pack(side="left", padx=(0, 4))

        self.btn_play_sel = self._make_btn(row_tools, "▶ Auswahl", lambda: self._play_audio(selection_only=True), bg="#2e7d32")
        self.btn_play_sel.pack(side="left", padx=(0, 4))

        self.btn_play_stop = self._make_btn(row_tools, "⏹", self._stop_playback, bg="#455a64")
        self.btn_play_stop.pack(side="left", padx=(0, 14))

        # Maus-Interaktionsmodus
        tk.Label(row_tools, text="Maus-Modus:", bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side="left")
        self.mouse_mode_var = tk.StringVar(value="measure")
        tk.Radiobutton(
            row_tools, text="📏 2-Punkt-Messung (Hz & Δt)", variable=self.mouse_mode_var, value="measure",
            command=self._update_mouse_mode, bg=self.BG_PANEL, fg="white", selectcolor=self.BG_INPUT,
            activebackground=self.BG_PANEL, activeforeground="white", font=("Segoe UI", 9)
        ).pack(side="left", padx=(4, 4))
        tk.Radiobutton(
            row_tools, text="✂️ Zeitfenster für Fourier markieren", variable=self.mouse_mode_var, value="select",
            command=self._update_mouse_mode, bg=self.BG_PANEL, fg="white", selectcolor=self.BG_INPUT,
            activebackground=self.BG_PANEL, activeforeground="white", font=("Segoe UI", 9)
        ).pack(side="left", padx=(0, 6))

        self._make_btn(row_tools, "Marker löschen", self._clear_measurement_markers, bg="#455a64", font_bold=False).pack(side="left", padx=(0, 4))
        self._make_btn(row_tools, "↺ Ganzes Signal", self._reset_time_selection, bg="#455a64", font_bold=False).pack(side="left", padx=(0, 4))
        self._make_btn(row_tools, "✂️ Zuschneiden", self._crop_to_selection, bg="#455a64", font_bold=False).pack(side="left", padx=(0, 4))
        self.btn_undo_crop = self._make_btn(row_tools, "↶ Rückgängig", self._undo_crop, bg="#455a64", font_bold=False)
        self.btn_undo_crop.configure(state="disabled")
        self.btn_undo_crop.pack(side="left", padx=(0, 10))

        # Rechts: Ansichts-Umschalter
        self.view_mode_var = tk.StringVar(value="all")
        for mode_key, mode_lbl in [("fourier", "Groß: Fourier"), ("spec", "Groß: Spektrogramm"), ("all", "Alle 3 Diagramme")]:
            rb = tk.Radiobutton(
                row_tools, text=mode_lbl, variable=self.view_mode_var, value=mode_key,
                command=self._refresh_plots, indicatoron=False,
                bg=self.BG_INPUT, fg="white", selectcolor=self.ACCENT_BLUE,
                activebackground=self.ACCENT_BLUE, activeforeground="white",
                padx=8, pady=4, relief="flat", bd=0, font=("Segoe UI", 8, "bold"), cursor="hand2"
            )
            rb.pack(side="right", padx=(4, 0))

        # Zeile B: Optionale Filter (nicht-destruktiv) + Export
        row_filter_exp = tk.Frame(mid_panel, bg=self.BG_PANEL)
        row_filter_exp.pack(fill="x")

        tk.Label(row_filter_exp, text="Filter (optional):", bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))

        self.hp_active_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            row_filter_exp, text="Hochpass (Hz):", variable=self.hp_active_var, command=self._apply_filters_and_plot,
            bg=self.BG_PANEL, fg="white", selectcolor=self.BG_INPUT, activebackground=self.BG_PANEL, activeforeground="white"
        ).pack(side="left")
        self.hp_freq_var = tk.StringVar(value="300")
        hp_entry = tk.Entry(row_filter_exp, textvariable=self.hp_freq_var, width=5, bg=self.BG_INPUT, fg="white", insertbackground="white", relief="flat")
        hp_entry.pack(side="left", padx=(2, 8))
        hp_entry.bind("<Return>", lambda _e: self._apply_filters_and_plot())

        self.lp_active_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            row_filter_exp, text="Tiefpass (Hz):", variable=self.lp_active_var, command=self._apply_filters_and_plot,
            bg=self.BG_PANEL, fg="white", selectcolor=self.BG_INPUT, activebackground=self.BG_PANEL, activeforeground="white"
        ).pack(side="left")
        self.lp_freq_var = tk.StringVar(value="15000")
        lp_entry = tk.Entry(row_filter_exp, textvariable=self.lp_freq_var, width=6, bg=self.BG_INPUT, fg="white", insertbackground="white", relief="flat")
        lp_entry.pack(side="left", padx=(2, 8))
        lp_entry.bind("<Return>", lambda _e: self._apply_filters_and_plot())

        self.nr_active_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            row_filter_exp, text="Rauschfilter", variable=self.nr_active_var, command=self._apply_filters_and_plot,
            bg=self.BG_PANEL, fg="white", selectcolor=self.BG_INPUT, activebackground=self.BG_PANEL, activeforeground="white"
        ).pack(side="left", padx=(0, 6))

        self._make_btn(row_filter_exp, "Anwenden", self._apply_filters_and_plot, bg="#455a64", font_bold=False).pack(side="left")

        # Rechts: Export-Steuerung
        self._make_btn(row_filter_exp, "📁 Export-Ordner", self._open_export_folder, bg="#455a64", font_bold=False).pack(side="right", padx=(4, 0))
        self._make_btn(row_filter_exp, "💾 Speichern unter...", self._export_save_as, bg="#5c6bc0").pack(side="right", padx=(4, 0))
        self._make_btn(row_filter_exp, "💾 Komplett-Export (WAV + PNGs)", self._export_quick, bg=self.ACCENT_BLUE).pack(side="right", padx=(6, 0))

        self.export_sel_only_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            row_filter_exp, text="Nur Auswahl", variable=self.export_sel_only_var,
            bg=self.BG_PANEL, fg=self.FG_MUTED, selectcolor=self.BG_INPUT,
            activebackground=self.BG_PANEL, activeforeground="white", font=("Segoe UI", 8)
        ).pack(side="right", padx=(6, 2))

        self.export_name_var = tk.StringVar(value="Buch_Vogelstimme")
        tk.Entry(
            row_filter_exp, textvariable=self.export_name_var, width=20,
            bg=self.BG_INPUT, fg="white", insertbackground="white", relief="flat", font=("Segoe UI", 9)
        ).pack(side="right", padx=(4, 2))
        tk.Label(row_filter_exp, text="Name:", bg=self.BG_PANEL, fg=self.FG_TEXT, font=("Segoe UI", 9, "bold")).pack(side="right")

        # ================= 3. DIAGRAMM-BEREICH (MATPLOTLIB CANVAS) =================
        plot_frame = tk.Frame(self.root, bg=self.BG_MAIN)
        plot_frame.pack(fill="both", expand=True, padx=10, pady=(0, 4))

        self.fig = Figure(figsize=(12, 7.2), dpi=100, facecolor=self.BG_MAIN)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.configure(bg=self.BG_MAIN, highlightthickness=0)
        self.canvas_widget.pack(fill="both", expand=True)

        # Untere Info- & Matplotlib-Zoom-Leiste
        bottom_bar = tk.Frame(self.root, bg=self.BG_PANEL, padx=10, pady=3, highlightbackground="#37474f", highlightthickness=1)
        bottom_bar.pack(fill="x", padx=10, pady=(0, 8))

        toolbar_wrap = tk.Frame(bottom_bar, bg="#cfd8dc", padx=2, pady=1)
        toolbar_wrap.pack(side="left")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_wrap, pack_toolbar=False)
        self.toolbar.configure(bg="#cfd8dc")
        for child in self.toolbar.winfo_children():
            try:
                child.configure(bg="#cfd8dc")
            except Exception:
                pass
        self.toolbar.update()
        self.toolbar.pack(side="left")

        self.measure_info_lbl = tk.Label(
            bottom_bar,
            text="📏 Messung: Klicke 2 Punkte im Spektrogramm für Frequenz (Hz) & Zeitdifferenz (Δt)",
            bg=self.BG_PANEL, fg="#ffeb3b", font=("Segoe UI", 9, "bold")
        )
        self.measure_info_lbl.pack(side="left", padx=(16, 10))

        self.cursor_info_lbl = tk.Label(
            bottom_bar, text="", bg=self.BG_PANEL, fg=self.ACCENT_CYAN, font=("Consolas", 9)
        )
        self.cursor_info_lbl.pack(side="right", padx=(8, 4))

        self.metrics_lbl = tk.Label(
            bottom_bar, text="Bereit", bg=self.BG_PANEL, fg=self.FG_TEXT, font=("Segoe UI", 9)
        )
        self.metrics_lbl.pack(side="right", padx=(8, 12))

        # Matplotlib Maus-Events verbinden
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self.canvas.mpl_connect("motion_notify_event", self._on_canvas_hover)

        self._draw_vu_meter(0.0)

    # --------------------------------------------------------------------------
    # MIKROFON-VERWALTUNG & LIVE-PEGEL
    # --------------------------------------------------------------------------

    def _refresh_microphones(self):
        self.mic_devices = [(-1, "Standard-Mikrofon (Windows Standard)")]
        pa = None
        try:
            pa = pyaudio.PyAudio()
            count = pa.get_device_count()
            seen_names = set()
            for i in range(count):
                try:
                    info = pa.get_device_info_by_index(i)
                    if int(info.get("maxInputChannels", 0)) > 0:
                        raw_name = info.get("name", f"Mikrofon {i}")
                        if isinstance(raw_name, bytes):
                            raw_name = raw_name.decode("utf-8", errors="ignore")
                        clean_name = str(raw_name).strip()
                        # Übersichtliche Anzeige mit Geräte-Index
                        label = f"[{i}] {clean_name}"
                        if clean_name.lower() not in seen_names:
                            seen_names.add(clean_name.lower())
                        self.mic_devices.append((i, label))
                except Exception:
                    pass
        except Exception as e:
            self._set_status(f"PyAudio Hinweis: {e}", self.ACCENT_ORANGE)
        finally:
            if pa is not None:
                try:
                    pa.terminate()
                except Exception:
                    pass

        values = [lbl for _idx, lbl in self.mic_devices]
        self.mic_combo["values"] = values
        if values:
            self.mic_combo.current(0)

    def _get_selected_mic_index(self):
        sel_idx = self.mic_combo.current()
        if 0 <= sel_idx < len(self.mic_devices):
            return self.mic_devices[sel_idx][0]
        return -1

    def _open_input_stream(self, pa, mic_index):
        """Öffnet den PyAudio-Stream mit automatischem Samplerate-Fallback (48kHz -> 44.1kHz -> Gerätestandard)."""
        candidate_rates = [DEFAULT_RATE, 44100]
        try:
            info = pa.get_device_info_by_index(mic_index) if mic_index >= 0 else pa.get_default_input_device_info()
            dev_rate = int(float(info.get("defaultSampleRate", DEFAULT_RATE)))
            if dev_rate not in candidate_rates:
                candidate_rates.insert(1, dev_rate)
        except Exception:
            pass
        for extra_r in (32000, 22050, 16000):
            if extra_r not in candidate_rates:
                candidate_rates.append(extra_r)

        last_err = None
        for rate in candidate_rates:
            try:
                kwargs = {
                    "format": pyaudio.paInt16,
                    "channels": 1,
                    "rate": rate,
                    "input": True,
                    "frames_per_buffer": CHUNK_SIZE,
                }
                if mic_index >= 0:
                    kwargs["input_device_index"] = mic_index
                stream = pa.open(**kwargs)
                return stream, rate
            except Exception as err:
                last_err = err
        raise RuntimeError(f"Mikrofon konnte nicht geöffnet werden: {last_err}")

    def _on_trigger_slider_change(self):
        val = self.trigger_thresh_var.get()
        self.trigger_val_lbl.configure(text=f"{val} %")
        self._draw_vu_meter(getattr(self, "_last_vu_pct", 0.0))

    def _draw_vu_meter(self, level_pct):
        self._last_vu_pct = max(0.0, min(100.0, float(level_pct)))
        w = 180
        h = 18
        self.vu_canvas.delete("all")
        fill_w = int(round((self._last_vu_pct / 100.0) * w))
        if fill_w > 0:
            if self._last_vu_pct < 55:
                col = "#4caf50"
            elif self._last_vu_pct < 85:
                col = "#ffb300"
            else:
                col = "#e53935"
            self.vu_canvas.create_rectangle(0, 0, fill_w, h, fill=col, width=0)

        # Orangefarbene Linie für Auto-Trigger-Schwelle
        thresh_x = int(round((self.trigger_thresh_var.get() / 100.0) * w))
        self.vu_canvas.create_line(thresh_x, 0, thresh_x, h, fill="#ff9800", width=2)
        self.vu_label.configure(text=f"{self._last_vu_pct:4.0f} %")

    def _toggle_level_monitor(self):
        if self.is_recording:
            return
        if self.is_monitoring_level:
            self.record_stop_event.set()
            return

        self.is_monitoring_level = True
        self.record_stop_event.clear()
        self.btn_monitor.configure(text="⏹ Pegel-Test Stop", bg=self.ACCENT_ORANGE)
        self._set_status("🎙 Live-Pegel aktiv (stelle die Trigger-Schwelle passend ein)", self.ACCENT_CYAN)
        mic_idx = self._get_selected_mic_index()
        threading.Thread(target=self._level_monitor_worker, args=(mic_idx,), daemon=True).start()

    def _level_monitor_worker(self, mic_idx):
        pa = pyaudio.PyAudio()
        stream = None
        try:
            stream, _rate = self._open_input_stream(pa, mic_idx)
            while not self.record_stop_event.is_set():
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                arr = np.frombuffer(data, dtype=np.int16)
                pct = (float(np.max(np.abs(arr))) / 32768.0) * 100.0 if len(arr) else 0.0
                self.ui_queue.put(("vu", pct))
        except Exception as e:
            self.ui_queue.put(("rec_error", str(e)))
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            pa.terminate()
            self.ui_queue.put(("monitor_stopped", None))

    # --------------------------------------------------------------------------
    # DIE 3 MIKROFON-AUFNAHMEMODI
    # --------------------------------------------------------------------------

    def _prepare_recording_start(self):
        self._stop_playback()
        if self.is_monitoring_level:
            self.record_stop_event.set()
            time.sleep(0.08)
        if self.is_recording:
            return False

        self.is_recording = True
        self.record_stop_event.clear()
        for b in (self.btn_rec_manual, self.btn_rec_auto, self.btn_rec_3s, self.btn_rec_5s, self.btn_monitor):
            b.configure(state="disabled")
        self.btn_rec_stop.configure(state="normal", bg=self.ACCENT_RED)
        return True

    def _start_manual_recording(self):
        if not self._prepare_recording_start():
            return
        mic_idx = self._get_selected_mic_index()
        self.record_thread = threading.Thread(
            target=self._record_worker,
            args=("manual", mic_idx, MAX_RECORD_SECONDS, 0, 0.0),
            daemon=True,
        )
        self.record_thread.start()

    def _start_fixed_recording(self, duration_sec):
        if not self._prepare_recording_start():
            return
        mic_idx = self._get_selected_mic_index()
        self.record_thread = threading.Thread(
            target=self._record_worker,
            args=("fixed", mic_idx, float(duration_sec), 0, 0.0),
            daemon=True,
        )
        self.record_thread.start()

    def _start_auto_trigger_recording(self):
        if not self._prepare_recording_start():
            return
        mic_idx = self._get_selected_mic_index()
        thresh_pct = float(self.trigger_thresh_var.get())
        try:
            silence_sec = max(0.3, float(self.silence_sec_var.get()))
        except Exception:
            silence_sec = 1.2
        self.record_thread = threading.Thread(
            target=self._record_worker,
            args=("auto", mic_idx, MAX_RECORD_SECONDS, thresh_pct, silence_sec),
            daemon=True,
        )
        self.record_thread.start()

    def _stop_recording(self):
        self.record_stop_event.set()

    def _record_worker(self, mode, mic_idx, max_seconds, thresh_pct, silence_stop_sec):
        pa = pyaudio.PyAudio()
        stream = None
        try:
            stream, rate = self._open_input_stream(pa, mic_idx)
            chunk_sec = CHUNK_SIZE / float(rate)
            pre_roll_chunks = max(1, int(math.ceil(PRE_ROLL_SECONDS / chunk_sec)))
            pre_buffer = deque(maxlen=pre_roll_chunks)
            recorded_chunks = []

            triggered = (mode != "auto")
            start_time = time.perf_counter() if triggered else None
            last_loud_time = None

            if mode == "auto":
                self.ui_queue.put(("status", (f"⏳ Warte auf Ton über {thresh_pct:.0f} % (Buch/Video jetzt abspielen)...", self.ACCENT_ORANGE)))

            while not self.record_stop_event.is_set():
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                arr = np.frombuffer(data, dtype=np.int16)
                pct = (float(np.max(np.abs(arr))) / 32768.0) * 100.0 if len(arr) else 0.0
                self.ui_queue.put(("vu", pct))

                now = time.perf_counter()

                if not triggered:
                    pre_buffer.append(arr.copy())
                    if pct >= thresh_pct:
                        triggered = True
                        start_time = now
                        last_loud_time = now
                        recorded_chunks.extend(pre_buffer)
                        pre_buffer.clear()
                else:
                    recorded_chunks.append(arr.copy())
                    elapsed = (len(recorded_chunks) * CHUNK_SIZE) / float(rate)

                    if mode == "manual":
                        self.ui_queue.put(("status", (f"🔴 Aufnahme läuft: {elapsed:04.1f} s (Klicke Stop zum Auswerten)", "#ff5252")))
                    elif mode == "fixed":
                        rem = max(0.0, max_seconds - elapsed)
                        self.ui_queue.put(("status", (f"🔴 Kurzaufnahme ({max_seconds:.0f}s): {elapsed:04.1f} s / Rest {rem:03.1f} s", "#ff5252")))
                        if elapsed >= max_seconds:
                            break
                    elif mode == "auto":
                        if pct >= thresh_pct:
                            last_loud_time = now
                        quiet_for = now - (last_loud_time or now)
                        self.ui_queue.put(("status", (f"🔴 Auto-Aufnahme: {elapsed:04.1f} s (Stille: {quiet_for:0.1f}/{silence_stop_sec:0.1f} s)", "#ff5252")))
                        if quiet_for >= silence_stop_sec and elapsed >= (PRE_ROLL_SECONDS + 0.4):
                            break

                    if elapsed >= max_seconds:
                        break

            if recorded_chunks:
                full_int16 = np.concatenate(recorded_chunks)
                y_float = (full_int16.astype(np.float32) / 32768.0)
                ts_label = datetime.datetime.now().strftime("%H:%M:%S")
                mode_names = {"manual": "Mikrofon", "fixed": f"Mikrofon ({max_seconds:.0f}s)", "auto": "Auto-Trigger"}
                label = f"{mode_names.get(mode, 'Mikrofon')} [{ts_label}]"
                self.ui_queue.put(("recording_done", (y_float, rate, label)))
            else:
                self.ui_queue.put(("recording_cancelled", None))

        except Exception as e:
            self.ui_queue.put(("rec_error", str(e)))
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            pa.terminate()

    def _finish_recording_ui_reset(self):
        self.is_recording = False
        for b in (self.btn_rec_manual, self.btn_rec_auto, self.btn_rec_3s, self.btn_rec_5s, self.btn_monitor):
            b.configure(state="normal")
        self.btn_rec_stop.configure(state="disabled", bg="#546e7a")
        self._draw_vu_meter(0.0)

    # --------------------------------------------------------------------------
    # DATEI ÖFFNEN & SIGNAL-VERARBEITUNG (FILTER / ZUSCHNEIDEN)
    # --------------------------------------------------------------------------

    def _open_audio_file(self):
        if self.is_recording:
            return
        filetypes = [
            ("Audiodateien", "*.wav *.mp3 *.flac *.ogg *.m4a *.aac *.wma"),
            ("Alle Dateien", "*.*"),
        ]
        path = filedialog.askopenfilename(title="Vogel-Sounddatei öffnen", filetypes=filetypes)
        if not path:
            return

        self._stop_playback()
        self._set_status("Lade Audiodatei...", self.ACCENT_CYAN)
        self.root.update_idletasks()

        if not self.librosa_ready.is_set():
            self.librosa_ready.wait(timeout=30)

        try:
            y, sr = librosa.load(path, sr=None, mono=True)
            base_name = os.path.splitext(os.path.basename(path))[0]
            self.export_name_var.set(base_name[:40])
            self._load_new_audio(y.astype(np.float32), int(sr), os.path.basename(path))
        except Exception as e:
            messagebox.showerror("Fehler beim Laden", f"Audiodatei konnte nicht gelesen werden:\n{e}")
            self._set_status("Fehler beim Laden der Datei", self.ACCENT_RED)

    def _open_similarity_comparison(self):
        """Öffnet eine 2. Audiodatei und startet den 1:1-Ähnlichkeitsvergleich (CS + Subsequence-DTW)."""
        if self.is_recording:
            return
        if self.raw_y is None or len(self.raw_y) == 0:
            messagebox.showinfo(
                "Keine Ausgangsaufnahme",
                "Bitte zuerst eine Aufnahme erstellen oder eine erste Audiodatei öffnen."
            )
            return

        filetypes = [
            ("Audiodateien", "*.wav *.mp3 *.flac *.ogg *.m4a *.aac *.wma"),
            ("Alle Dateien", "*.*"),
        ]
        path_b = filedialog.askopenfilename(title="2. Vergleichs-Audiodatei öffnen", filetypes=filetypes)
        if not path_b:
            return

        self._stop_playback()
        self.btn_similarity.configure(state="disabled")
        self._set_status("Berechne Ähnlichkeitsanalyse (CS & Subsequence-DTW)...", self.ACCENT_CYAN)
        self.root.update_idletasks()

        y_a_copy = self.raw_y.copy()
        sr_a = int(self.sr)
        label_a = self.source_label
        label_b = os.path.basename(path_b)
        init_range_a = self.selection_range

        def _worker():
            try:
                if not self.librosa_ready.is_set():
                    self.librosa_ready.wait(timeout=30)
                if self.librosa_error:
                    raise RuntimeError(self.librosa_error)
                y_b, sr_b = librosa.load(path_b, sr=None, mono=True)
                y_b_arr = y_b.astype(np.float32)
                sr_b_int = int(sr_b)
                result = compute_audio_similarity(
                    y_a_copy, sr_a, y_b_arr, sr_b_int, range_a=init_range_a, range_b=None
                )
                self.ui_queue.put(("similarity_done", (label_a, label_b, y_a_copy, sr_a, y_b_arr, sr_b_int, result)))
            except Exception as e:
                self.ui_queue.put(("similarity_error", str(e)))

        threading.Thread(target=_worker, daemon=True).start()

    def _show_similarity_window(self, label_a, label_b, y_a_raw, sr_a, y_b_raw, sr_b, res):
        """Zeigt das separate Vergleichsfenster mit CS-, DTW- & Gesamtwert sowie manueller Nutzsignal-Auswahl."""
        win = tk.Toplevel(self.root)
        win.title("Akustische Ähnlichkeitsanalyse (Cosine Similarity & Subsequence-DTW)")
        win.geometry("1120x840")
        win.minsize(900, 680)
        win.configure(bg=self.BG_MAIN)

        state = {
            "range_a": res.get("range_a"),
            "range_b": res.get("range_b"),
            "res": res,
            "dtw_artists": [],
            "sel_artists_a": [],
            "sel_artists_b": [],
            "is_busy": False,
        }
        cached_full_specs = (res["S_a_dB"], res["dur_a_full"], res["S_b_dB"], res["dur_b_full"], res["fmax"])

        def _fmt_range(r, full_dur):
            if r is None:
                return f"Gesamt (0.00–{full_dur:.2f} s)"
            return f"{r[0]:.2f}–{r[1]:.2f} s ({r[1] - r[0]:.2f} s)"

        # 1. Kopfbereich mit Dateinamen & Vorverarbeitungshinweis
        header = tk.Frame(win, bg=self.BG_PANEL, padx=14, pady=10, highlightbackground="#37474f", highlightthickness=1)
        header.pack(fill="x", padx=10, pady=(10, 6))

        tk.Label(
            header,
            text="🔍 Akustischer 1:1-Vergleich (Cosine Similarity & Subsequence-DTW)",
            bg=self.BG_PANEL, fg=self.ACCENT_CYAN, font=("Segoe UI", 12, "bold")
        ).pack(anchor="w")

        header_info_lbl = tk.Label(
            header,
            text="",
            bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Segoe UI", 9)
        )
        header_info_lbl.pack(anchor="w", pady=(3, 0))

        # 2. Drei Ergebnis-Karten (CS, DTW, Gesamt)
        cards_frame = tk.Frame(win, bg=self.BG_MAIN)
        cards_frame.pack(fill="x", padx=10, pady=(0, 6))

        def _make_card(parent, title, value_str, subtitle, accent_color):
            card = tk.Frame(parent, bg=self.BG_PANEL, padx=14, pady=10, highlightbackground=accent_color, highlightthickness=1)
            card.pack(side="left", fill="both", expand=True, padx=4)
            tk.Label(card, text=title, bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Segoe UI", 9, "bold")).pack(anchor="w")
            val_lbl = tk.Label(card, text=value_str, bg=self.BG_PANEL, fg=accent_color, font=("Segoe UI", 20, "bold"))
            val_lbl.pack(anchor="w", pady=(2, 2))
            sub_lbl = tk.Label(card, text=subtitle, bg=self.BG_PANEL, fg=self.FG_TEXT, font=("Segoe UI", 9))
            sub_lbl.pack(anchor="w")
            return card, val_lbl, sub_lbl

        _, cs_val_lbl, _ = _make_card(
            cards_frame,
            "Cosine Similarity (Gewicht 40 %)",
            f"{res['score_cs']:.1f} / 100",
            "Spektrale Gesamtähnlichkeit (Mean + Std)",
            "#42a5f5",
        )
        _, dtw_val_lbl, _ = _make_card(
            cards_frame,
            "Subsequence-DTW (Gewicht 60 %)",
            f"{res['score_dtw']:.1f} / 100",
            "Zeitlich ausgerichtete Rufstruktur (Cosine Distance)",
            "#ab47bc",
        )
        tot_card, tot_val_lbl, tot_sub_lbl = _make_card(
            cards_frame,
            "Kombinierter Ähnlichkeitsindex",
            f"{res['score_total']:.1f} / 100",
            f"{res['rating']} – {res['interpretation']}",
            res["color"],
        )

        # 3. Hinweis-Banner (keine Artbestimmungswahrscheinlichkeit) + DTW-Trefferbereich
        info_bar = tk.Frame(win, bg=self.BG_PANEL, padx=12, pady=6, highlightbackground="#37474f", highlightthickness=1)
        info_bar.pack(fill="x", padx=10, pady=(0, 4))

        dtw_info_lbl = tk.Label(
            info_bar,
            text="",
            bg=self.BG_PANEL, fg="#ffeb3b", font=("Segoe UI", 9, "bold")
        )
        dtw_info_lbl.pack(side="left")

        tk.Label(
            info_bar,
            text="⚠ Rein akustische Ähnlichkeit – ausdrücklich keine Artbestimmungswahrscheinlichkeit!",
            bg=self.BG_PANEL, fg="#ffab91", font=("Segoe UI", 9, "bold")
        ).pack(side="right")

        # Bedienungshinweis für manuelle Nutzsignal-Markierung
        tk.Label(
            win,
            text="✂️ Tipp: Ziehe mit der Maus in Aufnahme A und/oder Aufnahme B ein Zeitfenster auf das gewünschte Nutzsignal und klicke auf „Markierte Bereiche vergleichen“.",
            bg=self.BG_MAIN, fg=self.ACCENT_CYAN, font=("Segoe UI", 9)
        ).pack(anchor="w", padx=14, pady=(0, 2))

        # 5. Fußzeile mit Auswahlstatus & Aktions-Buttons (vor plot_wrap mit side="bottom" packen, damit sie immer sichtbar bleibt)
        footer = tk.Frame(win, bg=self.BG_MAIN)
        footer.pack(side="bottom", fill="x", padx=10, pady=(0, 10))

        # 4. Gegenüberstellung der beiden Mel-Spektrogramme
        plot_wrap = tk.Frame(win, bg=self.BG_MAIN)
        plot_wrap.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        fig = Figure(figsize=(10.5, 5.4), dpi=100, facecolor=self.BG_MAIN)
        ax_a = fig.add_axes([0.075, 0.56, 0.84, 0.36])
        cax_a = fig.add_axes([0.925, 0.56, 0.015, 0.36])
        ax_b = fig.add_axes([0.075, 0.10, 0.84, 0.36])
        cax_b = fig.add_axes([0.925, 0.10, 0.015, 0.36])

        img_a = librosa_display.specshow(
            res["S_a_dB"], x_axis="time", y_axis="mel",
            sr=res["sr"], hop_length=SIMILARITY_HOP_LENGTH, fmax=res["fmax"], ax=ax_a
        )
        ax_a.set_xlim(0, max(0.01, res["dur_a_full"]))
        ax_a.set_title(f"Aufnahme A: {label_a} ({res['dur_a_full']:.2f} s)", fontsize=10, fontweight="bold", color=self.ACCENT_CYAN)
        ax_a.set_xlabel("")
        ax_a.set_ylabel("Frequenz (Hz)")
        self._style_dark_axes(ax_a)
        cb_a = fig.colorbar(img_a, cax=cax_a, format="%+2.0f dB")
        cb_a.ax.tick_params(colors=self.FG_TEXT, labelsize=8)

        img_b = librosa_display.specshow(
            res["S_b_dB"], x_axis="time", y_axis="mel",
            sr=res["sr"], hop_length=SIMILARITY_HOP_LENGTH, fmax=res["fmax"], ax=ax_b
        )
        ax_b.set_xlim(0, max(0.01, res["dur_b_full"]))
        ax_b.set_title(f"Aufnahme B: {label_b} ({res['dur_b_full']:.2f} s)", fontsize=10, fontweight="bold", color=self.ACCENT_CYAN)
        ax_b.set_xlabel("Zeit (s)")
        ax_b.set_ylabel("Frequenz (Hz)")
        self._style_dark_axes(ax_b)
        cb_b = fig.colorbar(img_b, cax=cax_b, format="%+2.0f dB")
        cb_b.ax.tick_params(colors=self.FG_TEXT, labelsize=8)

        canvas = FigureCanvasTkAgg(fig, master=plot_wrap)
        canvas.get_tk_widget().configure(bg=self.BG_MAIN, highlightthickness=0)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

        sel_status_lbl = tk.Label(
            footer, text="", bg=self.BG_MAIN, fg=self.FG_MUTED, font=("Segoe UI", 9)
        )
        sel_status_lbl.pack(side="left")

        def _clear_artists(artist_list):
            for art in artist_list:
                try:
                    art.remove()
                except Exception:
                    pass
            artist_list.clear()

        def _update_sel_status():
            s_a = _fmt_range(state["range_a"], res["dur_a_full"])
            s_b = _fmt_range(state["range_b"], res["dur_b_full"])
            sel_status_lbl.configure(text=f"Auswahl A: {s_a}   |   Auswahl B: {s_b}")

        def _draw_selection_overlay(ax, artist_list, time_range, prefix):
            _clear_artists(artist_list)
            if time_range is None:
                return
            t0, t1 = time_range
            artist_list.append(ax.axvspan(t0, t1, color="#00e5ff", alpha=0.16, zorder=3))
            artist_list.append(ax.axvline(t0, color="#00e5ff", linestyle=":", linewidth=1.5, zorder=4))
            artist_list.append(ax.axvline(t1, color="#00e5ff", linestyle=":", linewidth=1.5, zorder=4))
            artist_list.append(ax.text(
                0.5 * (t0 + t1), res["fmax"] * 0.96,
                f"{prefix} ({t0:.2f}–{t1:.2f} s)",
                color="#00e5ff", fontsize=8, fontweight="bold", ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#12181b", edgecolor="#00e5ff", alpha=0.85),
                zorder=6,
            ))

        def _draw_dtw_overlay(res_cur):
            _clear_artists(state["dtw_artists"])
            ax_host = ax_b if res_cur["match_target"] == "B" else ax_a
            t0, t1 = res_cur["match_t0"], res_cur["match_t1"]
            state["dtw_artists"].append(ax_host.axvspan(t0, t1, color="#00e676", alpha=0.20, zorder=4))
            state["dtw_artists"].append(ax_host.axvline(t0, color="#00e676", linestyle="--", linewidth=1.6, zorder=5))
            state["dtw_artists"].append(ax_host.axvline(t1, color="#00e676", linestyle="--", linewidth=1.6, zorder=5))
            state["dtw_artists"].append(ax_host.text(
                0.5 * (t0 + t1), res_cur["fmax"] * 0.78,
                f"DTW-Treffer ({t0:.2f}–{t1:.2f} s)",
                color="#00e676", fontsize=8.5, fontweight="bold", ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#12181b", edgecolor="#00e676", alpha=0.88),
                zorder=7,
            ))

        def _apply_result_to_ui(res_cur):
            state["res"] = res_cur
            header_info_lbl.configure(
                text=(
                    f"Aufnahme A: {label_a} ({_fmt_range(res_cur.get('range_a'), res_cur['dur_a_full'])})   vs.   "
                    f"Aufnahme B: {label_b} ({_fmt_range(res_cur.get('range_b'), res_cur['dur_b_full'])})   |   "
                    f"Basis: {res_cur['sr'] // 1000} kHz · Mono · Normalisiert · Amplituden-Mel & Delta"
                )
            )
            cs_val_lbl.configure(text=f"{res_cur['score_cs']:.1f} / 100")
            dtw_val_lbl.configure(text=f"{res_cur['score_dtw']:.1f} / 100")
            tot_val_lbl.configure(text=f"{res_cur['score_total']:.1f} / 100", fg=res_cur["color"])
            tot_sub_lbl.configure(text=f"{res_cur['rating']} – {res_cur['interpretation']}")
            tot_card.configure(highlightbackground=res_cur["color"])

            target_name = f"Aufnahme {res_cur['match_target']} ({label_b if res_cur['match_target'] == 'B' else label_a})"
            dtw_info_lbl.configure(
                text=f"🎯 Bester Subsequence-DTW-Treffer in {target_name}: {res_cur['match_t0']:.2f} s – {res_cur['match_t1']:.2f} s"
            )
            _draw_selection_overlay(ax_a, state["sel_artists_a"], state["range_a"], "Auswahl A")
            _draw_selection_overlay(ax_b, state["sel_artists_b"], state["range_b"], "Auswahl B")
            _draw_dtw_overlay(res_cur)
            _update_sel_status()
            canvas.draw_idle()

        def _on_select_a(tmin, tmax):
            if abs(tmax - tmin) < 0.02:
                return
            state["range_a"] = (max(0.0, min(tmin, tmax)), min(res["dur_a_full"], max(tmin, tmax)))
            _draw_selection_overlay(ax_a, state["sel_artists_a"], state["range_a"], "Auswahl A")
            _update_sel_status()
            canvas.draw_idle()

        def _on_select_b(tmin, tmax):
            if abs(tmax - tmin) < 0.02:
                return
            state["range_b"] = (max(0.0, min(tmin, tmax)), min(res["dur_b_full"], max(tmin, tmax)))
            _draw_selection_overlay(ax_b, state["sel_artists_b"], state["range_b"], "Auswahl B")
            _update_sel_status()
            canvas.draw_idle()

        # SpanSelector-Referenzen am Fenster halten, damit der GC sie nicht entfernt
        win._span_a = SpanSelector(
            ax_a, _on_select_a, "horizontal",
            useblit=True, props=dict(alpha=0.25, facecolor="#00e5ff"),
            interactive=False, drag_from_anywhere=True,
        )
        win._span_b = SpanSelector(
            ax_b, _on_select_b, "horizontal",
            useblit=True, props=dict(alpha=0.25, facecolor="#00e5ff"),
            interactive=False, drag_from_anywhere=True,
        )

        def _run_recompute():
            if state["is_busy"]:
                return
            state["is_busy"] = True
            btn_recompute.configure(state="disabled")
            btn_reset_sel.configure(state="disabled")
            r_a = state["range_a"]
            r_b = state["range_b"]

            def _worker_recompute():
                try:
                    new_res = compute_audio_similarity(
                        y_a_raw, sr_a, y_b_raw, sr_b,
                        range_a=r_a, range_b=r_b, full_specs=cached_full_specs,
                    )
                    def _done():
                        if not win.winfo_exists():
                            return
                        state["is_busy"] = False
                        btn_recompute.configure(state="normal")
                        btn_reset_sel.configure(state="normal")
                        _apply_result_to_ui(new_res)
                    win.after(0, _done)
                except Exception as exc:
                    def _err():
                        if not win.winfo_exists():
                            return
                        state["is_busy"] = False
                        btn_recompute.configure(state="normal")
                        btn_reset_sel.configure(state="normal")
                        messagebox.showerror("Fehler bei Neuberechnung", str(exc), parent=win)
                    win.after(0, _err)

            threading.Thread(target=_worker_recompute, daemon=True).start()

        def _reset_selections():
            if state["is_busy"]:
                return
            state["range_a"] = None
            state["range_b"] = None
            _run_recompute()

        self._make_btn(footer, "Schließen", win.destroy, bg="#455a64").pack(side="right", padx=(6, 0))
        btn_reset_sel = self._make_btn(footer, "✖ Auswahl zurücksetzen", _reset_selections, bg="#546e7a")
        btn_reset_sel.pack(side="right", padx=6)
        btn_recompute = self._make_btn(footer, "🔄 Markierte Bereiche vergleichen", _run_recompute, bg="#0277bd")
        btn_recompute.pack(side="right")

        _apply_result_to_ui(res)

    def _load_new_audio(self, y_float, sr, label):
        self.raw_y = y_float
        self.undo_crop_y = None
        self.btn_undo_crop.configure(state="disabled")
        self.sr = int(sr)
        self.source_label = label
        self.selection_range = None
        self._clear_measurement_markers(redraw=False)
        self._apply_filters_and_plot()

    def _apply_filters_and_plot(self):
        if self.raw_y is None or len(self.raw_y) == 0:
            return

        y_work = self.raw_y.astype(np.float64).copy()
        nyq = 0.5 * float(self.sr)

        if self.hp_active_var.get():
            try:
                cutoff = float(self.hp_freq_var.get().strip())
                if 5.0 <= cutoff < nyq * 0.98 and len(y_work) > 32:
                    b_hp, a_hp = signal.butter(4, cutoff / nyq, btype="high", analog=False)
                    y_work = signal.filtfilt(b_hp, a_hp, y_work)
            except Exception as e:
                self._set_status(f"Hochpass-Hinweis: {e}", self.ACCENT_ORANGE)

        if self.lp_active_var.get():
            try:
                cutoff = float(self.lp_freq_var.get().strip())
                if 50.0 < cutoff < nyq * 0.99 and len(y_work) > 32:
                    b_lp, a_lp = signal.butter(4, cutoff / nyq, btype="low", analog=False)
                    y_work = signal.filtfilt(b_lp, a_lp, y_work)
            except Exception as e:
                self._set_status(f"Tiefpass-Hinweis: {e}", self.ACCENT_ORANGE)

        if self.nr_active_var.get():
            try:
                import noisereduce as nr
                if len(y_work) > int(self.sr * 0.2):
                    y_work = nr.reduce_noise(y=y_work.astype(np.float32), sr=self.sr, prop_decrease=0.8)
            except Exception as e:
                self._set_status(f"Rauschfilter-Hinweis: {e}", self.ACCENT_ORANGE)

        self.proc_y = np.clip(y_work, -1.0, 1.0).astype(np.float32)
        self._refresh_plots()

    def _get_selected_audio_slice(self):
        """Gibt (y_slice, t_start, t_end, is_subselection) zurück."""
        if self.proc_y is None or len(self.proc_y) == 0:
            return None, 0.0, 0.0, False
        total_dur = len(self.proc_y) / float(self.sr)
        if self.selection_range is None:
            return self.proc_y, 0.0, total_dur, False

        t0, t1 = self.selection_range
        t0 = max(0.0, min(total_dur, t0))
        t1 = max(0.0, min(total_dur, t1))
        if t1 - t0 < 0.03:
            return self.proc_y, 0.0, total_dur, False

        i0 = max(0, int(round(t0 * self.sr)))
        i1 = min(len(self.proc_y), int(round(t1 * self.sr)))
        if i1 - i0 < 32:
            return self.proc_y, 0.0, total_dur, False
        return self.proc_y[i0:i1], t0, t1, True

    def _reset_time_selection(self):
        if self.selection_range is not None:
            self.selection_range = None
            self._refresh_plots()

    def _crop_to_selection(self):
        if self.raw_y is None or self.selection_range is None:
            messagebox.showinfo("Hinweis", "Markiere zuerst im Modus '✂️ Zeitfenster' einen Bereich mit gedrückter Maustaste im Spektrogramm.")
            return
        t0, t1 = self.selection_range
        i0 = max(0, int(round(t0 * self.sr)))
        i1 = min(len(self.raw_y), int(round(t1 * self.sr)))
        if i1 - i0 < int(self.sr * 0.05):
            return
        self.undo_crop_y = self.raw_y.copy()
        self.btn_undo_crop.configure(state="normal")
        self.raw_y = self.raw_y[i0:i1].copy()
        self.selection_range = None
        self._clear_measurement_markers(redraw=False)
        self._apply_filters_and_plot()
        self._set_status(f"✂️ Auf Auswahl zugeschnitten ({(i1 - i0)/self.sr:.2f} s)", self.ACCENT_GREEN)

    def _undo_crop(self):
        if self.undo_crop_y is not None:
            self.raw_y = self.undo_crop_y
            self.undo_crop_y = None
            self.btn_undo_crop.configure(state="disabled")
            self.selection_range = None
            self._clear_measurement_markers(redraw=False)
            self._apply_filters_and_plot()
            self._set_status("↶ Zuschneiden rückgängig gemacht", self.ACCENT_CYAN)

    # --------------------------------------------------------------------------
    # DIAGRAMME ZEICHNEN (SPEKTROGRAMM, AMPLITUDE & FOURIER-ANALYSE)
    # --------------------------------------------------------------------------

    def _draw_placeholder_figure(self, subtitle):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor("#1e272c")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#37474f")
        ax.text(
            0.5, 0.56, "🦉 Vogel-Audio-Labor",
            ha="center", va="center", color=self.ACCENT_CYAN, fontsize=18, fontweight="bold", transform=ax.transAxes
        )
        ax.text(
            0.5, 0.44, subtitle,
            ha="center", va="center", color=self.FG_MUTED, fontsize=11, transform=ax.transAxes
        )
        ax.text(
            0.5, 0.31,
            "Tipp: Nutze '⚡ Auto-Trigger', halte das Buch / Smartphone ans Mikrofon und drücke Play.\n"
            "Die Aufnahme startet automatisch beim ersten Ton und berechnet sofort Spektrogramm & Fourier-Analyse!",
            ha="center", va="center", color="#90a4ae", fontsize=9.5, transform=ax.transAxes
        )
        self.canvas.draw_idle()

    def _style_dark_axes(self, ax):
        ax.set_facecolor("#12181b")
        ax.tick_params(colors=self.FG_TEXT, labelsize=8.5)
        ax.xaxis.label.set_color(self.FG_TEXT)
        ax.yaxis.label.set_color(self.FG_TEXT)
        ax.title.set_color(self.ACCENT_CYAN)
        for sp in ax.spines.values():
            sp.set_color("#455a64")

    def _refresh_plots(self):
        if self.proc_y is None or len(self.proc_y) == 0:
            return
        if not self.librosa_ready.is_set():
            self.librosa_ready.wait(timeout=30)
        if self.librosa_error:
            messagebox.showerror("Audio-Engine Fehler", f"Librosa konnte nicht initialisiert werden:\n{self.librosa_error}")
            return

        self.fig.clear()
        self.ax_spec = None
        self.ax_wave = None
        self.ax_fourier = None
        self.playhead_lines = []
        self.measure_artists = []
        self.span_selector = None

        y_full = self.proc_y
        sr = self.sr
        total_dur = max(0.01, len(y_full) / float(sr))
        fmax_spec = min(20000.0, float(sr) / 2.0)

        y_fourier, sel_t0, sel_t1, is_sub = self._get_selected_audio_slice()
        snr_val = calculate_snr_db(y_fourier, sr)
        fourier_data = compute_fourier_spectrum(y_fourier, sr)

        view_mode = self.view_mode_var.get()

        if view_mode == "all":
            # 3 optimal abgestimmte Achsen (Spektrogramm + Amplitude zeitsynchron + Fourier darunter)
            self.ax_spec = self.fig.add_axes([0.075, 0.605, 0.825, 0.34])
            cax_spec = self.fig.add_axes([0.912, 0.605, 0.016, 0.34])
            self.ax_wave = self.fig.add_axes([0.075, 0.435, 0.825, 0.12])
            self.ax_fourier = self.fig.add_axes([0.075, 0.07, 0.825, 0.275])
        elif view_mode == "spec":
            self.ax_spec = self.fig.add_axes([0.075, 0.32, 0.825, 0.61])
            cax_spec = self.fig.add_axes([0.912, 0.32, 0.016, 0.61])
            self.ax_wave = self.fig.add_axes([0.075, 0.08, 0.825, 0.18])
        else:  # "fourier"
            self.ax_fourier = self.fig.add_axes([0.075, 0.09, 0.86, 0.83])
            cax_spec = None

        # 1. Mel-Spektrogramm zeichnen
        if self.ax_spec is not None:
            S = librosa.feature.melspectrogram(y=y_full, sr=sr, n_mels=128, fmax=fmax_spec)
            S_dB = librosa.power_to_db(S, ref=np.max)
            img = librosa_display.specshow(
                S_dB, x_axis="time", y_axis="mel", sr=sr, fmax=fmax_spec, ax=self.ax_spec
            )
            self.ax_spec.set_xlim(0, total_dur)
            self.ax_spec.set_title(f"Mel-Spektrogramm: {self.source_label}", fontsize=10, fontweight="bold", color=self.ACCENT_CYAN)
            self.ax_spec.set_ylabel("Frequenz (Hz)")
            if self.ax_wave is not None:
                self.ax_spec.set_xlabel("")
            else:
                self.ax_spec.set_xlabel("Zeit (s)")
            self._style_dark_axes(self.ax_spec)

            cbar = self.fig.colorbar(img, cax=cax_spec, format="%+2.0f dB")
            cbar.ax.tick_params(colors=self.FG_TEXT, labelsize=8)
            cbar.outline.set_edgecolor("#455a64")

            if is_sub:
                self.ax_spec.axvspan(sel_t0, sel_t1, color="#00e5ff", alpha=0.16, zorder=4)
                self.ax_spec.axvline(sel_t0, color="#00e5ff", linestyle="--", linewidth=1.2, zorder=5)
                self.ax_spec.axvline(sel_t1, color="#00e5ff", linestyle="--", linewidth=1.2, zorder=5)

            ph_s = self.ax_spec.axvline(0, color="#ff1744", linewidth=1.5, visible=False, zorder=9)
            self.playhead_lines.append(ph_s)

        # 2. Amplitudenspektrum zeichnen
        if self.ax_wave is not None:
            librosa_display.waveshow(y_full, sr=sr, ax=self.ax_wave, color="#42a5f5")
            self.ax_wave.set_xlim(0, total_dur)
            self.ax_wave.set_ylabel("Ampl. (dB)", fontsize=8.5)
            self.ax_wave.set_xlabel("Zeit (s)", fontsize=8.5)
            self.ax_wave.grid(True, linestyle="--", alpha=0.25)
            self._style_dark_axes(self.ax_wave)

            def lin_to_db(x, _pos):
                val = abs(x)
                if val < 1e-10:
                    return "-inf"
                return f"{20.0 * np.log10(val):.0f}"

            self.ax_wave.yaxis.set_major_formatter(ticker.FuncFormatter(lin_to_db))

            if is_sub:
                self.ax_wave.axvspan(sel_t0, sel_t1, color="#00e5ff", alpha=0.18, zorder=4)
                self.ax_wave.axvline(sel_t0, color="#00e5ff", linestyle="--", linewidth=1.2, zorder=5)
                self.ax_wave.axvline(sel_t1, color="#00e5ff", linestyle="--", linewidth=1.2, zorder=5)

            ph_w = self.ax_wave.axvline(0, color="#ff1744", linewidth=1.5, visible=False, zorder=9)
            self.playhead_lines.append(ph_w)

        # 3. Fourier-Analyse zeichnen
        if self.ax_fourier is not None:
            self._style_dark_axes(self.ax_fourier)
            if is_sub:
                f_title = f"Fourier-Analyse (Auswahl {sel_t0:.2f} s – {sel_t1:.2f} s, Dauer {sel_t1 - sel_t0:.2f} s)"
            else:
                f_title = f"Fourier-Analyse (Gesamte Aufnahme: {total_dur:.2f} s)"
            draw_fourier_on_axes(self.ax_fourier, fourier_data, f_title, dark_theme=True)

        # SpanSelector für Zeitfenster-Markierung einrichten
        if self.ax_spec is not None:
            self.span_selector = SpanSelector(
                self.ax_spec,
                self._on_span_selected,
                "horizontal",
                useblit=True,
                props=dict(alpha=0.25, facecolor="#00e5ff"),
                interactive=False,
                drag_from_anywhere=True,
            )
            self.span_selector.set_active(self.mouse_mode_var.get() == "select")

        # Vorhandene Messpunkte wieder einzeichnen
        self._redraw_measurement_overlay()

        # Kennzahlen aktualisieren
        top1_str = (
            f"{fourier_data['top_peaks'][0][1]:.0f} Hz"
            if fourier_data["top_peaks"]
            else "-"
        )
        sel_str = f"Auswahl: {sel_t0:.2f}–{sel_t1:.2f} s" if is_sub else f"Dauer: {total_dur:.2f} s"
        self.metrics_lbl.configure(
            text=f"{sel_str}  |  {sr/1000:.1f} kHz  |  SNR: {snr_val:.1f} dB  |  Hauptfrequenz #1: {top1_str}"
        )
        self._set_status(f"✅ Analysiert: {self.source_label}", self.ACCENT_GREEN)
        self.canvas.draw_idle()

    # --------------------------------------------------------------------------
    # INTERAKTIVE WERKZEUGE (2-PUNKT-MESSUNG & ZEITFENSTER-AUSWAHL)
    # --------------------------------------------------------------------------

    def _update_mouse_mode(self):
        mode = self.mouse_mode_var.get()
        if self.span_selector is not None:
            self.span_selector.set_active(mode == "select")
        if mode == "measure":
            self.measure_info_lbl.configure(
                text="📏 Messung aktiv: Klicke 2 Punkte im Spektrogramm für Frequenz (Hz) & Zeitdifferenz (Δt)"
            )
        else:
            self.measure_info_lbl.configure(
                text="✂️ Zeitfenster-Auswahl aktiv: Ziehe mit der Maus über einen Vogelruf im Spektrogramm"
            )

    def _on_span_selected(self, tmin, tmax):
        if self.toolbar.mode != "":
            return
        if abs(tmax - tmin) < 0.04:
            return
        self.selection_range = (min(tmin, tmax), max(tmin, tmax))
        self._refresh_plots()

    def _clear_measurement_markers(self, redraw=True):
        self.measure_click_state = 0
        self.measure_p1 = None
        self.measure_p2 = None
        for art in self.measure_artists:
            try:
                art.remove()
            except Exception:
                pass
        self.measure_artists = []
        if self.mouse_mode_var.get() == "measure":
            self.measure_info_lbl.configure(
                text="📏 Messung: Klicke 2 Punkte im Spektrogramm für Frequenz (Hz) & Zeitdifferenz (Δt)"
            )
        if redraw:
            self.canvas.draw_idle()

    def _redraw_measurement_overlay(self):
        for art in self.measure_artists:
            try:
                art.remove()
            except Exception:
                pass
        self.measure_artists = []

        if self.ax_spec is None or self.measure_p1 is None:
            return

        t1, f1 = self.measure_p1
        (p1_dot,) = self.ax_spec.plot(
            [t1], [f1], marker="o", color="#4caf50", markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, zorder=10
        )
        p1_ann = self.ax_spec.annotate(
            f"{round(f1)} Hz | {t1:.2f}s",
            xy=(t1, f1), xytext=(8, 8), textcoords="offset points",
            fontsize=8.5, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#1b5e20", edgecolor="white", alpha=0.9),
            zorder=11
        )
        self.measure_artists.extend([p1_dot, p1_ann])

        if self.measure_p2 is not None:
            t2, f2 = self.measure_p2
            (p2_dot,) = self.ax_spec.plot(
                [t2], [f2], marker="o", color="#f44336", markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, zorder=10
            )
            p2_ann = self.ax_spec.annotate(
                f"{round(f2)} Hz | {t2:.2f}s",
                xy=(t2, f2), xytext=(8, -14), textcoords="offset points",
                fontsize=8.5, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#b71c1c", edgecolor="white", alpha=0.9),
                zorder=11
            )
            (conn_line,) = self.ax_spec.plot(
                [t1, t2], [f1, f2], color="#ffeb3b", linewidth=1.8, linestyle="-", zorder=9
            )
            dt_ms = abs(t2 - t1) * 1000.0
            df_hz = f2 - f1
            mid_t = 0.5 * (t1 + t2)
            mid_f = 0.5 * (f1 + f2)
            delta_ann = self.ax_spec.annotate(
                f"Δt: {round(dt_ms)} ms | Δf: {df_hz:+.0f} Hz",
                xy=(mid_t, mid_f), xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=8.5, fontweight="bold", color="black",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffeb3b", edgecolor="#333", alpha=0.94),
                zorder=12
            )
            self.measure_artists.extend([p2_dot, p2_ann, conn_line, delta_ann])

    def _on_canvas_click(self, event):
        # Wenn Zoom oder Pan in der Matplotlib-Toolbar aktiv ist, nicht dazwischenfunken
        if self.toolbar.mode != "":
            return
        if self.mouse_mode_var.get() != "measure":
            return
        if self.ax_spec is None or event.inaxes != self.ax_spec:
            return
        if event.button != 1 or event.xdata is None or event.ydata is None:
            return

        click_t = max(0.0, float(event.xdata))
        click_f = max(0.0, float(event.ydata))

        if self.measure_click_state == 0:
            self.measure_p1 = (click_t, click_f)
            self.measure_p2 = None
            self.measure_click_state = 1
            self.measure_info_lbl.configure(
                text=f"📏 Punkt 1: {round(click_f)} Hz bei {click_t:.2f} s  →  Klicke Punkt 2 für Δt & Δf"
            )
        elif self.measure_click_state == 1:
            self.measure_p2 = (click_t, click_f)
            self.measure_click_state = 2
            dt_ms = abs(click_t - self.measure_p1[0]) * 1000.0
            df_hz = click_f - self.measure_p1[1]
            self.measure_info_lbl.configure(
                text=(
                    f"📏 P1: {round(self.measure_p1[1])} Hz ({self.measure_p1[0]:.2f}s)  |  "
                    f"P2: {round(click_f)} Hz ({click_t:.2f}s)  ⇒  "
                    f"Δt = {round(dt_ms)} ms  |  Δf = {df_hz:+.0f} Hz   (3. Klick setzt zurück)"
                )
            )
        else:
            self._clear_measurement_markers(redraw=True)
            return

        self._redraw_measurement_overlay()
        self.canvas.draw_idle()

    def _on_canvas_hover(self, event):
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            self.cursor_info_lbl.configure(text="")
            return
        if event.inaxes == self.ax_spec:
            self.cursor_info_lbl.configure(text=f"Maus: {event.xdata:5.2f} s | {max(0.0, event.ydata):6.0f} Hz")
        elif event.inaxes == self.ax_fourier:
            self.cursor_info_lbl.configure(text=f"Maus: {max(0.0, event.xdata):6.0f} Hz | {max(0.0, event.ydata):5.1f} %")
        elif event.inaxes == self.ax_wave:
            self.cursor_info_lbl.configure(text=f"Maus: {event.xdata:5.2f} s")

    # --------------------------------------------------------------------------
    # AUDIO-WIEDERGABE MIT LIVE-PLAYHEAD
    # --------------------------------------------------------------------------

    def _play_audio(self, selection_only=False):
        if self.proc_y is None or len(self.proc_y) == 0 or self.is_recording:
            return
        self._stop_playback()

        if selection_only and self.selection_range is not None:
            y_play, t0, t1, _is_sub = self._get_selected_audio_slice()
        elif selection_only and self.selection_range is None:
            y_play = self.proc_y
            t0 = 0.0
            t1 = len(y_play) / float(self.sr)
        else:
            y_play = self.proc_y
            t0 = 0.0
            t1 = len(y_play) / float(self.sr)

        if y_play is None or len(y_play) == 0:
            return

        try:
            sf.write(self.temp_play_wav, np.clip(y_play, -1.0, 1.0), self.sr, subtype="PCM_16")
            winsound.PlaySound(self.temp_play_wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
            self.is_playing = True
            self.play_start_perf = time.perf_counter()
            self.play_offset_sec = t0
            self.play_duration_sec = max(0.05, t1 - t0)
            for ph in self.playhead_lines:
                ph.set_xdata([t0, t0])
                ph.set_visible(True)
            self._animate_playhead()
        except Exception as e:
            messagebox.showerror("Wiedergabefehler", f"Audio konnte nicht abgespielt werden:\n{e}")

    def _animate_playhead(self):
        if not self.is_playing:
            return
        elapsed = time.perf_counter() - self.play_start_perf
        if elapsed >= self.play_duration_sec:
            self._stop_playback()
            return
        cur_t = self.play_offset_sec + elapsed
        for ph in self.playhead_lines:
            ph.set_xdata([cur_t, cur_t])
        self.canvas.draw_idle()
        self.root.after(45, self._animate_playhead)

    def _stop_playback(self):
        if self.is_playing:
            self.is_playing = False
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        for ph in self.playhead_lines:
            ph.set_visible(False)
        try:
            self.canvas.draw_idle()
        except Exception:
            pass

    # --------------------------------------------------------------------------
    # EXPORT (WAV + SPEKTROGRAMM + FOURIERANALYSE + AMPLITUDENSPEKTRUM)
    # --------------------------------------------------------------------------

    def _sanitize_filename(self, raw_name):
        cleaned = re.sub(r'[<>:"/\\|?*]+', "_", str(raw_name).strip())
        cleaned = re.sub(r"\s+", "_", cleaned)
        return cleaned if cleaned else "Vogelaufnahme"

    def _get_export_audio(self):
        if self.proc_y is None or len(self.proc_y) == 0:
            messagebox.showinfo("Keine Aufnahme", "Bitte zuerst ein Signal aufnehmen oder eine Audiodatei laden.")
            return None
        if self.export_sel_only_var.get() and self.selection_range is not None:
            y_sel, _t0, _t1, is_sub = self._get_selected_audio_slice()
            if is_sub and y_sel is not None:
                return y_sel
        return self.proc_y

    def _export_quick(self):
        y_exp = self._get_export_audio()
        if y_exp is None:
            return
        os.makedirs(EXPORT_DIR, exist_ok=True)
        safe_name = self._sanitize_filename(self.export_name_var.get())
        ts = datetime.datetime.now().strftime("%y-%m-%d-%H-%M-%S")
        base_name = f"{safe_name}_{ts}"
        base_path = os.path.join(EXPORT_DIR, base_name)
        self._run_export(y_exp, base_path, f"{base_name}.wav")

    def _export_save_as(self):
        y_exp = self._get_export_audio()
        if y_exp is None:
            return
        os.makedirs(EXPORT_DIR, exist_ok=True)
        safe_name = self._sanitize_filename(self.export_name_var.get())
        chosen = filedialog.asksaveasfilename(
            title="Speichern unter (erzeugt WAV + Spektrogramm + Fourieranalyse)",
            initialdir=EXPORT_DIR,
            initialfile=f"{safe_name}.wav",
            defaultextension=".wav",
            filetypes=[("WAV + Analyse-PNGs", "*.wav")],
        )
        if not chosen:
            return
        base_path = os.path.splitext(chosen)[0]
        display_name = os.path.basename(base_path) + ".wav"
        self._run_export(y_exp, base_path, display_name)

    def _run_export(self, y_exp, base_path, display_name):
        try:
            self._set_status("💾 Exportiere WAV, Spektrogramm & Fourieranalyse...", self.ACCENT_CYAN)
            self.root.update_idletasks()
            wav_p, spec_p, four_p, wave_p = save_publication_exports(y_exp, self.sr, base_path, display_name)
            self._set_status(f"💾 Gespeichert: {os.path.basename(base_path)} (.wav + PNGs)", self.ACCENT_GREEN)
            messagebox.showinfo(
                "Export erfolgreich",
                "Folgende Dateien wurden erstellt:\n\n"
                f"• {os.path.basename(wav_p)}\n"
                f"• {os.path.basename(spec_p)}\n"
                f"• {os.path.basename(four_p)}\n"
                f"• {os.path.basename(wave_p)}\n\n"
                f"Ordner:\n{os.path.dirname(wav_p)}",
            )
        except Exception as e:
            messagebox.showerror("Export-Fehler", f"Dateien konnten nicht gespeichert werden:\n{e}")
            self._set_status("Fehler beim Export", self.ACCENT_RED)

    def _open_export_folder(self):
        os.makedirs(EXPORT_DIR, exist_ok=True)
        try:
            os.startfile(EXPORT_DIR)
        except Exception as e:
            messagebox.showerror("Fehler", f"Ordner konnte nicht geöffnet werden:\n{e}")

    # --------------------------------------------------------------------------
    # THREAD-SICHERE UI-QUEUE & BEENDEN
    # --------------------------------------------------------------------------

    def _set_status(self, text, color=None):
        self.rec_status_lbl.configure(text=text, fg=color or self.FG_TEXT)

    def _process_ui_queue(self):
        try:
            while True:
                msg_type, payload = self.ui_queue.get_nowait()
                if msg_type == "vu":
                    self._draw_vu_meter(payload)
                elif msg_type == "status":
                    txt, col = payload
                    self._set_status(txt, col)
                elif msg_type == "librosa_ready":
                    if not self.is_recording and self.raw_y is None:
                        self._set_status("Bereit für Aufnahme", self.ACCENT_GREEN)
                        self._draw_placeholder_figure("Bereit – wähle oben einen Aufnahmemodus oder öffne eine Audiodatei")
                elif msg_type == "librosa_error":
                    self._set_status(f"Fehler beim Laden von Librosa: {payload}", self.ACCENT_RED)
                elif msg_type == "monitor_stopped":
                    self.is_monitoring_level = False
                    self.btn_monitor.configure(text="🎙 Pegel testen", bg="#455a64")
                    self._draw_vu_meter(0.0)
                    if not self.is_recording:
                        self._set_status("Bereit für Aufnahme", self.ACCENT_GREEN)
                elif msg_type == "recording_done":
                    self._finish_recording_ui_reset()
                    y_float, rate, label = payload
                    self._set_status("Berechne Spektrogramm & Fourier-Analyse...", self.ACCENT_CYAN)
                    self.root.update_idletasks()
                    self._load_new_audio(y_float, rate, label)
                elif msg_type == "recording_cancelled":
                    self._finish_recording_ui_reset()
                    self._set_status("Aufnahme abgebrochen (kein Signal aufgezeichnet)", self.FG_MUTED)
                elif msg_type == "rec_error":
                    self.is_monitoring_level = False
                    self.btn_monitor.configure(text="🎙 Pegel testen", bg="#455a64")
                    self._finish_recording_ui_reset()
                    self._set_status("Mikrofon-Fehler", self.ACCENT_RED)
                    messagebox.showerror("Mikrofon-Fehler", payload)
                elif msg_type == "similarity_done":
                    self.btn_similarity.configure(state="normal")
                    label_a, label_b, y_a_raw, sr_a, y_b_raw, sr_b, res = payload
                    self._set_status(
                        f"Ähnlichkeitsanalyse fertig: {res['score_total']:.1f} / 100 ({res['rating']})",
                        self.ACCENT_GREEN
                    )
                    self._show_similarity_window(label_a, label_b, y_a_raw, sr_a, y_b_raw, sr_b, res)
                elif msg_type == "similarity_error":
                    self.btn_similarity.configure(state="normal")
                    self._set_status("Fehler bei Ähnlichkeitsanalyse", self.ACCENT_RED)
                    messagebox.showerror("Fehler bei Ähnlichkeitsanalyse", payload)
        except queue.Empty:
            pass
        self.root.after(40, self._process_ui_queue)

    def _on_close(self):
        self.record_stop_event.set()
        self._stop_playback()
        try:
            if os.path.exists(self.temp_play_wav):
                os.remove(self.temp_play_wav)
        except Exception:
            pass
        self.root.destroy()


def main():
    root = tk.Tk()
    _app = VogelAudioLaborApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
