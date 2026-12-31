import os
import math
import time
import contextlib
import threading
import multiprocessing as mp
import sqlite3
import datetime
from astral import LocationInfo
from astral.sun import sun
import pyaudio
import wave
import json
import csv
import logging
import traceback
from collections import deque
import numpy as np
import pandas as pd
import queue
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import requests
import soundfile as sf
import base64

from flask import Flask, render_template, jsonify, request, send_file, abort, send_from_directory, session, redirect, url_for, render_template_string
from waitress import serve
import librosa
import librosa.display

# BirdNET V3.0.0 & V2.4-Fallback Modell-Konfiguration
LOCAL_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
BIRDNET_V3_MODEL_FILENAME = "BirdNET+_V3.0_Global_12K_FP32.tflite"
BIRDNET_V3_LABELS_FILENAME = "BirdNET+_V3.0_Global_12K_Labels.csv"
BIRDNET_V3_MODEL_PATH = os.path.join(LOCAL_MODEL_DIR, BIRDNET_V3_MODEL_FILENAME)
BIRDNET_V3_LABELS_PATH = os.path.join(LOCAL_MODEL_DIR, BIRDNET_V3_LABELS_FILENAME)
BIRDNET_V3_MODEL_MIN_BYTES = 100 * 1024 * 1024   # Mind. 100 MB (FP32 ist ~328 MB)
BIRDNET_V3_LABELS_MIN_BYTES = 1 * 1024 * 1024    # Mind. 1 MB (CSV ist ~7,6 MB)
BIRDNET_V3_ZENODO_RECORD_ID = "24362980"
BIRDNET_V24_MODEL_FILENAME = "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"
BIRDNET_V24_LABELS_FILENAME = "BirdNET_GLOBAL_6K_V2.4_Labels.txt"
BIRDNET_MODEL_VERSION = "V3.0.0"
BIRDNET_MODEL_RATE = 32000  # BirdNET V3.0.0 Inferenz-Abtastrate (32 kHz)
BIRDWEATHER_ALGORITHM = "3p0"

# Startzeit für Laufzeiterfassung speichern
START_TIME = time.time()

# --- KONFIGURATION ---
APP_VERSION = "V2.0.1-RC1"
COUNTERAPI_URL = "https://api.counterapi.dev/v2/birds_ai_sound_classifier/birds_ai_sound_classifier"
COUNTERAPI_TOKEN = "ut_lzriKTlSuUcOse5rqmKUp23OoXKwpbA0rYiMDHQm"
VERSION_YEAR = "2026"
DB_FILE = "birds_audio_stats.db"
SETTINGS_FILE = "settings.json"
DICTIONARY_FILE = "dictionary.json"
BIRDWEATHER_FILE = "birdweather.json"
PUSHOVER_FILE = "pushover.json"
GEMINI_FILE = "gemini.json"
BIRDWEATHER_QUEUE_DIR = "birdweather_queue"
MAX_BIRDWEATHER_QUEUE = 500
FLASK_PORT = 5001
RECORD_SECONDS = 3
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 48000 # BirdNET standard is 48kHz
MIN_CONFIDENCE = 0.3 # Konfidenz-Schwellenwert
AUDIO_DIR = "audio_temp"
WAITING_DIR = os.path.join(AUDIO_DIR, "waiting")
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(WAITING_DIR, exist_ok=True)
os.makedirs(BIRDWEATHER_QUEUE_DIR, exist_ok=True)
TEMP_WAV = os.path.join(AUDIO_DIR, "temp.wav")
import tempfile
MODEL_RUNTIME_STATUS_FILE = os.path.join(tempfile.gettempdir(), "birds_ai_model_runtime_status.json")


app = Flask(__name__)
app.secret_key = 'birdnet_super_secret_session_key'
log_messages = deque(maxlen=100)
latest_audio_level = 0
latest_queue_length = 0

# --- MULTIPROCESSING GLOBALS ---
log_queue_global = None
live_radar_queue_global = None
live_radar_telemetry = {}
live_radar_lock = threading.Lock()
shared_audio_level_global = None
shared_queue_length_global = None
shared_waterfall_global = None
monitor_running_event = None
reload_analyzer_event = None
monitor_process = None
zc = None
zc_info = None
# -------------------------------

def _apply_live_radar_event(payload):
    if not isinstance(payload, dict):
        return
    action = payload.get("action")
    with live_radar_lock:
        if action == "update":
            sp = payload.get("species")
            if sp:
                live_radar_telemetry[sp] = {
                    "snr": float(payload.get("snr", 0.0)),
                    "confidence": float(payload.get("confidence", 0.0)),
                    "timestamp": str(payload.get("timestamp", "")),
                    "geo_prob": float(payload.get("geo_prob", 0.0)),
                    "updated_epoch": float(payload.get("updated_epoch", time.time()))
                }
        elif action == "clear_species":
            sp = payload.get("species")
            if sp:
                live_radar_telemetry.pop(sp, None)
        elif action == "clear_all":
            live_radar_telemetry.clear()

def publish_live_radar_event(payload):
    if live_radar_queue_global is not None:
        try:
            live_radar_queue_global.put_nowait(payload)
        except Exception:
            pass
    else:
        _apply_live_radar_event(payload)

def drain_live_radar_queue():
    if live_radar_queue_global is None:
        return
    while True:
        try:
            item = live_radar_queue_global.get_nowait()
            _apply_live_radar_event(item)
        except queue.Empty:
            break
        except Exception:
            break

def sanitize_radar_distance_species(rules_str):
    if not rules_str:
        return ""
    cleaned = []
    for part in str(rules_str).split(','):
        token = part.strip()
        if not token:
            continue
        norm = token.lstrip('-').strip().lower()
        if norm in ("alle", "neu"):
            continue
        cleaned.append(token)
    return ", ".join(cleaned)
WATERFALL_HEIGHT = 150
MAX_FREQ = 20000
freq_resolution = RATE / CHUNK
max_bin = int(MAX_FREQ / freq_resolution)
latest_waterfall_data = np.zeros((WATERFALL_HEIGHT, max_bin), dtype=np.float32)


DEFAULT_BIRD_TRANSLATIONS = {
    # Meisen & Baumläufer
    "Great Tit": "Kohlmeise", "Eurasian Blue Tit": "Blaumeise", "Coal Tit": "Tannenmeise", 
    "Crested Tit": "Haubenmeise", "Marsh Tit": "Sumpfmeise", "Willow Tit": "Weidenmeise", 
    "Long-tailed Tit": "Schwanzmeise", "Eurasian Nuthatch": "Kleiber", 
    "Eurasian Treecreeper": "Waldbaumläufer", "Short-toed Treecreeper": "Gartenbaumläufer",
    
    # Finken & Sperlinge
    "House Sparrow": "Haussperling", "Eurasian Tree Sparrow": "Feldsperling",
    "Common Chaffinch": "Buchfink", "European Greenfinch": "Grünfink", "European Goldfinch": "Stieglitz",
    "Eurasian Siskin": "Erlenzeisig", "Common Linnet": "Bluthänfling", "Eurasian Linnet": "Bluthänfling", "Eurasian Bullfinch": "Gimpel (Dompfaff)",
    "Hawfinch": "Kernbeißer", "Yellowhammer": "Goldammer", "Common Reed Bunting": "Rohrammer", "Reed Bunting": "Rohrammer", "Common Reed-Bunting": "Rohrammer",
    
    # Drosseln, Grasmücken & Fliegenschnäpper
    "Eurasian Blackbird": "Amsel", "Song Thrush": "Singdrossel", "Mistle Thrush": "Misteldrossel",
    "Fieldfare": "Wacholderdrossel", "Redwing": "Rotdrossel", "Ring Ouzel": "Ringdrossel",
    "European Robin": "Rotkehlchen", "Common Nightingale": "Nachtigall", 
    "Black Redstart": "Hausrotschwanz", "Common Redstart": "Gartenrotschwanz",
    "Eurasian Blackcap": "Mönchsgrasmücke", "Garden Warbler": "Gartengrasmücke", 
    "Common Whitethroat": "Dorngrasmücke", "Lesser Whitethroat": "Klappergrasmücke",
    "Common Chiffchaff": "Zilpzalp", "Willow Warbler": "Fitis", "Wood Warbler": "Waldlaubsänger",
    "Icterine Warbler": "Gelbspötter",
    "Goldcrest": "Wintergoldhähnchen", "Firecrest": "Sommergoldhähnchen",
    "Spotted Flycatcher": "Grauschnäpper", "European Pied Flycatcher": "Trauerschnäpper",
    "European Stonechat": "Schwarzkehlchen", "Whinchat": "Braunkehlchen", "Northern Wheatear": "Steinschmätzer",
    "Eurasian Wren": "Zaunkönig", "Dunnock": "Heckenbraunelle",
    
    # Schwalben & Segler
    "Common Swift": "Mauersegler", "Barn Swallow": "Rauchschwalbe", "Common House-Martin": "Mehlschwalbe",
    
    # Spechte
    "Great Spotted Woodpecker": "Buntspecht", "Middle Spotted Woodpecker": "Mittelspecht", 
    "Lesser Spotted Woodpecker": "Kleinspecht", "Black Woodpecker": "Schwarzspecht", 
    "European Green Woodpecker": "Grünspecht", "Eurasian Green Woodpecker": "Grünspecht", "Grey-headed Woodpecker": "Grauspecht", "Eurasian Wryneck": "Wendehals",
    
    # Rabenvögel & Stare
    "Common Starling": "Star", "Eurasian Magpie": "Elster", "Eurasian Jay": "Eichelhäher",
    "Eurasian Jackdaw": "Dohle", "Rook": "Saatkrähe", "Carrion Crow": "Rabenkrähe", 
    "Hooded Crow": "Nebelkrähe", "Northern Raven": "Kolkrabe",
    
    # Tauben, Kuckuck & Fasan
    "Common Wood-Pigeon": "Ringeltaube", "Eurasian Collared-Dove": "Türkentaube", 
    "Feral Pigeon": "Straßentaube", "Rock Pigeon": "Felsentaube", "Stock Dove": "Hohltaube", "European Turtle-Dove": "Turteltaube",
    "Common Cuckoo": "Kuckuck", "Ring-necked Pheasant": "Jagdfasan",
    
    # Greifvögel & Eulen
    "Eurasian Kestrel": "Turmfalke", "Common Buzzard": "Mäusebussard", "Red Kite": "Rotmilan",
    "Northern Goshawk": "Habicht", "Eurasian Sparrowhawk": "Sperber", 
    "Tawny Owl": "Waldkauz", "Barn Owl": "Schleiereule", "Little Owl": "Steinkauz", "Long-eared Owl": "Waldohreule",
    
    # Wasservögel & Reiher
    "Gray Heron": "Graureiher", "Grey Heron": "Graureiher", "Great Egret": "Silberreiher",
    "White Stork": "Weißstorch", "Black Stork": "Schwarzstorch",
    "Mute Swan": "Höckerschwan", "Greylag Goose": "Graugans", "Graylag Goose": "Graugans", "Canada Goose": "Kanadagans",
    "Mallard": "Stockente", "Eurasian Teal": "Krickente", "Tufted Duck": "Reiherente", "Gadwall": "Schnatterente",
    "Great Crested Grebe": "Haubentaucher", "Little Grebe": "Zwergtaucher", "Great Cormorant": "Kormoran",
    "Water Rail": "Wasserralle", "Common Moorhen": "Teichhuhn", "Eurasian Coot": "Blässhuhn",
    "Black-headed Gull": "Lachmöwe", "Common Kingfisher": "Eisvogel",
    
    # Stelzen & Pieper
    "White Wagtail": "Bachstelze", "Grey Wagtail": "Gebirgsstelze", "Gray Wagtail": "Gebirgsstelze", "Western Yellow Wagtail": "Schafstelze",
    "Tree Pipit": "Baumpieper", "Meadow Pipit": "Wiesenpieper", "Water Pipit": "Bergpieper",
    "Eurasian Hoopoe": "Wiedehopf", "Common Crane": "Kranich", "Eurasian Golden Oriole": "Pirol", "Common Raven": "Kolkrabe",
    
    # Lerchen
    "Eurasian Skylark": "Feldlerche", "Wood Lark": "Heckenlerche",
    
    # Würger & BirdNET V3.0 Taxonomie-Ergänzungen
    "Red-backed Shrike": "Neuntöter",
    "Eurasian Chaffinch": "Buchfink", "Common Blackbird": "Amsel", "Western Barn Owl": "Schleiereule",
    "Western House Martin": "Mehlschwalbe", "Western Jackdaw": "Dohle", "Eurasian Goshawk": "Habicht",
    "Common Wood Pigeon": "Ringeltaube", "Eurasian Collared Dove": "Türkentaube", "Common Kestrel": "Turmfalke",
    "Common Hoopoe": "Wiedehopf", "Common Pheasant": "Jagdfasan", "Rock Dove": "Felsentaube",
    "European Turtle Dove": "Turteltaube", "Western Cattle Egret": "Kuhreiher", "Sand Martin": "Uferschwalbe",
    "Redpoll": "Birkenzeisig"
}

# Bidirektionales Taxonomie-Mapping zwischen BirdNET V2.4 (Clements) und BirdNET V3.0 (AviList)
V24_TO_V30_EN_MAP = {
    "Arctic Loon": "Black-throated Loon",
    "Bank Swallow": "Sand Martin",
    "Barn Owl": "Western Barn Owl",
    "Black-bellied Plover": "Grey Plover",
    "Black-crowned Night-Heron": "Black-crowned Night Heron",
    "Brant": "Brant Goose",
    "Cattle Egret": "Western Cattle Egret",
    "Common Chaffinch": "Eurasian Chaffinch",
    "Common Grasshopper-Warbler": "Common Grasshopper Warbler",
    "Common House-Martin": "Western House Martin",
    "Common Raven": "Northern Raven",
    "Common Redpoll": "Redpoll",
    "Common Reed-Bunting": "Common Reed Bunting",
    "Common Wood-Pigeon": "Common Wood Pigeon",
    "Eared Grebe": "Black-necked Grebe",
    "Eurasian Blackbird": "Common Blackbird",
    "Eurasian Collared-Dove": "Eurasian Collared Dove",
    "Eurasian Crag-Martin": "Eurasian Crag Martin",
    "Eurasian Green Woodpecker": "European Green Woodpecker",
    "Eurasian Hoopoe": "Common Hoopoe",
    "Eurasian Jackdaw": "Western Jackdaw",
    "Eurasian Kestrel": "Common Kestrel",
    "Eurasian Linnet": "Common Linnet",
    "Eurasian Marsh-Harrier": "Western Marsh Harrier",
    "Eurasian Moorhen": "Common Moorhen",
    "Eurasian Nightjar": "European Nightjar",
    "Eurasian Nutcracker": "Northern Nutcracker",
    "Eurasian Penduline-Tit": "Eurasian Penduline Tit",
    "Eurasian Pygmy-Owl": "Eurasian Pygmy Owl",
    "Eurasian Reed Warbler": "Common Reed Warbler",
    "Eurasian Scops-Owl": "Eurasian Scops Owl",
    "European Golden-Plover": "European Golden Plover",
    "European Honey-buzzard": "European Honey Buzzard",
    "European Starling": "Common Starling",
    "European Storm-Petrel": "European Storm Petrel",
    "European Turtle-Dove": "European Turtle Dove",
    "Gray Heron": "Grey Heron",
    "Gray Partridge": "Grey Partridge",
    "Gray Wagtail": "Grey Wagtail",
    "Gray-headed Woodpecker": "Grey-headed Woodpecker",
    "Graylag Goose": "Greylag Goose",
    "Great Bittern": "Eurasian Bittern",
    "Great Gray Shrike": "Great Grey Shrike",
    "Greater Whitethroat": "Common Whitethroat",
    "Herring Gull": "European Herring Gull",
    "Leach's Storm-Petrel": "Leach's Storm Petrel",
    "Northern Goshawk": "Eurasian Goshawk",
    "Reed Bunting": "Common Reed Bunting",
    "Ring-necked Pheasant": "Common Pheasant",
    "Rock Pigeon": "Rock Dove",
    "Rock Pipit": "European Rock Pipit",
    "Rough-legged Hawk": "Rough-legged Buzzard",
    "Rufous-tailed Rock-Thrush": "Common Rock Thrush",
    "Taiga Bean-Goose": "Taiga Bean Goose",
    "Tundra Bean-Goose": "Tundra Bean Goose",
    "Whimbrel": "Eurasian Whimbrel",
    "Wood Lark": "Woodlark",
    "Yellow-billed Chough": "Alpine Chough"
}
V30_TO_V24_EN_MAP = {v: k for k, v in V24_TO_V30_EN_MAP.items() if k != "Common Reed-Bunting"}

V24_TO_V30_SCI_MAP = {
    "Apus melba": "Tachymarptis melba",
    "Emberiza melanocephala": "Melophus melanocephalus",
    "Bubulcus ibis": "Ardea ibis",
    "Charadrius morinellus": "Eudromias morinellus",
    "Corvus monedula": "Coloeus monedula",
    "Troglodytes troglodytes": "Nannus troglodytes",
    "Ixobrychus minutus": "Botaurus minutus",
    "Charadrius dubius": "Thinornis dubius",
    "Accipiter gentilis": "Astur gentilis",
    "Emberiza schoeniclus": "Schoeniclus schoeniclus"
}
V30_TO_V24_SCI_MAP = {v: k for k, v in V24_TO_V30_SCI_MAP.items()}

def canonicalize_v3_eng_name(name):
    s = str(name or "").strip()
    return V24_TO_V30_EN_MAP.get(s, s)

def load_dictionary():
    if os.path.exists(DICTIONARY_FILE):
        try:
            with open(DICTIONARY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return DEFAULT_BIRD_TRANSLATIONS

def save_dictionary(dict_data):
    try:
        with open(DICTIONARY_FILE, 'w', encoding='utf-8') as f:
            json.dump(dict_data, f, ensure_ascii=True)
    except Exception:
        pass

def get_bird_dictionary():
    raw_dict = load_dictionary()
    flat_dict = {}
    for k, v in raw_dict.items():
        if isinstance(v, dict):
            trans = v.get("translation", "")
            val = trans if str(trans).strip() != "" else k
        else:
            val = v if str(v).strip() != "" else k
        flat_dict[k] = val
        canon_k = canonicalize_v3_eng_name(k)
        if canon_k not in flat_dict:
            flat_dict[canon_k] = val
    return flat_dict

def lookup_dict_entry(eng_species, full_bird_dict):
    """Sucht einen Eintrag im Wörterbuch (unterstützt V3.0-Keys sowie Legacy-V2.4-Synonyme)."""
    if not full_bird_dict or not eng_species:
        return None, None
    if eng_species in full_bird_dict:
        val = full_bird_dict[eng_species]
        return eng_species, (val if isinstance(val, dict) else {"translation": str(val)})
    canon = canonicalize_v3_eng_name(eng_species)
    if canon in full_bird_dict:
        val = full_bird_dict[canon]
        return canon, (val if isinstance(val, dict) else {"translation": str(val)})
    legacy = V30_TO_V24_EN_MAP.get(eng_species)
    if legacy and legacy in full_bird_dict:
        val = full_bird_dict[legacy]
        return legacy, (val if isinstance(val, dict) else {"translation": str(val)})
    return None, None

# --- BIRDNET V3.0.0 LABEL-KATALOG, GEOMODEL-ADAPTER & TFLITE-ANALYZER ---
_v3_catalog_cache = None
_v3_catalog_lock = threading.Lock()
_geo_adapter_instance = None
_geo_adapter_lock = threading.Lock()

def _ensure_keras_home_accessible():
    """Verhindert PermissionError beim Import von TensorFlow, falls ~/.keras nicht lesbar ist."""
    if "KERAS_HOME" in os.environ:
        return
    keras_cfg = os.path.join(os.path.expanduser("~"), ".keras", "keras.json")
    try:
        if os.path.exists(keras_cfg):
            with open(keras_cfg, "r", encoding="utf-8"):
                pass
    except PermissionError:
        import tempfile
        os.environ["KERAS_HOME"] = tempfile.gettempdir()
    except Exception:
        pass

def _create_tflite_interpreter(model_path, num_threads=4):
    """Erstellt einen TFLite-/LiteRT-Interpreter für BirdNET V3.0.0."""
    try:
        from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter
        return LiteRTInterpreter(model_path=model_path, num_threads=num_threads)
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter as TFLiteRuntimeInterpreter
        return TFLiteRuntimeInterpreter(model_path=model_path, num_threads=num_threads)
    except ImportError:
        pass
    _ensure_keras_home_accessible()
    import warnings
    import tensorflow as tf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tf.lite.Interpreter(model_path=model_path, num_threads=num_threads)

def is_valid_v3_labels_csv_file(path):
    """Prüft, ob eine gültige BirdNET V3.0 Labels-CSV vorliegt (kein LFS-Pointer / kein HTML-Fehler)."""
    try:
        if not path or not os.path.isfile(path):
            return False, "Label-Datei (CSV) fehlt im Ordner 'model/'."
        fsize = os.path.getsize(path)
        if fsize < 1024:
            with open(path, "rb") as f:
                head = f.read(128)
            if b"git-lfs" in head:
                return False, "Label-Datei ist nur ein Git-LFS-Zeiger (echte CSV muss geladen werden)."
            return False, f"Label-Datei zu klein ({fsize} Bytes)."
        if fsize < BIRDNET_V3_LABELS_MIN_BYTES:
            return False, f"Label-Datei unvollständig ({fsize / (1024*1024):.1f} MB)."
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            first_line = f.readline().strip()
        if "scientific_name" not in first_line or "taxon_group" not in first_line:
            return False, "Ungültiger CSV-Header in Label-Datei."
        return True, ""
    except Exception as e:
        return False, f"Fehler beim Prüfen der Label-Datei: {e}"

def is_valid_v3_tflite_file(path):
    """Prüft, ob eine gültige BirdNET V3.0 TFLite-Modelldatei vorliegt (TFL3-Header & Mindestgröße)."""
    try:
        if not path or not os.path.isfile(path):
            return False, "Modelldatei (.tflite) fehlt im Ordner 'model/'."
        fsize = os.path.getsize(path)
        if fsize < 1024:
            with open(path, "rb") as f:
                head = f.read(128)
            if b"git-lfs" in head:
                return False, "Modelldatei ist nur ein Git-LFS-Zeiger (328-MB-Modell muss geladen werden)."
            return False, f"Modelldatei zu klein ({fsize} Bytes)."
        if fsize < BIRDNET_V3_MODEL_MIN_BYTES:
            return False, f"Modelldatei unvollständig ({fsize / (1024*1024):.1f} MB statt ~328 MB)."
        with open(path, "rb") as f:
            magic = f.read(16)
        if len(magic) < 8 or magic[4:8] != b"TFL3":
            return False, "Ungültiges Dateiformat (kein TFLite TFL3-Header)."
        return True, ""
    except Exception as e:
        return False, f"Fehler beim Prüfen der Modelldatei: {e}"

def _find_v3_labels_csv_path():
    if os.path.exists(BIRDNET_V3_LABELS_PATH):
        return BIRDNET_V3_LABELS_PATH
    if os.path.exists(LOCAL_MODEL_DIR):
        for fname in sorted(os.listdir(LOCAL_MODEL_DIR)):
            if fname.lower().endswith("labels.csv"):
                return os.path.join(LOCAL_MODEL_DIR, fname)
    return BIRDNET_V3_LABELS_PATH

def _find_v3_model_tflite_path():
    if os.path.exists(BIRDNET_V3_MODEL_PATH):
        return BIRDNET_V3_MODEL_PATH
    if os.path.exists(LOCAL_MODEL_DIR):
        for fname in sorted(os.listdir(LOCAL_MODEL_DIR)):
            fl = fname.lower()
            if fl.endswith(".tflite") and "v2.4" not in fl and "geomodel" not in fl and "mdata" not in fl:
                return os.path.join(LOCAL_MODEL_DIR, fname)
    return BIRDNET_V3_MODEL_PATH

def _find_v24_model_and_labels():
    """Sucht vorhandene BirdNET-V2.4-Dateien zuerst im lokalen Ordner 'model/' und danach im installierten Paket 'birdnetlib'."""
    candidates = [
        (
            os.path.join(LOCAL_MODEL_DIR, BIRDNET_V24_MODEL_FILENAME),
            os.path.join(LOCAL_MODEL_DIR, BIRDNET_V24_LABELS_FILENAME),
            "model/"
        )
    ]
    try:
        import importlib.util
        spec = importlib.util.find_spec("birdnetlib")
        if spec and spec.origin:
            bdir = os.path.join(os.path.dirname(spec.origin), "models", "analyzer")
            candidates.append((
                os.path.join(bdir, BIRDNET_V24_MODEL_FILENAME),
                os.path.join(bdir, BIRDNET_V24_LABELS_FILENAME),
                "birdnetlib"
            ))
    except Exception:
        pass

    for m_path, l_path, src_tag in candidates:
        try:
            if (
                os.path.isfile(m_path)
                and os.path.getsize(m_path) > 10 * 1024 * 1024
                and os.path.isfile(l_path)
                and os.path.getsize(l_path) > 50 * 1024
            ):
                return m_path, l_path, src_tag
        except Exception:
            continue
    return None, None, None

def invalidate_v3_catalog_cache():
    global _v3_catalog_cache
    with _v3_catalog_lock:
        _v3_catalog_cache = None

def load_v3_aves_catalog():
    """Lädt und cached BirdNET+_V3.0_Global_12K_Labels.csv (mit automatischem Fallback auf V2.4 Labels.txt, falls CSV noch heruntergeladen wird)."""
    global _v3_catalog_cache
    csv_path = _find_v3_labels_csv_path()
    csv_ok, _ = is_valid_v3_labels_csv_file(csv_path)

    if _v3_catalog_cache is not None:
        if not (_v3_catalog_cache.get("is_fallback_v24") and csv_ok):
            return _v3_catalog_cache

    with _v3_catalog_lock:
        if _v3_catalog_cache is not None:
            if not (_v3_catalog_cache.get("is_fallback_v24") and csv_ok):
                return _v3_catalog_cache

        if csv_ok:
            raw_rows = []
            max_ix = -1
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ix = int(row["ix"])
                    if ix > max_ix:
                        max_ix = ix
                    raw_rows.append((ix, row))

            num_classes = max_ix + 1
            all_entries = [None] * num_classes
            aves_mask = np.zeros(num_classes, dtype=bool)
            aves_entries = []
            by_common_lower = {}
            by_sci_lower = {}
            by_de_lower = {}
            api_labels_list = []
            api_labels_de = {}

            for ix, row in raw_rows:
                sci = (row.get("scientific_name") or "").strip()
                com = (row.get("common_name") or row.get("common_name_en") or "").strip()
                de = (row.get("common_name_de") or "").strip()
                tg = (row.get("taxon_group") or "").strip()
                lbl = f"{sci}_{com}" if sci and com else (com or sci)
                entry = {
                    "ix": ix,
                    "birdnet_id": (row.get("birdnet_id") or "").strip(),
                    "scientific_name": sci,
                    "common_name": com,
                    "common_name_de": de,
                    "taxon_group": tg,
                    "ebird_code": (row.get("ebird_code") or "").strip(),
                    "label": lbl
                }
                all_entries[ix] = entry
                if tg == "Aves":
                    aves_mask[ix] = True
                    aves_entries.append(entry)
                    api_labels_list.append(lbl)
                    if de:
                        api_labels_de[lbl] = de
                        by_de_lower.setdefault(de.lower(), entry)
                    if com:
                        by_common_lower[com.lower()] = entry
                        by_common_lower[com.lower().replace("-", " ")] = entry
                    if sci:
                        by_sci_lower[sci.lower()] = entry

            for v24_en, v30_en in V24_TO_V30_EN_MAP.items():
                target = by_common_lower.get(v30_en.lower())
                if target is not None:
                    by_common_lower.setdefault(v24_en.lower(), target)
                    by_common_lower.setdefault(v24_en.lower().replace("-", " "), target)
            for v24_sci, v30_sci in V24_TO_V30_SCI_MAP.items():
                target = by_sci_lower.get(v30_sci.lower())
                if target is not None:
                    by_sci_lower.setdefault(v24_sci.lower(), target)

            _v3_catalog_cache = {
                "csv_path": csv_path,
                "is_fallback_v24": False,
                "num_classes": num_classes,
                "all_entries": all_entries,
                "aves_mask": aves_mask,
                "aves_entries": aves_entries,
                "by_common_lower": by_common_lower,
                "by_sci_lower": by_sci_lower,
                "by_de_lower": by_de_lower,
                "api_labels_list": api_labels_list,
                "api_labels_de": api_labels_de
            }
            return _v3_catalog_cache

        # Fallback: V2.4 Labels.txt nutzen, damit Web-UI & APIs auch ohne V3.0-CSV sofort funktionieren
        _, v24_labels_path, _ = _find_v24_model_and_labels()
        if not v24_labels_path:
            raise FileNotFoundError(f"Weder BirdNET V3.0 Labels ({csv_path}) noch V2.4 Fallback-Labels gefunden.")

        all_entries = []
        aves_entries = []
        by_common_lower = {}
        by_sci_lower = {}
        by_de_lower = {}
        api_labels_list = []
        api_labels_de = {}
        raw_dict = load_dictionary()
        en_to_de = {}
        for dk, dv in raw_dict.items():
            tr = dv.get("translation", "") if isinstance(dv, dict) else str(dv)
            if str(tr).strip():
                en_to_de[dk.lower()] = str(tr).strip()
                v24_alias = V30_TO_V24_EN_MAP.get(dk)
                if v24_alias:
                    en_to_de[v24_alias.lower()] = str(tr).strip()

        with open(v24_labels_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]

        for ix, ln in enumerate(lines):
            parts = ln.split("_", 1)
            sci = parts[0].strip() if len(parts) > 1 else ""
            com = parts[1].strip() if len(parts) > 1 else ln
            de = en_to_de.get(com.lower(), "")
            entry = {
                "ix": ix,
                "birdnet_id": "",
                "scientific_name": sci,
                "common_name": com,
                "common_name_de": de,
                "taxon_group": "Aves",
                "ebird_code": "",
                "label": ln
            }
            all_entries.append(entry)
            aves_entries.append(entry)
            api_labels_list.append(ln)
            if de:
                api_labels_de[ln] = de
                by_de_lower.setdefault(de.lower(), entry)
            if com:
                by_common_lower[com.lower()] = entry
                by_common_lower[com.lower().replace("-", " ")] = entry
                if com in V24_TO_V30_EN_MAP:
                    v3_c = V24_TO_V30_EN_MAP[com]
                    by_common_lower.setdefault(v3_c.lower(), entry)
            if sci:
                by_sci_lower[sci.lower()] = entry
                if sci in V24_TO_V30_SCI_MAP:
                    by_sci_lower.setdefault(V24_TO_V30_SCI_MAP[sci].lower(), entry)

        _v3_catalog_cache = {
            "csv_path": v24_labels_path,
            "is_fallback_v24": True,
            "num_classes": len(all_entries),
            "all_entries": all_entries,
            "aves_mask": np.ones(len(all_entries), dtype=bool),
            "aves_entries": aves_entries,
            "by_common_lower": by_common_lower,
            "by_sci_lower": by_sci_lower,
            "by_de_lower": by_de_lower,
            "api_labels_list": api_labels_list,
            "api_labels_de": api_labels_de
        }
        return _v3_catalog_cache

def resolve_v3_aves_entry(query_name, allow_de=True):
    """Löst einen englischen (V3.0/V2.4), wissenschaftlichen, 'Sci_Common'- oder optional deutschen Namen in den V3.0-Aves-Eintrag auf."""
    if not query_name:
        return None
    catalog = load_v3_aves_catalog()
    raw = str(query_name).strip()
    if not raw:
        return None

    if "_" in raw:
        s_part, c_part = raw.split("_", 1)
        if s_part.strip().lower() in catalog["by_sci_lower"]:
            return catalog["by_sci_lower"][s_part.strip().lower()]
        if c_part.strip().lower() in catalog["by_common_lower"]:
            return catalog["by_common_lower"][c_part.strip().lower()]

    clean = raw.lower()
    if clean in catalog["by_common_lower"]:
        return catalog["by_common_lower"][clean]
    if clean in catalog["by_sci_lower"]:
        return catalog["by_sci_lower"][clean]
    if allow_de and clean in catalog["by_de_lower"]:
        return catalog["by_de_lower"][clean]

    clean_norm = clean.replace("-", " ")
    if clean_norm in catalog["by_common_lower"]:
        return catalog["by_common_lower"][clean_norm]

    if "grey" in clean_norm:
        us = clean_norm.replace("grey", "gray")
        if us in catalog["by_common_lower"]:
            return catalog["by_common_lower"][us]
    if "gray" in clean_norm:
        uk = clean_norm.replace("gray", "grey")
        if uk in catalog["by_common_lower"]:
            return catalog["by_common_lower"][uk]

    for p in ("eurasian ", "european ", "common ", "northern ", "western ", "eastern "):
        cand = p + clean_norm
        if cand in catalog["by_common_lower"]:
            return catalog["by_common_lower"][cand]
        if clean_norm.startswith(p):
            cand2 = clean_norm[len(p):]
            if cand2 in catalog["by_common_lower"]:
                return catalog["by_common_lower"][cand2]
    return None


class GeoProbabilityResult:
    """Schnelles Lookup-Objekt für Standort- und Wochenwahrscheinlichkeiten über V3.0- und V2.4-Taxonomie."""
    def __init__(self, by_sci_lower, by_com_lower):
        self.by_sci_lower = by_sci_lower
        self.by_com_lower = by_com_lower

    def get_prob(self, common_name="", scientific_name=""):
        if scientific_name:
            s_low = scientific_name.strip().lower()
            if s_low in self.by_sci_lower:
                return self.by_sci_lower[s_low]
            s_v24 = V30_TO_V24_SCI_MAP.get(scientific_name.strip(), "").lower()
            if s_v24 and s_v24 in self.by_sci_lower:
                return self.by_sci_lower[s_v24]
            s_v30 = V24_TO_V30_SCI_MAP.get(scientific_name.strip(), "").lower()
            if s_v30 and s_v30 in self.by_sci_lower:
                return self.by_sci_lower[s_v30]

        if common_name:
            entry = resolve_v3_aves_entry(common_name, allow_de=True)
            if entry is not None:
                e_sci = entry["scientific_name"].lower()
                if e_sci in self.by_sci_lower:
                    return self.by_sci_lower[e_sci]
                e_sci_24 = V30_TO_V24_SCI_MAP.get(entry["scientific_name"], "").lower()
                if e_sci_24 and e_sci_24 in self.by_sci_lower:
                    return self.by_sci_lower[e_sci_24]
                e_com = entry["common_name"].lower()
                if e_com in self.by_com_lower:
                    return self.by_com_lower[e_com]

            c_low = common_name.strip().lower()
            if c_low in self.by_com_lower:
                return self.by_com_lower[c_low]
            c_norm = c_low.replace("-", " ")
            if c_norm in self.by_com_lower:
                return self.by_com_lower[c_norm]
            c_v24 = V30_TO_V24_EN_MAP.get(common_name.strip(), "").lower()
            if c_v24 and c_v24 in self.by_com_lower:
                return self.by_com_lower[c_v24]
        return 0.0


class GeoModelAdapter:
    """Gecachter Geomodel-Adapter mit bidirektionalem Taxonomie-Mapping (V3.0 <-> V2.4)."""
    def __init__(self):
        self._lock = threading.Lock()
        self._cache = {}
        self._max_cache = 256
        _ensure_keras_home_accessible()
        with open(os.devnull, "w") as f_null, contextlib.redirect_stdout(f_null), contextlib.redirect_stderr(f_null):
            from birdnetlib.species import SpeciesList
            self._sl = SpeciesList()

    def predict(self, lat, lon, dt=None):
        if dt is None:
            dt = datetime.datetime.now()
        d_obj = dt.date() if isinstance(dt, datetime.datetime) else dt
        cache_key = (round(float(lat), 4), round(float(lon), 4), d_obj.year, d_obj.month, d_obj.day)
        with self._lock:
            if cache_key in self._cache:
                return self._cache[cache_key]

            with open(os.devnull, "w") as f_null, contextlib.redirect_stdout(f_null), contextlib.redirect_stderr(f_null):
                pred_list = self._sl.return_list(lat=float(lat), lon=float(lon), date=d_obj, threshold=0.0)

            by_sci = {}
            by_com = {}
            for p in pred_list:
                s_raw = (p.get("scientific_name") or "").strip()
                c_raw = (p.get("common_name") or "").strip()
                val = float(p.get("threshold", 0.0))
                if s_raw:
                    by_sci[s_raw.lower()] = val
                    if s_raw in V24_TO_V30_SCI_MAP:
                        by_sci[V24_TO_V30_SCI_MAP[s_raw].lower()] = val
                if c_raw:
                    by_com[c_raw.lower()] = val
                    by_com[c_raw.lower().replace("-", " ")] = val
                    if c_raw in V24_TO_V30_EN_MAP:
                        v3_c = V24_TO_V30_EN_MAP[c_raw]
                        by_com[v3_c.lower()] = val
                        by_com[v3_c.lower().replace("-", " ")] = val

            res = GeoProbabilityResult(by_sci, by_com)
            if len(self._cache) >= self._max_cache:
                self._cache.clear()
            self._cache[cache_key] = res
            return res


def get_geo_model_adapter():
    global _geo_adapter_instance
    if _geo_adapter_instance is not None:
        return _geo_adapter_instance
    with _geo_adapter_lock:
        if _geo_adapter_instance is None:
            _geo_adapter_instance = GeoModelAdapter()
        return _geo_adapter_instance


class BirdNetV3Analyzer:
    """Natives TFLite-Inferenzmodul für BirdNET+ V3.0 Global 12K (32 kHz Input, reine Aves-Auswertung)."""
    def __init__(self, model_path=None, num_threads=None):
        csv_path = _find_v3_labels_csv_path()
        csv_ok, csv_err = is_valid_v3_labels_csv_file(csv_path)
        if not csv_ok:
            raise FileNotFoundError(csv_err)

        self.model_path = model_path or _find_v3_model_tflite_path()
        tf_ok, tf_err = is_valid_v3_tflite_file(self.model_path)
        if not tf_ok:
            raise FileNotFoundError(tf_err)

        self.catalog = load_v3_aves_catalog()
        if self.catalog.get("is_fallback_v24"):
            invalidate_v3_catalog_cache()
            self.catalog = load_v3_aves_catalog()

        self.active_model_version = "V3.0.0"
        self.birdweather_algorithm = "3p0"
        self.is_fallback = False
        self.fallback_reason = ""
        self.species_count = len(self.catalog["aves_entries"])

        self.target_samples = int(BIRDNET_MODEL_RATE * RECORD_SECONDS)  # 96.000 Samples @ 32 kHz (3.0 s)
        threads = num_threads or max(1, min(8, (os.cpu_count() or 4)))
        self._lock = threading.Lock()

        self.interpreter = _create_tflite_interpreter(self.model_path, num_threads=threads)
        in_details = self.interpreter.get_input_details()
        self.input_index = in_details[0]["index"]
        self.interpreter.resize_tensor_input(self.input_index, [1, self.target_samples])
        self.interpreter.allocate_tensors()

        num_classes = self.catalog["num_classes"]
        out_details = self.interpreter.get_output_details()
        self.prob_output_index = None
        for od in out_details:
            shape = tuple(int(x) for x in od["shape"])
            if len(shape) == 2 and shape[1] == num_classes:
                self.prob_output_index = od["index"]
                break
        if self.prob_output_index is None:
            raise RuntimeError(f"Konnte Output-Tensor [1, {num_classes}] im Modell {self.model_path} nicht finden.")

        # Warmup-Lauf für XNNPACK Kernel-Initialisierung
        warm = np.zeros((1, self.target_samples), dtype=np.float32)
        self.interpreter.set_tensor(self.input_index, warm)
        self.interpreter.invoke()

        # Geomodel im selben Prozess vorwärmen
        self.geo_adapter = get_geo_model_adapter()

    def analyze_audio(self, raw_pcm_int16_bytes, sr=RATE, lat=-1.0, lon=-1.0, dt=None, min_conf=MIN_CONFIDENCE, occ_thresh=0.03):
        audio_f32 = np.frombuffer(raw_pcm_int16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if sr != BIRDNET_MODEL_RATE and len(audio_f32) > 0:
            if sr == 48000 and BIRDNET_MODEL_RATE == 32000:
                audio_32k = signal.resample_poly(audio_f32, 2, 3).astype(np.float32)
            else:
                g = math.gcd(int(BIRDNET_MODEL_RATE), int(sr))
                audio_32k = signal.resample_poly(audio_f32, int(BIRDNET_MODEL_RATE) // g, int(sr) // g).astype(np.float32)
        else:
            audio_32k = audio_f32

        audio_32k = np.clip(audio_32k, -1.0, 1.0)
        if len(audio_32k) < self.target_samples:
            audio_32k = np.pad(audio_32k, (0, self.target_samples - len(audio_32k)))
        elif len(audio_32k) > self.target_samples:
            audio_32k = audio_32k[:self.target_samples]

        input_tensor = audio_32k.reshape(1, self.target_samples)
        with self._lock:
            self.interpreter.set_tensor(self.input_index, input_tensor)
            self.interpreter.invoke()
            probs = self.interpreter.get_tensor(self.prob_output_index)[0].copy()

        # Strikt auf Vögel (taxon_group == "Aves") und >= min_conf filtern
        aves_probs = np.where(self.catalog["aves_mask"], probs, 0.0)
        cand_indices = np.where(aves_probs >= float(min_conf))[0]
        if len(cand_indices) > 1:
            cand_indices = cand_indices[np.argsort(aves_probs[cand_indices])[::-1]]

        geo_filter_active = (
            lat is not None and lon is not None
            and not (float(lat) == -1.0 and float(lon) == -1.0)
        )
        geo_lookup = self.geo_adapter.predict(lat, lon, dt=dt) if geo_filter_active else None

        valid_detections = []
        all_detections = []
        all_entries = self.catalog["all_entries"]
        for idx in cand_indices:
            entry = all_entries[int(idx)]
            if entry is None or entry["taxon_group"] != "Aves":
                continue
            conf_val = float(aves_probs[int(idx)])
            sci = entry["scientific_name"]
            com = entry["common_name"]
            geo_p = geo_lookup.get_prob(com, sci) if geo_lookup is not None else 1.0
            det_dict = {
                "common_name": com,
                "scientific_name": sci,
                "common_name_de": entry["common_name_de"],
                "label": entry["label"],
                "confidence": conf_val,
                "geo_prob": float(geo_p),
                "start_time": 0.0,
                "end_time": float(RECORD_SECONDS)
            }
            all_detections.append(det_dict)
            if (not geo_filter_active) or (geo_p >= float(occ_thresh)):
                valid_detections.append(det_dict)

        return valid_detections, all_detections, geo_lookup


class BirdNetV24FallbackAnalyzer:
    """Kompatibler BirdNET-V2.4-Fallback-Analyzer (nutzt lokale V2.4-Dateien oder das in birdnetlib enthaltene V2.4-Modell)."""
    def __init__(self, reason=""):
        _ensure_keras_home_accessible()
        m_path, l_path, src_tag = _find_v24_model_and_labels()
        if not m_path or not l_path:
            raise FileNotFoundError("Kein BirdNET V2.4 Fallback-Modell gefunden.")

        import birdnetlib.analyzer
        from birdnetlib.analyzer import Analyzer as LegacyAnalyzer
        from birdnetlib import RecordingBuffer as LegacyRecordingBuffer

        birdnetlib.analyzer.MODEL_PATH = m_path
        birdnetlib.analyzer.LABEL_PATH = l_path
        self._LegacyRecordingBuffer = LegacyRecordingBuffer
        self._lock = threading.Lock()
        with open(os.devnull, "w") as f_null, contextlib.redirect_stdout(f_null), contextlib.redirect_stderr(f_null):
            self._bnet_analyzer = LegacyAnalyzer()

        self.geo_adapter = get_geo_model_adapter()
        self.active_model_version = "V2.4"
        self.birdweather_algorithm = "2p4"
        self.is_fallback = True
        self.fallback_reason = str(reason or "").strip()
        self.fallback_source = src_tag
        self.species_count = 6522

    def analyze_audio(self, raw_pcm_int16_bytes, sr=RATE, lat=-1.0, lon=-1.0, dt=None, min_conf=MIN_CONFIDENCE, occ_thresh=0.03):
        if dt is None:
            dt = datetime.datetime.now()
        audio_f32 = np.frombuffer(raw_pcm_int16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if int(sr) != 48000 and len(audio_f32) > 0:
            g = math.gcd(48000, int(sr))
            audio_48k = signal.resample_poly(audio_f32, 48000 // g, int(sr) // g).astype(np.float32)
        else:
            audio_48k = audio_f32

        with self._lock:
            rec = self._LegacyRecordingBuffer(
                self._bnet_analyzer,
                audio_48k,
                48000,
                lat=lat,
                lon=lon,
                date=dt,
                min_conf=float(min_conf),
                filter_threshold=float(occ_thresh)
            )
            with open(os.devnull, "w") as f_null, contextlib.redirect_stdout(f_null), contextlib.redirect_stderr(f_null):
                rec.analyze()

        geo_filter_active = (
            lat is not None and lon is not None
            and not (float(lat) == -1.0 and float(lon) == -1.0)
        )
        geo_lookup = self.geo_adapter.predict(lat, lon, dt=dt) if geo_filter_active else None

        valid_labels = {d.get("label") for d in (rec.detections or [])}
        valid_detections = []
        all_detections = []

        if hasattr(rec, "detection_list") and rec.detection_list:
            for raw_d in rec.detection_list:
                conf_val = float(raw_d.confidence)
                if conf_val < float(min_conf):
                    continue
                lbl = str(getattr(raw_d, "label", ""))
                parts = lbl.split("_", 1)
                sci = getattr(raw_d, "scientific_name", "") or (parts[0] if len(parts) > 1 else "")
                com_raw = getattr(raw_d, "common_name", "") or (parts[1] if len(parts) > 1 else lbl)
                com_canon = canonicalize_v3_eng_name(com_raw)
                geo_p = geo_lookup.get_prob(com_canon, sci) if geo_lookup is not None else 1.0
                det_dict = {
                    "common_name": com_canon,
                    "scientific_name": V24_TO_V30_SCI_MAP.get(sci, sci),
                    "common_name_de": "",
                    "label": lbl,
                    "confidence": conf_val,
                    "geo_prob": float(geo_p),
                    "start_time": 0.0,
                    "end_time": float(RECORD_SECONDS)
                }
                all_detections.append(det_dict)
                if lbl in valid_labels:
                    valid_detections.append(det_dict)
        else:
            for d in (rec.detections or []):
                sci = d.get("scientific_name", "")
                com_canon = canonicalize_v3_eng_name(d.get("common_name", ""))
                geo_p = geo_lookup.get_prob(com_canon, sci) if geo_lookup is not None else 1.0
                det_dict = {
                    "common_name": com_canon,
                    "scientific_name": V24_TO_V30_SCI_MAP.get(sci, sci),
                    "common_name_de": "",
                    "label": d.get("label", f"{sci}_{com_canon}"),
                    "confidence": float(d.get("confidence", 0.0)),
                    "geo_prob": float(geo_p),
                    "start_time": 0.0,
                    "end_time": float(RECORD_SECONDS)
                }
                all_detections.append(det_dict)
                valid_detections.append(det_dict)

        return valid_detections, all_detections, geo_lookup


def write_model_runtime_status(active_analyzer, error_detail=""):
    """Schreibt den aktuell im Audio-Prozess geladenen KI-Modell-Status persistent für das Web-Dashboard."""
    try:
        os.makedirs(os.path.dirname(MODEL_RUNTIME_STATUS_FILE), exist_ok=True)
        if active_analyzer is not None:
            payload = {
                "active_model": getattr(active_analyzer, "active_model_version", "Unbekannt"),
                "birdweather_algorithm": getattr(active_analyzer, "birdweather_algorithm", BIRDWEATHER_ALGORITHM),
                "fallback_active": bool(getattr(active_analyzer, "is_fallback", False)),
                "fallback_reason": getattr(active_analyzer, "fallback_reason", "") or error_detail,
                "species_count": int(getattr(active_analyzer, "species_count", 0)),
                "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        else:
            payload = {
                "active_model": "Nicht geladen",
                "birdweather_algorithm": BIRDWEATHER_ALGORITHM,
                "fallback_active": True,
                "fallback_reason": error_detail or "Kein KI-Modell geladen.",
                "species_count": 0,
                "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        tmp_p = MODEL_RUNTIME_STATUS_FILE + ".tmp"
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp_p, MODEL_RUNTIME_STATUS_FILE)
    except Exception:
        pass

def read_model_runtime_status():
    try:
        if os.path.isfile(MODEL_RUNTIME_STATUS_FILE):
            with open(MODEL_RUNTIME_STATUS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    csv_ok, _ = is_valid_v3_labels_csv_file(_find_v3_labels_csv_path())
    tf_ok, _ = is_valid_v3_tflite_file(_find_v3_model_tflite_path())
    pref = str(load_settings().get("preferred_birdnet_model", "auto")).strip().lower()
    if pref == "v2.4":
        return {"active_model": "V2.4", "birdweather_algorithm": "2p4", "fallback_active": True, "fallback_reason": "Kompatibilitätsmodus BirdNET V2.4 in den Einstellungen gewählt.", "species_count": 6522}
    if csv_ok and tf_ok:
        return {"active_model": "V3.0.0", "birdweather_algorithm": "3p0", "fallback_active": False, "fallback_reason": "", "species_count": 9788}
    return {"active_model": "V2.4", "birdweather_algorithm": "2p4", "fallback_active": True, "fallback_reason": "BirdNET V3.0 Modelldateien noch nicht vorhanden.", "species_count": 6522}

def create_best_available_analyzer(preferred_mode=None):
    """Lädt bevorzugt BirdNET V3.0.0 und fällt bei fehlenden Dateien oder inkompatibler Umgebung unterbrechungsfrei auf V2.4 zurück."""
    if preferred_mode is None:
        preferred_mode = str(load_settings().get("preferred_birdnet_model", "auto")).strip().lower()

    if preferred_mode == "v2.4":
        msg = "Manueller Kompatibilitätsmodus (BirdNET V2.4) in Einstellungen aktiv."
        fb = BirdNetV24FallbackAnalyzer(reason=msg)
        write_model_runtime_status(fb)
        update_log("KI-Modell: BirdNET V2.4 (Kompatibilitätsmodus) aktiv.")
        return fb

    try:
        v3 = BirdNetV3Analyzer()
        write_model_runtime_status(v3)
        update_log(f"KI-Modell: BirdNET V3.0.0 aktiv ({v3.species_count} Vogelarten, 32 kHz).")
        return v3
    except Exception as v3_err:
        reason_str = str(v3_err)
        print(f"Hinweis: BirdNET V3.0.0 konnte noch nicht geladen werden ({reason_str}). Wechsle auf sicheren V2.4-Fallback...")
        try:
            fb = BirdNetV24FallbackAnalyzer(reason=reason_str)
            write_model_runtime_status(fb, error_detail=reason_str)
            update_log(f"WARNUNG: BirdNET V3.0 nicht bereit ({reason_str}) -> Station läuft unterbrechungsfrei im BirdNET V2.4 Fallback-Modus weiter.")
            return fb
        except Exception as fb_err:
            combined = f"V3.0 Fehler: {reason_str} | V2.4 Fallback Fehler: {fb_err}"
            write_model_runtime_status(None, error_detail=combined)
            update_log(f"KRITISCH: Weder BirdNET V3.0 noch V2.4 konnte geladen werden: {combined}")
            raise


# --- ZERO-TOUCH SELF-HEALING: AUTO-PIP, AUTO-MODEL-DOWNLOAD & DICTIONARY-MIGRATION ---
_model_setup_lock = threading.Lock()
_model_setup_state = {
    "running": False,
    "step": "idle",
    "progress_pct": 0,
    "downloaded_mb": 0.0,
    "total_mb": 0.0,
    "message": "",
    "error": "",
    "updated_at": ""
}

def _update_setup_state(**kwargs):
    _model_setup_state.update(kwargs)
    _model_setup_state["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def count_legacy_v24_dictionary_keys():
    try:
        if not os.path.isfile(DICTIONARY_FILE):
            return 0
        with open(DICTIONARY_FILE, "r", encoding="utf-8") as f:
            d = json.load(f)
        return sum(1 for k in d.keys() if k in V24_TO_V30_EN_MAP)
    except Exception:
        return 0

def auto_migrate_dictionary_to_v3():
    """Migriert eine lokale V2.4-dictionary.json verlustfrei in-place auf BirdNET-V3.0-Keys (inkl. Backup unter backup_db/)."""
    try:
        if not os.path.isfile(DICTIONARY_FILE):
            return {"migrated": 0, "backup": None}
        with open(DICTIONARY_FILE, "r", encoding="utf-8") as f:
            raw_dict = json.load(f)
        if not isinstance(raw_dict, dict):
            return {"migrated": 0, "backup": None}

        legacy_keys = [k for k in raw_dict.keys() if k in V24_TO_V30_EN_MAP]
        if not legacy_keys:
            return {"migrated": 0, "backup": None}

        base_dir = os.path.dirname(os.path.abspath(__file__))
        backup_dir = os.path.join(base_dir, "backup_db")
        os.makedirs(backup_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = os.path.join(backup_dir, f"dictionary_v24_backup_{ts}.json")
        with open(backup_path, "w", encoding="utf-8") as bf:
            json.dump(raw_dict, bf, ensure_ascii=True)

        migrated_dict = {}
        migrated_count = 0
        for k, v in raw_dict.items():
            new_k = V24_TO_V30_EN_MAP.get(k, k)
            if new_k != k:
                migrated_count += 1
            if new_k not in migrated_dict:
                migrated_dict[new_k] = v

        sorted_migrated = dict(sorted(migrated_dict.items(), key=lambda item: item[0]))
        tmp_path = DICTIONARY_FILE + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as wf:
            json.dump(sorted_migrated, wf, ensure_ascii=True)
        os.replace(tmp_path, DICTIONARY_FILE)
        update_log(f"Wörterbuch automatisch auf BirdNET V3.0 migriert ({migrated_count} Artnamen angepasst, Backup: backup_db/{os.path.basename(backup_path)}).")
        return {"migrated": migrated_count, "backup": backup_path}
    except Exception as e:
        update_log(f"Hinweis bei Wörterbuch-Migration: {e}")
        return {"migrated": 0, "backup": None, "error": str(e)}

def inspect_v3_environment():
    """Prüft sämtliche System-, Paket-, Speicher- und Modellvoraussetzungen für BirdNET V3.0.0."""
    import sys
    import platform
    import shutil

    py_ver_str = platform.python_version()
    py_ok = sys.version_info >= (3, 9)

    ram_gb = None
    ram_ok = True
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
        ram_ok = ram_gb >= 1.5
    except Exception:
        pass

    csv_path = _find_v3_labels_csv_path()
    tf_path = _find_v3_model_tflite_path()
    csv_ok, csv_msg = is_valid_v3_labels_csv_file(csv_path)
    tf_ok, tf_msg = is_valid_v3_tflite_file(tf_path)

    free_mb = 0
    disk_ok = True
    try:
        free_mb = int(shutil.disk_usage(LOCAL_MODEL_DIR).free / (1024 * 1024))
        if not (csv_ok and tf_ok):
            disk_ok = free_mb >= 500
    except Exception:
        pass

    tflite_backend = None
    tflite_ver = ""
    packages_missing = []

    for req_mod, pip_spec in (("scipy", "scipy>=1.7.0"), ("soundfile", "soundfile"), ("birdnetlib", "birdnetlib==0.18.1")):
        try:
            __import__(req_mod)
        except ImportError:
            packages_missing.append(pip_spec)

    try:
        import importlib.util
        if importlib.util.find_spec("ai_edge_litert") is not None:
            tflite_backend = "ai-edge-litert"
        elif importlib.util.find_spec("tflite_runtime") is not None:
            tflite_backend = "tflite-runtime"
        elif importlib.util.find_spec("tensorflow") is not None:
            import importlib.metadata
            try:
                tflite_ver = importlib.metadata.version("tensorflow")
            except Exception:
                tflite_ver = "installiert"
            tflite_backend = f"tensorflow ({tflite_ver})"
            # Prüfe Mindestversion >= 2.12 für moderne V3.0 TFLite-Operatoren
            try:
                ver_nums = [int(x) for x in tflite_ver.split(".")[:2] if x.isdigit()]
                if len(ver_nums) >= 2 and tuple(ver_nums[:2]) < (2, 12):
                    packages_missing.append("tensorflow>=2.15.0")
            except Exception:
                pass
        else:
            packages_missing.append("tensorflow>=2.15.0")
    except Exception:
        packages_missing.append("tensorflow>=2.15.0")

    packages_ok = (tflite_backend is not None) and (len(packages_missing) == 0)
    v24_m, _, v24_src = _find_v24_model_and_labels()
    legacy_dict_count = count_legacy_v24_dictionary_keys()
    runtime = read_model_runtime_status()
    pref_mode = str(load_settings().get("preferred_birdnet_model", "auto")).strip().lower()

    return {
        "preferred_birdnet_model": pref_mode,
        "runtime": runtime,
        "setup": dict(_model_setup_state),
        "v3_ready": bool(py_ok and ram_ok and packages_ok and csv_ok and tf_ok),
        "checks": {
            "python_ok": py_ok,
            "python_version": py_ver_str,
            "ram_ok": ram_ok,
            "ram_gb": ram_gb,
            "disk_ok": disk_ok,
            "free_disk_mb": free_mb,
            "packages_ok": packages_ok,
            "tflite_backend": tflite_backend or "Fehlt",
            "packages_missing": packages_missing,
            "csv_ok": csv_ok,
            "csv_msg": "Vorhanden (9.788 Vogelarten)" if csv_ok else csv_msg,
            "tflite_ok": tf_ok,
            "tflite_msg": f"Vorhanden ({os.path.getsize(tf_path) / (1024*1024):.1f} MB)" if tf_ok else tf_msg,
            "dict_v3_ok": legacy_dict_count == 0,
            "dict_legacy_count": legacy_dict_count,
            "v24_fallback_available": v24_m is not None,
            "v24_source": v24_src or ""
        }
    }

def _run_auto_pip_install(packages):
    """Installiert oder aktualisiert fehlende Python-Pakete vollautomatisch im aktuellen Interpreter."""
    import sys
    import subprocess
    if not packages:
        return True, ""
    cmd = [
        sys.executable, "-m", "pip", "install",
        "--upgrade", "--disable-pip-version-check", "--no-input"
    ] + list(packages)
    kwargs = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "timeout": 600
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        update_log(f"Auto-Setup: Installiere/aktualisiere Python-Pakete ({', '.join(packages)})...")
        proc = subprocess.run(cmd, **kwargs)
        if proc.returncode == 0:
            update_log(f"Auto-Setup: Python-Pakete erfolgreich eingerichtet ({', '.join(packages)}).")
            return True, ""
        tail = (proc.stdout or "")[-400:].strip()
        return False, f"pip-Installation fehlgeschlagen (Code {proc.returncode}): {tail}"
    except Exception as e:
        return False, f"Automatische Paketinstallation fehlgeschlagen: {e}"

def _build_v3_download_urls(filename):
    """Erstellt priorisierte Download-Quellen (1. Eigene GitHub Releases, 2. GitHub Raw/LFS Media, 3. Offizielles BirdNET Zenodo-Archiv)."""
    from urllib.parse import quote
    enc_name = quote(filename, safe="")
    urls = []

    # 1. Dynamische Suche in GitHub Releases des Projekts (unterstützt bis 2 GB Release-Assets ohne LFS-Limit)
    try:
        r = requests.get(
            "https://api.github.com/repos/mobifu1/birds_ai_sound_classifier/releases?per_page=10",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10
        )
        if r.status_code == 200 and isinstance(r.json(), list):
            for rel in r.json():
                for asset in (rel.get("assets") or []):
                    if asset.get("name") == filename and asset.get("browser_download_url"):
                        urls.append(asset["browser_download_url"])
    except Exception:
        pass

    urls.append(f"https://github.com/mobifu1/birds_ai_sound_classifier/releases/latest/download/{enc_name}")
    urls.append(f"https://github.com/mobifu1/birds_ai_sound_classifier/releases/download/V2.0.0/{enc_name}")

    # 2. GitHub Raw (ideal für 8-MB-CSV) & GitHub LFS Media
    if filename.lower().endswith(".csv"):
        urls.append(f"https://raw.githubusercontent.com/mobifu1/birds_ai_sound_classifier/main/model/{enc_name}")
        urls.append(f"https://raw.githubusercontent.com/mobifu1/birds_ai_sound_classifier/dev_v3.0.0_model/model/{enc_name}")
    else:
        urls.append(f"https://media.githubusercontent.com/media/mobifu1/birds_ai_sound_classifier/main/model/{enc_name}")
        urls.append(f"https://media.githubusercontent.com/media/mobifu1/birds_ai_sound_classifier/dev_v3.0.0_model/model/{enc_name}")

    # 3. Offizielles BirdNET Zenodo-Archiv (DOI 10.5281/zenodo.24362980)
    try:
        zr = requests.get(f"https://zenodo.org/api/records/{BIRDNET_V3_ZENODO_RECORD_ID}", timeout=10)
        if zr.status_code == 200:
            for zf in (zr.json().get("files") or []):
                if zf.get("key") == filename:
                    zlink = (zf.get("links") or {}).get("self")
                    if zlink:
                        urls.append(zlink)
    except Exception:
        pass
    urls.append(f"https://zenodo.org/records/{BIRDNET_V3_ZENODO_RECORD_ID}/files/{enc_name}?download=1")
    urls.append(f"https://zenodo.org/records/{BIRDNET_V3_ZENODO_RECORD_ID}/files/{filename}?download=1")

    # Duplikate unter Erhalt der Reihenfolge entfernen
    deduped = []
    seen = set()
    for u in urls:
        if u and u not in seen:
            seen.add(u)
            deduped.append(u)
    return deduped

def _download_v3_file_verified(filename, dst_path, validator_fn, expected_default_bytes, step_name, base_pct, span_pct):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    part_path = dst_path + ".part"
    urls = _build_v3_download_urls(filename)
    last_err = "Keine erreichbare Download-Quelle gefunden."

    for url in urls:
        try:
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except Exception:
                    pass

            with requests.get(url, stream=True, headers={"User-Agent": "Mozilla/5.0"}, timeout=(15, 120)) as resp:
                if resp.status_code != 200:
                    last_err = f"HTTP {resp.status_code} bei {url}"
                    continue

                total_bytes = int(resp.headers.get("Content-Length") or 0) or expected_default_bytes
                downloaded = 0
                first_chunk_checked = False

                with open(part_path, "wb") as out_f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        if not first_chunk_checked:
                            first_chunk_checked = True
                            if chunk.startswith(b"version https://git-lfs") or chunk.lstrip().startswith(b"<!DOCTYPE html"):
                                raise ValueError("Quelle lieferte LFS-Zeiger oder HTML-Seite statt Binärdatei.")
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        dl_mb = round(downloaded / (1024 * 1024), 1)
                        tot_mb = round(max(total_bytes, downloaded) / (1024 * 1024), 1)
                        ratio = min(1.0, downloaded / max(1, total_bytes))
                        _update_setup_state(
                            step=step_name,
                            progress_pct=int(base_pct + ratio * span_pct),
                            downloaded_mb=dl_mb,
                            total_mb=tot_mb,
                            message=f"Lade {filename} herunter ({dl_mb:.1f} / {tot_mb:.1f} MB)..."
                        )

            ok, err_msg = validator_fn(part_path)
            if not ok:
                last_err = err_msg
                continue

            os.replace(part_path, dst_path)
            update_log(f"Auto-Setup: '{filename}' erfolgreich heruntergeladen und verifiziert.")
            return True, ""
        except Exception as e:
            last_err = str(e)
            continue
        finally:
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except Exception:
                    pass

    return False, f"Download von '{filename}' fehlgeschlagen ({last_err})"

def trigger_analyzer_reload():
    invalidate_v3_catalog_cache()
    if reload_analyzer_event is not None:
        reload_analyzer_event.set()

def _v3_auto_setup_worker(reason="manual", force_switch_to_auto=False):
    try:
        if force_switch_to_auto:
            save_setting("preferred_birdnet_model", "auto")

        _update_setup_state(
            running=True,
            step="checking_env",
            progress_pct=5,
            downloaded_mb=0.0,
            total_mb=0.0,
            error="",
            message="Prüfe Python-Umgebung, Arbeitsspeicher und Speicherplatz..."
        )
        env = inspect_v3_environment()
        chk = env["checks"]

        if not chk["python_ok"]:
            msg = f"Python {chk['python_version']} ist zu alt für BirdNET V3.0 (mind. Python 3.9/3.10 erforderlich). Station läuft sicher mit BirdNET V2.4 weiter."
            _update_setup_state(running=False, step="error", progress_pct=0, error=msg, message=msg)
            update_log(f"Auto-Setup Hinweis: {msg}")
            return

        if not chk["ram_ok"]:
            msg = f"Zu wenig Arbeitsspeicher ({chk['ram_gb']} GB RAM < 1.5 GB). Station bleibt zum Schutz der Stabilität auf BirdNET V2.4."
            _update_setup_state(running=False, step="error", progress_pct=0, error=msg, message=msg)
            update_log(f"Auto-Setup Hinweis: {msg}")
            return

        if not chk["disk_ok"]:
            msg = f"Zu wenig freier Festplattenspeicher ({chk['free_disk_mb']} MB frei, mind. 500 MB benötigt). Station läuft sicher mit BirdNET V2.4 weiter."
            _update_setup_state(running=False, step="error", progress_pct=0, error=msg, message=msg)
            update_log(f"Auto-Setup Hinweis: {msg}")
            return

        # 1. Fehlende / veraltete Python-Pakete automatisch per pip installieren
        if chk["packages_missing"]:
            _update_setup_state(
                step="installing_deps",
                progress_pct=10,
                message=f"Installiere benötigte Python-Pakete ({', '.join(chk['packages_missing'])})..."
            )
            pip_ok, pip_err = _run_auto_pip_install(chk["packages_missing"])
            if not pip_ok:
                msg = f"{pip_err} – Station läuft unterbrechungsfrei mit BirdNET V2.4 weiter."
                _update_setup_state(running=False, step="error", progress_pct=0, error=msg, message=msg)
                update_log(f"Auto-Setup Warnung: {msg}")
                return

        # 2. BirdNET V3.0 Labels-CSV herunterladen, falls fehlend
        csv_path = _find_v3_labels_csv_path()
        csv_ok, _ = is_valid_v3_labels_csv_file(csv_path)
        if not csv_ok:
            dl_ok, dl_err = _download_v3_file_verified(
                BIRDNET_V3_LABELS_FILENAME,
                BIRDNET_V3_LABELS_PATH,
                is_valid_v3_labels_csv_file,
                8007144,
                "downloading_csv",
                15,
                10
            )
            if not dl_ok:
                msg = f"{dl_err} – Station läuft unterbrechungsfrei mit BirdNET V2.4 weiter."
                _update_setup_state(running=False, step="error", progress_pct=0, error=msg, message=msg)
                update_log(f"Auto-Setup Warnung: {msg}")
                return

        # 3. BirdNET V3.0 TFLite-Modell (328 MB) herunterladen, falls fehlend
        tf_path = _find_v3_model_tflite_path()
        tf_ok, _ = is_valid_v3_tflite_file(tf_path)
        if not tf_ok:
            dl_ok, dl_err = _download_v3_file_verified(
                BIRDNET_V3_MODEL_FILENAME,
                BIRDNET_V3_MODEL_PATH,
                is_valid_v3_tflite_file,
                344136732,
                "downloading_tflite",
                25,
                60
            )
            if not dl_ok:
                msg = f"{dl_err} – Station läuft unterbrechungsfrei mit BirdNET V2.4 weiter."
                _update_setup_state(running=False, step="error", progress_pct=0, error=msg, message=msg)
                update_log(f"Auto-Setup Warnung: {msg}")
                return

        # 4. TFLite-Interpreter Probe-Lauf (und automatisches TensorFlow-Upgrade, falls TFLite-Operatoren zu alt sind)
        _update_setup_state(
            step="verifying_model",
            progress_pct=88,
            message="Prüfe BirdNET V3.0.0 TFLite-Modellkompatibilität..."
        )
        try:
            test_interp = _create_tflite_interpreter(_find_v3_model_tflite_path(), num_threads=2)
            in_idx = test_interp.get_input_details()[0]["index"]
            test_interp.resize_tensor_input(in_idx, [1, int(BIRDNET_MODEL_RATE * RECORD_SECONDS)])
            test_interp.allocate_tensors()
            del test_interp
        except Exception as tf_load_err:
            _update_setup_state(
                step="installing_deps",
                progress_pct=90,
                message="Aktualisiere TensorFlow-Runtime für BirdNET V3.0 Operatoren..."
            )
            pip_ok, pip_err = _run_auto_pip_install(["tensorflow>=2.15.0"])
            if not pip_ok:
                msg = f"TFLite-Kompatibilitätsfehler ({tf_load_err}); TensorFlow-Update fehlgeschlagen ({pip_err}). Station bleibt sicher auf BirdNET V2.4."
                _update_setup_state(running=False, step="error", progress_pct=0, error=msg, message=msg)
                update_log(f"Auto-Setup Warnung: {msg}")
                return

        # 5. Lokale dictionary.json verlustfrei auf V3.0-Artnamen migrieren (inkl. Backup)
        _update_setup_state(
            step="migrating_dict",
            progress_pct=95,
            message="Prüfe und migriere lokales Wörterbuch verlustfrei auf BirdNET V3.0..."
        )
        auto_migrate_dictionary_to_v3()

        # 6. Laufenden Audio-Prozess live auf BirdNET V3.0.0 umschalten
        _update_setup_state(
            step="activating",
            progress_pct=98,
            message="Aktiviere BirdNET V3.0.0 im laufenden Audio-Prozess..."
        )
        trigger_analyzer_reload()
        time.sleep(1.5)

        _update_setup_state(
            running=False,
            step="completed",
            progress_pct=100,
            error="",
            message="BirdNET V3.0.0 (Global 12K – 9.788 Vogelarten) ist vollständig eingerichtet und aktiv!"
        )
    except Exception as e:
        msg = f"Unerwarteter Fehler beim Auto-Setup: {e}"
        _update_setup_state(running=False, step="error", progress_pct=0, error=msg, message=msg)
        update_log(msg)

def start_v3_auto_setup_async(reason="manual", force_switch_to_auto=False):
    with _model_setup_lock:
        if _model_setup_state.get("running"):
            return False, "Die automatische BirdNET-V3.0-Einrichtung läuft bereits im Hintergrund."
        _update_setup_state(
            running=True,
            step="starting",
            progress_pct=1,
            downloaded_mb=0.0,
            total_mb=0.0,
            error="",
            message="Starte automatische BirdNET-V3.0-Prüfung und Einrichtung..."
        )
        t = threading.Thread(
            target=_v3_auto_setup_worker,
            args=(reason, force_switch_to_auto),
            daemon=True
        )
        t.start()
        return True, "Automatische Einrichtung für BirdNET V3.0.0 wurde im Hintergrund gestartet."


# Analyzer laden (wird im Hintergrundprozess initialisiert)
analyzer = None

def update_log(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{ts}] {msg}"
    # print(formatted) # Terminal-Ausgabe deaktiviert für Dauerbetrieb
    if log_queue_global is not None:
        try:
            log_queue_global.put(formatted, block=False)
        except:
            pass
    else:
        log_messages.appendleft(formatted)

DEFAULT_BIRDWEATHER_REGIONS = [
    {
        "name": "Deutschland",
        "sw": "47.2, 5.8",
        "ne": "55.1, 15.1",
        "species": "Wiedehopf, Bienenfresser",
        "confidence": 70
    },
    {"name": "", "sw": "", "ne": "", "species": "", "confidence": 70},
    {"name": "", "sw": "", "ne": "", "species": "", "confidence": 70},
    {"name": "", "sw": "", "ne": "", "species": "", "confidence": 70}
]

def normalize_birdweather_regions(regions):
    res = []
    if isinstance(regions, list):
        for r in regions[:10]:
            if isinstance(r, dict):
                try:
                    conf_val = int(float(r.get("confidence", 70)))
                except Exception:
                    conf_val = 70
                conf_val = max(0, min(100, conf_val))
                res.append({
                    "name": str(r.get("name", "")).strip(),
                    "sw": str(r.get("sw", "")).strip(),
                    "ne": str(r.get("ne", "")).strip(),
                    "species": str(r.get("species", "")).strip(),
                    "confidence": conf_val
                })
    while len(res) < 4:
        if len(res) == 0:
            res.append(dict(DEFAULT_BIRDWEATHER_REGIONS[0]))
        else:
            res.append({"name": "", "sw": "", "ne": "", "species": "", "confidence": 70})
    return res

def load_settings():
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            changed = False
            if "auto_app_update" not in data:
                data["auto_app_update"] = True
                changed = True
            if "birdweather_regions" not in data or not isinstance(data.get("birdweather_regions"), list) or len(data.get("birdweather_regions", [])) < 4:
                data["birdweather_regions"] = normalize_birdweather_regions(data.get("birdweather_regions"))
                changed = True
            if "birdweather_query_period" not in data:
                data["birdweather_query_period"] = "1_day"
                changed = True
            if "birdweather_query_station_type" not in data:
                data["birdweather_query_station_type"] = "all"
                changed = True
            if "radar_snr_max_distance" not in data:
                data["radar_snr_max_distance"] = 1.9
                changed = True
            if "radar_air_absorption" not in data:
                data["radar_air_absorption"] = 7.0
                changed = True
            if "radar_distance_species" not in data:
                data["radar_distance_species"] = ""
                changed = True
            else:
                sanitized_dist_sp = sanitize_radar_distance_species(data.get("radar_distance_species", ""))
                if sanitized_dist_sp != data.get("radar_distance_species", ""):
                    data["radar_distance_species"] = sanitized_dist_sp
                    changed = True
            if "preferred_birdnet_model" not in data:
                data["preferred_birdnet_model"] = "auto"
                changed = True
            if changed:
                try:
                    with open(SETTINGS_FILE, 'w', encoding='utf-8') as fw:
                        json.dump(data, fw)
                except:
                    pass
            return data
        except:
            pass
    return {
        "auto_app_update": True,
        "birdweather_regions": normalize_birdweather_regions(None),
        "birdweather_query_period": "1_day",
        "birdweather_query_station_type": "all",
        "radar_snr_max_distance": 1.9,
        "radar_air_absorption": 7.0,
        "radar_distance_species": ""
    }

def get_effective_occurrence_threshold():
    settings = load_settings()
    if not settings.get("auto_season_lowering", False):
        return float(settings.get("occurrence_threshold", 0.03))
    
    lowering_file = "auto_season_lowering.json"
    default_val = 0.03
    if os.path.exists(lowering_file):
        try:
            import datetime, json
            with open(lowering_file, "r") as f:
                data = json.load(f)
            default_val = float(data.get("default", 0.03))
            current_cw = datetime.datetime.now().isocalendar()[1]
            weeks = data.get("weeks", {})
            cw_str = str(current_cw)
            if cw_str in weeks:
                return float(weeks[cw_str])
        except Exception:
            pass
    return default_val

def load_birdweather_settings():
    if os.path.exists(BIRDWEATHER_FILE):
        try:
            with open(BIRDWEATHER_FILE, 'r') as f:
                return json.load(f)
        except:
            pass
    return {}

def save_birdweather_setting(key, value):
    data = load_birdweather_settings()
    data[key] = value
    try:
        with open(BIRDWEATHER_FILE, 'w') as f:
            json.dump(data, f)
    except:
        pass

def load_pushover_settings():
    if os.path.exists(PUSHOVER_FILE):
        try:
            with open(PUSHOVER_FILE, 'r') as f:
                return json.load(f)
        except:
            pass
    return {}

def save_pushover_setting(key, value):
    data = load_pushover_settings()
    data[key] = value
    try:
        with open(PUSHOVER_FILE, 'w') as f:
            json.dump(data, f)
    except:
        pass

def load_gemini_settings():
    if os.path.exists(GEMINI_FILE):
        try:
            with open(GEMINI_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return {}

def save_gemini_setting(key, value):
    data = load_gemini_settings()
    data[key] = value
    try:
        with open(GEMINI_FILE, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
    except:
        pass

def save_setting(key, value):
    data = load_settings()
    data[key] = value
    try:
        with open(SETTINGS_FILE, 'w', encoding='utf-8') as f:
            json.dump(data, f)
    except:
        pass

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('PRAGMA journal_mode=WAL;')
    c.execute('''CREATE TABLE IF NOT EXISTS detections 
                 (id INTEGER PRIMARY KEY, species TEXT, timestamp TEXT, confidence REAL)''')
    try:
        c.execute('ALTER TABLE detections ADD COLUMN snr REAL DEFAULT 0.0')
    except sqlite3.OperationalError:
        pass # Spalte existiert bereits
    try:
        c.execute('ALTER TABLE detections ADD COLUMN geo_prob REAL DEFAULT 0.0')
    except sqlite3.OperationalError:
        pass # Spalte existiert bereits
    c.execute('CREATE INDEX IF NOT EXISTS idx_timestamp ON detections(timestamp)')
    # Bestehende manuelle Einträge korrigieren, die versehentlich mit confidence=100.0 statt 1.0 gespeichert wurden
    c.execute('UPDATE detections SET confidence = 1.0 WHERE confidence > 1.0')
    conn.commit()
    conn.close()

def save_detection(species, confidence, snr=0.0, ts=None, geo_prob=0.0):
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        if ts is None:
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        c.execute("INSERT INTO detections (species, timestamp, confidence, snr, geo_prob) VALUES (?, ?, ?, ?, ?)",
                  (species, ts, confidence, snr, geo_prob))
        conn.commit()
        conn.close()
    except Exception as e:
        update_log(f"DB Fehler: {e}")

def has_german_translation_in_dict(eng_species, full_bird_dict=None):
    if full_bird_dict is None:
        full_bird_dict = load_dictionary()
    _, entry = lookup_dict_entry(eng_species, full_bird_dict)
    if entry is None:
        return False, None
    trans = str(entry.get("translation", "")).strip()
    if trans != "":
        return True, trans
    return False, None

def resolve_eng_and_sci_name(species_de, eng_species="", scientific_name=""):
    eng_res = canonicalize_v3_eng_name(eng_species) if eng_species else ""
    sci_res = str(scientific_name or "").strip()
    full_bird_dict = load_dictionary()
    if not eng_res and species_de:
        sp_clean = str(species_de).strip().lower()
        for k, v in full_bird_dict.items():
            trans = v.get("translation", "") if isinstance(v, dict) else str(v)
            if str(trans).strip().lower() == sp_clean or str(k).strip().lower() == sp_clean:
                eng_res = canonicalize_v3_eng_name(k)
                break
    try:
        v3_entry = resolve_v3_aves_entry(sci_res or eng_res or species_de, allow_de=True)
        if v3_entry is not None:
            if not eng_res:
                eng_res = v3_entry["common_name"]
            if not sci_res:
                sci_res = v3_entry["scientific_name"]
    except Exception:
        pass
    if not eng_res:
        eng_res = str(species_de or "").strip()
    return eng_res, sci_res

def send_or_queue_birdweather(wav_path, eng_species, scientific_name, confidence, lat, lon, iso_time=None, bw_algorithm=None):
    if not bw_algorithm:
        bw_algorithm = read_model_runtime_status().get("birdweather_algorithm", BIRDWEATHER_ALGORITHM)
    bw_settings = load_birdweather_settings()
    birdweather_id = bw_settings.get("birdweather_id", "").strip()
    birdweather_active = bw_settings.get("birdweather_active", False)
    if not (birdweather_active and birdweather_id):
        return
    if not wav_path or not os.path.exists(wav_path):
        return
    flac_data = None
    if not iso_time:
        iso_time = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.000Z")
    try:
        data_sf, samplerate_sf = sf.read(wav_path)
        buf_sf = io.BytesIO()
        sf.write(buf_sf, data_sf, samplerate_sf, format='FLAC')
        flac_data = buf_sf.getvalue()

        soundscape_url = f'https://app.birdweather.com/api/v1/stations/{birdweather_id}/soundscapes?timestamp={iso_time}'
        resp = requests.post(url=soundscape_url, data=flac_data, timeout=10, headers={'Content-Type': 'audio/flac'})
        sdata = resp.json()
        if sdata.get('success'):
            soundscape_id = sdata['soundscape']['id']
            det_url = f'https://app.birdweather.com/api/v1/stations/{birdweather_id}/detections'
            det_data = {
                'timestamp': iso_time,
                'lat': lat,
                'lon': lon,
                'soundscapeId': soundscape_id,
                'soundscapeStartTime': 0.0,
                'soundscapeEndTime': float(RECORD_SECONDS),
                'commonName': eng_species,
                'scientificName': scientific_name or '',
                'algorithm': bw_algorithm,
                'confidence': float(confidence)
            }
            requests.post(det_url, json=det_data, timeout=10)
            update_log(f"An BirdWeather gesendet: {eng_species}")
        else:
            raise Exception(f"API Fehler: {sdata.get('message')}")
    except Exception as e:
        update_log(f"BirdWeather Upload verzögert ({e}), ab in Warteschlange.")
        if flac_data:
            try:
                ts_filename = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                flac_path = os.path.join(BIRDWEATHER_QUEUE_DIR, f"{ts_filename}.flac")
                json_path = os.path.join(BIRDWEATHER_QUEUE_DIR, f"{ts_filename}.json")
                with open(flac_path, 'wb') as f:
                    f.write(flac_data)
                queue_data = {
                    'iso_time': iso_time,
                    'lat': lat,
                    'lon': lon,
                    'eng_species': eng_species,
                    'scientific_name': scientific_name or '',
                    'algorithm': bw_algorithm,
                    'confidence': float(confidence)
                }
                with open(json_path, 'w') as f:
                    json.dump(queue_data, f)

                all_json = sorted([f for f in os.listdir(BIRDWEATHER_QUEUE_DIR) if f.endswith('.json')])
                if len(all_json) > MAX_BIRDWEATHER_QUEUE:
                    for f_to_del in all_json[:-MAX_BIRDWEATHER_QUEUE]:
                        base = f_to_del[:-5]
                        try:
                            os.remove(os.path.join(BIRDWEATHER_QUEUE_DIR, base + ".json"))
                            os.remove(os.path.join(BIRDWEATHER_QUEUE_DIR, base + ".flac"))
                        except Exception:
                            pass
            except Exception as qe:
                update_log(f"Fehler Warteschlange: {qe}")

def store_audio_in_latest_and_archive(wav_source_path, species, ts_file, confidence, calculated_snr, settings=None, is_new_species=False, force_archive=False):
    import shutil
    if settings is None:
        settings = load_settings()
    safe_species = species.replace(" ", "_").replace("/", "_")
    latest_species_filepath = None
    try:
        latest_dir = os.path.join(AUDIO_DIR, "latest")
        os.makedirs(latest_dir, exist_ok=True)
        latest_species_filepath = os.path.join(latest_dir, f"{safe_species}.wav")
        shutil.copy(wav_source_path, latest_species_filepath)
    except Exception as e:
        update_log(f"Fehler beim Speichern der letzten Art-Audio-Datei: {e}")

    archive_species_str = settings.get("archive_species", "")
    should_archive = force_archive
    if not should_archive and archive_species_str:
        should_archive, _ = check_species_match(species, archive_species_str, is_new_species)

    if should_archive:
        archive_dir = os.path.join(AUDIO_DIR, "archive")
        highscore_dir = os.path.join(archive_dir, "highscore")
        os.makedirs(archive_dir, exist_ok=True)
        os.makedirs(highscore_dir, exist_ok=True)

        max_archive_files = int(settings.get("max_archive_files", 0))
        if max_archive_files > 0:
            half_max = max(1, max_archive_files // 2)

            # 1. FIFO Logic in archive_dir
            new_filename = f"{safe_species}_{ts_file}.wav"
            new_filepath = os.path.join(archive_dir, new_filename)
            try:
                shutil.copy(wav_source_path, new_filepath)
                update_log(f"Audio archiviert (FIFO): {new_filename}")
            except Exception as e:
                update_log(f"Fehler beim Archivieren: {e}")

            existing_fifo = [f for f in os.listdir(archive_dir) if f.startswith(safe_species + "_") and f.endswith(".wav") and os.path.isfile(os.path.join(archive_dir, f))]
            if len(existing_fifo) > half_max:
                existing_fifo.sort(key=lambda x: os.path.getmtime(os.path.join(archive_dir, x)))
                files_to_delete = existing_fifo[:len(existing_fifo) - half_max]
                for f in files_to_delete:
                    try:
                        os.remove(os.path.join(archive_dir, f))
                    except Exception:
                        pass

            # 2. Highscore Logic
            score = int((float(confidence) * 100) + (float(calculated_snr) * 2))
            highscore_filename = f"{safe_species}_{score}_{ts_file}.wav"
            highscore_filepath = os.path.join(highscore_dir, highscore_filename)

            existing_high = [f for f in os.listdir(highscore_dir) if f.startswith(safe_species + "_") and f.endswith(".wav") and os.path.isfile(os.path.join(highscore_dir, f))]
            if len(existing_high) < half_max:
                try:
                    shutil.copy(wav_source_path, highscore_filepath)
                    update_log(f"Audio archiviert (Highscore {score}): {highscore_filename}")
                except Exception:
                    pass
            else:
                lowest_score = float('inf')
                lowest_file = None
                for f in existing_high:
                    parts = f.replace(".wav", "").split("_")
                    try:
                        f_score = int(parts[-2])
                        if f_score < lowest_score:
                            lowest_score = f_score
                            lowest_file = f
                    except Exception:
                        pass

                if score > lowest_score and lowest_file is not None:
                    try:
                        os.remove(os.path.join(highscore_dir, lowest_file))
                        shutil.copy(wav_source_path, highscore_filepath)
                        update_log(f"Neuer Highscore ({score} > {lowest_score}), Audio archiviert.")
                    except Exception:
                        pass
        elif force_archive:
            new_filename = f"{safe_species}_{ts_file}.wav"
            new_filepath = os.path.join(archive_dir, new_filename)
            try:
                shutil.copy(wav_source_path, new_filepath)
                update_log(f"Audio archiviert: {new_filename}")
            except Exception as e:
                update_log(f"Fehler beim Archivieren: {e}")

    return latest_species_filepath

def save_waiting_detection(de_species, eng_species, scientific_name, confidence, calculated_snr, geo_prob_val, lat, lon, now_dt=None, wav_source_path=None):
    try:
        import shutil
        if eng_species:
            full_bird_dict = load_dictionary()
            if eng_species in full_bird_dict and isinstance(full_bird_dict[eng_species], dict):
                if bool(full_bird_dict[eng_species].get("blocklist", False)):
                    return
        os.makedirs(WAITING_DIR, exist_ok=True)
        if now_dt is None:
            now_dt = datetime.datetime.now()
        if wav_source_path is None:
            wav_source_path = TEMP_WAV
        if not os.path.exists(wav_source_path):
            return
        ts_db = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        ts_file = now_dt.strftime("%y-%m-%d-%H-%M-%S")
        iso_time = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.000Z")
        safe_species = de_species.replace(" ", "_").replace("/", "_")
        wav_filename = f"{safe_species}_{ts_file}.wav"
        json_filename = f"{safe_species}_{ts_file}.json"
        wav_filepath = os.path.join(WAITING_DIR, wav_filename)
        json_filepath = os.path.join(WAITING_DIR, json_filename)

        shutil.copy(wav_source_path, wav_filepath)
        meta = {
            "filename": wav_filename,
            "species": de_species,
            "eng_species": eng_species,
            "scientific_name": scientific_name or "",
            "timestamp": ts_db,
            "ts_file": ts_file,
            "iso_time": iso_time,
            "confidence": float(confidence),
            "snr": float(calculated_snr),
            "geo_prob": float(geo_prob_val),
            "lat": float(lat),
            "lon": float(lon)
        }
        with open(json_filepath, "w", encoding="utf-8") as jf:
            json.dump(meta, jf, ensure_ascii=False, indent=2)
    except Exception as e:
        update_log(f"Fehler beim Speichern im Wartebereich: {e}")

class AudioMonitor:
    def __init__(self):
        self.running = False
        self.record_thread = None
        self.analyze_thread = None
        self.pa = pyaudio.PyAudio()
        self.audio_queue = queue.Queue(maxsize=10) # Maximal 10 Pakete Rückstand

    def start(self):
        self.running = True
        self.record_thread = threading.Thread(target=self.loop_record, daemon=True)
        self.analyze_thread = threading.Thread(target=self.loop_analyze, daemon=True)
        self.bw_queue_thread = threading.Thread(target=self.loop_birdweather_queue, daemon=True)
        self.record_thread.start()
        self.analyze_thread.start()
        self.bw_queue_thread.start()
        update_log("Audio-Ueberwachung (Multi-Thread) gestartet.")

    def stop(self):
        self.running = False
        update_log("Audio-Ueberwachung gestoppt.")

    def loop_birdweather_queue(self):
        while self.running:
            try:
                time.sleep(60)
                bw_settings = load_birdweather_settings()
                birdweather_id = bw_settings.get("birdweather_id", "").strip()
                if not birdweather_id or not bw_settings.get("birdweather_active", False):
                    continue
                
                queue_files = sorted([f for f in os.listdir(BIRDWEATHER_QUEUE_DIR) if f.endswith('.json')])
                for qf in queue_files:
                    if not self.running: break
                    base = qf[:-5]
                    json_path = os.path.join(BIRDWEATHER_QUEUE_DIR, qf)
                    flac_path = os.path.join(BIRDWEATHER_QUEUE_DIR, base + ".flac")
                    if not os.path.exists(flac_path):
                        os.remove(json_path)
                        continue
                    
                    with open(json_path, 'r') as f:
                        qdata = json.load(f)
                    
                    with open(flac_path, 'rb') as f:
                        flac_data = f.read()
                    
                    iso_time = qdata['iso_time']
                    soundscape_url = f'https://app.birdweather.com/api/v1/stations/{birdweather_id}/soundscapes?timestamp={iso_time}'
                    resp = requests.post(url=soundscape_url, data=flac_data, timeout=10, headers={'Content-Type': 'audio/flac'})
                    sdata = resp.json()
                    
                    if sdata.get('success'):
                        soundscape_id = sdata['soundscape']['id']
                        det_url = f'https://app.birdweather.com/api/v1/stations/{birdweather_id}/detections'
                        det_data = {
                            'timestamp': iso_time,
                            'lat': qdata['lat'],
                            'lon': qdata['lon'],
                            'soundscapeId': soundscape_id,
                            'soundscapeStartTime': 0.0,
                            'soundscapeEndTime': float(RECORD_SECONDS),
                            'commonName': qdata['eng_species'],
                            'scientificName': qdata.get('scientific_name', ''),
                            'algorithm': qdata.get('algorithm', BIRDWEATHER_ALGORITHM),
                            'confidence': qdata['confidence']
                        }
                        requests.post(det_url, json=det_data, timeout=10)
                        update_log(f"BirdWeather Queue gesendet: {qdata['eng_species']}")
                        os.remove(json_path)
                        os.remove(flac_path)
                    else:
                        raise Exception(sdata.get('message', 'Unbekannt'))
            except Exception as e:
                pass # Fehler (z.B. Offline) -> nächste Runde abwarten

    def loop_record(self):
        try:
            settings = load_settings()
            mic_index = int(settings.get("mic_index", -1))
            
            stream_kwargs = {
                'format': FORMAT,
                'channels': CHANNELS,
                'rate': RATE,
                'input': True,
                'frames_per_buffer': CHUNK
            }
            if mic_index >= 0:
                stream_kwargs['input_device_index'] = mic_index

            stream = self.pa.open(**stream_kwargs)
            
            while self.running:
                buffer_frames = getattr(self, '_buffer_frames', [])
                chunk_step_needed = int(RATE / CHUNK * 1.5)  # 1.5 Sekunden Schritte
                chunks_total_needed = int(RATE / CHUNK * RECORD_SECONDS) # 3 Sekunden Puffer
                frames_step = []
                
                # Filter vorbereiten, falls aktiv (für Live-Pegel Anzeige)
                current_settings = load_settings()
                hpf_active = current_settings.get("highpass_active", False)
                if hpf_active:
                    try:
                        cutoff = float(current_settings.get("highpass_freq", 150))
                        if 0 < cutoff < RATE / 2:
                            b, a = signal.butter(4, cutoff / (0.5 * RATE), btype='high', analog=False)
                            zi = signal.lfilter_zi(b, a) * 0.0
                        else:
                            hpf_active = False
                    except:
                        hpf_active = False

                lpf_active = current_settings.get("lowpass_active", False)
                if lpf_active:
                    try:
                        lpf_cutoff = float(current_settings.get("lowpass_freq", 12000))
                        if 0 < lpf_cutoff < RATE / 2:
                            b_lpf, a_lpf = signal.butter(4, lpf_cutoff / (0.5 * RATE), btype='low', analog=False)
                            zi_lpf = signal.lfilter_zi(b_lpf, a_lpf) * 0.0
                        else:
                            lpf_active = False
                    except:
                        lpf_active = False

                for i in range(chunk_step_needed):
                    if not self.running:
                        break
                    data = stream.read(CHUNK, exception_on_overflow=False)
                    frames_step.append(data)
                    
                    try:
                        audio_chunk = np.frombuffer(data, dtype=np.int16)
                        audio_chunk_proc = audio_chunk
                        if hpf_active:
                            audio_chunk_proc, zi = signal.lfilter(b, a, audio_chunk_proc, zi=zi)
                        if lpf_active:
                            audio_chunk_proc, zi_lpf = signal.lfilter(b_lpf, a_lpf, audio_chunk_proc, zi=zi_lpf)
                        
                        chunk_amp = int(np.max(np.abs(audio_chunk_proc)))
                        vis_audio = audio_chunk_proc.astype(np.float32)
                        
                        if shared_audio_level_global is not None:
                            shared_audio_level_global.value = chunk_amp
                        else:
                            global latest_audio_level
                            latest_audio_level = chunk_amp

                        # Waterfall processing
                        global latest_waterfall_data, max_bin
                        window = np.hanning(len(vis_audio))
                        vis_audio = vis_audio * window
                        fft_data = np.fft.rfft(vis_audio)
                        fft_mag = np.abs(fft_data)
                        fft_mag = 20 * np.log10(fft_mag + 1e-6)
                        fft_mag_cropped = fft_mag[:max_bin]
                        
                        nr_active = current_settings.get("nr_active", False)
                        if nr_active:
                            quality = current_settings.get("nr_quality", "Medium")
                            perc = 50 if quality == "Low" else (90 if quality == "High" else 75)
                            reduction = 10 if quality == "Low" else (30 if quality == "High" else 20)
                            noise_floor = np.percentile(fft_mag_cropped, perc)
                            fft_mag_cropped = np.where(fft_mag_cropped < noise_floor, fft_mag_cropped - reduction, fft_mag_cropped)
                            
                        min_db = -20
                        max_db = 100
                        fft_norm = np.clip((fft_mag_cropped - min_db) / (max_db - min_db), 0, 1)
                        latest_waterfall_data = np.roll(latest_waterfall_data, 1, axis=0)
                        latest_waterfall_data[0, :] = fft_norm
                        if shared_waterfall_global is not None:
                            with shared_waterfall_global.get_lock():
                                np_shared = np.frombuffer(shared_waterfall_global.get_obj(), dtype=np.float32)
                                np_shared[:] = latest_waterfall_data.flatten()
                    except:
                        pass

                self._buffer_frames = buffer_frames + frames_step
                if len(self._buffer_frames) > chunks_total_needed:
                    self._buffer_frames = self._buffer_frames[-chunks_total_needed:]

                if self.running and len(self._buffer_frames) == chunks_total_needed:
                    raw_data = b''.join(self._buffer_frames)
                    # Blockiert nicht ewig, wenn Queue voll ist (verwirft im Zweifel alte Daten)
                    if self.audio_queue.full():
                        try:
                            self.audio_queue.get_nowait()
                        except:
                            pass
                    self.audio_queue.put(raw_data)
                    
                    if shared_queue_length_global is not None:
                        shared_queue_length_global.value = self.audio_queue.qsize()
                    else:
                        global latest_queue_length
                        latest_queue_length = self.audio_queue.qsize()

            stream.stop_stream()
            stream.close()
        except Exception as e:
            update_log(f"Fehler im Aufnahme-Thread: {e}")

    def _commit_detection(self, det):
        species = det['species']
        confidence = det['confidence']
        calculated_snr = det['snr']
        is_new_species = det['is_new_species']
        raw_data = det['raw_data']
        eng_species = det['eng_species']
        best = det['best']
        lat = det['lat']
        lon = det['lon']
        geo_prob = det.get('geo_prob', 0.0)
        bw_algo = det.get('bw_algorithm', getattr(analyzer, 'birdweather_algorithm', BIRDWEATHER_ALGORITHM))
        settings = det['settings']
        
        update_log(f"Erkannt: {species} ({confidence:.0%}) | SNR: {calculated_snr:.1f}dB | Geo-Prob: {geo_prob*100:.2f}%")
        
        now_dt = datetime.datetime.now()
        ts_db = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        ts_file = now_dt.strftime("%y-%m-%d-%H-%M-%S")
        save_detection(species, confidence, calculated_snr, ts_db, geo_prob)
        publish_live_radar_event({"action": "clear_species", "species": species})
        
        threading.Thread(target=check_and_send_pushover, args=(species, confidence, is_new_species), daemon=True).start()
        
        if is_new_species:
            full_bird_dict = load_dictionary()
            existing_key, _ = lookup_dict_entry(eng_species, full_bird_dict)
            if existing_key is None:
                auto_de = str(det.get('auto_translation', '') or '').strip()
                full_bird_dict[eng_species] = {
                    "translation": auto_de,
                    "aufenthalt": "",
                    "status": "",
                    "blocklist": False,
                    "force_active": False,
                    "ind_conf": None,
                    "ind_occt": None
                }
                save_dictionary(full_bird_dict)
                if auto_de:
                    update_log(f"INFO: Neue Art ins Dictionary aufgenommen: {eng_species} -> {auto_de}")
                else:
                    update_log(f"INFO: Neue Art ins Dictionary aufgenommen: {eng_species}")
        
        temp_commit_wav = "temp_commit.wav"
        try:
            wf = wave.open(temp_commit_wav, 'wb')
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(self.pa.get_sample_size(FORMAT))
            wf.setframerate(RATE)
            wf.writeframes(raw_data)
            wf.close()
        except Exception as e:
            update_log(f"Fehler beim Speichern der temporären Audio-Datei: {e}")
            return

        # Immer die jeweils letzte Aufnahme pro Vogelart für das Radar vorhalten (Variante A)
        try:
            import shutil
            latest_dir = os.path.join(AUDIO_DIR, "latest")
            os.makedirs(latest_dir, exist_ok=True)
            safe_species_latest = species.replace(" ", "_").replace("/", "_")
            latest_species_filepath = os.path.join(latest_dir, f"{safe_species_latest}.wav")
            shutil.copy(temp_commit_wav, latest_species_filepath)
        except Exception as e:
            update_log(f"Fehler beim Speichern der letzten Art-Audio-Datei: {e}")
            
        bw_settings = load_birdweather_settings()
        birdweather_id = bw_settings.get("birdweather_id", "").strip()
        birdweather_active = bw_settings.get("birdweather_active", False)
        if birdweather_active and birdweather_id:
            try:
                data_sf, samplerate_sf = sf.read(temp_commit_wav)
                buf_sf = io.BytesIO()
                sf.write(buf_sf, data_sf, samplerate_sf, format='FLAC')
                flac_data = buf_sf.getvalue()
                
                iso_time = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.000Z")
                soundscape_url = f'https://app.birdweather.com/api/v1/stations/{birdweather_id}/soundscapes?timestamp={iso_time}'
                
                resp = requests.post(url=soundscape_url, data=flac_data, timeout=10, headers={'Content-Type': 'audio/flac'})
                sdata = resp.json()
                if sdata.get('success'):
                    soundscape_id = sdata['soundscape']['id']
                    det_url = f'https://app.birdweather.com/api/v1/stations/{birdweather_id}/detections'
                    det_data = {
                        'timestamp': iso_time,
                        'lat': lat,
                        'lon': lon,
                        'soundscapeId': soundscape_id,
                        'soundscapeStartTime': 0.0,
                        'soundscapeEndTime': float(RECORD_SECONDS),
                        'commonName': eng_species,
                        'scientificName': best.get('scientific_name', ''),
                        'algorithm': bw_algo,
                        'confidence': confidence
                    }
                    requests.post(det_url, json=det_data, timeout=10)
                    update_log(f"An BirdWeather gesendet: {eng_species}")
                else:
                    raise Exception(f"API Fehler: {sdata.get('message')}")
            except Exception as e:
                update_log(f"BirdWeather Upload verzögert ({e}), ab in Warteschlange.")
                try:
                    ts_filename = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    flac_path = os.path.join(BIRDWEATHER_QUEUE_DIR, f"{ts_filename}.flac")
                    json_path = os.path.join(BIRDWEATHER_QUEUE_DIR, f"{ts_filename}.json")
                    with open(flac_path, 'wb') as f:
                        f.write(flac_data)
                    queue_data = {
                        'iso_time': iso_time,
                        'lat': lat,
                        'lon': lon,
                        'eng_species': eng_species,
                        'scientific_name': best.get('scientific_name', ''),
                        'algorithm': bw_algo,
                        'confidence': confidence
                    }
                    with open(json_path, 'w') as f:
                        json.dump(queue_data, f)
                    
                    all_json = sorted([f for f in os.listdir(BIRDWEATHER_QUEUE_DIR) if f.endswith('.json')])
                    if len(all_json) > MAX_BIRDWEATHER_QUEUE:
                        for f_to_del in all_json[:-MAX_BIRDWEATHER_QUEUE]:
                            base = f_to_del[:-5]
                            try:
                                os.remove(os.path.join(BIRDWEATHER_QUEUE_DIR, base + ".json"))
                                os.remove(os.path.join(BIRDWEATHER_QUEUE_DIR, base + ".flac"))
                            except:
                                pass
                except Exception as qe:
                    update_log(f"Fehler Warteschlange: {qe}")
        
        archive_species_str = settings.get("archive_species", "")
        if archive_species_str:
            should_archive, _ = check_species_match(species, archive_species_str, is_new_species)

            if should_archive:
                import shutil
                archive_dir = os.path.join(AUDIO_DIR, "archive")
                highscore_dir = os.path.join(archive_dir, "highscore")
                if not os.path.exists(archive_dir):
                    os.makedirs(archive_dir)
                if not os.path.exists(highscore_dir):
                    os.makedirs(highscore_dir)
                
                safe_species = species.replace(" ", "_").replace("/", "_")
                max_archive_files = int(settings.get("max_archive_files", 0))
                
                if max_archive_files > 0:
                    half_max = max(1, max_archive_files // 2)
                    
                    # 1. FIFO Logic in archive_dir
                    new_filename = f"{safe_species}_{ts_file}.wav"
                    new_filepath = os.path.join(archive_dir, new_filename)
                    
                    try:
                        shutil.copy(temp_commit_wav, new_filepath)
                        update_log(f"Audio archiviert (FIFO): {new_filename}")
                    except Exception as e:
                        update_log(f"Fehler beim Archivieren: {e}")
                        
                    existing_fifo = [f for f in os.listdir(archive_dir) if f.startswith(safe_species + "_") and f.endswith(".wav") and os.path.isfile(os.path.join(archive_dir, f))]
                    if len(existing_fifo) > half_max:
                        existing_fifo.sort(key=lambda x: os.path.getmtime(os.path.join(archive_dir, x)))
                        files_to_delete = existing_fifo[:len(existing_fifo) - half_max]
                        for f in files_to_delete:
                            try:
                                os.remove(os.path.join(archive_dir, f))
                            except:
                                pass
                                
                    # 2. Highscore Logic
                    score = int((confidence * 100) + (calculated_snr * 2))
                    highscore_filename = f"{safe_species}_{score}_{ts_file}.wav"
                    highscore_filepath = os.path.join(highscore_dir, highscore_filename)
                    
                    existing_high = [f for f in os.listdir(highscore_dir) if f.startswith(safe_species + "_") and f.endswith(".wav") and os.path.isfile(os.path.join(highscore_dir, f))]
                    
                    if len(existing_high) < half_max:
                        try:
                            shutil.copy(temp_commit_wav, highscore_filepath)
                            update_log(f"Audio archiviert (Highscore {score}): {highscore_filename}")
                        except Exception as e:
                            pass
                    else:
                        lowest_score = float('inf')
                        lowest_file = None
                        for f in existing_high:
                            parts = f.replace(".wav", "").split("_")
                            try:
                                f_score = int(parts[-2])
                                if f_score < lowest_score:
                                    lowest_score = f_score
                                    lowest_file = f
                            except:
                                pass
                                
                        if score > lowest_score and lowest_file is not None:
                            try:
                                os.remove(os.path.join(highscore_dir, lowest_file))
                                shutil.copy(temp_commit_wav, highscore_filepath)
                                update_log(f"Neuer Highscore ({score} > {lowest_score}), Audio archiviert.")
                            except Exception as e:
                                pass

    def loop_analyze(self):
        previous_detected_species = set()
        pending_detections = {}
        while self.running:
            try:
                global analyzer
                if reload_analyzer_event is not None and reload_analyzer_event.is_set():
                    reload_analyzer_event.clear()
                    try:
                        analyzer = create_best_available_analyzer()
                    except Exception as rel_err:
                        update_log(f"Fehler beim Live-Umschalten des KI-Modells: {rel_err}")

                # Wartet auf neues Audio-Paket (max 1 Sekunde, um while-Bedingung regelmäßig zu prüfen)
                try:
                    raw_data = self.audio_queue.get(timeout=1.0)
                    if shared_queue_length_global is not None:
                        shared_queue_length_global.value = self.audio_queue.qsize()
                    else:
                        global latest_queue_length
                        latest_queue_length = self.audio_queue.qsize()
                except queue.Empty:
                    continue
                
                # Filters
                settings = load_settings()
                
                audio_data_proc = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
                processed = False
                
                if settings.get("highpass_active", False):
                    try:
                        cutoff = float(settings.get("highpass_freq", 150))
                        if 0 < cutoff < RATE / 2:
                            b_hp, a_hp = signal.butter(4, cutoff / (0.5 * RATE), btype='high', analog=False)
                            audio_data_proc = signal.filtfilt(b_hp, a_hp, audio_data_proc)
                            processed = True
                    except Exception as e:
                        print(f"Fehler bei Highpass Filter: {e}")

                if settings.get("lowpass_active", False):
                    try:
                        lpf_cutoff = float(settings.get("lowpass_freq", 12000))
                        if 0 < lpf_cutoff < RATE / 2:
                            b_lpf_2, a_lpf_2 = signal.butter(4, lpf_cutoff / (0.5 * RATE), btype='low', analog=False)
                            audio_data_proc = signal.filtfilt(b_lpf_2, a_lpf_2, audio_data_proc)
                            processed = True
                    except Exception as e:
                        print(f"Fehler bei Lowpass Filter: {e}")
                        
                if processed:
                    raw_data = np.clip(audio_data_proc, -32768, 32767).astype(np.int16).tobytes()

                # Noise Reduction (using noisereduce)
                if settings.get("nr_active", False):
                    try:
                        import noisereduce as nr
                        quality = settings.get("nr_quality", "Medium")
                        if quality == "Low":
                            prop_decrease = 0.5
                        elif quality == "Medium":
                            prop_decrease = 0.8
                        elif quality == "High":
                            prop_decrease = 1.0
                        else:
                            prop_decrease = 0.8
                            
                        audio_data_nr = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
                        
                        # Apply noisereduce
                        audio_data_nr = nr.reduce_noise(y=audio_data_nr, sr=RATE, prop_decrease=prop_decrease)
                        
                        raw_data = np.clip(audio_data_nr, -32768, 32767).astype(np.int16).tobytes()
                    except Exception as e:
                        print(f"Fehler bei Noise Reduction: {e}")

                # Speichern in Temp-Datei
                wf = wave.open(TEMP_WAV, 'wb')
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(self.pa.get_sample_size(FORMAT))
                wf.setframerate(RATE)
                wf.writeframes(raw_data)
                wf.close()

                # Ereignis-SNR berechnen (95. Perzentil der 100-ms-Fenster gegen 10. Perzentil Grundrauschen)
                try:
                    audio_data = np.frombuffer(raw_data, dtype=np.int16)
                    if np.max(np.abs(audio_data)) > 0:
                        audio_f32 = audio_data.astype(np.float32)
                        window_size = max(1, RATE // 10)
                        windows = [audio_f32[i:i+window_size] for i in range(0, len(audio_f32), window_size)]
                        rms_windows = [float(np.sqrt(np.mean(np.square(w)))) for w in windows if len(w) > 0]
                        if rms_windows:
                            rms_signal = float(np.percentile(rms_windows, 95))
                            noise_floor = max(float(np.percentile(rms_windows, 10)), 1.0)
                        else:
                            rms_signal = float(np.sqrt(np.mean(np.square(audio_f32))))
                            noise_floor = 1.0
                        if rms_signal > 0.0:
                            calculated_snr = max(0.0, float(20.0 * np.log10(rms_signal / noise_floor)))
                        else:
                            calculated_snr = 0.0
                    else:
                        calculated_snr = 0.0
                except Exception as e:
                    calculated_snr = 0.0
                    print(f"Fehler bei SNR Berechnung: {e}")

                # BirdNET Klassifizierung
                settings = load_settings()
                bird_dict = get_bird_dictionary()
                lat_val = settings.get("gps_lat")
                try:
                    lat = float(lat_val) if lat_val else -1.0
                except ValueError:
                    lat = -1.0
                    
                lon_val = settings.get("gps_lon")
                try:
                    lon = float(lon_val) if lon_val else -1.0
                except ValueError:
                    lon = -1.0
                
                # Update Occurrence Threshold dynamically
                occ_thresh = get_effective_occurrence_threshold()
                now_eval = datetime.datetime.now()
                full_bird_dict = load_dictionary()

                valid_detections, all_detections, geo_lookup = analyzer.analyze_audio(
                    raw_data,
                    sr=RATE,
                    lat=lat,
                    lon=lon,
                    dt=now_eval,
                    min_conf=MIN_CONFIDENCE,
                    occ_thresh=occ_thresh
                )

                # Manuell Forced-/Ind-OccT-Species retten und lokationsgefilterte Arten loggen
                if all_detections:
                    allowed_labels = {d['label'] for d in valid_detections}
                    app_min_conf = float(settings.get("threshold", MIN_CONFIDENCE * 100)) / 100.0

                    for raw_d in all_detections:
                        eng_species = raw_d['common_name']
                        raw_sci = raw_d.get('scientific_name', '')
                        raw_conf = float(raw_d['confidence'])
                        geo_prob_val = float(raw_d.get('geo_prob', 0.0))
                        species_min_conf = app_min_conf

                        dict_key, dict_props = lookup_dict_entry(eng_species, full_bird_dict)
                        is_forced = False
                        ind_occt_val = None
                        if dict_props is not None:
                            is_forced = bool(dict_props.get("force_active", False))
                            ind_conf_val = dict_props.get("ind_conf")
                            if ind_conf_val is not None and str(ind_conf_val).strip() != "":
                                try:
                                    species_min_conf = float(ind_conf_val) / 100.0
                                except (ValueError, TypeError):
                                    pass

                            ind_occt_str = dict_props.get("ind_occt")
                            if ind_occt_str is not None and str(ind_occt_str).strip() != "":
                                try:
                                    ind_occt_val = float(ind_occt_str)
                                except (ValueError, TypeError):
                                    pass

                        if raw_d['label'] not in allowed_labels:
                            rescue = False
                            if is_forced:
                                rescue = True
                            elif ind_occt_val is not None and geo_prob_val >= ind_occt_val:
                                rescue = True

                            if rescue:
                                conf_to_check = MIN_CONFIDENCE if is_forced else species_min_conf
                                if raw_conf >= conf_to_check:
                                    valid_detections.append(dict(raw_d))
                                    allowed_labels.add(raw_d['label'])
                            else:
                                if raw_conf >= species_min_conf:
                                    try:
                                        species = bird_dict.get(eng_species) or (raw_d.get('common_name_de') or eng_species)
                                        if settings.get("log_blocklist", True):
                                            prob_switch_active = settings.get("log_blocklist_prob_switch", False)

                                            should_log = True
                                            if prob_switch_active and round(geo_prob_val * 100, 2) <= 0.1:
                                                should_log = False

                                            if should_log:
                                                with open("blocklist-log.txt", "a", encoding="utf-8") as f:
                                                    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                                    f.write(f"{ts} > Low probability for your area,LAT:{lat},LON:{lon},K:{raw_conf*100:.0f}%,P:{geo_prob_val*100:.2f}%,SNR:{calculated_snr:.1f}dB,Species:{species} > erkannt\n")
                                                is_dict_blocked = bool(dict_props and dict_props.get("blocklist", False))
                                                has_de, de_name = has_german_translation_in_dict(eng_species, full_bird_dict)
                                                if has_de and not is_dict_blocked:
                                                    save_waiting_detection(
                                                        de_species=de_name,
                                                        eng_species=eng_species,
                                                        scientific_name=raw_sci,
                                                        confidence=raw_conf,
                                                        calculated_snr=calculated_snr,
                                                        geo_prob_val=geo_prob_val,
                                                        lat=lat,
                                                        lon=lon
                                                    )
                                                if settings.get("log_blocklist_pushover", False) and dict_key is not None:
                                                    if not is_dict_blocked:
                                                        threading.Thread(
                                                            target=check_and_send_blocklist_pushover,
                                                            args=(species, raw_conf),
                                                            daemon=True
                                                        ).start()
                                    except Exception:
                                        pass

                if valid_detections:
                    current_detected_species = set()
                    live_radar_candidates = {}
                    radar_dist_rules = sanitize_radar_distance_species(settings.get("radar_distance_species", ""))
                    existing_de_translations = {
                        str(v.get("translation", "")).strip().lower()
                        for v in full_bird_dict.values()
                        if isinstance(v, dict) and str(v.get("translation", "")).strip()
                    }

                    for best in valid_detections:
                        eng_species = best['common_name']
                        geo_prob_val = float(best.get('geo_prob', 0.0))

                        # Zeitbasierte Plausibilitätskorrektur: Sperber (tagaktiv) -> Waldohreule (nachtaktiv)
                        # Bettelrufe von jungen Waldohreulen werden nachts oft fälschlich als Sperber erkannt.
                        current_hour = now_eval.hour
                        if eng_species == "Eurasian Sparrowhawk" and (current_hour >= 21 or current_hour <= 4):
                            eng_species = "Long-eared Owl"
                            best = dict(best)
                            best['common_name'] = "Long-eared Owl"
                            best['scientific_name'] = "Asio otus"
                            best['common_name_de'] = "Waldohreule"
                            if geo_lookup is not None:
                                geo_prob_val = float(geo_lookup.get_prob("Long-eared Owl", "Asio otus"))
                            update_log("INFO: Sperber in der Nacht erkannt -> Automatisch korrigiert zu Waldohreule")

                        dict_key, dict_props = lookup_dict_entry(eng_species, full_bird_dict)
                        auto_translation = ""
                        if dict_key is not None:
                            species = bird_dict.get(dict_key, bird_dict.get(eng_species, eng_species))
                        else:
                            csv_de = str(best.get('common_name_de') or '').strip()
                            if csv_de and csv_de.lower() not in existing_de_translations:
                                species = csv_de
                                auto_translation = csv_de
                            else:
                                species = bird_dict.get(eng_species, eng_species)

                        confidence = float(best['confidence'])
                        min_conf = float(settings.get("threshold", MIN_CONFIDENCE * 100)) / 100.0
                        min_snr_val = float(settings.get("min_snr", 0.0))

                        is_blocklisted = False
                        is_forced = False
                        ind_occt_val = None
                        if dict_props is not None:
                            is_blocklisted = bool(dict_props.get("blocklist", False))
                            is_forced = bool(dict_props.get("force_active", False))

                            ind_conf_val = dict_props.get("ind_conf")
                            if ind_conf_val is not None and str(ind_conf_val).strip() != "":
                                try:
                                    min_conf = float(ind_conf_val) / 100.0
                                except (ValueError, TypeError):
                                    pass

                            ind_occt_str = dict_props.get("ind_occt")
                            if ind_occt_str is not None and str(ind_occt_str).strip() != "":
                                try:
                                    ind_occt_val = float(ind_occt_str)
                                except (ValueError, TypeError):
                                    pass

                        if is_blocklisted:
                            if confidence >= min_conf and calculated_snr > min_snr_val:
                                try:
                                    if settings.get("log_blocklist", True):
                                        prob_switch_active = settings.get("log_blocklist_prob_switch", False)

                                        should_log = True
                                        if prob_switch_active and round(geo_prob_val * 100, 2) <= 0.1:
                                            should_log = False

                                        if should_log:
                                            with open("blocklist-log.txt", "a", encoding="utf-8") as f:
                                                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                                f.write(f"{ts}, {species}, {confidence*100:.0f}%, {calculated_snr:.1f} dB, Geo-Prob: {geo_prob_val*100:.2f}%, {lat}, {lon}\n")
                                except Exception:
                                    pass
                                update_log(f"Ignoriert (Blocklist): {species}")

                            # If a bird is blocklisted, remove pending
                            if species in pending_detections:
                                del pending_detections[species]

                        else:
                            passes_occt = True
                            if not is_forced and ind_occt_val is not None:
                                if geo_prob_val < ind_occt_val:
                                    passes_occt = False

                            if passes_occt and confidence >= min_conf and calculated_snr > min_snr_val:
                                current_detected_species.add(species)

                                is_new_species = False
                                try:
                                    conn_check = sqlite3.connect(DB_FILE)
                                    c_check = conn_check.cursor()
                                    c_check.execute("SELECT COUNT(*) FROM detections WHERE species = ?", (species,))
                                    if c_check.fetchone()[0] == 0:
                                        is_new_species = True
                                    conn_check.close()
                                except Exception as e:
                                    print(f"Fehler bei DB-Check für neue Art: {e}")

                                current_det_data = {
                                    'species': species,
                                    'confidence': confidence,
                                    'snr': calculated_snr,
                                    'is_new_species': is_new_species,
                                    'raw_data': raw_data,
                                    'eng_species': eng_species,
                                    'auto_translation': auto_translation,
                                    'best': best,
                                    'lat': lat,
                                    'lon': lon,
                                    'geo_prob': geo_prob_val,
                                    'bw_algorithm': getattr(analyzer, 'birdweather_algorithm', BIRDWEATHER_ALGORITHM),
                                    'settings': settings
                                }

                                if species in pending_detections:
                                    if confidence > pending_detections[species]['confidence']:
                                        self._commit_detection(current_det_data)
                                    else:
                                        self._commit_detection(pending_detections[species])
                                        prev_cand = live_radar_candidates.get(species)
                                        if prev_cand is None or confidence > prev_cand['confidence']:
                                            live_radar_candidates[species] = current_det_data
                                    previous_detected_species.add(species)
                                    del pending_detections[species]
                                elif species in previous_detected_species:
                                    prev_cand = live_radar_candidates.get(species)
                                    if prev_cand is None or confidence > prev_cand['confidence']:
                                        live_radar_candidates[species] = current_det_data
                                else:
                                    pending_detections[species] = current_det_data

                    # Live-SNR-Nachführung für aktive Überflüge (ohne neuen DB-Eintrag und ohne BirdWeather-Upload)
                    if live_radar_candidates and radar_dist_rules:
                        has_unlisted_species_in_chunk = any(
                            not check_species_match(sp_chk, radar_dist_rules, is_new_species=False, allow_wildcards=False)[0]
                            for sp_chk in current_detected_species
                        )
                        if not has_unlisted_species_in_chunk:
                            now_live_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            now_live_epoch = time.time()
                            for sp_live, cand_det in live_radar_candidates.items():
                                is_dist_sp, _ = check_species_match(sp_live, radar_dist_rules, is_new_species=False, allow_wildcards=False)
                                if is_dist_sp:
                                    publish_live_radar_event({
                                        "action": "update",
                                        "species": sp_live,
                                        "snr": float(cand_det['snr']),
                                        "confidence": float(cand_det['confidence']),
                                        "timestamp": now_live_ts,
                                        "geo_prob": float(cand_det.get('geo_prob', 0.0)),
                                        "updated_epoch": now_live_epoch
                                    })

                    # Commit pending detections that are not in current chunk (they stopped singing or dropped below threshold)
                    for sp in list(pending_detections.keys()):
                        if sp not in current_detected_species:
                            self._commit_detection(pending_detections[sp])
                            previous_detected_species.add(sp)
                            del pending_detections[sp]
                        
                    # Maintain streak only for species in current chunk
                    new_prev = set()
                    for sp in current_detected_species:
                        if sp in previous_detected_species:
                            new_prev.add(sp)
                    previous_detected_species = new_prev
                    
                else:
                    # Keine Erkennung in diesem Chunk, alle verbleibenden pendings speichern
                    for sp in list(pending_detections.keys()):
                        self._commit_detection(pending_detections[sp])
                        previous_detected_species.add(sp)
                    pending_detections.clear()
                    previous_detected_species.clear()
                
                self.audio_queue.task_done()

            except Exception as e:
                update_log(f"Fehler in Analyse-Schleife: {e}")
                time.sleep(1)


# --- FLASK ROUTEN ---
@app.context_processor
def inject_version():
    return dict(version=APP_VERSION, year=VERSION_YEAR)

@app.route('/favicon.ico')
def favicon():
    return send_from_directory(os.path.join(app.root_path, 'static'),
                               'feather.ico', mimetype='image/vnd.microsoft.icon')

@app.route('/')
def index():
    s = load_settings()
    icon_dir = os.path.join(app.root_path, 'static', 'bird_icons')
    available_icons = [f for f in os.listdir(icon_dir) if os.path.isfile(os.path.join(icon_dir, f))] if os.path.exists(icon_dir) else []
    waiting_count = len(get_waiting_files_list())
    return render_template('index.html', s=s, available_icons=available_icons, waiting_count=waiting_count)

@app.route('/manual_pdf')
def manual_pdf():
    return send_from_directory(os.getcwd(), 'Einstellungen_Beschreibung.pdf')
@app.route('/login', methods=['GET', 'POST'])
def login_page():
    if request.method == 'POST':
        if request.form.get('password') == 'admin':
            session['authenticated'] = True
            return redirect(url_for('settings_page'))
        else:
            return render_template_string('''
            <html><head><title>Login</title><style>body { font-family: sans-serif; background: #121212; color: #fff; display: flex; justify-content: center; align-items: center; height: 100vh; margin: 0; }</style></head>
            <body><div style="background: #1e1e1e; padding: 30px; border-radius: 8px; text-align: center; border: 1px solid #333;">
            <h2 style="color: #f44336; margin-top: 0;">Falsches Passwort!</h2>
            <a href="/login" style="color: #4CAF50; text-decoration: none;">Erneut versuchen</a>
            </div></body></html>
            ''')
    
    return render_template_string('''
    <html><head><title>Login - Kindersicherung</title><style>
        body { font-family: sans-serif; background: #121212; color: #fff; display: flex; justify-content: center; align-items: center; height: 100vh; margin: 0; }
        .box { background: #1e1e1e; padding: 30px; border-radius: 8px; text-align: center; border: 1px solid #333; box-shadow: 0 4px 15px rgba(0,0,0,0.5); }
        input[type="password"] { padding: 10px; width: 200px; border-radius: 4px; border: 1px solid #444; background: #111; color: #fff; font-size: 16px; margin-bottom: 15px; }
        button { padding: 10px 20px; background: #4CAF50; border: none; border-radius: 4px; color: white; cursor: pointer; font-size: 16px; }
        button:hover { background: #45a049; }
    </style></head>
    <body><div class="box">
        <h2 style="margin-top: 0;">Kindersicherung</h2>
        <p style="color: #aaa; margin-bottom: 20px;">Bitte gib das Passwort ein, um die Einstellungen zu öffnen.</p>
        <form method="POST">
            <input type="password" name="password" placeholder="Passwort..." autofocus><br>
            <button type="submit">Entsperren</button>
        </form>
        <div style="margin-top: 20px;"><a href="/" style="color: #81d4fa; text-decoration: none; font-size: 0.9em;">Zurück zur Startseite</a></div>
    </div></body></html>
    ''')


@app.route('/settings')
def settings_page():
    s = load_settings()
    if s.get('settings_password', '') == 'admin' and not session.get('authenticated'):
        return redirect(url_for('login_page'))
    
    bw = load_birdweather_settings()
    s['birdweather_id'] = bw.get('birdweather_id', '')
    s['birdweather_active'] = bw.get('birdweather_active', False)
    
    po = load_pushover_settings()
    s['pushover_active'] = po.get('pushover_active', False)
    s['pushover_user_key'] = po.get('pushover_user_key', '')
    s['pushover_api_token'] = po.get('pushover_api_token', '')
    s['pushover_birds'] = po.get('pushover_birds', '')
    s['pushover_cooldown'] = po.get('pushover_cooldown', 300)

    gm = load_gemini_settings()
    s['gemini_active'] = gm.get('gemini_active', False)
    s['gemini_api_key'] = gm.get('gemini_api_key', '')
    s['gemini_model'] = gm.get('gemini_model', 'gemini-2.5-flash')
    s['gemini_use_weather'] = gm.get('gemini_use_weather', True)
    s['gemini_cache_minutes'] = gm.get('gemini_cache_minutes', 60)

    s["bird_dictionary"] = load_dictionary()
    
    queue_size = 0
    if os.path.exists(BIRDWEATHER_QUEUE_DIR):
        queue_size = len([f for f in os.listdir(BIRDWEATHER_QUEUE_DIR) if f.endswith('.json')])
    
    pa = pyaudio.PyAudio()
    mics = []
    for i in range(pa.get_device_count()):
        try:
            info = pa.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                try:
                    name = info.get("name", f"Device {i}")
                    if isinstance(name, bytes):
                        name = name.decode('utf-8', errors='ignore')
                except Exception:
                    name = f"Unknown Device {i}"
                mics.append({"index": i, "name": name})
        except Exception:
            pass
    pa.terminate()
    return render_template('settings.html', s=s, mics=mics, queue_size=queue_size, version=APP_VERSION, year=VERSION_YEAR)

def create_chart(title, labels, values):
    height = max(6, len(labels) * 0.4)
    plt.figure(figsize=(10, height), facecolor='#1e1e1e')
    ax = plt.axes()
    ax.set_facecolor('#1e1e1e')
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_color('#444')
    
    color_palette = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6', '#bcf60c', '#fabebe', '#008080', '#e6beff', '#9a6324', '#fffac8', '#800000', '#aaffc3', '#808000', '#ffd8b1', '#000075', '#808080', '#ffffff', '#000000']
    bar_colors = [color_palette[i % len(color_palette)] for i in range(len(labels))]
    
    labels_rev = list(reversed(labels))
    values_rev = list(reversed(values))
    bar_colors_rev = list(reversed(bar_colors))
    
    bars = plt.barh(labels_rev, values_rev, color=bar_colors_rev)
    if title:
        plt.title(title, color='white')
    else:
        plt.title('Anzahl', color='white', pad=20)
        
    plt.xscale('symlog', subs=list(range(1, 10)))
    
    max_val = max(values) if values else 10
    plt.xlim(left=0, right=max(10, max_val * 1.1))
    
    # Tick parameters for both top and bottom
    ax.tick_params(axis='x', which='both', bottom=True, top=True, labelbottom=True, labeltop=True, colors='white')
    ax.tick_params(axis='y', colors='white')
    ax.set_xlabel('Anzahl', color='white')
    plt.grid(True, which='major', axis='x', color='#666', linestyle='-', alpha=0.5)
    plt.grid(True, which='minor', axis='x', color='#444', linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', facecolor='#1e1e1e')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return f"data:image/png;base64,{img_base64}"

def create_daily_line_chart(title, all_detections):
    plt.figure(figsize=(10, 6), facecolor='#1e1e1e')
    ax = plt.axes()
    ax.set_facecolor('#1e1e1e')
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_color('#444')
    
    hours = list(range(24))
    hour_labels = [f"{h:02d}:00" for h in hours]
    
    if not all_detections:
        plt.plot([], [])
    else:
        from collections import defaultdict
        species_hourly = defaultdict(lambda: [0]*24)
        for species, timestamp in all_detections:
            try:
                hour = int(timestamp.split(' ')[1].split(':')[0])
                species_hourly[species][hour] += 1
            except:
                pass
                
        for species, counts in species_hourly.items():
            if sum(counts) > 0:
                plt.plot(hours, counts, label=species, marker='o', markersize=4, linewidth=2)
                
        plt.legend(facecolor='#1e1e1e', labelcolor='white', edgecolor='#444', bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.title(title, color='white')
    plt.xticks(hours, hour_labels, rotation=45, ha='right', color='white')
    plt.yscale('symlog')
    plt.ylim(bottom=0)
    plt.yticks(color='white')
    plt.grid(color='#444', linestyle='--', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return f"data:image/png;base64,{img_base64}"

@app.route('/daily')
def daily_page():
    today = datetime.date.today()
    date_str = request.args.get('date', today.strftime('%Y-%m-%d'))
    try:
        dt = datetime.datetime.strptime(date_str, '%Y-%m-%d').date()
    except:
        dt = today
        date_str = dt.strftime('%Y-%m-%d')
        
    prev_date = (dt - datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    next_date = (dt + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) as c FROM detections WHERE timestamp LIKE ?", (f"{date_str}%",))
    total_row = c.fetchone()
    total = total_row[0] if total_row else 0
    
    c.execute("SELECT species, timestamp FROM detections WHERE timestamp LIKE ? ORDER BY timestamp ASC LIMIT 1", (f"{date_str}%",))
    first = c.fetchone()
    conn.close()
    
    first_bird = first[0] if first else None
    first_bird_time = first[1].split(' ')[1][:5] if first else None

    s = load_settings()
    daily_chart = create_daily_total_chart(date_str)
    daily_pie = get_daily_pie_data(date_str)
    return render_template('daily.html', 
        s=s,
        selected_date_str=date_str, total_birds_day=total, 
        first_bird=first_bird, first_bird_time=first_bird_time,
        prev_date=prev_date, next_date=next_date,
        is_today=(dt == today), today_str=today.strftime('%Y-%m-%d'),
        table_content=generate_daily_heatmap_html(date_str),
        daily_chart=daily_chart,
        daily_pie=daily_pie
    )

def create_daily_total_chart(date_str):
    query = f"""
    SELECT 
        strftime('%H', timestamp) as hour_sort,
        COUNT(*) as counts,
        COUNT(DISTINCT species) as unique_species
    FROM detections
    WHERE timestamp LIKE '{date_str}%'
    GROUP BY hour_sort
    ORDER BY hour_sort
    """
    
    conn = sqlite3.connect(DB_FILE, timeout=10)
    try:
        grouped = pd.read_sql_query(query, conn)
    except:
        grouped = pd.DataFrame()
    finally:
        conn.close()

    fig, ax1 = plt.subplots(figsize=(10, 3), facecolor='#1e1e1e')
    ax1.set_facecolor('#1e1e1e')
    ax1.tick_params(colors='white')
    for spine in ax1.spines.values():
        spine.set_color('#444')
    
    hours = list(range(24))
    hour_labels = [f"{h:02d}:00" for h in hours]
    
    counts = [0] * 24
    species_counts = [0] * 24
    if not grouped.empty:
        for _, row in grouped.iterrows():
            if pd.notna(row['hour_sort']):
                try:
                    h = int(row['hour_sort'])
                    counts[h] = int(row['counts'])
                    if 'unique_species' in row:
                        species_counts[h] = int(row['unique_species'])
                except:
                    pass

    line1 = ax1.plot(hours, counts, color='#e5c07b', linewidth=2, marker='o', markersize=4, label='Rufe (Gesamt)')
    ax1.fill_between(hours, counts, color='#e5c07b', alpha=0.1)
    
    ax1.set_xticks(hours)
    ax1.set_xticklabels(hour_labels, rotation=45, ha='right', color='white')
    
    from matplotlib.ticker import MaxNLocator
    ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
    
    ax1.set_ylim(bottom=0)
    if max(counts) == 0:
        ax1.set_ylim(top=10)
    
    ax2 = ax1.twinx()
    line2 = ax2.plot(hours, species_counts, color='#56b6c2', linewidth=2, marker='s', markersize=4, label='Arten (Diversifikation)')
    ax2.fill_between(hours, species_counts, color='#56b6c2', alpha=0.1)
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_ylim(bottom=0)
    if max(species_counts) == 0:
        ax2.set_ylim(top=10)
    ax2.tick_params(colors='white')
    for spine in ax2.spines.values():
        spine.set_color('#444')

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', facecolor='#263238', edgecolor='#444', labelcolor='white')

    ax1.grid(color='#444', linestyle='--', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', transparent=True)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

def get_daily_pie_data(date_str):
    query = f"SELECT species, COUNT(*) as count FROM detections WHERE timestamp LIKE '{date_str}%' GROUP BY species"
    
    conn = sqlite3.connect(DB_FILE, timeout=10)
    try:
        df = pd.read_sql_query(query, conn)
    except:
        df = pd.DataFrame()
    finally:
        conn.close()

    if df.empty:
        return None

    d = load_dictionary()
    status_counts = {}
    status_species = {}
    
    for _, row in df.iterrows():
        sp = row['species']
        # count = row['count']  # We no longer need the call count
        status = 'Unbekannt'
        if sp in d:
            status = d[sp].get('status', 'Unbekannt')
        else:
            for k, v in d.items():
                if v.get('translation') == sp:
                    status = v.get('status', 'Unbekannt')
                    break
                    
        if not status:
            status = 'Unbekannt'
            
        status_counts[status] = status_counts.get(status, 0) + 1
        if status not in status_species:
            status_species[status] = []
        if sp not in status_species[status]:
            status_species[status].append(sp)

    if not status_counts:
        return None
        
    status_order = ["Standvogel", "Teilzieher", "Zugvogel", "Wintergast", "Durchzieher"]
    status_colors = {
        "Standvogel": "#8dd3c7",
        "Teilzieher": "#ccebc5",
        "Zugvogel": "#fdb462",
        "Wintergast": "#80b1d3",
        "Durchzieher": "#bebada",
        "Unbekannt": "#d9d9d9",
    }

    ordered_labels = [s for s in status_order if s in status_counts]
    for s in status_counts:
        if s not in ordered_labels:
            ordered_labels.append(s)

    labels = ordered_labels
    sizes = [status_counts[s] for s in labels]
    


    colors_hex = [status_colors.get(s, "#d9d9d9") for s in labels]
    
    species_lists = [", ".join(status_species[s]) for s in labels]
    
    return {
        "labels": labels,
        "sizes": sizes,
        "colors": colors_hex,
        "species": species_lists
    }

def generate_daily_heatmap_html(date_str):
    query = f"""
    SELECT 
        CASE WHEN species = 'IGNORED_LOW_CONFIDENCE' THEN 'Unbekannt' ELSE species END as species,
        strftime('%H', timestamp) as hour_sort,
        strftime('%H', timestamp) || ':00' as hour_display,
        COUNT(*) as counts
    FROM detections
    WHERE timestamp LIKE '{date_str}%'
    GROUP BY species, hour_sort, hour_display
    ORDER BY hour_sort
    """
    
    conn = sqlite3.connect(DB_FILE, timeout=10)
    try:
        grouped = pd.read_sql_query(query, conn)
    except:
        grouped = pd.DataFrame()
    finally:
        conn.close()

    html_table = "<p>Keine Daten für diesen Tag vorhanden.</p>"

    icon_map = {}
    static_folder = os.path.join(app.root_path, 'static', 'bird_icons')
    if os.path.exists(static_folder):
        for f in os.listdir(static_folder):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                icon_map[os.path.splitext(f)[0].lower()] = f"bird_icons/{f}"
                icon_map[f.lower()] = f"bird_icons/{f}"

    def get_bird_icon(sp):
        if not sp: return 'bird_icons/Unbekannt.png'
        clean = sp.strip().lower()
        if clean in icon_map:
            return icon_map[clean]
        if clean + '.png' in icon_map:
            return icon_map[clean + '.png']
        return 'bird_icons/Unbekannt.png'

    if not grouped.empty:
        pivot_counts = grouped.pivot(index='species', columns='hour_display', values='counts').fillna(0)
        
        # Sicherstellen dass alle 24 Stunden da sind
        all_hours = [f"{h:02d}:00" for h in range(24)]
        pivot_counts = pivot_counts.reindex(columns=all_hours, fill_value=0)
        
        hour_totals = pivot_counts.sum(axis=0)
        # Avoid division by zero
        pivot_pct = pivot_counts.div(hour_totals.replace(0, 1), axis=1).mul(100).fillna(0)
        
        total_counts = pivot_counts.sum(axis=1)
        pivot_pct['total_sort_idx'] = total_counts
        pivot_pct = pivot_pct.sort_values('total_sort_idx', ascending=False)
        pivot_pct = pivot_pct.drop('total_sort_idx', axis=1)
        
        num_species = len(pivot_counts.index)
        html_table = '<div class="table-responsive" style="margin-top:20px;"><table class="weekly-table">'
        html_table += f'<thead><tr><th style="text-align:left;">Vogelarten ({num_species})</th>'
        for col in pivot_pct.columns:
            total_in_hour = int(hour_totals[col])
            # Kürzeres Format für die Uhrzeit z.B. nur '14' statt '14:00' um Platz zu sparen, aber '14:00' ist auch ok
            html_table += f'<th title="Gesamtsumme: {total_in_hour}">{col[:2]}h</th>'
        html_table += '</tr></thead><tbody>'
        
        from flask import url_for
        for species, row in pivot_pct.iterrows():
            img_src = url_for('static', filename=get_bird_icon(species))
            if 'Unbekannt.png' in img_src:
                img_tag = '<div class="bird-icon-placeholder">?</div>'
            else:
                img_tag = f'<img src="{img_src}" class="bird-icon-small">'

            total_species_count = int(pivot_counts.loc[species].sum())
            html_table += f'<tr><td style="text-align:left; font-weight:bold;"><div class="species-wrapper">{img_tag}<span>{species} ({total_species_count})</span></div></td>'
            
            for col_name, val in row.items():
                absolute_count = int(pivot_counts.at[species, col_name])
                total_in_hour = int(hour_totals[col_name])
                
                style = 'background-color: transparent;'
                if absolute_count > 0:
                    alpha = 0.15 + (val / 50.0) * 0.85 
                    alpha = min(alpha, 1.0) 
                    style = f'background-color: rgba(76, 175, 80, {alpha});'
                
                if total_in_hour > 0:
                    tooltip = f"{val:.1f}% ({absolute_count} von {total_in_hour} Vögeln)"
                else:
                    tooltip = "0%"
                    
                html_table += f'<td title="{tooltip}" style="{style}"></td>'
            html_table += '</tr>'
        html_table += '</tbody></table></div>'
        
        html_table += """
        <div class="legend-container">
            <div class="legend-item"><div class="legend-box" style="background-color: transparent;"></div><span>0 Sichtungen</span></div>
            <div class="legend-item"><div class="legend-box" style="background-color: rgba(76, 175, 80, 0.2);"></div><span>Wenige</span></div>
            <div class="legend-item"><div class="legend-box" style="background-color: rgba(76, 175, 80, 0.6);"></div><span>Mittel</span></div>
            <div class="legend-item"><div class="legend-box" style="background-color: rgba(76, 175, 80, 1.0);"></div><span>Viele</span></div>
        </div>
        """

    return html_table

_WEEKLY_SUN_WINDOW_CACHE = {}
_ISO_DATE_YW_CACHE = {}

def _iso_weeks_in_year(iso_year):
    """Gibt die exakte Anzahl der ISO-8601-Kalenderwochen (52 oder 53) eines Jahres zurück."""
    return datetime.date(int(iso_year), 12, 28).isocalendar()[1]

def _iso_year_sql_bounds(iso_year, include_prev_week=False):
    """Liefert [start_date_iso, end_date_exclusive_iso) für alle Tage eines ISO-8601-Wochenjahres.
    Mit include_prev_week=True wird zusätzlich die letzte ISO-KW des Vorjahres einbezogen (für KW-01-Jaccard).
    """
    y = int(iso_year)
    num_w = _iso_weeks_in_year(y)
    d_start = datetime.date.fromisocalendar(y, 1, 1)
    if include_prev_week:
        d_start = d_start - datetime.timedelta(days=7)
    d_end_excl = datetime.date.fromisocalendar(y, num_w, 7) + datetime.timedelta(days=1)
    return d_start.isoformat(), d_end_excl.isoformat()

def _date_str_to_iso_yw(d_str):
    """Wandelt 'YYYY-MM-DD' performant (gecached) in (iso_year, iso_week) nach ISO 8601 um."""
    if not d_str or len(d_str) < 10:
        return None
    key = d_str[:10]
    cached = _ISO_DATE_YW_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        iso = datetime.date.fromisoformat(key).isocalendar()
        res = (int(iso[0]), int(iso[1]))
        _ISO_DATE_YW_CACHE[key] = res
        return res
    except ValueError:
        return None

def _iso_week_date_range_str(iso_year, iso_week):
    """Formatiert den Datumsbereich (Mo–So) einer ISO-KW, z. B. '28.12.2026 – 03.01.2027'."""
    d_mon = datetime.date.fromisocalendar(int(iso_year), int(iso_week), 1)
    d_sun = datetime.date.fromisocalendar(int(iso_year), int(iso_week), 7)
    return f"{d_mon.strftime('%d.%m.%Y')} \u2013 {d_sun.strftime('%d.%m.%Y')}"

def _normalize_weekly_time_filter(time_filter):
    tf = str(time_filter or 'all').strip().lower()
    return tf if tf in ('all', 'day', 'night') else 'all'

def _prepare_weekly_time_filter_sql(conn, year_str=None, time_filter='all', include_prev_week=False):
    """Bereitet JOIN- und WHERE-Klauseln für die Wochenansicht (Gesamt / Tag / Nacht) auf Basis
    des ISO-8601-Wochenjahres vor.
    Tag/Nacht-Definition analog zu index.html (Variante A):
    - Nacht: ab Sonnenuntergang + 30 Min. bis Sonnenaufgang - 30 Min.
    - Tag:   zwischen Sonnenaufgang - 30 Min. und Sonnenuntergang + 30 Min.
    """
    tf = _normalize_weekly_time_filter(time_filter)
    if year_str:
        try:
            start_iso, end_excl_iso = _iso_year_sql_bounds(int(year_str), include_prev_week=include_prev_week)
            where_clause = "WHERE d.timestamp IS NOT NULL AND d.timestamp != '' AND d.timestamp >= ? AND d.timestamp < ?"
            params = (start_iso, end_excl_iso)
        except (ValueError, TypeError):
            where_clause = "WHERE d.timestamp IS NOT NULL AND d.timestamp != '' AND d.timestamp LIKE ?"
            params = (f"{year_str}%",)
    else:
        where_clause = "WHERE d.timestamp IS NOT NULL AND d.timestamp != ''"
        params = ()

    if tf == 'all':
        return "", where_clause, "", params

    settings = load_settings()
    try:
        lat = float(settings.get("gps_lat", -1.0))
        lon = float(settings.get("gps_lon", -1.0))
    except (ValueError, TypeError):
        lat, lon = -1.0, -1.0
    if lat == -1.0 or lon == -1.0:
        lat, lon = 51.1, 10.45

    coord_key = (round(lat, 4), round(lon, 4))
    loc = LocationInfo(latitude=lat, longitude=lon)

    cur = conn.cursor()
    cur.execute(f"SELECT DISTINCT substr(d.timestamp, 1, 10) FROM detections d {where_clause}", params)
    date_rows = [r[0] for r in cur.fetchall() if r and r[0] and len(r[0]) == 10]

    wins = []
    for d_str in date_rows:
        cache_key = (coord_key, d_str)
        cached = _WEEKLY_SUN_WINDOW_CACHE.get(cache_key)
        if cached is None:
            try:
                dt_date = datetime.date.fromisoformat(d_str)
                s_d = sun(loc.observer, date=dt_date)
                sr_dt = s_d['sunrise'].astimezone() - datetime.timedelta(minutes=30)
                ss_dt = s_d['sunset'].astimezone() + datetime.timedelta(minutes=30)
                sr_str = sr_dt.strftime("%Y-%m-%d %H:%M:%S")
                ss_str = ss_dt.strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                sr_str = f"{d_str} 05:30:00"
                ss_str = f"{d_str} 21:30:00"
            cached = (sr_str, ss_str)
            _WEEKLY_SUN_WINDOW_CACHE[cache_key] = cached
        wins.append((d_str, cached[0], cached[1]))

    cur.execute("CREATE TEMP TABLE IF NOT EXISTS temp_weekly_sun_win (d TEXT PRIMARY KEY, sr TEXT, ss TEXT)")
    cur.execute("DELETE FROM temp_weekly_sun_win")
    if wins:
        cur.executemany("INSERT INTO temp_weekly_sun_win VALUES (?, ?, ?)", wins)

    join_clause = "JOIN temp_weekly_sun_win sw ON substr(d.timestamp, 1, 10) = sw.d"
    if tf == 'day':
        extra_where = "AND d.timestamp > sw.sr AND d.timestamp < sw.ss"
    else:
        extra_where = "AND (d.timestamp <= sw.sr OR d.timestamp >= sw.ss)"

    return join_clause, where_clause, extra_where, params

def generate_weekly_heatmap_html(year_str=None, time_filter='all'):
    tf = _normalize_weekly_time_filter(time_filter)
    bar_color_class = "barchart-day" if tf == "day" else ("barchart-night" if tf == "night" else "")
    bar_class_attr = f"barchart-bar {bar_color_class}".strip()
    legend_class_attr = f"barchart-legend-ramp {bar_color_class}".strip()

    target_year_filter = None
    if year_str:
        try:
            target_year_filter = int(year_str)
        except (ValueError, TypeError):
            target_year_filter = None

    conn = sqlite3.connect(DB_FILE, timeout=10)
    try:
        join_clause, where_clause, extra_where, params = _prepare_weekly_time_filter_sql(conn, year_str, tf)
        query = f"""
        SELECT 
            CASE WHEN d.species = 'IGNORED_LOW_CONFIDENCE' THEN 'Unbekannt' ELSE d.species END as species,
            substr(d.timestamp, 1, 10) as date_str,
            COUNT(*) as counts
        FROM detections d
        {join_clause}
        {where_clause}
        {extra_where}
        GROUP BY species, date_str
        """
        cur = conn.cursor()
        cur.execute(query, params)
        raw_rows = cur.fetchall()
    except Exception:
        raw_rows = []
    finally:
        conn.close()

    agg_counts = {}
    for sp_val, d_str, cnt_val in raw_rows:
        yw = _date_str_to_iso_yw(d_str)
        if yw is None:
            continue
        iso_y, iso_w = yw
        if target_year_filter is not None and iso_y != target_year_filter:
            continue
        key = (sp_val, iso_y, iso_w)
        agg_counts[key] = agg_counts.get(key, 0) + int(cnt_val)

    if agg_counts:
        records = []
        for (sp_val, iso_y, iso_w), cnt_val in agg_counts.items():
            short_iso_y = str(iso_y)[-2:]
            records.append({
                'species': sp_val,
                'week_sort': f"{iso_y:04d}-{iso_w:02d}",
                'week_display': f"{iso_w:02d}<br><small style='color:#aaa'>'{short_iso_y}</small>",
                'counts': cnt_val
            })
        grouped = pd.DataFrame(records).sort_values('week_sort')
    else:
        grouped = pd.DataFrame()

    now = datetime.datetime.now()
    now_iso_y, now_iso_w, _ = now.date().isocalendar()
    current_year = target_year_filter if target_year_filter is not None else now_iso_y
    short_y = str(current_year)[-2:]
    num_weeks_current = _iso_weeks_in_year(current_year)
    all_weeks_display_empty = [
        (current_year, w, f"{w:02d}<br><small style='color:#aaa'>'{short_y}</small>")
        for w in range(1, num_weeks_current + 1)
    ]
    
    current_week_str = f"{now_iso_w:02d}<br><small style='color:#aaa'>'{str(now_iso_y)[-2:]}</small>"

    def _format_th_tooltip(y_val, w_val, total_cnt):
        return f"KW {w_val:02d}/{y_val} ({_iso_week_date_range_str(y_val, w_val)}) | Gesamtsumme: {total_cnt}"

    html_table = '<div class="table-responsive" style="margin-top:30px;"><table class="weekly-table">'
    html_table += '<thead><tr><th style="text-align:left;">Vogelarten (0)</th>'
    for y_col, w_col, col in all_weeks_display_empty:
        th_title = _format_th_tooltip(y_col, w_col, 0)
        if col == current_week_str:
            html_table += f'<th title="{th_title}" style="background-color: #81d4fa; color: black;">{col}</th>'
        else:
            html_table += f'<th title="{th_title}">{col}</th>'
    html_table += '</tr></thead><tbody>'
    html_table += f'<tr><td colspan="{len(all_weeks_display_empty)+1}" style="text-align:center;">Keine Daten vorhanden.</td></tr>'
    html_table += '</tbody></table></div>'

    icon_map = {}
    static_folder = os.path.join(app.root_path, 'static', 'bird_icons')
    if os.path.exists(static_folder):
        for f in os.listdir(static_folder):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                icon_map[os.path.splitext(f)[0].lower()] = f"bird_icons/{f}"
                icon_map[f.lower()] = f"bird_icons/{f}"

    def get_bird_icon(sp):
        if not sp: return 'bird_icons/Unbekannt.png'
        clean = sp.strip().lower()
        if clean in icon_map:
            return icon_map[clean]
        if clean + '.png' in icon_map:
            return icon_map[clean + '.png']
        return 'bird_icons/Unbekannt.png'

    if not grouped.empty:
        pivot_counts = grouped.pivot(index='species', columns='week_display', values='counts').fillna(0)
        
        years_to_show = {current_year}
        for ws in grouped['week_sort']:
            try:
                years_to_show.add(int(ws.split('-')[0]))
            except Exception:
                pass
        
        years_to_show = sorted(list(years_to_show))
        all_weeks_display = []
        col_yw_map = {}
        for y in years_to_show:
            short_y = str(y)[-2:]
            num_weeks_y = _iso_weeks_in_year(y)
            for w in range(1, num_weeks_y + 1):
                disp = f"{w:02d}<br><small style='color:#aaa'>'{short_y}</small>"
                all_weeks_display.append(disp)
                col_yw_map[disp] = (y, w)
                    
        pivot_counts = pivot_counts.reindex(columns=all_weeks_display, fill_value=0)
        
        week_totals = pivot_counts.sum(axis=0)
        pivot_pct = pivot_counts.div(week_totals.replace(0, 1), axis=1).mul(100).fillna(0)
        
        total_counts = pivot_counts.sum(axis=1)
        pivot_pct['total_sort_idx'] = total_counts
        pivot_pct = pivot_pct.sort_values('total_sort_idx', ascending=False)
        pivot_pct = pivot_pct.drop('total_sort_idx', axis=1)

        num_species = len(pivot_pct)
        html_table = '<div class="table-responsive" style="margin-top:30px;"><table class="weekly-table">'
        html_table += f'<thead><tr><th style="text-align:left;">Vogelarten ({num_species})</th>'
        for col in pivot_pct.columns:
            total_in_week = int(week_totals[col])
            yw_col = col_yw_map.get(col)
            th_title = _format_th_tooltip(yw_col[0], yw_col[1], total_in_week) if yw_col else f"Gesamtsumme: {total_in_week}"
            if col == current_week_str:
                html_table += f'<th title="{th_title}" style="background-color: #81d4fa; color: black;">{col}</th>'
            else:
                html_table += f'<th title="{th_title}">{col}</th>'
        html_table += '</tr></thead><tbody>'
        
        import re
        from flask import url_for
        
        status_map = {
            "Standvogel": "SV",
            "Teilzieher": "TZ",
            "Zugvogel": "ZV",
            "Wintergast": "WG",
            "Durchzieher": "DZ"
        }

        settings = load_settings()
        raw_bird_dict = load_dictionary()
        species_meta = {}
        for eng, data in raw_bird_dict.items():
            if isinstance(data, dict):
                trans = data.get("translation", "")
                trans = trans if str(trans).strip() != "" else eng
                species_meta[trans] = {
                    "aufenthalt": data.get("aufenthalt", ""),
                    "status": data.get("status", "")
                }

        raw_barchart_max = settings.get("barchart_max_calls_weekly", 3000)
        barchart_is_auto = isinstance(raw_barchart_max, str) and raw_barchart_max.strip().lower() == "auto"
        if not barchart_is_auto:
            try:
                fixed_barchart_max = max(int(raw_barchart_max), 1)
            except (ValueError, TypeError):
                fixed_barchart_max = 3000

        for species, row in pivot_pct.iterrows():
            if barchart_is_auto:
                species_max = int(pivot_counts.loc[species].max()) if species in pivot_counts.index else 0
                barchart_max = max(species_max, 1)
            else:
                barchart_max = fixed_barchart_max
            img_src = url_for('static', filename=get_bird_icon(species))
            if 'Unbekannt.png' in img_src:
                img_tag = '<div class="bird-icon-placeholder">?</div>'
            else:
                img_tag = f'<img src="{img_src}" class="bird-icon-small">'

            meta = species_meta.get(species, {})
            status_full = meta.get("status", "")
            aufenthalt = meta.get("aufenthalt", "")

            status_short = status_map.get(status_full, "")
            display_species = f"{species} ({status_short})" if status_short else species

            html_table += f'<tr><td style="text-align:left; font-weight:bold;"><div class="species-wrapper">{img_tag}<span>{display_species}</span></div></td>'
            
            periods = []
            if aufenthalt:
                matches = re.findall(r'(\d+)\s*-\s*(\d+)', aufenthalt)
                for s, e in matches:
                    periods.append((int(s), int(e)))
            
            in_range_list = []
            for col_name in row.keys():
                w_match = re.search(r"^(\d{2})<br>.*?\'(\d{2})</small>$", col_name)
                is_in_range = False
                if w_match and periods:
                    w = int(w_match.group(1))
                    y = 2000 + int(w_match.group(2))
                    try:
                        # Donnerstag (Tag 4) repräsentiert nach ISO 8601 den Mehrheitsmonat der KW
                        month = datetime.date.fromisocalendar(y, w, 4).month
                    except (ValueError, AttributeError):
                        try:
                            month = datetime.datetime.strptime(f'{y}-W{w-1}-1', "%Y-W%W-%w").month
                        except:
                            month = ((w - 1) * 12) // 52 + 1
                    
                    for start_m, end_m in periods:
                        if start_m <= end_m:
                            if start_m <= month <= end_m:
                                is_in_range = True
                        else:
                            if month >= start_m or month <= end_m:
                                is_in_range = True
                in_range_list.append(is_in_range)
                
            for i, (col_name, val) in enumerate(row.items()):
                absolute_count = int(pivot_counts.at[species, col_name])
                total_in_week = int(week_totals[col_name])
                
                is_in_range = in_range_list[i]
                
                style = ''
                
                if is_in_range:
                    wraps = any(s > e for s, e in periods)
                    if periods and wraps:
                        is_start = (i > 0) and not in_range_list[i-1]
                        is_end = (i < len(in_range_list) - 1) and not in_range_list[i+1]
                    else:
                        is_start = (i == 0) or not in_range_list[i-1]
                        is_end = (i == len(in_range_list) - 1) or not in_range_list[i+1]
                    
                    shadows = []
                    
                    if is_start:
                        shadows.append('inset 2px 0 0 0 rgba(255, 235, 59, 0.8)')
                        shadows.append('inset 0 1px 0 0 rgba(255, 235, 59, 0.8)')
                        shadows.append('inset 0 -1px 0 0 rgba(255, 235, 59, 0.8)')
                        
                    if is_end:
                        shadows.append('inset -2px 0 0 0 rgba(255, 235, 59, 0.8)')
                        if not is_start:
                            shadows.append('inset 0 1px 0 0 rgba(255, 235, 59, 0.8)')
                            shadows.append('inset 0 -1px 0 0 rgba(255, 235, 59, 0.8)')
                    
                    if shadows:
                        style += ' box-shadow: ' + ', '.join(shadows) + ';'
                
                if total_in_week > 0:
                    tooltip = f"{val:.1f}% ({absolute_count} von {total_in_week} Vögeln)"
                else:
                    tooltip = "0%"
                    
                import math
                inner_html = ""
                if absolute_count > 0:
                    step = math.ceil((absolute_count / barchart_max) * 10)
                    step = min(step, 10)
                    step = max(step, 1)
                    height_pct = step * 10
                    inner_html = f'<div class="data-cell-inner"><div class="{bar_class_attr}" style="height: {height_pct}%;"></div></div>'
                    
                html_table += f'<td title="{tooltip}" style="{style}">{inner_html}</td>'
            html_table += '</tr>'
        html_table += '</tbody></table></div>'
        
        html_table += f"""
        <div class="legend-container" id="barchartLegend" style="display: flex; align-items: center;">
            <div class="legend-item" style="display: flex; align-items: center;">
                <div style="border-left: 1px solid #fff; height: 16px; margin-right: 4px;"></div>
                <div class="{legend_class_attr}"></div>
                <span>= selten bis oft</span>
            </div>
        </div>
        """

    return html_table

def create_weekly_total_chart(year_str, time_filter='all'):
    tf = _normalize_weekly_time_filter(time_filter)
    now_iso_y, now_iso_w, _ = datetime.date.today().isocalendar()
    try:
        target_year = int(year_str) if year_str else now_iso_y
    except (ValueError, TypeError):
        target_year = now_iso_y

    num_weeks = _iso_weeks_in_year(target_year)
    prev_year = target_year - 1
    prev_last_week = _iso_weeks_in_year(prev_year)

    conn = sqlite3.connect(DB_FILE, timeout=10)
    try:
        join_clause, where_clause, extra_where, params = _prepare_weekly_time_filter_sql(
            conn, str(target_year), tf, include_prev_week=True
        )
        query = f"""
        SELECT 
            d.species as species,
            substr(d.timestamp, 1, 10) as date_str,
            COUNT(*) as counts
        FROM detections d
        {join_clause}
        {where_clause}
        {extra_where}
        GROUP BY d.species, date_str
        """
        cur = conn.cursor()
        cur.execute(query, params)
        raw_rows = cur.fetchall()
    except Exception:
        raw_rows = []
    finally:
        conn.close()

    fig, ax1 = plt.subplots(figsize=(10, 3), facecolor='#1e1e1e')
    ax1.set_facecolor('#1e1e1e')
    ax1.tick_params(colors='white')
    for spine in ax1.spines.values():
        spine.set_color('#444')
    
    weeks = list(range(1, num_weeks + 1))
    week_labels = [f"KW{w:02d}" for w in weeks]
    
    counts = [0] * num_weeks
    species_sets = [set() for _ in range(num_weeks)]
    prev_year_last_week_species = set()
    
    for sp_val, d_str, cnt_val in raw_rows:
        yw = _date_str_to_iso_yw(d_str)
        if yw is None:
            continue
        iso_y, iso_w = yw
        if iso_y == target_year and 1 <= iso_w <= num_weeks:
            counts[iso_w - 1] += int(cnt_val)
            if sp_val:
                species_sets[iso_w - 1].add(sp_val)
        elif iso_y == prev_year and iso_w == prev_last_week:
            if sp_val:
                prev_year_last_week_species.add(sp_val)

    species_counts = [len(s) for s in species_sets]

    # Zukünftige Wochen im laufenden/zukünftigen Jahr nicht als künstlichen 0-Absturz zeichnen
    last_data_week = max((w for w in range(1, num_weeks + 1) if counts[w - 1] > 0), default=0)
    if target_year < now_iso_y:
        last_plot_week = num_weeks
    elif target_year == now_iso_y:
        last_plot_week = min(num_weeks, max(now_iso_w, last_data_week))
    else:
        last_plot_week = last_data_week

    plot_counts = [float(counts[i]) if (i + 1) <= last_plot_week else np.nan for i in range(num_weeks)]
    plot_species_counts = [float(species_counts[i]) if (i + 1) <= last_plot_week else np.nan for i in range(num_weeks)]

    jaccard_indices = [np.nan] * num_weeks
    if last_plot_week >= 1 and prev_year_last_week_species:
        union_0 = len(prev_year_last_week_species.union(species_sets[0]))
        jaccard_indices[0] = (
            len(prev_year_last_week_species.intersection(species_sets[0])) / union_0
            if union_0 > 0 else np.nan
        )
    for i in range(1, last_plot_week):
        set_prev = species_sets[i - 1]
        set_curr = species_sets[i]
        if set_prev or set_curr:
            intersection = len(set_prev.intersection(set_curr))
            union = len(set_prev.union(set_curr))
            jaccard_indices[i] = intersection / union if union > 0 else np.nan

    calls_label_map = {
        'all': 'Rufe (Gesamt)',
        'day': 'Rufe (Tag)',
        'night': 'Rufe (Nacht)'
    }
    line1 = ax1.plot(weeks, plot_counts, color='#e5c07b', linewidth=2, marker='o', markersize=4, label=calls_label_map.get(tf, 'Rufe (Gesamt)'))
    ax1.fill_between(weeks, plot_counts, color='#e5c07b', alpha=0.1)
    
    ax1.set_xlim(0.5, num_weeks + 0.5)
    ax1.set_xticks(weeks)
    ax1.set_xticklabels(week_labels, rotation=90, ha='center', color='white', fontsize=8)
    
    from matplotlib.ticker import MaxNLocator
    ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
    
    ax1.set_ylim(bottom=0)
    if max(counts, default=0) == 0:
        ax1.set_ylim(top=10)
    
    ax2 = ax1.twinx()
    line2 = ax2.plot(weeks, plot_species_counts, color='#56b6c2', linewidth=2, marker='s', markersize=4, label='Arten (Diversifikation)')
    ax2.fill_between(weeks, plot_species_counts, color='#56b6c2', alpha=0.1)
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_ylim(bottom=0)
    if max(species_counts, default=0) == 0:
        ax2.set_ylim(top=10)
    ax2.tick_params(colors='white')
    for spine in ax2.spines.values():
        spine.set_color('#444')

    ax3 = ax1.twinx()
    line3 = ax3.plot(weeks, jaccard_indices, color='#98c379', linewidth=2, linestyle='--', marker='^', markersize=4, label='Konstanz (Jaccard-Index)')
    ax3.set_ylim(0, 1)
    ax3.yaxis.set_visible(False)
    for spine in ax3.spines.values():
        spine.set_visible(False)

    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', facecolor='#263238', edgecolor='#444', labelcolor='white')

    ax1.grid(color='#444', linestyle='--', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', transparent=True)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

@app.route('/weekly')
def weekly_page():
    import datetime
    today = datetime.date.today()
    current_iso_year = today.isocalendar()[0]
    year_str = request.args.get('year', str(current_iso_year))
    time_filter = _normalize_weekly_time_filter(request.args.get('time_filter', 'all'))
    try:
        year = int(year_str)
    except Exception:
        year = current_iso_year
        year_str = str(year)

    num_weeks = _iso_weeks_in_year(year)
    weekly_chart = create_weekly_total_chart(year_str, time_filter=time_filter)
    
    dictionary = get_bird_dictionary()
    sorted_dict = sorted(dictionary.items(), key=lambda x: x[1].lower() if isinstance(x[1], str) else str(x[1]).lower())

    settings = load_settings()
    raw_barchart_max = settings.get("barchart_max_calls_weekly", 3000)
    barchart_is_auto = isinstance(raw_barchart_max, str) and raw_barchart_max.strip().lower() == "auto"
    if barchart_is_auto:
        barchart_max_calls = "auto"
    else:
        try:
            barchart_max_calls = max(int(raw_barchart_max), 1)
        except (ValueError, TypeError):
            barchart_max_calls = 3000

    return render_template('weekly.html', 
        table_content=generate_weekly_heatmap_html(year_str, time_filter=time_filter),
        weekly_chart=weekly_chart,
        selected_year=year,
        num_weeks=num_weeks,
        prev_year=year-1,
        next_year=year+1,
        is_current_year=(year == current_iso_year),
        current_year=current_iso_year,
        dictionary=sorted_dict,
        barchart_is_auto=barchart_is_auto,
        barchart_max_calls=barchart_max_calls,
        time_filter=time_filter
    )

def create_species_polar_chart(species, hourly_counts, time_mode='relative_sunrise'):
    plt.figure(figsize=(8, 8), facecolor='#1e1e1e')
    ax = plt.subplot(111, polar=True)
    ax.set_facecolor('#1e1e1e')
    
    # 24 hours
    theta = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)
    
    # 0 degrees location depending on mode
    if time_mode == 'relative_sunset':
        ax.set_theta_zero_location("S")
    else:
        ax.set_theta_zero_location("N")
        
    # going clockwise
    ax.set_theta_direction(-1)
    
    ax.set_xticks(theta)
    if time_mode == 'relative_sunset':
        labels = ["Sonnen-\nuntergang" if i == 0 else f"+{i}h" if i <= 12 else f"-{24-i}h" for i in range(24)]
    elif time_mode == 'relative_sunrise':
        labels = ["Sonnen-\naufgang" if i == 0 else f"+{i}h" if i <= 12 else f"-{24-i}h" for i in range(24)]
    else:
        labels = [f"{i:02d}:00" for i in range(24)]
        
    ax.set_xticklabels(labels, color='white', fontsize=9)
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_color('#444')
    
    bars = ax.bar(theta, hourly_counts, width=2*np.pi/24, bottom=0.0, color='#4CAF50', alpha=0.7, edgecolor='white')
    
    if time_mode == 'relative_sunset':
        title_text = f"Aktivität (Relativ zum Sonnenuntergang): {species}"
    elif time_mode == 'relative_sunrise':
        title_text = f"Aktivität (Relativ zum Sonnenaufgang): {species}"
    else:
        title_text = f"Aktivität über 24h: {species}"
    plt.title(title_text, color='white', y=1.08)
    plt.grid(color='#444', linestyle='--', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return f"data:image/png;base64,{img_base64}"

@app.route('/territory')
def territory_page():
    import struct
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    
    # Einstellungen laden (für Persistenz)
    current_settings = load_settings()
    
    # 1. Parameter aus dem Request holen (falls der Nutzer auf "Anwenden" geklickt hat)
    custom_threshold_str = request.args.get('threshold')
    custom_min_calls_str = request.args.get('min_calls')
    
    if custom_threshold_str is not None:
        threshold = float(custom_threshold_str)
        save_setting("territory_threshold", threshold)
    else:
        threshold = float(current_settings.get("territory_threshold", 25.0))
        
    if custom_min_calls_str is not None:
        min_calls = int(custom_min_calls_str)
        save_setting("territory_min_calls", min_calls)
    else:
        min_calls = int(current_settings.get("territory_min_calls", 20))
    
    # 2. Alle Erkennungen abrufen und im Python-Code aggregieren
    c.execute("SELECT species, snr FROM detections WHERE species != 'IGNORED_LOW_CONFIDENCE'")
    rows = c.fetchall()
    conn.close()
    
    species_calls = {}
    
    for row in rows:
        sp = row[0]
        snr_val = row[1]
        
        # SNR parsen (manche Werte wurden evtl. binär von numpy/sqlite gespeichert)
        if isinstance(snr_val, bytes):
            if len(snr_val) == 8:
                snr_val = struct.unpack('d', snr_val)[0]
            elif len(snr_val) == 4:
                snr_val = struct.unpack('f', snr_val)[0]
            else:
                snr_val = 0.0
        elif snr_val is None:
            snr_val = 0.0
        else:
            snr_val = float(snr_val)
            
        if sp not in species_calls:
            species_calls[sp] = []
        species_calls[sp].append(snr_val)
        
        if snr_val > 0:
            pass # Wir sammeln all_snrs nicht mehr für min/max Berechnung
            
    residents = []     # > 66%
    commuters = []     # 33% - 66%
    transients = []    # < 33%
    
    for sp, snrs in species_calls.items():
        total = len(snrs)
        if total >= min_calls:
            high = sum(1 for s in snrs if s >= threshold)
            pct = (high / total) * 100.0 if total > 0 else 0
            
            entry = {'species': sp, 'total': total, 'high': high, 'percent': round(pct, 1)}
            
            if pct > 66:
                residents.append(entry)
            elif pct >= 33:
                commuters.append(entry)
            else:
                transients.append(entry)
                
    # Sortieren nach Prozent absteigend
    residents.sort(key=lambda x: x['percent'], reverse=True)
    commuters.sort(key=lambda x: x['percent'], reverse=True)
    transients.sort(key=lambda x: x['percent'], reverse=True)
    
    categories = {
        'residents': residents,
        'commuters': commuters,
        'transients': transients
    }
    
    return render_template('territory.html', threshold=round(threshold, 1), min_calls=min_calls, categories=categories)


@app.route('/co_occurrence')
def co_occurrence_page():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT DISTINCT strftime('%Y', timestamp) FROM detections WHERE timestamp IS NOT NULL AND species != 'IGNORED_LOW_CONFIDENCE'")
    years = [row[0] for row in c.fetchall() if row[0]]
    conn.close()

    current_year = str(datetime.datetime.now().year)
    if not years:
        years = [current_year]
    years.sort(reverse=True)

    focus_species = request.args.get('species', '').strip()
    if focus_species == 'Wartebereich':
        focus_species = ''

    return render_template(
        'co_occurrence.html',
        available_years=years,
        focus_species=focus_species
    )


@app.route('/api/co_occurrence_data')
def api_co_occurrence_data():
    import math
    from collections import Counter, defaultdict

    year_param = request.args.get('year', 'all').strip()
    period_param = request.args.get('period', 'all').strip()

    try:
        bin_minutes = int(request.args.get('bin_minutes', 10))
    except (ValueError, TypeError):
        bin_minutes = 10
    if bin_minutes not in (3, 5, 10, 15, 30):
        bin_minutes = 10

    try:
        min_bins = int(request.args.get('min_bins', 25))
    except (ValueError, TypeError):
        min_bins = 25
    min_bins = max(3, min(500, min_bins))

    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    if year_param != 'all' and len(year_param) == 4 and year_param.isdigit():
        c.execute(
            "SELECT species, timestamp FROM detections WHERE timestamp IS NOT NULL AND species != 'IGNORED_LOW_CONFIDENCE' AND strftime('%Y', timestamp) = ?",
            (year_param,)
        )
    else:
        year_param = 'all'
        c.execute(
            "SELECT species, timestamp FROM detections WHERE timestamp IS NOT NULL AND species != 'IGNORED_LOW_CONFIDENCE'"
        )
    rows = c.fetchall()
    conn.close()

    if not rows:
        return jsonify({
            'insufficient_data': True,
            'message': 'Keine Erkennungen für den gewählten Zeitraum in der Datenbank gefunden.',
            'summary': {
                'total_detections': 0,
                'total_species_raw': 0,
                'filtered_rare_species': 0,
                'eligible_species': 0,
                'active_bins_total': 0,
                'strata_count': 0
            }
        })

    def matches_period(month_int):
        if period_param == 'all':
            return True
        if period_param == 'spring':
            return month_int in (3, 4, 5)
        if period_param == 'summer':
            return month_int in (6, 7, 8)
        if period_param == 'autumn':
            return month_int in (9, 10, 11)
        if period_param == 'winter':
            return month_int in (12, 1, 2)
        if period_param.startswith('m') and len(period_param) == 3 and period_param[1:].isdigit():
            m_target = int(period_param[1:])
            if 1 <= m_target <= 12:
                return month_int == m_target
        return True

    # Cache Datums-Metadaten für alle vorkommenden Kalendertage
    date_meta = {}
    occupied_date_hours = set()
    for _, ts in rows:
        if len(ts) < 16:
            continue
        d_str = ts[:10]
        h_str = ts[11:13]
        if not h_str.isdigit():
            continue
        h_int = int(h_str)
        if d_str not in date_meta:
            try:
                d_obj = datetime.date.fromisoformat(d_str)
                iso = d_obj.isocalendar()
                date_meta[d_str] = (d_obj.toordinal(), d_obj.month, f"{iso[0]}-W{iso[1]:02d}")
            except ValueError:
                date_meta[d_str] = None
        meta = date_meta[d_str]
        if meta is not None and 0 <= h_int < 24:
            occupied_date_hours.add(meta[0] * 24 + h_int)

    # Rekonstruktion der aktiven Aufnahmestunden (inkl. stiller Nachtstunden bei laufendem System, Lücke <= 10h;
    # längere Abschaltzeiten werden exakt ausgeschlossen, um künstliche gemeinsame Nullen zu vermeiden)
    sorted_hour_ords = sorted(occupied_date_hours)
    active_hour_ords = set(sorted_hour_ords)
    for idx_h in range(len(sorted_hour_ords) - 1):
        h_curr = sorted_hour_ords[idx_h]
        h_next = sorted_hour_ords[idx_h + 1]
        gap = h_next - h_curr
        if 1 < gap <= 10:
            for h_fill in range(h_curr + 1, h_next):
                active_hour_ords.add(h_fill)

    ord_to_meta = {}
    active_hours_per_stratum = Counter()
    for h_ord in active_hour_ords:
        day_ord, h_int = divmod(h_ord, 24)
        if day_ord not in ord_to_meta:
            d_obj = datetime.date.fromordinal(day_ord)
            if year_param != 'all' and f"{d_obj.year:04d}" != year_param:
                ord_to_meta[day_ord] = None
            else:
                iso = d_obj.isocalendar()
                ord_to_meta[day_ord] = (d_obj.month, f"{iso[0]}-W{iso[1]:02d}")
        m_info = ord_to_meta[day_ord]
        if m_info is not None and matches_period(m_info[0]):
            active_hours_per_stratum[(m_info[1], h_int)] += 1

    # Detektionen in kurze Zeitfenster (Präsenz/Absenz) einsortieren
    bin_species = defaultdict(set)
    sp_det_counts = Counter()
    sp_hour_counts = defaultdict(lambda: [0] * 24)
    sp_months = defaultdict(set)
    total_detections_filtered = 0

    for sp, ts in rows:
        if len(ts) < 16:
            continue
        d_str = ts[:10]
        meta = date_meta.get(d_str)
        if meta is None:
            continue
        day_ord, month_int, yw_key = meta
        if not matches_period(month_int):
            continue
        try:
            h_int = int(ts[11:13])
            min_int = int(ts[14:16])
        except ValueError:
            continue
        if not (0 <= h_int < 24 and 0 <= min_int < 60):
            continue

        m_bin = min_int // bin_minutes
        bin_species[(yw_key, h_int, day_ord, m_bin)].add(sp)
        sp_det_counts[sp] += 1
        sp_hour_counts[sp][h_int] += 1
        sp_months[sp].add(month_int)
        total_detections_filtered += 1

    sp_bin_counts = Counter()
    for spset in bin_species.values():
        for sp in spset:
            sp_bin_counts[sp] += 1

    total_species_raw = len(sp_bin_counts)
    eligible_species = sorted([sp for sp, cnt in sp_bin_counts.items() if cnt >= min_bins])
    filtered_rare_count = total_species_raw - len(eligible_species)
    S = len(eligible_species)

    bins_per_hour = 60 // bin_minutes
    total_active_bins = sum(cnt * bins_per_hour for cnt in active_hours_per_stratum.values())

    if S < 2:
        return jsonify({
            'insufficient_data': True,
            'message': (
                f'Für diesen Filter erfüllen nur {S} Vogelart(en) das Mindestkriterium von {min_bins} '
                f'belegten Zeitfenstern ({filtered_rare_count} seltene Arten wurden zur Rauschunterdrückung gefiltert). '
                f'Bitte wählen Sie einen größeren Zeitraum oder reduzieren Sie „Min. Zeitfenster“.'
            ),
            'summary': {
                'total_detections': total_detections_filtered,
                'total_species_raw': total_species_raw,
                'filtered_rare_species': filtered_rare_count,
                'eligible_species': S,
                'active_bins_total': total_active_bins,
                'strata_count': len(active_hours_per_stratum)
            }
        })

    sp_idx = {sp: i for i, sp in enumerate(eligible_species)}
    strata_bins = defaultdict(list)
    for (yw_key, h_int, day_ord, m_bin), spset in bin_species.items():
        idxs = [sp_idx[sp] for sp in spset if sp in sp_idx]
        if idxs:
            strata_bins[(yw_key, h_int)].append(idxs)

    # Doppelt stratifiziertes Cochran-Mantel-Haenszel-Modell über (Kalenderwoche x Tagesstunde)
    O = np.zeros((S, S), dtype=np.float64)
    E = np.zeros((S, S), dtype=np.float64)
    V = np.zeros((S, S), dtype=np.float64)
    overlap_strata = np.zeros((S, S), dtype=np.int32)
    used_strata_count = 0

    for stratum_key, bin_list in strata_bins.items():
        n_active_h = active_hours_per_stratum.get(stratum_key, 1)
        n_s = max(n_active_h * bins_per_hour, len(bin_list))
        if n_s <= 1:
            continue
        used_strata_count += 1

        X = np.zeros((len(bin_list), S), dtype=np.float64)
        for r_i, idxs in enumerate(bin_list):
            X[r_i, idxs] = 1.0

        a = X.sum(axis=0)
        O += X.T @ X
        E += np.outer(a, a) / n_s
        rem = n_s - a
        V += (np.outer(a, a) * np.outer(rem, rem)) / (n_s * n_s * (n_s - 1))

        present_mask = (a > 0).astype(np.int32)
        overlap_strata += np.outer(present_mask, present_mask)

    # Paarweise Teststatistik + Benjamini-Hochberg FDR-Korrektur
    raw_pairs = []
    testable_indices = []
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    for i in range(S):
        for j in range(i + 1, S):
            obs = int(round(O[i, j]))
            exp = float(E[i, j])
            var = float(V[i, j])
            ov_strata = int(overlap_strata[i, j])

            if var > 1e-12:
                diff = obs - exp
                adj_diff = max(0.0, abs(diff) - 0.5)
                z = (1.0 if diff >= 0 else -1.0) * (adj_diff / math.sqrt(var))
                p = math.erfc(abs(z) * inv_sqrt2)
                testable_indices.append(len(raw_pairs))
            else:
                z = 0.0
                p = 1.0

            log2_lift = math.log2((obs + 0.5) / (exp + 0.5))
            lift = (obs / exp) if exp >= 0.1 else ((obs + 0.25) / (exp + 0.25))

            raw_pairs.append({
                's1': i,
                's2': j,
                'obs': obs,
                'exp': round(exp, 2),
                'lift': round(lift, 2),
                'log2_lift': round(log2_lift, 3),
                'z': round(z, 2),
                'p': p,
                'ov_strata': ov_strata
            })

    q_values = [1.0] * len(raw_pairs)
    m_tests = len(testable_indices)
    if m_tests > 0:
        sorted_testable = sorted(testable_indices, key=lambda idx_k: raw_pairs[idx_k]['p'])
        min_q = 1.0
        for rank_rev in range(m_tests - 1, -1, -1):
            pair_idx = sorted_testable[rank_rev]
            rank = rank_rev + 1
            q_val = min(min_q, raw_pairs[pair_idx]['p'] * m_tests / rank)
            min_q = q_val
            q_values[pair_idx] = min(1.0, q_val)

    pos_counts = [0] * S
    neg_counts = [0] * S
    rand_counts = [0] * S
    sep_counts = [0] * S
    cat_totals = {'positive': 0, 'negative': 0, 'random': 0, 'separated': 0}

    Z_mat = np.zeros((S, S), dtype=np.float64)

    for k, pair in enumerate(raw_pairs):
        q_val = q_values[k]
        pair['q'] = round(q_val, 6)
        del pair['p']

        i, j = pair['s1'], pair['s2']
        obs = pair['obs']
        exp = pair['exp']
        z_val = pair['z']
        Z_mat[i, j] = z_val
        Z_mat[j, i] = z_val

        if q_val < 0.05 and obs > exp:
            cat = 'positive'
            pos_counts[i] += 1
            pos_counts[j] += 1
        elif q_val < 0.05 and obs < exp and exp >= 2.0:
            cat = 'negative'
            neg_counts[i] += 1
            neg_counts[j] += 1
        elif exp < 1.0:
            cat = 'separated'
            sep_counts[i] += 1
            sep_counts[j] += 1
        else:
            cat = 'random'
            rand_counts[i] += 1
            rand_counts[j] += 1

        pair['cat'] = cat
        cat_totals[cat] += 1

    # Hierarchische Cluster-Reihenfolge für die Heatmap
    cluster_order = list(range(S))
    if S >= 3:
        try:
            from scipy.cluster.hierarchy import linkage, leaves_list
            from scipy.spatial.distance import squareform
            sim = np.tanh(Z_mat / 6.0)
            dist = np.clip(1.0 - sim, 0.0, 2.0)
            np.fill_diagonal(dist, 0.0)
            cluster_order = [int(x) for x in leaves_list(linkage(squareform(dist), method='average'))]
        except Exception:
            cluster_order = sorted(range(S), key=lambda idx_s: sp_bin_counts[eligible_species[idx_s]], reverse=True)

    # Vogel-Icons und ökologische Tageszeit-Signatur aufbereiten
    icon_dir = os.path.join(app.root_path, 'static', 'bird_icons')
    available_icons = set(os.listdir(icon_dir)) if os.path.exists(icon_dir) else set()
    month_names_short = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]

    species_info = []
    for i, sp in enumerate(eligible_species):
        h_hist = sp_hour_counts[sp]
        total_sp_det = max(1, sp_det_counts[sp])
        peak_h = int(np.argmax(h_hist))
        night_calls = sum(h_hist[h] for h in (22, 23, 0, 1, 2, 3))
        dawn_dusk_calls = sum(h_hist[h] for h in (4, 5, 6, 19, 20, 21))
        night_share = night_calls / total_sp_det
        dawn_share = dawn_dusk_calls / total_sp_det

        if night_share >= 0.45:
            diel_label = "Nacht-/Dämmerungsaktiv"
        elif dawn_share >= 0.60:
            diel_label = "Morgen-/Abendchor"
        else:
            diel_label = "Tagaktiv"

        m_sorted = sorted(sp_months[sp])
        months_str = ", ".join(month_names_short[m - 1] for m in m_sorted)
        icon_file = f"{sp}.png"
        icon_url = f"/static/bird_icons/{icon_file}" if icon_file in available_icons else None

        species_info.append({
            'id': i,
            'name': sp,
            'icon': icon_url,
            'detections': int(sp_det_counts[sp]),
            'bins': int(sp_bin_counts[sp]),
            'peak_hour': f"{peak_h:02d}:00–{(peak_h + 1) % 24:02d}:00",
            'diel': diel_label,
            'months': months_str,
            'pos_count': pos_counts[i],
            'neg_count': neg_counts[i],
            'rand_count': rand_counts[i],
            'sep_count': sep_counts[i]
        })

    return jsonify({
        'insufficient_data': False,
        'summary': {
            'total_detections': total_detections_filtered,
            'total_species_raw': total_species_raw,
            'filtered_rare_species': filtered_rare_count,
            'eligible_species': S,
            'total_pairs': len(raw_pairs),
            'active_bins_total': total_active_bins,
            'strata_count': used_strata_count,
            'bin_minutes': bin_minutes,
            'min_bins': min_bins,
            'categories': cat_totals
        },
        'species': species_info,
        'pairs': raw_pairs,
        'cluster_order': cluster_order
    })


@app.route('/intersection')
def intersection_page():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT DISTINCT strftime('%Y', timestamp) FROM detections WHERE timestamp IS NOT NULL")
    years = [row[0] for row in c.fetchall() if row[0]]
    conn.close()
    
    current_year = str(datetime.datetime.now().year)
    if not years:
        years = [current_year]
    elif current_year not in years:
        years.append(current_year)
    
    years.sort(reverse=True)
        
    return render_template('intersection.html', available_years=years, current_year=current_year)

@app.route('/api/intersection_data')
def api_intersection_data():
    default_iso_year = str(datetime.date.today().isocalendar()[0])
    year = request.args.get('year', default_iso_year)
    division = request.args.get('division', 'quarter')
    try:
        year_int = int(year)
    except (ValueError, TypeError):
        year_int = datetime.date.today().isocalendar()[0]
        year = str(year_int)
    
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    if division == 'week':
        start_iso, end_excl_iso = _iso_year_sql_bounds(year_int)
        c.execute(
            "SELECT species, timestamp FROM detections WHERE timestamp IS NOT NULL AND timestamp >= ? AND timestamp < ?",
            (start_iso, end_excl_iso)
        )
    else:
        c.execute("SELECT species, timestamp FROM detections WHERE strftime('%Y', timestamp) = ?", (year,))
    rows = c.fetchall()
    conn.close()
    
    from collections import defaultdict
    import datetime as dt
    species_in_bucket = defaultdict(set)
    
    for species, ts_str in rows:
        if not ts_str: continue
        try:
            ts = dt.datetime.strptime(ts_str, '%Y-%m-%d %H:%M:%S')
        except ValueError:
            continue
            
        bucket = None
        if division == 'half':
            bucket = "H1" if ts.month <= 6 else "H2"
        elif division == 'tertial':
            if ts.month <= 4: bucket = "T1"
            elif ts.month <= 8: bucket = "T2"
            else: bucket = "T3"
        elif division == 'quarter':
            if ts.month <= 3: bucket = "Q1"
            elif ts.month <= 6: bucket = "Q2"
            elif ts.month <= 9: bucket = "Q3"
            else: bucket = "Q4"
        elif division == 'month':
            months = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]
            bucket = months[ts.month - 1]
        elif division == 'week':
            iso_y, iso_w, _ = ts.isocalendar()
            if iso_y == year_int:
                bucket = f"KW {iso_w}"
            
        if bucket:
            species_in_bucket[bucket].add(species)
            
    # Removed Top-5 limit to show all available weeks
    if len(species_in_bucket) < 2:
        return jsonify({'error': 'Zu wenig Daten für die gewählten Zeiträume vorhanden.'})
        
    # Sort buckets chronologically
    expected_order = []
    if division == 'half': expected_order = ["H1", "H2"]
    elif division == 'tertial': expected_order = ["T1", "T2", "T3"]
    elif division == 'quarter': expected_order = ["Q1", "Q2", "Q3", "Q4"]
    elif division == 'month': expected_order = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]
    elif division == 'week': expected_order = [f"KW {w}" for w in range(1, _iso_weeks_in_year(year_int) + 1)]
    
    # Only keep buckets that have data, keeping their chronological order
    chronological_buckets = [b for b in expected_order if b in species_in_bucket]
    # Handle any edge case (like custom buckets in the future)
    for b in species_in_bucket.keys():
        if b not in chronological_buckets:
            chronological_buckets.append(b)

    venn_data = []
    
    # 1-way sets
    for b in chronological_buckets:
        venn_data.append({
            'sets': [b], 
            'size': len(species_in_bucket[b]), 
            'species': list(species_in_bucket[b])
        })
        
    # 2-way sets (Only chronologically adjacent intersections)
    for i in range(len(chronological_buckets) - 1):
        b1 = chronological_buckets[i]
        b2 = chronological_buckets[i+1]
        
        intersect = species_in_bucket[b1].intersection(species_in_bucket[b2])
        union_len = len(species_in_bucket[b1].union(species_in_bucket[b2]))
        
        if len(intersect) > 0:
            jaccard = len(intersect) / union_len if union_len > 0 else 0
            venn_data.append({
                'sets': [b1, b2],
                'size': len(intersect),
                'species': list(intersect),
                'jaccard': jaccard
            })
                
    return jsonify({'data': venn_data})

@app.route('/fft')
def fft_page():
    species_counts = {}
    for species in get_bird_dictionary().values():
        species_counts[species] = 0
        
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    try:
        c.execute("SELECT species, COUNT(*) FROM detections GROUP BY species")
        for row in c.fetchall():
            if row[0] != 'IGNORED_LOW_CONFIDENCE':
                species_counts[row[0]] = row[1]
    except:
        pass
        
    all_species = [s for s, _ in sorted(species_counts.items(), key=lambda x: (-x[1], x[0]))]
    
    return render_template('fft.html', all_species=all_species)

@app.route('/api/fft_plot')
def api_fft_plot():
    species = request.args.get('species')
    if not species:
        return jsonify({"error": "No species provided"})
    
    bin_min = int(request.args.get('bin', 60))
    threshold_pct = float(request.args.get('threshold', 15.0))
    show_raw = int(request.args.get('raw', 1)) == 1
    
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT timestamp, confidence, snr FROM detections WHERE species=? ORDER BY timestamp", (species,))
    rows = c.fetchall()
    conn.close()
    
    if not rows:
        return jsonify({"error": f"Keine Detektionen für '{species}' gefunden."})
        
    fmt = "%Y-%m-%d %H:%M:%S"
    parsed = []
    for ts, conf, snr in rows:
        try:
            dt = datetime.datetime.strptime(ts, fmt)
            parsed.append(dt)
        except ValueError:
            pass
    
    if not parsed:
        return jsonify({"error": "Konnte Zeitstempel nicht parsen."})
        
    t0, t1 = parsed[0], parsed[-1]
    n_bins = int((t1 - t0).total_seconds() / 60) // bin_min + 2
    cnt = np.zeros(n_bins)
    for dt in parsed:
        i = min(int((dt - t0).total_seconds() / 60) // bin_min, n_bins - 1)
        cnt[i] += 1
        
    sig = cnt
    times = [t0 + datetime.timedelta(minutes=i * bin_min) for i in range(n_bins)]
    
    if len(sig) < 8:
        return jsonify({"error": "Zu wenige Datenpunkte für eine FFT."})
        
    N = len(sig)
    sc = sig - np.mean(sig)
    w = np.hanning(N)
    fft_v = np.fft.rfft(sc * w)
    freqs = np.fft.rfftfreq(N, d=bin_min / 60.0)
    power = (np.abs(fft_v) ** 2) / N
    
    freqs = freqs[1:]
    power = power[1:]
    
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import io
    import base64
    
    BG       = "#1e1e2e"
    PANEL    = "#2a2a3e"
    ACCENT   = "#7c9ded"
    YELLOW   = "#f9e2af"
    TEXT     = "#cdd6f4"
    SUBTEXT  = "#a6adc8"
    
    fig = plt.figure(figsize=(10.8, 7.2), dpi=100)
    fig.patch.set_facecolor(BG)
    
    if show_raw:
        gs  = fig.add_gridspec(2,1,hspace=0.42,top=0.91,bottom=0.08,left=0.12,right=0.97,height_ratios=[1,2])
        a0  = fig.add_subplot(gs[0])
        a1  = fig.add_subplot(gs[1])
        a0.set_facecolor(PANEL)
        a0.plot(times, sig, color=ACCENT, lw=0.8, alpha=0.9)
        a0.fill_between(times, sig, alpha=0.18, color=ACCENT)
        a0.set_ylabel("Detektionen / Bin", fontsize=9, color=SUBTEXT)
        a0.set_title("Zeitreihe (Eingangssignal)", fontsize=10, color=TEXT, pad=4)
        a0.grid(True, color="#3a3a5e", linestyle="--", alpha=0.5)
        a0.tick_params(axis="x", labelrotation=20, labelsize=8, colors=SUBTEXT)
        a0.tick_params(axis="y", colors=SUBTEXT)
        for spine in a0.spines.values(): spine.set_color(SUBTEXT)
    else:
        gs = fig.add_gridspec(1,1,top=0.91,bottom=0.10,left=0.12,right=0.97)
        a1 = fig.add_subplot(gs[0])

    a1.set_facecolor(PANEL)
    a1.plot(freqs, power, color=ACCENT, lw=1.0, zorder=3)
    a1.fill_between(freqs, power, alpha=0.22, color=ACCENT, zorder=2)
    
    if len(power) > 0:
        local_max = np.where((power[1:-1] > power[:-2]) & (power[1:-1] > power[2:]))[0] + 1
        min_dist = max(3, len(freqs) // 80)
        candidates = sorted(local_max, key=lambda i: power[i], reverse=True)
        selected = []
        for pi in candidates:
            if all(abs(pi - s) >= min_dist for s in selected):
                selected.append(pi)
        
        if selected:
            pct = max(0.1, threshold_pct) / 100.0
            threshold = power[selected[0]] * pct
            selected = [pi for pi in selected if power[pi] >= threshold][:6]
            
        ylims = a1.get_ylim()
        y_range = ylims[1] - ylims[0]
        offs = y_range * 0.10
        total_peak_power = sum(power[pi] for pi in selected) if selected else 1.0
        
        for pi in selected:
            fp, pp = freqs[pi], power[pi]
            if fp <= 0: continue
            ph = 1.0 / fp
            if ph >= 24: period_str = f"{ph/24:.1f}d"
            elif ph >= 1: period_str = f"{ph:.1f}h"
            else: period_str = f"{ph*60:.0f}m"
            share = pp / total_peak_power * 100.0
            pl = f"{period_str}\n{share:.1f}%"
            
            if (pp + offs) > ylims[1] - y_range * 0.05:
                y_text, va_text = pp - offs, "top"
            else:
                y_text, va_text = pp + offs, "bottom"
                
            a1.plot(fp, pp, "o", color=YELLOW, ms=5, zorder=6)
            a1.annotate(pl, xy=(fp, pp), xytext=(fp, y_text),
                        color=YELLOW, fontsize=8, ha="center", va=va_text,
                        fontweight="bold", arrowprops=dict(arrowstyle="->", color=YELLOW, lw=0.8),
                        annotation_clip=False, zorder=7)

    def period_fmt(x, _):
        if x <= 0: return ""
        h = 1.0 / x
        if h >= 720: return f"{h/24:.0f}d"
        if h >= 24:  return f"{h/24:.1f}d"
        if h >= 1:   return f"{h:.0f}h"
        return f"{h*60:.0f}m"

    a1.xaxis.set_major_formatter(ticker.FuncFormatter(period_fmt))
    a1.set_xlabel("Periode  (d=Tage, h=Stunden, m=Minuten)", fontsize=10, color=TEXT)
    a1.set_ylabel("Power  |X(f)|^2", fontsize=10, color=TEXT)
    a1.set_title(f"Frequenzspektrum  --  {species}  |  Zeitauflösung: {bin_min} min", fontsize=11, color=TEXT, pad=10, fontweight="bold")
    x_pad = (freqs.max() - freqs.min()) * 0.05
    a1.set_xlim(freqs.min() - x_pad, freqs.max() + x_pad)
    a1.grid(True, which="major", color="#3a3a5e", linestyle="--", alpha=0.5)
    a1.tick_params(axis="x", colors=SUBTEXT)
    a1.tick_params(axis="y", colors=SUBTEXT)
    for spine in a1.spines.values(): spine.set_color(SUBTEXT)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    
    t0s = times[0].strftime("%d.%m.%Y")
    t1s = times[-1].strftime("%d.%m.%Y")
    nd  = (times[-1] - times[0]).days
    
    info_text = (
        f"Art: {species}  |  "
        f"Detektionen: {len(rows)}  |  "
        f"Zeitraum: {t0s} - {t1s}  |  "
        f"Dauer: {nd} Tage  |  "
        f"Bins: {len(sig)} / FFT-Punkte: {len(freqs)}"
    )
    
    return jsonify({
        "info": info_text,
        "image": image_base64
    })

@app.route('/species')

def species_page():
    species_set = set(get_bird_dictionary().values())
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    try:
        c.execute("SELECT DISTINCT species FROM detections")
        for row in c.fetchall():
            if row[0] != 'IGNORED_LOW_CONFIDENCE':
                species_set.add(row[0])
    except:
        pass
        
    all_species = sorted(list(species_set))
    selected_species = request.args.get('species', '')
    time_mode = request.args.get('time_mode', 'relative_sunrise')
    
    chart_url = None
    total_count = 0
    wav_files = []
    confusion_report = []
    if selected_species:
        c.execute("SELECT COUNT(*) FROM detections WHERE species = ?", (selected_species,))
        total_row = c.fetchone()
        total_count = total_row[0] if total_row else 0
        
        hourly_counts = [0] * 24
        
        if total_count > 0:
            if time_mode in ('relative_sunrise', 'relative_sunset'):
                settings = load_settings()
                try:
                    lat = float(settings.get("gps_lat", -1.0))
                    lon = float(settings.get("gps_lon", -1.0))
                except:
                    lat, lon = -1.0, -1.0
                
                if lat != -1.0 and lon != -1.0:
                    loc = LocationInfo(latitude=lat, longitude=lon)
                    c.execute("SELECT timestamp FROM detections WHERE species = ?", (selected_species,))
                    rows = c.fetchall()
                    local_tz = datetime.datetime.now().astimezone().tzinfo
                    for r in rows:
                        if r[0] is not None:
                            try:
                                dt = datetime.datetime.strptime(r[0], "%Y-%m-%d %H:%M:%S")
                                s = sun(loc.observer, date=dt.date())
                                ref_dt = s['sunrise'] if time_mode == 'relative_sunrise' else s['sunset']
                                dt_aware = dt.replace(tzinfo=local_tz)
                                diff = dt_aware - ref_dt
                                diff_hours = diff.total_seconds() / 3600.0
                                rel_hour = int(diff_hours // 1) % 24
                                hourly_counts[rel_hour] += 1
                            except:
                                pass
                    chart_url = create_species_polar_chart(selected_species, hourly_counts, time_mode=time_mode)
                else:
                    time_mode = 'absolute'
                    
            if time_mode == 'absolute':
                c.execute("SELECT strftime('%H', timestamp) as hour, COUNT(*) FROM detections WHERE species = ? GROUP BY hour", (selected_species,))
                rows = c.fetchall()
                for r in rows:
                    if r[0] is not None:
                        try:
                            h = int(r[0])
                            if 0 <= h < 24:
                                hourly_counts[h] = r[1]
                        except:
                            pass
                chart_url = create_species_polar_chart(selected_species, hourly_counts, time_mode='absolute')
            
            try:
                c.execute('CREATE INDEX IF NOT EXISTS idx_timestamp ON detections(timestamp)')
                query = """
                    SELECT d2.species, COUNT(DISTINCT d1.rowid) as co_occurrences
                    FROM detections d1
                    CROSS JOIN detections d2 
                      ON d2.timestamp BETWEEN datetime(d1.timestamp, '-20 seconds') AND datetime(d1.timestamp, '+20 seconds')
                    WHERE d1.species = ? 
                      AND d2.species != ? 
                      AND d2.species != 'IGNORED_LOW_CONFIDENCE'
                    GROUP BY d2.species
                    ORDER BY co_occurrences DESC
                    LIMIT 10
                """
                c.execute(query, (selected_species, selected_species))
                for row in c.fetchall():
                    conf_percent = round((row[1] / total_count) * 100, 1)
                    confusion_report.append({
                        'species': row[0],
                        'count': row[1],
                        'percent': conf_percent
                    })
            except Exception as e:
                print(f"Error confusion report: {e}")
            
        archive_path = os.path.join(AUDIO_DIR, "archive")
        if os.path.exists(archive_path):
            prefix = selected_species + "_"
            wav_files = [f for f in os.listdir(archive_path) if f.startswith(prefix) and f.endswith('.wav') and os.path.isfile(os.path.join(archive_path, f))]
            wav_files.sort(reverse=True)
            
            highscore_path = os.path.join(archive_path, "highscore")
            if os.path.exists(highscore_path):
                hs_files = [f"highscore/{f}" for f in os.listdir(highscore_path) if f.startswith(prefix) and f.endswith('.wav') and os.path.isfile(os.path.join(highscore_path, f))]
                hs_files.sort(reverse=True)
                wav_files.extend(hs_files)
            
    conn.close()
    
    waiting_files = get_waiting_files_list() if selected_species == 'Wartebereich' else []
    return render_template('species.html', 
        waiting_files=waiting_files,
        all_species=all_species, 
        selected_species=selected_species,
        chart_url=chart_url,
        total_count=total_count,
        wav_files=wav_files,
        confusion_report=confusion_report,
        time_mode=time_mode
    )

@app.route('/api/archive/audio/<path:filename>')
def serve_archive_audio(filename):
    archive_path = os.path.join(AUDIO_DIR, "archive")
    file_path = os.path.join(archive_path, filename)
    if os.path.exists(file_path):
        as_attachment = request.args.get('download') == '1'
        return send_file(
            file_path,
            mimetype="audio/wav",
            as_attachment=as_attachment,
            download_name=os.path.basename(file_path)
        )
    abort(404)

@app.route('/api/latest_species_audio/<path:species>')
def serve_latest_species_audio(species):
    from flask import make_response
    safe_species = species.replace(" ", "_").replace("/", "_")
    latest_path = os.path.join(AUDIO_DIR, "latest", f"{safe_species}.wav")
    if os.path.exists(latest_path) and os.path.isfile(latest_path):
        resp = make_response(send_file(latest_path, mimetype="audio/wav"))
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return resp

    # Fallback: neueste Datei aus dem Archiv verwenden, falls vorhanden
    archive_path = os.path.join(AUDIO_DIR, "archive")
    if os.path.exists(archive_path):
        prefix = f"{safe_species}_"
        candidates = [
            os.path.join(archive_path, f)
            for f in os.listdir(archive_path)
            if f.startswith(prefix) and f.endswith(".wav") and os.path.isfile(os.path.join(archive_path, f))
        ]
        if candidates:
            newest_file = max(candidates, key=os.path.getmtime)
            resp = make_response(send_file(newest_file, mimetype="audio/wav"))
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            return resp

    abort(404)

@app.route('/api/archive/spectrogram/<path:filename>')
def serve_archive_spectrogram(filename):
    archive_path = os.path.join(AUDIO_DIR, "archive")
    file_path = os.path.join(archive_path, filename)
    if not os.path.exists(file_path):
        abort(404)
    
    try:
        y, sr = librosa.load(file_path, sr=None)
        fig = plt.figure(figsize=(8, 4))
        ax = fig.add_axes([0.12, 0.15, 0.75, 0.75])
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=20000)
        S_dB = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, fmax=20000, ax=ax)
        ax.set_title(f"Spectrogram: {filename}")
        
        cax = fig.add_axes([0.88, 0.15, 0.02, 0.75])
        fig.colorbar(img, cax=cax, format='%+2.0f dB')
        
        fig.canvas.draw()
        pos = ax.get_position()
        duration = librosa.get_duration(y=y, sr=sr)
        
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        buf.seek(0)
        plt.close(fig)
        
        from flask import make_response
        as_attachment = request.args.get('download') == '1'
        dl_base = os.path.splitext(os.path.basename(file_path))[0]
        response = make_response(send_file(
            buf,
            mimetype='image/png',
            as_attachment=as_attachment,
            download_name=f"{dl_base}_Spektrogramm.png"
        ))
        trans = (ax.transScale + ax.transLimits).inverted()
        import json
        ymap = [round(float(trans.transform((0.5, yr))[1]), 1) for yr in np.linspace(0, 1, 101)]
        response.headers['X-Plot-Left'] = str(pos.x0)
        response.headers['X-Plot-Bottom'] = str(pos.y0)
        response.headers['X-Plot-Width'] = str(pos.width)
        response.headers['X-Plot-Height'] = str(pos.height)
        response.headers['X-Audio-Duration'] = str(duration)
        response.headers['X-Plot-YMap'] = json.dumps(ymap)
        response.headers['Access-Control-Expose-Headers'] = 'X-Plot-Left, X-Plot-Bottom, X-Plot-Width, X-Plot-Height, X-Audio-Duration, X-Plot-YMap'
        return response
    except Exception as e:
        print(f"Error generating spectrogram: {e}")
        abort(500)

def _generate_fourier_analysis_response(file_path, display_name):
    y, sr = librosa.load(file_path, sr=None)
    duration = len(y) / sr if sr else 0.0

    y_centered = y - np.mean(y) if len(y) > 0 else np.zeros(1024)
    if len(y_centered) < 16:
        y_centered = np.pad(y_centered, (0, 16 - len(y_centered)))

    window = np.hanning(len(y_centered))
    fft_vals = np.fft.rfft(y_centered * window)
    freqs = np.fft.rfftfreq(len(y_centered), d=1.0 / sr)
    magnitudes = np.abs(fft_vals)

    nyquist = sr / 2.0
    fmax_limit = min(20000.0, nyquist)
    valid_mask = (freqs >= 80.0) & (freqs <= fmax_limit)
    if not np.any(valid_mask):
        valid_mask = freqs <= fmax_limit

    max_mag = float(np.max(magnitudes[valid_mask])) if np.any(valid_mask) else 0.0
    if max_mag > 0:
        norm_mag = (magnitudes / max_mag) * 100.0
    else:
        norm_mag = np.zeros_like(magnitudes)

    # 5 stärkste Frequenzen ermitteln (Mindestabstand 100 Hz für echte Teil-Peaks)
    from scipy.signal import find_peaks
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    min_dist_bins = max(1, int(round(100.0 / df)))

    search_mag = np.where(valid_mask, norm_mag, 0.0)
    peaks, _ = find_peaks(search_mag, distance=min_dist_bins)
    top_peaks = sorted(peaks, key=lambda idx: search_mag[idx], reverse=True)[:5]

    if len(top_peaks) < 5:
        sorted_all = np.argsort(search_mag)[::-1]
        for idx in sorted_all:
            if search_mag[idx] <= 0:
                break
            if all(abs(int(idx) - int(p)) >= min_dist_bins for p in top_peaks):
                top_peaks.append(int(idx))
                if len(top_peaks) == 5:
                    break

    max_peak_freq = max((float(freqs[p]) for p in top_peaks), default=8000.0)
    plot_fmax = min(fmax_limit, max(10000.0, np.ceil((max_peak_freq + 1000.0) / 1000.0) * 1000.0))
    plot_mask = freqs <= plot_fmax
    freqs_plot = freqs[plot_mask]
    mag_plot = norm_mag[plot_mask]

    fig = plt.figure(figsize=(8, 4))
    ax = fig.add_axes([0.12, 0.15, 0.75, 0.75])

    ax.plot(freqs_plot, mag_plot, color='#1565c0', linewidth=0.9, alpha=0.85, zorder=2)
    ax.fill_between(freqs_plot, mag_plot, color='#42a5f5', alpha=0.25, zorder=1)

    marker_colors = ['#d32f2f', '#f57c00', '#388e3c', '#7b1fa2', '#00796b']
    for rank, p_idx in enumerate(top_peaks, start=1):
        pfreq = float(freqs[p_idx])
        pval = float(norm_mag[p_idx])
        color = marker_colors[(rank - 1) % len(marker_colors)]

        ax.vlines(pfreq, 0, pval, color=color, linestyle='--', linewidth=0.9, alpha=0.75, zorder=3)
        ax.plot(
            pfreq, pval,
            marker='o', color=color, markersize=6,
            markeredgecolor='white', markeredgewidth=1.0, zorder=5,
            label=f"#{rank}: {pfreq:.1f} Hz ({pval:.1f}%)"
        )
        y_offset = 4.0 if (rank % 2 == 1) else 9.0
        ax.annotate(
            f"#{rank}: {pfreq:.0f} Hz",
            xy=(pfreq, pval),
            xytext=(pfreq, min(113.0, pval + y_offset)),
            ha='center', va='bottom',
            fontsize=8, fontweight='bold', color=color,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=color, alpha=0.85),
            arrowprops=dict(arrowstyle='->', color=color, lw=0.8),
            zorder=6
        )

    ax.set_xlim(0, plot_fmax)
    ax.set_ylim(0, 118)
    ax.set_title(f"Fourier Analyse: {display_name}")
    ax.set_xlabel("Frequenz (Hz)")
    ax.set_ylabel("Signalstärke (%)")
    ax.grid(True, linestyle='--', alpha=0.4)
    if top_peaks:
        ax.legend(loc='upper right', fontsize=8, framealpha=0.9, title="Top 5 Frequenzen", title_fontsize=8)

    # Unsichtbare Platzhalter-Colorbar für konsistente Bildbreite mit Spektrogramm & Amplitudenspektrum
    from matplotlib.colors import ListedColormap
    transparent_cmap = ListedColormap([(0, 0, 0, 0)])
    sm = plt.cm.ScalarMappable(cmap=transparent_cmap)
    sm.set_array([])
    cax = fig.add_axes([0.88, 0.15, 0.02, 0.75])
    cbar = fig.colorbar(sm, cax=cax, format='%+2.0f dB')
    cbar.ax.tick_params(color='none', labelcolor='none')
    cbar.outline.set_visible(False)

    fig.canvas.draw()
    pos = ax.get_position()

    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    buf.seek(0)
    plt.close(fig)

    from flask import make_response
    as_attachment = request.args.get('download') == '1'
    dl_base = os.path.splitext(os.path.basename(file_path))[0]
    response = make_response(send_file(
        buf,
        mimetype='image/png',
        as_attachment=as_attachment,
        download_name=f"{dl_base}_Fourieranalyse.png"
    ))
    response.headers['X-Plot-Left'] = str(pos.x0)
    response.headers['X-Plot-Bottom'] = str(pos.y0)
    response.headers['X-Plot-Width'] = str(pos.width)
    response.headers['X-Plot-Height'] = str(pos.height)
    response.headers['X-Audio-Duration'] = str(duration)
    response.headers['X-Plot-YMap'] = json.dumps([])
    response.headers['Access-Control-Expose-Headers'] = 'X-Plot-Left, X-Plot-Bottom, X-Plot-Width, X-Plot-Height, X-Audio-Duration, X-Plot-YMap'
    return response

@app.route('/api/archive/fourier/<path:filename>')
def serve_archive_fourier(filename):
    archive_path = os.path.join(AUDIO_DIR, "archive")
    file_path = os.path.join(archive_path, filename)
    if not os.path.exists(file_path):
        abort(404)

    try:
        return _generate_fourier_analysis_response(file_path, filename)
    except Exception as e:
        print(f"Error generating fourier analysis: {e}")
        abort(500)

@app.route('/api/archive/waveform/<path:filename>')
def serve_archive_waveform(filename):
    archive_path = os.path.join(AUDIO_DIR, "archive")
    file_path = os.path.join(archive_path, filename)
    if not os.path.exists(file_path):
        abort(404)
    
    try:
        y, sr = librosa.load(file_path, sr=None)
        fig = plt.figure(figsize=(8, 2.5))
        ax = fig.add_axes([0.12, 0.25, 0.75, 0.65])
        librosa.display.waveshow(y, sr=sr, ax=ax, color='b')
        ax.set_title(f"Amplitudenspektrum: {filename}")
        ax.set_ylabel("Amplitude (dB)")
        ax.set_xlabel("Zeit (s)")
        
        import matplotlib.ticker as ticker
        def lin_to_db(x, pos):
            val = np.abs(x)
            if val < 1e-10:
                return '-inf'
            return f'{20 * np.log10(val):.0f}'
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lin_to_db))
        
        # Exakte X-Achsen-Limits wie beim Spektrogramm erzwingen
        duration = len(y) / sr
        ax.set_xlim(0, duration)
        
        # Unsichtbare Platzhalter-Colorbar hinzufügen, 
        # damit die Bildbreite und Achsenausrichtung exakt mit dem Spektrogramm übereinstimmt.
        # Wir nutzen eine komplett transparente Colormap, damit kein Farbverlauf sichtbar ist.
        from matplotlib.colors import ListedColormap
        transparent_cmap = ListedColormap([(0,0,0,0)])
        sm = plt.cm.ScalarMappable(cmap=transparent_cmap)
        sm.set_array([])
        
        cax = fig.add_axes([0.88, 0.25, 0.02, 0.65])
        cbar = fig.colorbar(sm, cax=cax, format='%+2.0f dB')
        cbar.ax.tick_params(color='none', labelcolor='none')
        cbar.outline.set_visible(False)
        
        fig.canvas.draw()
        
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        buf.seek(0)
        plt.close(fig)
        return send_file(buf, mimetype='image/png')
    except Exception as e:
        print(f"Error generating waveform: {e}")
        abort(500)

@app.route('/api/archive/delete/<path:filename>', methods=['POST', 'DELETE'])
def delete_archive_audio(filename):
    archive_path = os.path.join(AUDIO_DIR, "archive")
    file_path = os.path.join(archive_path, filename)
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            return jsonify({"success": True, "msg": "Datei erfolgreich gelöscht."})
        except Exception as e:
            return jsonify({"success": False, "msg": str(e)}), 500
    return jsonify({"success": False, "msg": "Datei nicht gefunden."}), 404

def get_waiting_files_list():
    """Liest alle Soundfiles + Metadaten aus dem Wartebereich (audio_temp/waiting)."""
    items = []
    if not os.path.exists(WAITING_DIR):
        return items
    wav_filenames = [f for f in os.listdir(WAITING_DIR) if f.endswith(".wav")]
    if not wav_filenames:
        return items
    full_bird_dict = load_dictionary()
    de_to_eng = {}
    for eng_k, val in full_bird_dict.items():
        if isinstance(val, dict):
            tr = str(val.get("translation", "")).strip()
            if tr:
                de_to_eng[tr] = eng_k
                de_to_eng[tr.replace(" ", "_").replace("/", "_")] = eng_k
        elif isinstance(val, str) and val.strip():
            tr = val.strip()
            de_to_eng[tr] = eng_k
            de_to_eng[tr.replace(" ", "_").replace("/", "_")] = eng_k

    for fname in wav_filenames:
        fpath = os.path.join(WAITING_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        base_no_ext = os.path.splitext(fname)[0]
        json_path = os.path.join(WAITING_DIR, base_no_ext + ".json")
        meta = {}
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as jf:
                    meta = json.load(jf)
            except Exception:
                meta = {}

        species = meta.get("species", "")
        eng_species = meta.get("eng_species", "")
        scientific_name = meta.get("scientific_name", "")
        timestamp = meta.get("timestamp", "")
        ts_file = meta.get("ts_file", "")
        confidence = meta.get("confidence", None)
        snr = meta.get("snr", None)
        geo_prob = meta.get("geo_prob", 0.0)

        # Fallback-Parsing aus Dateiname: {safe_species}_{YYYYMMDD}_{HHMMSS}_{conf}%_{snr}dB.wav
        if not species or confidence is None or snr is None or not timestamp:
            m = re.match(r"^(.+)_(\d{8})_(\d{6})_(\d+)%_([+-]?\d+(?:\.\d+)?)dB\.wav$", fname)
            if m:
                raw_sp, d_str, t_str, conf_str, snr_str = m.groups()
                if not species:
                    species = raw_sp.replace("_", " ")
                if not ts_file:
                    ts_file = f"{d_str}_{t_str}"
                if not timestamp:
                    try:
                        dt = datetime.datetime.strptime(ts_file, "%Y%m%d_%H%M%S")
                        timestamp = dt.strftime("%Y-%m-%d %H:%M:%S")
                    except Exception:
                        timestamp = ts_file
                if confidence is None:
                    confidence = float(conf_str) / 100.0
                if snr is None:
                    snr = float(snr_str)

        if not eng_species and species:
            eng_species = de_to_eng.get(species, "")

        # Prüfen ob die Vogelart in dictionary.json als deutscher Vogel angelegt ist
        if eng_species:
            has_de, de_name = has_german_translation_in_dict(eng_species, full_bird_dict)
            if not has_de:
                continue
            if de_name:
                species = de_name
        elif species not in de_to_eng:
            continue

        conf_pct = int(round(float(confidence or 0.0) * 100))
        snr_val = round(float(snr or 0.0), 1)
        geo_pct = round(float(geo_prob or 0.0) * 100, 2)

        items.append({
            "filename": fname,
            "species": species,
            "eng_species": eng_species,
            "scientific_name": scientific_name,
            "timestamp": timestamp or fname,
            "confidence_pct": conf_pct,
            "snr": snr_val,
            "geo_prob_pct": geo_pct
        })

    items.sort(key=lambda x: x["timestamp"], reverse=True)
    return items

@app.route('/api/waiting/audio/<path:filename>')
def serve_waiting_audio(filename):
    safe_name = os.path.basename(filename)
    file_path = os.path.join(WAITING_DIR, safe_name)
    if os.path.exists(file_path) and os.path.isfile(file_path):
        as_attachment = request.args.get('download') == '1'
        return send_file(
            file_path,
            mimetype="audio/wav",
            as_attachment=as_attachment,
            download_name=safe_name
        )
    abort(404)

@app.route('/api/waiting/spectrogram/<path:filename>')
def serve_waiting_spectrogram(filename):
    safe_name = os.path.basename(filename)
    file_path = os.path.join(WAITING_DIR, safe_name)
    if not os.path.exists(file_path):
        abort(404)
    try:
        y, sr = librosa.load(file_path, sr=None)
        fig = plt.figure(figsize=(8, 4))
        ax = fig.add_axes([0.12, 0.15, 0.75, 0.75])
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=20000)
        S_dB = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, fmax=20000, ax=ax)
        ax.set_title(f"Spectrogram: {safe_name}")

        cax = fig.add_axes([0.88, 0.15, 0.02, 0.75])
        fig.colorbar(img, cax=cax, format='%+2.0f dB')

        fig.canvas.draw()
        pos = ax.get_position()
        duration = librosa.get_duration(y=y, sr=sr)

        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        buf.seek(0)
        plt.close(fig)

        from flask import make_response
        as_attachment = request.args.get('download') == '1'
        dl_base = os.path.splitext(os.path.basename(file_path))[0]
        response = make_response(send_file(
            buf,
            mimetype='image/png',
            as_attachment=as_attachment,
            download_name=f"{dl_base}_Spektrogramm.png"
        ))
        trans = (ax.transScale + ax.transLimits).inverted()
        ymap = [round(float(trans.transform((0.5, yr))[1]), 1) for yr in np.linspace(0, 1, 101)]
        response.headers['X-Plot-Left'] = str(pos.x0)
        response.headers['X-Plot-Bottom'] = str(pos.y0)
        response.headers['X-Plot-Width'] = str(pos.width)
        response.headers['X-Plot-Height'] = str(pos.height)
        response.headers['X-Audio-Duration'] = str(duration)
        response.headers['X-Plot-YMap'] = json.dumps(ymap)
        response.headers['Access-Control-Expose-Headers'] = 'X-Plot-Left, X-Plot-Bottom, X-Plot-Width, X-Plot-Height, X-Audio-Duration, X-Plot-YMap'
        return response
    except Exception as e:
        print(f"Error generating waiting spectrogram: {e}")
        abort(500)

@app.route('/api/waiting/fourier/<path:filename>')
def serve_waiting_fourier(filename):
    safe_name = os.path.basename(filename)
    file_path = os.path.join(WAITING_DIR, safe_name)
    if not os.path.exists(file_path):
        abort(404)
    try:
        return _generate_fourier_analysis_response(file_path, safe_name)
    except Exception as e:
        print(f"Error generating waiting fourier analysis: {e}")
        abort(500)

@app.route('/api/waiting/waveform/<path:filename>')
def serve_waiting_waveform(filename):
    safe_name = os.path.basename(filename)
    file_path = os.path.join(WAITING_DIR, safe_name)
    if not os.path.exists(file_path):
        abort(404)
    try:
        y, sr = librosa.load(file_path, sr=None)
        fig = plt.figure(figsize=(8, 2.5))
        ax = fig.add_axes([0.12, 0.25, 0.75, 0.65])
        librosa.display.waveshow(y, sr=sr, ax=ax, color='b')
        ax.set_title(f"Amplitudenspektrum: {safe_name}")
        ax.set_ylabel("Amplitude (dB)")
        ax.set_xlabel("Zeit (s)")

        import matplotlib.ticker as ticker
        def lin_to_db(x, pos):
            val = np.abs(x)
            if val < 1e-10:
                return '-inf'
            return f'{20 * np.log10(val):.0f}'
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lin_to_db))

        duration = len(y) / sr
        ax.set_xlim(0, duration)

        from matplotlib.colors import ListedColormap
        transparent_cmap = ListedColormap([(0, 0, 0, 0)])
        sm = plt.cm.ScalarMappable(cmap=transparent_cmap)
        sm.set_array([])

        cax = fig.add_axes([0.88, 0.25, 0.02, 0.65])
        cbar = fig.colorbar(sm, cax=cax, format='%+2.0f dB')
        cbar.ax.tick_params(color='none', labelcolor='none')
        cbar.outline.set_visible(False)

        fig.canvas.draw()
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        buf.seek(0)
        plt.close(fig)
        return send_file(buf, mimetype='image/png')
    except Exception as e:
        print(f"Error generating waiting waveform: {e}")
        abort(500)

@app.route('/api/waiting/reject/<path:filename>', methods=['POST', 'DELETE'])
def reject_waiting_audio(filename):
    safe_name = os.path.basename(filename)
    wav_path = os.path.join(WAITING_DIR, safe_name)
    json_path = os.path.join(WAITING_DIR, os.path.splitext(safe_name)[0] + ".json")
    removed = False
    try:
        if os.path.exists(wav_path):
            os.remove(wav_path)
            removed = True
        if os.path.exists(json_path):
            os.remove(json_path)
            removed = True
        if removed:
            update_log(f"Wartebereich: Aufnahme abgelehnt und gelöscht ({safe_name})")
            return jsonify({"success": True, "msg": "Aufnahme aus dem Wartebereich gelöscht."})
        return jsonify({"success": False, "msg": "Datei nicht gefunden."}), 404
    except Exception as e:
        return jsonify({"success": False, "msg": str(e)}), 500

@app.route('/api/waiting/accept/<path:filename>', methods=['POST'])
def accept_waiting_audio(filename):
    safe_name = os.path.basename(filename)
    wav_path = os.path.join(WAITING_DIR, safe_name)
    json_path = os.path.join(WAITING_DIR, os.path.splitext(safe_name)[0] + ".json")
    if not os.path.exists(wav_path):
        return jsonify({"success": False, "msg": "Soundfile nicht im Wartebereich gefunden."}), 404

    try:
        meta = {}
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as jf:
                    meta = json.load(jf)
            except Exception:
                meta = {}

        species = meta.get("species", "")
        eng_species = meta.get("eng_species", "")
        scientific_name = meta.get("scientific_name", "")
        timestamp = meta.get("timestamp", "")
        ts_file = meta.get("ts_file", "")
        iso_time = meta.get("iso_time", "")
        confidence = meta.get("confidence", None)
        snr = meta.get("snr", None)
        geo_prob = float(meta.get("geo_prob", 0.0) or 0.0)
        lat = meta.get("lat", None)
        lon = meta.get("lon", None)

        # Fallback-Parsing aus Dateiname
        if not species or confidence is None or snr is None or not timestamp or not ts_file:
            m = re.match(r"^(.+)_(\d{8})_(\d{6})_(\d+)%_([+-]?\d+(?:\.\d+)?)dB\.wav$", safe_name)
            if m:
                raw_sp, d_str, t_str, conf_str, snr_str = m.groups()
                if not species:
                    species = raw_sp.replace("_", " ")
                if not ts_file:
                    ts_file = f"{d_str}_{t_str}"
                if not timestamp:
                    dt = datetime.datetime.strptime(ts_file, "%Y%m%d_%H%M%S")
                    timestamp = dt.strftime("%Y-%m-%d %H:%M:%S")
                if confidence is None:
                    confidence = float(conf_str) / 100.0
                if snr is None:
                    snr = float(snr_str)

        if not timestamp:
            now_dt = datetime.datetime.now()
            timestamp = now_dt.strftime("%Y-%m-%d %H:%M:%S")
            ts_file = now_dt.strftime("%Y%m%d_%H%M%S")

        if not iso_time:
            try:
                dt_parsed = datetime.datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
                iso_time = dt_parsed.astimezone().isoformat()
            except Exception:
                iso_time = datetime.datetime.now().astimezone().isoformat()

        confidence = float(confidence if confidence is not None else 0.7)
        snr = float(snr if snr is not None else 0.0)

        settings = load_settings()
        if lat is None or lon is None:
            lat = float(settings.get("gps_lat", -1.0))
            lon = float(settings.get("gps_lon", -1.0))
        else:
            lat = float(lat)
            lon = float(lon)

        eng_species, scientific_name = resolve_eng_and_sci_name(species, eng_species, scientific_name)

        # Prüfen ob die Vogelart neu in der Datenbank ist
        is_new_species = False
        try:
            conn = sqlite3.connect(DB_FILE)
            c = conn.cursor()
            c.execute("SELECT 1 FROM detections WHERE species = ? LIMIT 1", (species,))
            if c.fetchone() is None:
                is_new_species = True
            conn.close()
        except Exception:
            pass

        # 1. In Datenbank (birds_audio_stats.db) eintragen
        save_detection(species, confidence, snr, timestamp, geo_prob)

        # 2. Soundfile in latest, archive (FIFO) und highscore ablegen
        latest_fp = store_audio_in_latest_and_archive(
            wav_source_path=wav_path,
            species=species,
            ts_file=ts_file,
            confidence=confidence,
            calculated_snr=snr,
            settings=settings,
            is_new_species=is_new_species,
            force_archive=True
        )

        # 3. An BirdWeather nachliefern (nutzt latest_fp, damit wav_path im Wartebereich sofort gelöscht werden kann)
        bw_wav_source = latest_fp if (latest_fp and os.path.exists(latest_fp)) else None
        if bw_wav_source and eng_species and scientific_name:
            threading.Thread(
                target=send_or_queue_birdweather,
                args=(bw_wav_source, eng_species, scientific_name, confidence, lat, lon, iso_time),
                daemon=True
            ).start()

        # 4. Aus dem Wartebereich entfernen
        if os.path.exists(wav_path):
            os.remove(wav_path)
        if os.path.exists(json_path):
            os.remove(json_path)

        update_log(f"Wartebereich: {species} ({confidence*100:.0f}%, {snr:.1f}dB) akzeptiert -> DB, Archiv & BirdWeather")
        return jsonify({
            "success": True,
            "msg": f"Aufnahme für '{species}' wurde akzeptiert, in die Datenbank & das Archiv übernommen und an BirdWeather übermittelt."
        })
    except Exception as e:
        return jsonify({"success": False, "msg": str(e)}), 500

@app.route('/yearly')
def yearly_page():
    today = datetime.date.today()
    year_str = request.args.get('year', str(today.year))
    try:
        year = int(year_str)
    except:
        year = today.year
        year_str = str(year)

    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT species, COUNT(*) as c FROM detections WHERE timestamp LIKE ? GROUP BY species ORDER BY c DESC", (f"{year_str}%",))
    rows = c.fetchall()

    # Query first & last detection per species in selected year (window functions)
    c.execute("""
        SELECT
            species,
            MIN(timestamp) AS first_time,
            MAX(timestamp) AS last_time
        FROM detections
        WHERE timestamp LIKE ?
        GROUP BY species
        ORDER BY first_time DESC
    """, (f"{year_str}%",))
    first_last_rows = c.fetchall()

    # Query weekly counts per species for the Zeitmaschine view (ISO-8601-Wochenjahr)
    tm_start_iso, tm_end_excl_iso = _iso_year_sql_bounds(year)
    c.execute("""
        SELECT
            species,
            substr(timestamp, 1, 10) AS d_str,
            COUNT(*) AS c
        FROM detections
        WHERE timestamp IS NOT NULL AND timestamp != '' AND timestamp >= ? AND timestamp < ?
        GROUP BY species, d_str
    """, (tm_start_iso, tm_end_excl_iso))
    weekly_date_rows = c.fetchall()
    conn.close()

    total = sum([r[1] for r in rows])

    icon_map = {}
    static_folder = os.path.join(app.root_path, 'static', 'bird_icons')
    if os.path.exists(static_folder):
        for f in os.listdir(static_folder):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                icon_map[os.path.splitext(f)[0].lower()] = f"bird_icons/{f}"
                icon_map[f.lower()] = f"bird_icons/{f}"

    def get_icon(sp):
        if not sp: return 'bird_icons/Unbekannt.png'
        clean = sp.strip().lower()
        if clean in icon_map: return icon_map[clean]
        if clean + '.png' in icon_map: return icon_map[clean + '.png']
        return 'bird_icons/Unbekannt.png'

    def format_count(c):
        if c >= 1_000_000:
            return f"{c/1_000_000:.1f}M".replace('.', ',')
        elif c >= 1_000:
            return f"{c/1_000:.1f}K".replace('.', ',')
        else:
            return str(c)

    import math
    max_val = max([r[1] for r in rows]) if rows else 0
    max_log = math.log10(max_val + 1) if max_val > 0 else 1

    color_palette = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6', '#bcf60c', '#fabebe', '#008080', '#e6beff', '#9a6324', '#fffac8', '#800000', '#aaffc3', '#808000', '#ffd8b1', '#000075', '#808080', '#ffffff', '#000000']

    bird_data = []
    for i, r in enumerate(rows):
        species = r[0]
        count = r[1]
        width_pct = (math.log10(count + 1) / max_log) * 100
        bird_data.append({
            'species': species,
            'count': count,
            'formatted_count': format_count(count),
            'icon': get_icon(species),
            'width_pct': width_pct,
            'color': color_palette[i % len(color_palette)]
        })

    # Build first_seen_data: fetch exact row details for first and last timestamps
    # geo_prob may be stored as BLOB (bytes) – safe_float handles all cases
    def safe_float(v):
        if v is None:
            return None
        if isinstance(v, (bytes, bytearray)):
            try:
                import struct
                if len(v) == 8:
                    return struct.unpack('d', v)[0]
                elif len(v) == 4:
                    return struct.unpack('f', v)[0]
                return float(v.decode('utf-8', errors='replace'))
            except Exception:
                return None
        return float(v)

    first_seen_data = []
    conn2 = sqlite3.connect(DB_FILE)
    c2 = conn2.cursor()
    for row in first_last_rows:
        species, first_time, last_time = row[0], row[1], row[2]
        c2.execute("SELECT confidence, geo_prob, snr FROM detections WHERE species=? AND timestamp=? LIMIT 1", (species, first_time))
        fr = c2.fetchone()
        c2.execute("SELECT confidence, geo_prob, snr FROM detections WHERE species=? AND timestamp=? LIMIT 1", (species, last_time))
        lr = c2.fetchone()

        def _pct(v):
            f = safe_float(v)
            if f is None:
                return None
            # If value is already stored as percentage (> 1.0), don't multiply again
            pct = f if f > 1.0 else f * 100
            return round(min(pct, 100.0), 1)

        def _val(v):
            f = safe_float(v)
            return round(f, 1) if f is not None else None

        first_seen_data.append({
            'species': species,
            'icon': get_icon(species),
            'first_time': first_time,
            'first_conf': _pct(fr[0]) if fr else None,
            'first_prob': _pct(fr[1]) if fr else None,
            'first_snr':  _val(fr[2]) if fr else None,
            'last_time': last_time,
            'last_conf': _pct(lr[0]) if lr else None,
            'last_prob': _pct(lr[1]) if lr else None,
            'last_snr':  _val(lr[2]) if lr else None,
        })
    conn2.close()

    dictionary = get_bird_dictionary()
    sorted_dict = sorted(dictionary.items(), key=lambda x: x[1].lower() if isinstance(x[1], str) else str(x[1]).lower())

    # Build timemachine_data (weekly counts + migration status per species)
    raw_bird_dict = load_dictionary()
    species_status_map = {}
    for eng, data in raw_bird_dict.items():
        if isinstance(data, dict):
            st = data.get("status", "") or ""
            trans = data.get("translation", "")
            if trans and str(trans).strip():
                species_status_map[str(trans).strip()] = st
            species_status_map[eng] = st

    max_week = _iso_weeks_in_year(year)
    active_weeks = []
    species_weekly_map = {}
    for sp_name, d_str, cnt_val in weekly_date_rows:
        yw = _date_str_to_iso_yw(d_str)
        if yw is None:
            continue
        iso_y, cw_int = yw
        if iso_y != year or not (1 <= cw_int <= max_week):
            continue
        if cnt_val and cnt_val > 0:
            active_weeks.append(cw_int)
        if sp_name not in species_weekly_map:
            species_weekly_map[sp_name] = {}
        species_weekly_map[sp_name][cw_int] = species_weekly_map[sp_name].get(cw_int, 0) + int(cnt_val)

    first_active_week = min(active_weeks) if active_weeks else 1
    last_active_week = max(active_weeks) if active_weeks else max_week

    tm_species_list = []
    for r in rows:
        sp_name = r[0]
        w_dict = species_weekly_map.get(sp_name, {})
        w_counts = [w_dict.get(w, 0) for w in range(1, max_week + 1)]
        tm_species_list.append({
            'species': sp_name,
            'icon': url_for('static', filename=get_icon(sp_name)),
            'status': species_status_map.get(sp_name, ''),
            'weekly': w_counts
        })

    timemachine_data = {
        'year': year,
        'max_week': max_week,
        'first_active_week': first_active_week,
        'last_active_week': last_active_week,
        'species': tm_species_list
    }

    return render_template('yearly.html',
        bird_data=bird_data, selected_year=year, total_birds_year=total,
        prev_year=year-1, next_year=year+1,
        is_current_year=(year == today.year), current_year=today.year,
        unique_species_year=len(rows),
        first_seen_data=first_seen_data,
        dictionary=sorted_dict,
        timemachine_data=timemachine_data
    )

@app.route('/manual_entry')
def manual_entry_page():
    species_set = set(get_bird_dictionary().values())
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    try:
        c.execute("SELECT DISTINCT species FROM detections")
        for row in c.fetchall():
            species_set.add(row[0])
    except:
        pass
    conn.close()
    return render_template('manual_entry.html', species_list=sorted(list(species_set)))

@app.route('/delete_entry')
def delete_entry_page():
    species_set = set(get_bird_dictionary().values())
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    try:
        c.execute("SELECT DISTINCT species FROM detections")
        for row in c.fetchall():
            if row[0]:
                species_set.add(row[0])
    except:
        pass
    conn.close()
    clean_species = sorted([s for s in species_set if s and str(s).strip()], key=lambda x: str(x).lower())
    return render_template('delete_entry.html', species_list=clean_species)

@app.route('/db_edit')
def db_edit_page():
    species_set = set(get_bird_dictionary().values())
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    try:
        c.execute("SELECT DISTINCT species FROM detections")
        for row in c.fetchall():
            species_set.add(row[0])
    except:
        pass
    conn.close()
    return render_template('db_edit.html', species_list=sorted(list(species_set)))

@app.route('/wiki')
def wiki_page():
    wiki_dir = os.path.join('static', 'wiki')
    wiki_images = []
    if os.path.exists(wiki_dir):
        wiki_images = [f for f in os.listdir(wiki_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.webp'))]
    
    # Extract non-empty German names and sort them alphabetically
    german_names = sorted(list(set(name for name in get_bird_dictionary().values() if name)))
    
    return render_template('wiki.html', wiki_images=wiki_images, german_names=german_names)

_gemini_prediction_cache = {}

def _fetch_open_meteo_summary(lat, lon):
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat:.4f}&longitude={lon:.4f}"
            "&current=temperature_2m,precipitation,wind_speed_10m,wind_direction_10m,cloud_cover"
            "&hourly=temperature_2m,precipitation_probability,wind_speed_10m,wind_direction_10m,cloud_cover"
            "&forecast_days=2&timezone=auto"
        )
        r = requests.get(url, timeout=4)
        if r.status_code != 200:
            return None
        w = r.json()
        cur = w.get("current", {})
        hourly = w.get("hourly", {})
        times = hourly.get("time", [])
        temps = hourly.get("temperature_2m", [])
        p_probs = hourly.get("precipitation_probability", [])
        winds = hourly.get("wind_speed_10m", [])
        w_dirs = hourly.get("wind_direction_10m", [])
        clouds = hourly.get("cloud_cover", [])

        def deg_to_compass(deg):
            if deg is None:
                return "?"
            dirs = ["N", "NO", "O", "SO", "S", "SW", "W", "NW"]
            return dirs[int((deg + 22.5) // 45) % 8]

        cur_summary = (
            f"Aktuell: {cur.get('temperature_2m', '?')} °C, "
            f"Niederschlag: {cur.get('precipitation', 0)} mm, "
            f"Wind: {cur.get('wind_speed_10m', '?')} km/h aus {deg_to_compass(cur.get('wind_direction_10m'))}, "
            f"Bewölkung: {cur.get('cloud_cover', '?')}%"
        )

        night_slots = []
        for idx, t_str in enumerate(times[:36]):
            if len(t_str) >= 13:
                h_val = int(t_str[11:13])
                if h_val in (21, 0, 3, 6):
                    night_slots.append(
                        f"{t_str[11:16]} Uhr: {temps[idx] if idx < len(temps) else '?'}°C, "
                        f"Regenwahrsch. {p_probs[idx] if idx < len(p_probs) else '?'}%, "
                        f"Wind {winds[idx] if idx < len(winds) else '?'} km/h ({deg_to_compass(w_dirs[idx] if idx < len(w_dirs) else None)}), "
                        f"Wolken {clouds[idx] if idx < len(clouds) else '?'}%"
                    )
        return {
            "aktuell": cur_summary,
            "kommende_nacht_verlauf": night_slots[:5]
        }
    except Exception:
        return None


@app.route('/prediction')
def prediction_page():
    from collections import Counter
    import datetime

    try:
        days = int(request.args.get('days', 7))
    except ValueError:
        days = 7

    run_ai = request.args.get('run', '0') == '1'
    force_refresh = request.args.get('refresh', '0') == '1'
    end_date = datetime.datetime.now()
    start_date = end_date - datetime.timedelta(days=days)

    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()

    # Alle Erkennungen im gewählten Zeitraum
    c.execute(
        "SELECT species, timestamp, confidence, snr FROM detections WHERE timestamp >= ? AND species != 'IGNORED_LOW_CONFIDENCE'",
        (start_date.strftime('%Y-%m-%d %H:%M:%S'),)
    )
    rows = c.fetchall()

    # Diagramm 1: Rush-Hour (24-Stunden-Verteilung)
    hours = [int(row[1][11:13]) for row in rows if row[1] and len(row[1]) >= 13]
    hour_counts = Counter(hours)
    rush_hour_labels = [f"{h:02d}:00" for h in range(24)]
    rush_hour_data = [hour_counts.get(h, 0) for h in range(24)]
    busiest_hour = max(hour_counts, key=hour_counts.get) if hour_counts else 12

    # Diagramm 2: Arten-Wahrscheinlichkeit für die nächste Stunde
    next_h = (end_date.hour + 1) % 24
    next_h_species = [row[0] for row in rows if row[1] and len(row[1]) >= 13 and int(row[1][11:13]) == next_h]
    next_h_counts = Counter(next_h_species)
    total_next_h = sum(next_h_counts.values())
    probs = {}
    if total_next_h > 0:
        probs = {s: round((cnt / total_next_h) * 100, 1) for s, cnt in next_h_counts.most_common(10)}
    prob_labels = list(probs.keys())
    prob_data = list(probs.values())

    # Standort & Sonnenfenster für heute Nacht bestimmen
    settings = load_settings()
    try:
        lat = float(settings.get("gps_lat") or 51.1)
        lon = float(settings.get("gps_lon") or 10.1)
    except Exception:
        lat, lon = 51.1, 10.1
    loc = LocationInfo(latitude=lat, longitude=lon)
    local_tz = end_date.astimezone().tzinfo

    try:
        s_today = sun(loc.observer, date=end_date.date())
        s_tomorrow = sun(loc.observer, date=end_date.date() + datetime.timedelta(days=1))
        nacht_start_dt = s_today['sunset'].astimezone(local_tz) - datetime.timedelta(hours=1)
        nacht_ende_dt = s_tomorrow['sunrise'].astimezone(local_tz) + datetime.timedelta(hours=1)
        nacht_start_uhr = nacht_start_dt.strftime('%H:%M')
        nacht_ende_uhr = nacht_ende_dt.strftime('%H:%M')
    except Exception:
        nacht_start_uhr = "18:00"
        nacht_ende_uhr = "08:00"

    # Gemini Konfiguration prüfen (Frühzeitiger Abbruch ohne langsame Abfragen, falls KI-Bericht noch nicht gestartet)
    gm = load_gemini_settings()
    gemini_active = gm.get("gemini_active", False)
    gemini_api_key = gm.get("gemini_api_key", "").strip()
    gemini_model = gm.get("gemini_model", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    gemini_use_weather = gm.get("gemini_use_weather", True)
    try:
        gemini_cache_minutes = max(1, int(gm.get("gemini_cache_minutes", 60)))
    except Exception:
        gemini_cache_minutes = 60

    gemini_meta = {
        "active": bool(gemini_active and gemini_api_key),
        "model": gemini_model,
        "updated_at": None,
        "from_cache": False,
        "weather_text": None,
        "error": None,
        "report_loaded": False
    }

    if not gemini_active or not gemini_api_key:
        conn.close()
        hinweis = (
            "ℹ️ Google Gemini KI ist derzeit nicht aktiviert oder es wurde noch kein API-Key hinterlegt. "
            "Bitte öffnen Sie die Einstellungen (⚙️), um im Bereich „Google Gemini KI-Integration“ Ihren API-Key einzutragen und die KI-Auswertung zu aktivieren."
        )
        return render_template(
            'prediction.html',
            days=days,
            rush_hour_labels=rush_hour_labels,
            rush_hour_data=rush_hour_data,
            busiest_hour=busiest_hour,
            prob_labels=prob_labels,
            prob_data=prob_data,
            next_hour=next_h,
            selten_text=hinweis,
            zugvogel_text=hinweis,
            tagesbericht=hinweis,
            anomalies=[],
            nacht_rueckblick=hinweis,
            nacht_vorhersage=hinweis,
            nacht_start_uhr=nacht_start_uhr,
            nacht_ende_uhr=nacht_ende_uhr,
            gemini_meta=gemini_meta
        )

    if not run_ai and not force_refresh:
        conn.close()
        start_hinweis = (
            "ℹ️ Bitte wählen Sie oben den gewünschten Analyse-Zeitraum aus und klicken Sie auf "
            "„🔮 KI-Bericht starten“, um die KI-Auswertung für diesen Zeitraum zu erstellen."
        )
        return render_template(
            'prediction.html',
            days=days,
            rush_hour_labels=rush_hour_labels,
            rush_hour_data=rush_hour_data,
            busiest_hour=busiest_hour,
            prob_labels=prob_labels,
            prob_data=prob_data,
            next_hour=next_h,
            selten_text=start_hinweis,
            zugvogel_text=start_hinweis,
            tagesbericht=start_hinweis,
            anomalies=[],
            nacht_rueckblick=start_hinweis,
            nacht_vorhersage=start_hinweis,
            nacht_start_uhr=nacht_start_uhr,
            nacht_ende_uhr=nacht_ende_uhr,
            gemini_meta=gemini_meta
        )

    cache_key = (days, gemini_model, bool(gemini_use_weather))
    now_ts = time.time()
    cached_entry = _gemini_prediction_cache.get(cache_key)

    if not force_refresh and cached_entry and (now_ts - cached_entry["ts"] < gemini_cache_minutes * 60):
        conn.close()
        ai_data = cached_entry["data"]
        gemini_meta["updated_at"] = cached_entry["updated_at"]
        gemini_meta["from_cache"] = True
        gemini_meta["weather_text"] = cached_entry.get("weather_text")
        gemini_meta["report_loaded"] = True
        return render_template(
            'prediction.html',
            days=days,
            rush_hour_labels=rush_hour_labels,
            rush_hour_data=rush_hour_data,
            busiest_hour=busiest_hour,
            prob_labels=prob_labels,
            prob_data=prob_data,
            next_hour=next_h,
            selten_text=ai_data.get("selten_text", ""),
            zugvogel_text=ai_data.get("zugvogel_text", ""),
            tagesbericht=ai_data.get("tagesbericht", ""),
            anomalies=ai_data.get("anomalies", []),
            nacht_rueckblick=ai_data.get("nacht_rueckblick", ""),
            nacht_vorhersage=ai_data.get("nacht_vorhersage", ""),
            nacht_start_uhr=nacht_start_uhr,
            nacht_ende_uhr=nacht_ende_uhr,
            gemini_meta=gemini_meta
        )

    # Dictionary-Metadaten (Status & Aufenthaltszeitraum) laden
    full_bird_dict = load_dictionary()
    status_map = {}
    aufenthalt_map = {}
    for en_name, v in full_bird_dict.items():
        if isinstance(v, dict):
            tr = v.get('translation') or en_name
            status_map[tr] = v.get('status', '')
            aufenthalt_map[tr] = v.get('aufenthalt', '')

    # Rohdaten für Seltenheits-Radar & Gesamt-Datenbank-Kontext
    c.execute("SELECT species, COUNT(*) as cnt FROM detections WHERE species != 'IGNORED_LOW_CONFIDENCE' GROUP BY species ORDER BY cnt ASC")
    all_db_counts = {r[0]: r[1] for r in c.fetchall()}
    total_db_detections = sum(all_db_counts.values())

    # Aggregierte Art-Statistik im gewählten Zeitraum
    period_species_stats = {}
    for sp, ts, conf, snr in rows:
        st_entry = period_species_stats.setdefault(sp, {"count": 0, "conf_sum": 0.0, "max_conf": 0.0, "snr_sum": 0.0, "last_seen": ""})
        st_entry["count"] += 1
        c_val = float(conf or 0.0)
        s_val = float(snr or 0.0)
        st_entry["conf_sum"] += c_val
        if c_val > st_entry["max_conf"]:
            st_entry["max_conf"] = c_val
        st_entry["snr_sum"] += s_val
        if ts and ts > st_entry["last_seen"]:
            st_entry["last_seen"] = ts

    top_species_summary = []
    rare_in_period = []
    migratory_in_period = []

    for sp, st_d in sorted(period_species_stats.items(), key=lambda x: x[1]["count"], reverse=True):
        cnt = st_d["count"]
        avg_conf = round((st_d["conf_sum"] / cnt) * 100, 1) if cnt else 0.0
        max_conf = round(st_d["max_conf"] * 100, 1)
        avg_snr = round(st_d["snr_sum"] / cnt, 1) if cnt else 0.0
        db_total = all_db_counts.get(sp, cnt)
        sp_status = status_map.get(sp, "")
        sp_aufenthalt = aufenthalt_map.get(sp, "")

        info_obj = {
            "art": sp,
            "rufe_im_zeitraum": cnt,
            "rufe_gesamt_db": db_total,
            "avg_konfidenz_pct": avg_conf,
            "max_konfidenz_pct": max_conf,
            "avg_snr_db": avg_snr,
            "letzte_sichtung": st_d["last_seen"],
            "status": sp_status,
            "aufenthalt_monate": sp_aufenthalt
        }
        if len(top_species_summary) < 15:
            top_species_summary.append(info_obj)
        if db_total <= max(10, int(total_db_detections * 0.005)) or cnt <= 3:
            rare_in_period.append(info_obj)
        if sp_status and sp_status != "Standvogel":
            migratory_in_period.append(info_obj)

    rare_in_period = sorted(rare_in_period, key=lambda x: x["rufe_gesamt_db"])[:12]

    # Rohdaten für 24h-Abweichungen gegenüber 14-Tage-Baseline (für Anomaliekarte)
    baseline_days = max(14, days)
    baseline_start = end_date - datetime.timedelta(days=baseline_days)
    recent_start = end_date - datetime.timedelta(days=1)

    c.execute(
        "SELECT species, COUNT(*) FROM detections WHERE timestamp >= ? AND timestamp < ? AND species != 'IGNORED_LOW_CONFIDENCE' GROUP BY species",
        (baseline_start.strftime('%Y-%m-%d %H:%M:%S'), recent_start.strftime('%Y-%m-%d %H:%M:%S'))
    )
    hist_counts = {r[0]: r[1] for r in c.fetchall()}

    c.execute(
        "SELECT species, COUNT(*) FROM detections WHERE timestamp >= ? AND species != 'IGNORED_LOW_CONFIDENCE' GROUP BY species",
        (recent_start.strftime('%Y-%m-%d %H:%M:%S'),)
    )
    recent_counts = {r[0]: r[1] for r in c.fetchall()}
    conn.close()

    hist_days = max(1, baseline_days - 1)
    anomaly_candidates_influx = []
    anomaly_candidates_missing = []

    for s in set(list(hist_counts.keys()) + list(recent_counts.keys())):
        avg_daily = round(hist_counts.get(s, 0) / hist_days, 1)
        cur_24h = recent_counts.get(s, 0)
        if cur_24h > avg_daily and cur_24h >= 3:
            ratio = round(cur_24h / max(0.5, avg_daily), 1)
            anomaly_candidates_influx.append({
                "species": s,
                "letzte_24h": cur_24h,
                "normal_pro_tag": avg_daily,
                "faktor": ratio,
                "status_dict": status_map.get(s, "")
            })
        elif avg_daily >= 2.0 and cur_24h < avg_daily * 0.35:
            anomaly_candidates_missing.append({
                "species": s,
                "letzte_24h": cur_24h,
                "normal_pro_tag": avg_daily,
                "status_dict": status_map.get(s, "")
            })

    anomaly_candidates_influx.sort(key=lambda x: (x["faktor"], x["letzte_24h"]), reverse=True)
    anomaly_candidates_missing.sort(key=lambda x: x["normal_pro_tag"], reverse=True)

    # Rohdaten für Nachtfenster (1h vor Sonnenuntergang bis 1h nach Sonnenaufgang)
    def is_target_night_or_flock_bird(species):
        sp_l = species.lower()
        backyard = [
            'haussperling', 'feldsperling', 'blaumeise', 'kohlmeise', 'tannenmeise',
            'haubenmeise', 'sumpfmeise', 'weidenmeise', 'schwanzmeise', 'elster',
            'eichelhäher', 'dohle', 'rabenkrähe', 'nebelkrähe', 'saatkrähe', 'kolkrabe',
            'buntspecht', 'grünspecht', 'grauspecht', 'kleinspecht', 'mittelspecht',
            'schwarzspecht', 'türkentaube', 'ringeltaube', 'felsentaube', 'straßentaube',
            'hohltaube', 'hausrotschwanz', 'gartenrotschwanz', 'rotkehlchen', 'zaunkönig',
            'amsel', 'buchfink', 'grünfink', 'stieglitz', 'erlenzeisig', 'gimpel',
            'kleiber', 'baumläufer', 'goldhähnchen', 'star', 'girlitz', 'kernbeißer',
            'heckenbraunelle'
        ]
        if any(sp_l == b or sp_l.startswith(b) for b in backyard):
            return False, None

        st = status_map.get(species, 'Standvogel')
        if any(k in sp_l for k in ['eule', 'kauz', 'uhu', 'nachtschwalbe', 'ziegenmelker']):
            return True, 'Eulen & Nachtaktive'
        if any(k in sp_l for k in ['gans', 'gänse', 'schwan', 'schwäne']):
            return True, 'Gänse & Schwäne'
        if any(k in sp_l for k in ['ente', 'enten', 'säger']):
            return True, 'Enten & Wasservögel'
        if 'kranich' in sp_l:
            return True, 'Kraniche'
        if any(k in sp_l for k in ['singdrossel', 'rotdrossel', 'wacholderdrossel', 'misteldrossel', 'ringdrossel']):
            return True, 'Zugdrosseln'
        if any(k in sp_l for k in ['kiebitz', 'bekassine', 'schnepfe', 'brachvogel', 'regenpfeifer', 'strandläufer', 'wasserläufer', 'schenkel', 'knutt', 'kampfläufer']):
            return True, 'Watvögel / Limikolen'
        if any(k in sp_l for k in ['ralle', 'reiher', 'blässhuhn', 'teichhuhn', 'wachtel', 'dommel']):
            return True, 'Rallen & Reiher'
        if st in ['Durchzieher', 'Wintergast', 'Zugvogel']:
            return True, st
        return False, None

    sun_cache = {}
    def get_sun_window(d):
        if d not in sun_cache:
            try:
                s_d = sun(loc.observer, date=d)
                ss = s_d['sunset'].astimezone(local_tz)
                sr = s_d['sunrise'].astimezone(local_tz)
                ss_m1 = ss - datetime.timedelta(hours=1)
                sr_p1 = sr + datetime.timedelta(hours=1)
                sun_cache[d] = (ss_m1, sr_p1, ss, sr)
            except Exception:
                sun_cache[d] = (None, None, None, None)
        return sun_cache[d]

    night_species_counts = Counter()
    night_group_map = {}
    night_phase_counts = Counter()
    night_events = []

    for sp, ts, conf, snr in rows:
        if not ts:
            continue
        try:
            dt = datetime.datetime.strptime(ts, '%Y-%m-%d %H:%M:%S').replace(tzinfo=local_tz)
            ss_m1, sr_p1, ss, sr = get_sun_window(dt.date())
            if ss_m1 and sr_p1 and (dt >= ss_m1 or dt <= sr_p1):
                is_target, grp = is_target_night_or_flock_bird(sp)
                if is_target:
                    night_events.append((dt, sp))
                    night_species_counts[sp] += 1
                    night_group_map[sp] = grp
                    # Saubere Trennung zwischen Abend-Fenster (dt >= ss_m1) und Morgen-Fenster (dt <= sr_p1)
                    if dt >= ss_m1:
                        if dt <= ss + datetime.timedelta(hours=1, minutes=30):
                            night_phase_counts['Abenddämmerung (1h vor bis 1,5h nach SU)'] += 1
                        else:
                            night_phase_counts['Tiefe Kernnacht (NocMig)'] += 1
                    else:
                        if dt >= sr - datetime.timedelta(hours=1, minutes=30):
                            night_phase_counts['Morgenzug / Morgendämmerung (1,5h vor bis 1h nach SA)'] += 1
                        else:
                            night_phase_counts['Tiefe Kernnacht (NocMig)'] += 1
        except Exception:
            pass

    night_events.sort(key=lambda x: x[0])
    night_clusters = []
    if len(night_events) >= 2:
        last_dt, last_sp = night_events[0]
        c_cnt = 1
        for dt, sp in night_events[1:]:
            if sp == last_sp and (dt - last_dt).total_seconds() <= 1200:
                c_cnt += 1
            else:
                if c_cnt >= 3:
                    night_clusters.append(f"{last_sp}: {c_cnt} Rufe innerhalb kurzer Zeit am {last_dt.strftime('%d.%m. um %H:%M Uhr')}")
                c_cnt = 1
                last_dt, last_sp = dt, sp
        if c_cnt >= 3:
            night_clusters.append(f"{last_sp}: {c_cnt} Rufe innerhalb kurzer Zeit am {last_dt.strftime('%d.%m. um %H:%M Uhr')}")

    monate_namen = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember"]
    monat_str = monate_namen[end_date.month - 1]
    rueckblick_zeitraum_label = (
        "in den letzten 24 Stunden (vergangene Nacht)"
        if days == 1
        else f"in den letzten {days} Tagen ({days} Nächte summiert)"
    )

    # Gemini Konfiguration prüfen
    gm = load_gemini_settings()
    gemini_active = gm.get("gemini_active", False)
    gemini_api_key = gm.get("gemini_api_key", "").strip()
    gemini_model = gm.get("gemini_model", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    gemini_use_weather = gm.get("gemini_use_weather", True)
    try:
        gemini_cache_minutes = max(1, int(gm.get("gemini_cache_minutes", 60)))
    except Exception:
        gemini_cache_minutes = 60

    gemini_meta = {
        "active": bool(gemini_active and gemini_api_key),
        "model": gemini_model,
        "updated_at": None,
        "from_cache": False,
        "weather_text": None,
        "error": None
    }

    if not gemini_active or not gemini_api_key:
        hinweis = (
            "ℹ️ Google Gemini KI ist derzeit nicht aktiviert oder es wurde noch kein API-Key hinterlegt. "
            "Bitte öffnen Sie die Einstellungen (⚙️), um im Bereich „Google Gemini KI-Integration“ Ihren API-Key einzutragen und die KI-Auswertung zu aktivieren."
        )
        return render_template(
            'prediction.html',
            days=days,
            rush_hour_labels=rush_hour_labels,
            rush_hour_data=rush_hour_data,
            busiest_hour=busiest_hour,
            prob_labels=prob_labels,
            prob_data=prob_data,
            next_hour=next_h,
            selten_text=hinweis,
            zugvogel_text=hinweis,
            tagesbericht=hinweis,
            anomalies=[],
            nacht_rueckblick=hinweis,
            nacht_vorhersage=hinweis,
            nacht_start_uhr=nacht_start_uhr,
            nacht_ende_uhr=nacht_ende_uhr,
            gemini_meta=gemini_meta
        )

    cache_key = (days, gemini_model, bool(gemini_use_weather))
    now_ts = time.time()
    cached_entry = _gemini_prediction_cache.get(cache_key)

    if not force_refresh and cached_entry and (now_ts - cached_entry["ts"] < gemini_cache_minutes * 60):
        ai_data = cached_entry["data"]
        gemini_meta["updated_at"] = cached_entry["updated_at"]
        gemini_meta["from_cache"] = True
        gemini_meta["weather_text"] = cached_entry.get("weather_text")
    else:
        weather_info = _fetch_open_meteo_summary(lat, lon) if gemini_use_weather else None
        weather_text = weather_info.get("aktuell") if weather_info else None

        station_context = {
            "station_name": settings.get("station_name", "Vogelstimmen-Station"),
            "standort_gps": {"lat": lat, "lon": lon},
            "aktuelles_datum_uhrzeit": end_date.strftime("%d.%m.%Y %H:%M"),
            "aktueller_monat": monat_str,
            "analyse_zeitraum_tage": days,
            "gesamt_rufe_im_zeitraum": len(rows),
            "anzahl_verschiedene_arten_im_zeitraum": len(period_species_stats),
            "historische_rush_hour_uhrzeit": f"{busiest_hour:02d}:00",
            "stundensummen_24h": {f"{h:02d}:00": rush_hour_data[h] for h in range(24) if rush_hour_data[h] > 0},
            "naechste_stunde": f"{next_h:02d}:00",
            "historische_rufe_in_naechster_stunde": total_next_h,
            "wahrscheinlichste_arten_naechste_stunde_pct": probs,
            "top_15_arten_im_zeitraum": top_species_summary,
            "seltene_arten_im_zeitraum_details": rare_in_period,
            "zugvoegel_und_gastvoegel_im_zeitraum": migratory_in_period[:15],
            "abweichungen_letzte_24h_vs_14d_schnitt": {
                "starke_zunahmen_influx": anomaly_candidates_influx[:8],
                "starke_abnahmen_oder_vermisst": anomaly_candidates_missing[:8]
            },
            "nachtfenster_statistik": {
                "untersuchter_rueckblick_zeitraum": rueckblick_zeitraum_label,
                "anzahl_untersuchte_naechte": days,
                "erfasste_nacht_und_zugrufe_gesamt_ueber_alle_naechte": len(night_events),
                "durchschnittliche_nachtrufe_pro_nacht": round(len(night_events) / max(1, days), 1),
                "phasen_verteilung_ueber_zeitraum": dict(night_phase_counts),
                "top_nacht_und_zug_arten": [
                    {
                        "art": sp,
                        "rufe_im_zeitraum": cnt,
                        "gruppe": night_group_map.get(sp, ""),
                        "status": status_map.get(sp, "")
                    }
                    for sp, cnt in night_species_counts.most_common(12)
                ],
                "erkannte_trupp_cluster_20min": night_clusters[:8],
                "heute_nacht_prognose_fenster": f"{nacht_start_uhr} bis {nacht_ende_uhr} Uhr"
            },
            "lokales_wetter_und_nachtprognose": weather_info if weather_info else "Nicht abgerufen"
        }

        prompt_text = (
            "Du bist ein erfahrener Ornithologe und Datenanalyst für eine automatische KI-Vogelstimmen-Messstation (BirdNET). "
            "Analysiere die folgenden realen Messdaten der Station und erstelle präzise, fachkundige und gut lesbare Texte auf Deutsch "
            "für die 6 Textbereiche des Dashboards.\n\n"
            "Anforderungen an die Felder im JSON:\n"
            "1. 'tagesbericht': Lebendige Zusammenfassung (3-5 Sätze) der aktuellen Rufaktivität im gewählten Zeitraum (" + str(days) + " Tage), der dominanten Arten, "
            "der Rush-Hour sowie ein konkreter Ausblick auf die nächste Stunde (inkl. Wetterbezug, falls Wetterdaten vorliegen).\n"
            "2. 'selten_text': Ornithologische Einschätzung (3-4 Sätze) zu den seltenen Arten im Zeitraum ('seltene_arten_im_zeitraum_details'). "
            "Gehe auf Konfidenz, SNR und Jahreszeit/Status ein und bewerte kurz die Plausibilität (echter Durchzügler/Gast vs. mögliche akustische Verwechslung oder Imitation).\n"
            "3. 'zugvogel_text': Einordnung (3-4 Sätze) der Zugvogel-, Durchzieher- und Winter-/Sommergast-Aktivität passend zum aktuellen Monat und Standort. "
            "Welche Zugbewegungen zeigen sich bereits in den Daten und welche typischen Arten sind als Nächstes zu erwarten?\n"
            "4. 'anomalies': Array mit bis zu 6 besonders auffälligen Arten aus 'abweichungen_letzte_24h_vs_14d_schnitt'. "
            "Jedes Element MUSS enthalten: 'species' (Artname), 'status' (exakt 'influx' bei Zunahme oder 'missing' bei Rückgang/Fehlen), "
            "'title' (kurzes Schlagwort wie 'Starker Zuzug', 'Trupp-Einflug', 'Ungewöhnlich ruhig', 'Heute vermisst') und "
            "'desc' (1-2 Sätze mit konkreten Zahlen 24h vs. Normalwert und kurzer biologischer/wetterbezogener Erklärung).\n"
            "5. 'nacht_rueckblick': Fachkundiger Rückblick (3-4 Sätze) auf die erfassten Nachtzug-, Eulen- und Schwarmaktivitäten im Nachtfenster "
            "(1h vor Sonnenuntergang bis 1h nach Sonnenaufgang: Dämmerungsflüge, Eulen/Nachtaktive, NocMig-Nachtzug, erkannte Schwarm-/Trupp-Cluster). "
            "WICHTIG: Beziehe dich sprachlich exakt auf den Zeitraum '" + rueckblick_zeitraum_label + "' – wenn 'anzahl_untersuchte_naechte' > 1 ist (hier: " + str(days) + "), "
            "schreibe zwingend im Plural ('In den vergangenen " + str(days) + " Nächten...' bzw. 'In den letzten " + str(days) + " Tagen...'), NIEMALS 'Die vergangene Nacht'!\n"
            "6. 'nacht_vorhersage': Konkrete Prognose (3-4 Sätze) für die kommende Nacht (" + nacht_start_uhr + " bis " + nacht_ende_uhr + " Uhr) "
            "unter Berücksichtigung der Jahreszeit, der jüngsten Nacht-Sichtungen und insbesondere der Wetterdaten für die kommende Nacht (Wind, Regen, Bewölkung).\n\n"
            "Stationsdaten (JSON):\n" + json.dumps(station_context, ensure_ascii=False)
        )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={gemini_api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {
                "temperature": 0.35,
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {
                        "tagesbericht": {"type": "STRING"},
                        "selten_text": {"type": "STRING"},
                        "zugvogel_text": {"type": "STRING"},
                        "anomalies": {
                            "type": "ARRAY",
                            "items": {
                                "type": "OBJECT",
                                "properties": {
                                    "species": {"type": "STRING"},
                                    "status": {"type": "STRING"},
                                    "title": {"type": "STRING"},
                                    "desc": {"type": "STRING"}
                                },
                                "required": ["species", "status", "title", "desc"]
                            }
                        },
                        "nacht_rueckblick": {"type": "STRING"},
                        "nacht_vorhersage": {"type": "STRING"}
                    },
                    "required": [
                        "tagesbericht",
                        "selten_text",
                        "zugvogel_text",
                        "anomalies",
                        "nacht_rueckblick",
                        "nacht_vorhersage"
                    ]
                }
            }
        }

        try:
            resp = requests.post(url, json=payload, timeout=30)
            if resp.status_code == 200:
                resp_json = resp.json()
                raw_text = (
                    resp_json.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "{}")
                )
                ai_data = json.loads(raw_text)
                for a in ai_data.get("anomalies", []):
                    if a.get("status") not in ("influx", "missing"):
                        a["status"] = "influx"
                updated_str = datetime.datetime.now().strftime("%H:%M:%S")
                _gemini_prediction_cache[cache_key] = {
                    "ts": now_ts,
                    "updated_at": updated_str,
                    "weather_text": weather_text,
                    "data": ai_data
                }
                gemini_meta["updated_at"] = updated_str
                gemini_meta["from_cache"] = False
                gemini_meta["weather_text"] = weather_text
                gemini_meta["report_loaded"] = True
            else:
                try:
                    err_detail = resp.json().get("error", {}).get("message", resp.text[:200])
                except Exception:
                    err_detail = resp.text[:200]
                raise Exception(f"HTTP {resp.status_code}: {err_detail}")
        except Exception as e:
            gemini_meta["error"] = f"Fehler bei der Gemini-Abfrage: {e}"
            if cached_entry:
                ai_data = cached_entry["data"]
                gemini_meta["updated_at"] = cached_entry["updated_at"] + " (Cache nach Fehler)"
                gemini_meta["report_loaded"] = True
                gemini_meta["from_cache"] = True
                gemini_meta["weather_text"] = cached_entry.get("weather_text")
            else:
                err_msg = f"⚠️ Die KI-Auswertung konnte aktuell nicht von Google Gemini abgerufen werden ({e}). Bitte prüfen Sie Ihren API-Key und die Internetverbindung in den Einstellungen."
                ai_data = {
                    "tagesbericht": err_msg,
                    "selten_text": err_msg,
                    "zugvogel_text": err_msg,
                    "anomalies": [],
                    "nacht_rueckblick": err_msg,
                    "nacht_vorhersage": err_msg
                }

    return render_template(
        'prediction.html',
        days=days,
        rush_hour_labels=rush_hour_labels,
        rush_hour_data=rush_hour_data,
        busiest_hour=busiest_hour,
        prob_labels=prob_labels,
        prob_data=prob_data,
        next_hour=next_h,
        selten_text=ai_data.get("selten_text", ""),
        zugvogel_text=ai_data.get("zugvogel_text", ""),
        tagesbericht=ai_data.get("tagesbericht", ""),
        anomalies=ai_data.get("anomalies", []),
        nacht_rueckblick=ai_data.get("nacht_rueckblick", ""),
        nacht_vorhersage=ai_data.get("nacht_vorhersage", ""),
        nacht_start_uhr=nacht_start_uhr,
        nacht_ende_uhr=nacht_ende_uhr,
        gemini_meta=gemini_meta
    )

_gemini_plausibility_cache = {}

@app.route('/plausibility_check')
def plausibility_check_page():
    species = (request.args.get('species') or '').strip()
    side = (request.args.get('side') or 'first').strip().lower()
    if side not in ('first', 'last'):
        side = 'first'
    timestamp = (request.args.get('timestamp') or '').strip()
    conf_arg = (request.args.get('conf') or '').strip()
    prob_arg = (request.args.get('prob') or '').strip()
    snr_arg = (request.args.get('snr') or '').strip()
    year_arg = (request.args.get('year') or str(datetime.date.today().year)).strip()
    run_ai = request.args.get('run', '0') == '1'
    force_refresh = request.args.get('refresh', '0') == '1'

    def _safe_float(v):
        if v is None or v == '' or v == 'None':
            return None
        if isinstance(v, (bytes, bytearray)):
            try:
                import struct
                if len(v) == 8:
                    return struct.unpack('d', v)[0]
                elif len(v) == 4:
                    return struct.unpack('f', v)[0]
                return float(v.decode('utf-8', errors='replace'))
            except Exception:
                return None
        try:
            return float(str(v).replace(',', '.').replace('%', '').replace('dB', '').strip())
        except Exception:
            return None

    conf_val = _safe_float(conf_arg)
    prob_val = _safe_float(prob_arg)
    snr_val = _safe_float(snr_arg)

    # Fallback: Werte direkt aus der SQLite-Datenbank laden, falls nicht in URL übergeben
    if species and timestamp and (conf_val is None or prob_val is None or snr_val is None):
        try:
            conn = sqlite3.connect(DB_FILE)
            c = conn.cursor()
            c.execute("SELECT confidence, geo_prob, snr FROM detections WHERE species=? AND timestamp=? LIMIT 1", (species, timestamp))
            row = c.fetchone()
            conn.close()
            if row:
                if conf_val is None:
                    f_c = _safe_float(row[0])
                    if f_c is not None:
                        conf_val = round(min(f_c if f_c > 1.0 else f_c * 100.0, 100.0), 1)
                if prob_val is None:
                    f_p = _safe_float(row[1])
                    if f_p is not None:
                        prob_val = round(min(f_p if f_p > 1.0 else f_p * 100.0, 100.0), 1)
                if snr_val is None:
                    f_s = _safe_float(row[2])
                    if f_s is not None:
                        snr_val = round(f_s, 1)
        except Exception:
            pass

    # Icon für Vogelart ermitteln
    icon_rel = 'bird_icons/Unbekannt.png'
    static_folder = os.path.join(app.root_path, 'static', 'bird_icons')
    if species and os.path.exists(static_folder):
        clean_sp = species.strip().lower()
        for f_name in os.listdir(static_folder):
            if f_name.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                stem = os.path.splitext(f_name)[0].lower()
                if stem == clean_sp or f_name.lower() == clean_sp:
                    icon_rel = f"bird_icons/{f_name}"
                    break

    # Datum & Uhrzeit aufbereiten
    datum_str = timestamp
    uhrzeit_str = ""
    dt_obj = None
    if timestamp:
        for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%d.%m.%Y %H:%M:%S'):
            try:
                dt_obj = datetime.datetime.strptime(timestamp[:19], fmt)
                datum_str = dt_obj.strftime('%d.%m.%Y')
                uhrzeit_str = dt_obj.strftime('%H:%M:%S')
                break
            except Exception:
                continue
        if not uhrzeit_str and ' ' in timestamp:
            parts = timestamp.split(' ', 1)
            datum_str, uhrzeit_str = parts[0], parts[1]

    # Stationsname & GPS-Koordinaten laden
    settings = load_settings()
    station_name = (settings.get("station_name") or "").strip() or "Nicht benannte Station"
    raw_lat = settings.get("gps_lat")
    raw_lon = settings.get("gps_lon")
    try:
        lat = float(raw_lat) if raw_lat is not None and str(raw_lat).lower() != 'none' else 51.1657
        lon = float(raw_lon) if raw_lon is not None and str(raw_lon).lower() != 'none' else 10.4515
        gps_configured = (raw_lat is not None and raw_lon is not None and str(raw_lat).lower() != 'none' and str(raw_lon).lower() != 'none')
    except Exception:
        lat, lon = 51.1657, 10.4515
        gps_configured = False

    gps_display = f"{lat:.6f}, {lon:.6f}" if gps_configured else f"{lat:.4f}, {lon:.4f} (Standard/Fallback)"

    # Astronomische Sonnenstands-Referenz für den Erkennungszeitpunkt berechnen
    sun_info_text = "Nicht berechnet"
    if dt_obj is not None:
        try:
            loc = LocationInfo(latitude=lat, longitude=lon)
            local_tz = datetime.datetime.now().astimezone().tzinfo
            s_day = sun(loc.observer, date=dt_obj.date())
            dawn_dt = s_day['dawn'].astimezone(local_tz)
            sr_dt = s_day['sunrise'].astimezone(local_tz)
            ss_dt = s_day['sunset'].astimezone(local_tz)
            dusk_dt = s_day['dusk'].astimezone(local_tz)
            sun_info_text = (
                f"Morgendämmerung (Dawn): {dawn_dt.strftime('%H:%M')} Uhr, "
                f"Sonnenaufgang: {sr_dt.strftime('%H:%M')} Uhr, "
                f"Sonnenuntergang: {ss_dt.strftime('%H:%M')} Uhr, "
                f"Abenddämmerung (Dusk): {dusk_dt.strftime('%H:%M')} Uhr"
            )
        except Exception:
            pass

    # Wörterbuch-Zusatzinfos (Phänologie/Status) falls vorhanden
    dict_status = ""
    dict_aufenthalt = ""
    try:
        full_dict = load_dictionary()
        for en_k, v in full_dict.items():
            if isinstance(v, dict):
                tr = (v.get("translation") or en_k).strip()
                if tr.lower() == species.lower() or en_k.lower() == species.lower():
                    dict_status = v.get("status", "") or ""
                    dict_aufenthalt = v.get("aufenthalt", "") or ""
                    break
    except Exception:
        pass

    detection_info = {
        "species": species or "Unbekannt",
        "icon": icon_rel,
        "side": side,
        "side_label": "Erstmals erkannt" if side == "first" else "Zuletzt erkannt",
        "timestamp": timestamp,
        "datum": datum_str or "–",
        "uhrzeit": uhrzeit_str or "–",
        "conf": conf_val,
        "prob": prob_val,
        "snr": snr_val,
        "station_name": station_name,
        "lat": lat,
        "lon": lon,
        "gps_display": gps_display,
        "mikrofon_info": "Die Erkennung erfolgte mit einem stationären Mikrofon im Freien",
        "decoder_info": "Audio to Spectrum to local-AI-BirdNet-Model > running on Standard-PC",
        "sun_info": sun_info_text,
        "dict_status": dict_status,
        "dict_aufenthalt": dict_aufenthalt,
        "year": year_arg
    }

    # Gemini Konfiguration prüfen
    gm = load_gemini_settings()
    gemini_active = gm.get("gemini_active", False)
    gemini_api_key = gm.get("gemini_api_key", "").strip()
    gemini_model = gm.get("gemini_model", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    try:
        gemini_cache_minutes = max(1, int(gm.get("gemini_cache_minutes", 60)))
    except Exception:
        gemini_cache_minutes = 60

    gemini_meta = {
        "active": bool(gemini_active and gemini_api_key),
        "model": gemini_model,
        "updated_at": None,
        "from_cache": False,
        "error": None,
        "report_loaded": False
    }

    if not gemini_active or not gemini_api_key:
        return render_template(
            'plausibility_check.html',
            info=detection_info,
            report=None,
            gemini_meta=gemini_meta,
            auto_run=False
        )

    cache_key = (species.lower(), timestamp, side, gemini_model)
    now_ts = time.time()
    cached_entry = _gemini_plausibility_cache.get(cache_key)

    if not force_refresh and cached_entry and (now_ts - cached_entry["ts"] < gemini_cache_minutes * 60) and "klimawandel_analyse" in cached_entry.get("data", {}):
        gemini_meta["updated_at"] = cached_entry["updated_at"]
        gemini_meta["from_cache"] = True
        gemini_meta["report_loaded"] = True
        return render_template(
            'plausibility_check.html',
            info=detection_info,
            report=cached_entry["data"],
            gemini_meta=gemini_meta,
            auto_run=False
        )

    if not run_ai and not force_refresh:
        # Sofortiges Laden der Webseite mit Lade-Animation; Client stößt run=1 automatisch an
        return render_template(
            'plausibility_check.html',
            info=detection_info,
            report=None,
            gemini_meta=gemini_meta,
            auto_run=True
        )

    # Übergebenes Datenpaket exakt gemäß Spezifikation
    gemini_input_data = {
        "Erfassung": "Die Erkennung erfolgte mit einem stationären Mikrofon im Freien",
        "Decoder": "Audio to Spectrum to local-AI-BirdNet-Model > running on Standard-PC",
        "GPS-Standort(Lat/Lon)": {
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "koordinaten": gps_display
        },
        "Stationsname": station_name,
        "Vogelart (deutscher Name)": species,
        "Datum": datum_str,
        "Uhrzeit (Zeitpunkt)": uhrzeit_str,
        "Konfidenz": f"{conf_val}%" if conf_val is not None else "Nicht verfügbar",
        "Probability": f"{prob_val}%" if prob_val is not None else "Nicht verfügbar",
        "SNR": f"{snr_val} dB" if snr_val is not None else "Nicht verfügbar",
        "Erkennungstyp_in_Jahresstatistik": detection_info["side_label"],
        "Astronomische_Sonnenzeiten_am_Standort": sun_info_text
    }
    if dict_status or dict_aufenthalt:
        gemini_input_data["Lokales_Woerterbuch_Metadaten"] = {
            "Status": dict_status,
            "Typische_Aufenthaltsmonate": dict_aufenthalt
        }

    prompt_text = (
        "Du bist ein erfahrener Ornithologe, Bioakustik-Experte und Gutachter für automatisierte KI-Vogelstimmenerkennung. "
        "Der Nutzer fragt hier gezielt einen Edge-Case ab, der sich nicht auf den ersten Blick eindeutig selbst bewerten lässt, "
        "und wünscht sich einen fundierten Plausibilitätsbericht in Textform, der ihn bei der eigenen Meinungsfindung unterstützt.\n\n"
        "Folgende Erkennungsdaten liegen vor:\n"
        + json.dumps(gemini_input_data, ensure_ascii=False, indent=2) + "\n\n"
        "Bitte führe einen detaillierten, sachlichen Plausibilitätscheck auf Deutsch durch und beantworte dabei zwingend folgende Aspekte:\n"
        "1. 'tageszeit_analyse': Ermittle anhand des Datums (" + str(datum_str) + "), der Uhrzeit (" + str(uhrzeit_str) + ") und des GPS-Standorts, "
        "ob zum Zeitpunkt der Aufnahme **Tag, Nacht oder Dämmerung (Morgen-/Abenddämmerung)** vorherrschte. "
        "Bewerte ausführlich, ob diese Tages-/Nachtzeit zum typischen Ruf- oder Gesangsverhalten der Vogelart '" + str(species) + "' passt "
        "(z. B. Tagaktivität, Morgen-/Abendchor, Dämmerungsaktivität, Eulenruf oder nächtlicher Zugruf / NocMig im Überflug).\n"
        "2. 'standort_habitat_analyse': Ermittle anhand der GPS-Position (Lat/Lon: " + str(gps_display) + ") und des Stationsnamens ('" + str(station_name) + "'), "
        "in welcher geografischen Region sich die Station befindet und ob dort landschaftlich eher ein Gebiet mit **viel Wald, Wasser/Gewässern, Moor/Feuchtgebieten, "
        "Offenland/Agrarflächen oder Siedlungs-/Gartenstruktur** vorherrschend ist. Gleiche dies mit den Lebensraumansprüchen (Brut-, Rast- oder Überflughabitat) "
        "und der Jahreszeit (Datum) der Vogelart ab.\n"
        "3. 'messwerte_technik_analyse': Bewerte die technischen Parameter der Aufnahmekette (stationäres Mikrofon im Freien, "
        "Decoder: Audio to Spectrum to local-AI-BirdNet-Model > running on Standard-PC) im Zusammenspiel mit den konkreten Messwerten "
        "(Konfidenz, eBird-Probability, SNR in dB). Gehe gezielt auf typische Edge-Case-Szenarien ein: "
        "Spricht die Kombination eher für einen echten Nachweis (z. B. seltener Durchzügler mit naturgemäß niedriger eBird-Probability, aber gutem Signal) "
        "oder für eine mögliche Fehlklassifikation (z. B. niedriges SNR durch Wind/Regen/Umgebungsgeräusche im Freien, Frequenzüberlagerung oder Stimmimitation "
        "durch Spötter wie Star, Eichelhäher, Sumpfrohrsänger, Gelbspötter, Singdrossel)?\n"
        "4. 'klimawandel_analyse': Untersuche fundiert zur Unterstützung der Meinungsfindung, ob und inwiefern der **Klimawandel** diesen konkreten Edge-Case "
        "begünstigen könnte. Berücksichtige dabei insbesondere: "
        "a) **Phänologische Verschiebungen** (z. B. verfrühte Rückkehr aus den Überwinterungsgebieten im Frühjahr, verzögerter Wegzug / längeres Verweilen im Spätherbst "
        "oder zunehmende Überwinterungstendenz von Kurzstreckenziehern und Teilziehern infolge milderer Winter), "
        "b) **Arealverschiebungen und Nordwärts-Ausbreitung** wärmeliebender bzw. mediterraner Arten oder veränderte Rast-/Zugrouten durch Großwetterlagen, sowie "
        "c) die **Diskrepanz zu historischen eBird-Wahrscheinlichkeiten (Probability)**, da historische Vergleichsdaten jüngste klimabedingte Phänologie- und "
        "Verbreitungsänderungen oft noch unterschätzen. Ordne klar ein, ob der Klimawandel im vorliegenden Fall für die Vogelart '" + str(species) + "' "
        "am Datum " + str(datum_str) + " (" + str(detection_info["side_label"]) + ") eine plausible biologische Erklärung liefert oder ob die Abweichung auch "
        "unter Berücksichtigung klimatischer Trends ungewöhnlich bleibt.\n"
        "5. 'fazit_meinungsfindung': Gib eine ausgewogene, klar verständliche Zusammenfassung zur Unterstützung der Meinungsfindung des Nutzers unter "
        "Einbeziehung von Tageszeit, Habitat, Messwerten und möglichen Klimawandel-Effekten "
        "(inklusive konkreter Tipps, worauf der Nutzer beim Anhören der WAV-Aufnahme bzw. Prüfen des Spektrogramms achten sollte).\n"
        "6. 'kurzurteil': Ein prägnanter Satz als Überschrift für das Gesamtergebnis.\n"
        "7. 'plausibilitaet_stufe': Exakt einer der Werte 'hoch' (sehr plausibel / gut nachvollziehbar), 'mittel' (denkbarer Edge-Case / Überprüfung empfohlen) "
        "oder 'gering' (eher unwahrscheinlich / hoher Verdacht auf Verwechslung oder Störgeräusch)."
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={gemini_api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "temperature": 0.3,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "kurzurteil": {"type": "STRING"},
                    "plausibilitaet_stufe": {"type": "STRING"},
                    "tageszeit_analyse": {"type": "STRING"},
                    "standort_habitat_analyse": {"type": "STRING"},
                    "messwerte_technik_analyse": {"type": "STRING"},
                    "klimawandel_analyse": {"type": "STRING"},
                    "fazit_meinungsfindung": {"type": "STRING"}
                },
                "required": [
                    "kurzurteil",
                    "plausibilitaet_stufe",
                    "tageszeit_analyse",
                    "standort_habitat_analyse",
                    "messwerte_technik_analyse",
                    "klimawandel_analyse",
                    "fazit_meinungsfindung"
                ]
            }
        }
    }

    report_data = None
    try:
        resp = requests.post(url, json=payload, timeout=30)
        if resp.status_code == 200:
            resp_json = resp.json()
            raw_text = (
                resp_json.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "{}")
            )
            report_data = json.loads(raw_text)
            stufe = (report_data.get("plausibilitaet_stufe") or "mittel").strip().lower()
            if stufe not in ("hoch", "mittel", "gering"):
                report_data["plausibilitaet_stufe"] = "mittel"
            else:
                report_data["plausibilitaet_stufe"] = stufe
            updated_str = datetime.datetime.now().strftime("%H:%M:%S")
            _gemini_plausibility_cache[cache_key] = {
                "ts": now_ts,
                "updated_at": updated_str,
                "data": report_data
            }
            gemini_meta["updated_at"] = updated_str
            gemini_meta["from_cache"] = False
            gemini_meta["report_loaded"] = True
        else:
            try:
                err_detail = resp.json().get("error", {}).get("message", resp.text[:200])
            except Exception:
                err_detail = resp.text[:200]
            raise Exception(f"HTTP {resp.status_code}: {err_detail}")
    except Exception as e:
        gemini_meta["error"] = f"Fehler bei der Gemini-Abfrage: {e}"
        if cached_entry:
            report_data = cached_entry["data"]
            gemini_meta["updated_at"] = cached_entry["updated_at"] + " (Cache nach Fehler)"
            gemini_meta["from_cache"] = True
            gemini_meta["report_loaded"] = True

    return render_template(
        'plausibility_check.html',
        info=detection_info,
        report=report_data,
        gemini_meta=gemini_meta,
        auto_run=False
    )

@app.route('/api/settings/save', methods=['POST'])
def api_save_settings():
    data = request.json
    if "birdweather_id" in data:
        bw_id = data.get("birdweather_id", "")
        if bw_id != "****":
            save_birdweather_setting("birdweather_id", bw_id)
    if "birdweather_active" in data:
        save_birdweather_setting("birdweather_active", bool(data.get("birdweather_active", False)))
    
    if "pushover_active" in data:
        save_pushover_setting("pushover_active", bool(data.get("pushover_active", False)))
    if "pushover_user_key" in data:
        po_uk = data.get("pushover_user_key", "")
        if po_uk != "****":
            save_pushover_setting("pushover_user_key", po_uk)
    if "pushover_api_token" in data:
        po_at = data.get("pushover_api_token", "")
        if po_at != "****":
            save_pushover_setting("pushover_api_token", po_at)
    if "pushover_birds" in data:
        save_pushover_setting("pushover_birds", data.get("pushover_birds", ""))
    if "pushover_cooldown" in data:
        save_pushover_setting("pushover_cooldown", int(data.get("pushover_cooldown", 300)))

    if "gemini_active" in data:
        save_gemini_setting("gemini_active", bool(data.get("gemini_active", False)))
    if "gemini_api_key" in data:
        gm_key = data.get("gemini_api_key", "").strip()
        if gm_key != "****":
            save_gemini_setting("gemini_api_key", gm_key)
    if "gemini_model" in data:
        save_gemini_setting("gemini_model", data.get("gemini_model", "gemini-2.5-flash"))
    if "gemini_use_weather" in data:
        save_gemini_setting("gemini_use_weather", bool(data.get("gemini_use_weather", True)))
    if "gemini_cache_minutes" in data:
        try:
            save_gemini_setting("gemini_cache_minutes", max(1, int(data.get("gemini_cache_minutes", 60))))
        except Exception:
            save_gemini_setting("gemini_cache_minutes", 60)
    _gemini_prediction_cache.clear()
    _gemini_plausibility_cache.clear()
    save_setting("threshold", data.get("threshold", 30))
    save_setting("occurrence_threshold", float(data.get("occurrence_threshold", 0.03)))
    if "auto_season_lowering" in data:
        save_setting("auto_season_lowering", bool(data.get("auto_season_lowering", False)))
    save_setting("min_snr", data.get("min_snr", 0.0))
    save_setting("gps_lat", data.get("gps_lat"))
    save_setting("gps_lon", data.get("gps_lon"))
    save_setting("radar_zoom", data.get("radar_zoom", 1.0))
    save_setting("radar_max_birds", data.get("radar_max_birds", 10))
    save_setting("radar_time_range", data.get("radar_time_range", 24))
    save_setting("radar_snr_max", data.get("radar_snr_max", 20.0))
    raw_ref_dist = data.get("radar_snr_max_distance", 1.9)
    try:
        if isinstance(raw_ref_dist, str):
            raw_ref_dist = raw_ref_dist.replace(",", ".").strip()
        ref_dist_val = float(raw_ref_dist)
        if not math.isfinite(ref_dist_val) or ref_dist_val <= 0:
            ref_dist_val = 1.9
    except (ValueError, TypeError):
        ref_dist_val = 1.9
    save_setting("radar_snr_max_distance", ref_dist_val)
    raw_air_abs = data.get("radar_air_absorption", 7.0)
    try:
        if isinstance(raw_air_abs, str):
            raw_air_abs = raw_air_abs.replace(",", ".").strip()
        air_abs_val = float(raw_air_abs) if raw_air_abs is not None else 7.0
        if not math.isfinite(air_abs_val) or air_abs_val < 0.0:
            air_abs_val = 7.0
    except (ValueError, TypeError):
        air_abs_val = 7.0
    save_setting("radar_air_absorption", air_abs_val)
    save_setting("radar_snr_min", data.get("radar_snr_min", 5.0))
    if "radar_distance_species" in data:
        save_setting("radar_distance_species", sanitize_radar_distance_species(data.get("radar_distance_species", "")))
    raw_barchart_max = data.get("barchart_max_calls_weekly", 3000)
    if isinstance(raw_barchart_max, str) and raw_barchart_max.strip().lower() == "auto":
        save_setting("barchart_max_calls_weekly", "auto")
    else:
        try:
            val_int = int(raw_barchart_max)
            save_setting("barchart_max_calls_weekly", val_int if val_int > 0 else 3000)
        except (ValueError, TypeError):
            save_setting("barchart_max_calls_weekly", 3000)
    if "device_hostname" in data:
        save_setting("device_hostname", data.get("device_hostname", "bird-ai-sound-classifier"))
    if "station_name" in data:
        save_setting("station_name", data.get("station_name", ""))
    if "mic_index" in data:
        save_setting("mic_index", data.get("mic_index", -1))
    if "archive_species" in data:
        save_setting("archive_species", data.get("archive_species", ""))
    if "max_archive_files" in data:
        save_setting("max_archive_files", int(data.get("max_archive_files", 0)))
    if "alarm_active" in data:
        save_setting("alarm_active", bool(data.get("alarm_active", False)))
    if "click_sound_active" in data:
        save_setting("click_sound_active", bool(data.get("click_sound_active", False)))
    if "highpass_active" in data:
        save_setting("highpass_active", bool(data.get("highpass_active", False)))
    if "highpass_freq" in data:
        save_setting("highpass_freq", int(data.get("highpass_freq", 1000)))
    if "lowpass_active" in data:
        save_setting("lowpass_active", bool(data.get("lowpass_active", False)))
    if "lowpass_freq" in data:
        save_setting("lowpass_freq", int(data.get("lowpass_freq", 12000)))
    if "nr_active" in data:
        save_setting("nr_active", bool(data.get("nr_active", False)))
    if "nr_quality" in data:
        save_setting("nr_quality", str(data.get("nr_quality", "Medium")))
    if "log_blocklist" in data:
        save_setting("log_blocklist", bool(data.get("log_blocklist", True)))
    if "log_blocklist_prob_switch" in data:
        save_setting("log_blocklist_prob_switch", bool(data.get("log_blocklist_prob_switch", False)))
    if "log_blocklist_pushover" in data:
        save_setting("log_blocklist_pushover", bool(data.get("log_blocklist_pushover", False)))
    if "auto_app_update" in data:
        save_setting("auto_app_update", bool(data.get("auto_app_update", True)))
    if "spectrogram_enabled" in data:
        save_setting("spectrogram_enabled", bool(data.get("spectrogram_enabled", True)))
    if "settings_password" in data:
        save_setting("settings_password", str(data.get("settings_password", "")))
    if "birdweather_regions" in data:
        save_setting("birdweather_regions", normalize_birdweather_regions(data.get("birdweather_regions")))
    if "birdweather_query_period" in data:
        save_setting("birdweather_query_period", str(data.get("birdweather_query_period", "1_day")))
    if "birdweather_query_station_type" in data:
        save_setting("birdweather_query_station_type", str(data.get("birdweather_query_station_type", "all")))
    prev_model_pref = str(load_settings().get("preferred_birdnet_model", "auto")).strip().lower()
    if "preferred_birdnet_model" in data:
        new_pref = str(data.get("preferred_birdnet_model", "auto")).strip().lower()
        if new_pref not in ("auto", "v2.4"):
            new_pref = "auto"
        save_setting("preferred_birdnet_model", new_pref)
        if new_pref != prev_model_pref:
            trigger_analyzer_reload()
            if new_pref == "auto":
                env_now = inspect_v3_environment()
                if not env_now.get("v3_ready"):
                    start_v3_auto_setup_async(reason="settings_switch")
    if "bird_dictionary" in data:
        save_dictionary(data.get("bird_dictionary", {}))
    return jsonify({"msg": "Einstellungen gespeichert!"})

@app.route('/api/birdweather/test', methods=['POST'])
def api_birdweather_test():
    data = request.json
    token = data.get("birdweather_id", "").strip()
    if token == "****":
        token = load_birdweather_settings().get("birdweather_id", "")
    if not token:
        return jsonify({"success": False, "msg": "Kein Token angegeben."})
    try:
        url = f"https://app.birdweather.com/api/v1/stations/{token}"
        r = requests.get(url, timeout=10)
        try:
            resp_data = r.json()
        except:
            resp_data = {}
        
        if r.status_code == 200 or resp_data.get("success"):
            return jsonify({"success": True, "msg": "Verbindung erfolgreich! Token ist gültig."})
        else:
            return jsonify({"success": False, "msg": f"Zugriff verweigert oder ungültiger Token. Meldung: {resp_data.get('message', 'Unbekannt')}"})
    except Exception as e:
        return jsonify({"success": False, "msg": f"Fehler bei der Verbindung: {e}"})

BIRDWEATHER_GRAPHQL_URL = "https://app.birdweather.com/graphql"
_bw_species_id_cache = {}

def parse_lat_lon_pair(coord_str):
    if not coord_str or not str(coord_str).strip():
        return None, "Keine Koordinaten angegeben"
    raw = str(coord_str).strip()
    # Falls jemand 'sw: 47.2, 5.8' eingibt, Prefix entfernen
    if ":" in raw:
        raw = raw.split(":", 1)[1].strip()
    parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 2:
        return None, f"Ungültiges Format '{coord_str}' (erwartet: 'Lat, Lon', z.B. '47.2, 5.8')"
    try:
        lat = float(parts[0])
        lon = float(parts[1])
        if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
            return None, f"Koordinaten außerhalb des gültigen Bereichs: {lat}, {lon}"
        return {"lat": lat, "lon": lon}, None
    except ValueError:
        return None, f"Koordinaten sind keine gültigen Zahlen: '{coord_str}'"

def resolve_birdweather_species(species_input_name):
    sp_clean = str(species_input_name or "").strip()
    if not sp_clean:
        return None
    cache_key = sp_clean.lower()
    if cache_key in _bw_species_id_cache:
        return _bw_species_id_cache[cache_key]

    eng_name, sci_name = resolve_eng_and_sci_name(sp_clean)
    # Auch deutsche Übersetzung ermitteln, falls der Nutzer direkt Englisch/Wissenschaftlich eingegeben hat
    de_name = sp_clean
    full_dict = load_dictionary()
    if eng_name in full_dict:
        entry = full_dict[eng_name]
        trans = entry.get("translation", "") if isinstance(entry, dict) else str(entry)
        if str(trans).strip():
            de_name = str(trans).strip()

    search_terms = []
    if sci_name:
        search_terms.append(sci_name)
    if eng_name and eng_name not in search_terms:
        search_terms.append(eng_name)
    if sp_clean not in search_terms:
        search_terms.append(sp_clean)

    gql_query = """
    query SearchSpecies($query: String, $first: Int) {
      searchSpecies(query: $query, first: $first) {
        nodes {
          id
          commonName
          scientificName
        }
      }
    }
    """

    for term in search_terms:
        try:
            resp = requests.post(
                BIRDWEATHER_GRAPHQL_URL,
                json={"query": gql_query, "variables": {"query": term, "first": 10}},
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            if resp.status_code == 200:
                rdata = resp.json()
                nodes = ((rdata.get("data") or {}).get("searchSpecies") or {}).get("nodes") or []
                if nodes:
                    best_node = None
                    # 1. Exakter wissenschaftlicher Treffer
                    if sci_name:
                        for n in nodes:
                            if str(n.get("scientificName") or "").strip().lower() == sci_name.lower():
                                best_node = n
                                break
                    # 2. Exakter englischer Treffer
                    if not best_node and eng_name:
                        for n in nodes:
                            if str(n.get("commonName") or "").strip().lower() == eng_name.lower():
                                best_node = n
                                break
                    # 3. Erster Knoten
                    if not best_node:
                        best_node = nodes[0]

                    icon_name = f"{de_name}.png"
                    icon_exists = os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "bird_icons", icon_name))
                    res_obj = {
                        "id": str(best_node["id"]),
                        "input_name": sp_clean,
                        "de_name": de_name,
                        "common_name": best_node.get("commonName") or eng_name,
                        "scientific_name": best_node.get("scientificName") or sci_name,
                        "icon": f"/static/bird_icons/{icon_name}" if icon_exists else "/static/feather.png"
                    }
                    _bw_species_id_cache[cache_key] = res_obj
                    return res_obj
        except Exception:
            pass
    return None

def parse_period_selection(period_key):
    mapping = {
        "24_hours": {"count": 24, "unit": "hour", "label": "Letzte 24 Stunden"},
        "1_day": {"count": 1, "unit": "day", "label": "Letzte 24 Stunden (1 Tag)"},
        "3_days": {"count": 3, "unit": "day", "label": "Letzte 3 Tage"},
        "7_days": {"count": 7, "unit": "day", "label": "Letzte 7 Tage"},
        "14_days": {"count": 14, "unit": "day", "label": "Letzte 14 Tage"},
        "30_days": {"count": 30, "unit": "day", "label": "Letzte 30 Tage"}
    }
    p = mapping.get(str(period_key), mapping["1_day"])
    return {"count": p["count"], "unit": p["unit"]}, p["label"]

def parse_station_type_selection(st_key):
    st_clean = str(st_key or "all").strip().lower()
    mapping = {
        "all": (None, "Alle Stationstypen"),
        "puc": (["puc"], "BirdWeather PUC"),
        "birdnetpi": (["birdnetpi"], "BirdNET-Pi / Stationär"),
        "birdnet_pi": (["birdnetpi"], "BirdNET-Pi / Stationär"),
        "mobile": (["mobile"], "Mobile (BirdWeather App)"),
        "stream_audio": (["stream_audio"], "Audio-Stream"),
        "stream_youtube": (["stream_youtube"], "YouTube-Stream")
    }
    return mapping.get(st_clean, (None, "Alle Stationstypen"))

@app.route('/api/birdweather/regions_test', methods=['POST'])
def api_birdweather_regions_test():
    data = request.json or {}
    regions = normalize_birdweather_regions(data.get("birdweather_regions"))
    active_regions = [r for r in regions if r.get("name") or r.get("sw") or r.get("ne") or r.get("species")]
    if not active_regions:
        return jsonify({"success": False, "msg": "Bitte definiere mindestens ein Gebietsobjekt für den API-Test."})

    # 1. Basis-Erreichbarkeit der BirdWeather GraphQL API prüfen
    try:
        ping_q = 'query { counts(period: {count: 1, unit: "day"}) { detections stations } }'
        r_ping = requests.post(BIRDWEATHER_GRAPHQL_URL, json={"query": ping_q}, timeout=10)
        if r_ping.status_code != 200:
            return jsonify({"success": False, "msg": f"BirdWeather GraphQL API antwortet mit HTTP {r_ping.status_code}."})
    except Exception as e:
        return jsonify({"success": False, "msg": f"BirdWeather API nicht erreichbar: {e}"})

    # 2. Alle aktiven Gebietsobjekte validieren (Koordinaten & Vogelarten-Auflösung)
    report_lines = []
    has_errors = False
    valid_count = 0

    for idx, reg in enumerate(regions, start=1):
        name = reg.get("name", "").strip()
        sw_str = reg.get("sw", "").strip()
        ne_str = reg.get("ne", "").strip()
        sp_str = reg.get("species", "").strip()

        if not (name or sw_str or ne_str or sp_str):
            continue

        label = f"Gebiet {idx} ({name or 'Unbenannt'})"
        if not name:
            report_lines.append(f"❌ {label}: Gebietsname fehlt.")
            has_errors = True
            continue

        sw_coord, sw_err = parse_lat_lon_pair(sw_str)
        if sw_err:
            report_lines.append(f"❌ {label} (SW): {sw_err}")
            has_errors = True
            continue

        ne_coord, ne_err = parse_lat_lon_pair(ne_str)
        if ne_err:
            report_lines.append(f"❌ {label} (NE): {ne_err}")
            has_errors = True
            continue

        species_list = [s.strip() for s in sp_str.split(",") if s.strip()]
        if not species_list:
            report_lines.append(f"❌ {label}: Keine Vogelarten angegeben.")
            has_errors = True
            continue

        resolved_names = []
        unresolved_names = []
        for sp in species_list:
            sp_info = resolve_birdweather_species(sp)
            if sp_info:
                resolved_names.append(f"{sp_info['de_name']} ({sp_info['scientific_name']}, ID {sp_info['id']})")
            else:
                unresolved_names.append(sp)

        if unresolved_names:
            report_lines.append(f"⚠️ {label}: Art(en) nicht in BirdWeather gefunden: {', '.join(unresolved_names)}")
            has_errors = True
        else:
            valid_count += 1
            report_lines.append(
                f"✅ {label}: SW({sw_coord['lat']}, {sw_coord['lon']}) | NE({ne_coord['lat']}, {ne_coord['lon']}) | "
                f"Konfidenz >= {reg.get('confidence', 70)}% | Arten: {', '.join(resolved_names)}"
            )

    summary_msg = "BirdWeather GraphQL API ist erreichbar!\n\n" + "\n".join(report_lines)
    return jsonify({
        "success": not has_errors and valid_count > 0,
        "msg": summary_msg,
        "details": report_lines
    })

@app.route('/birdweather_stations')
def birdweather_stations_page():
    s = load_settings()
    regions = normalize_birdweather_regions(s.get("birdweather_regions"))
    period = s.get("birdweather_query_period", "1_day")
    station_type = s.get("birdweather_query_station_type", "all")
    return render_template(
        'birdweather_stations.html',
        s=s,
        regions=regions,
        selected_period=period,
        selected_station_type=station_type,
        version=APP_VERSION,
        year=VERSION_YEAR
    )

@app.route('/api/birdweather/query_regions', methods=['POST'])
def api_birdweather_query_regions():
    data = request.json or {}
    s = load_settings()
    period_key = data.get("period") or s.get("birdweather_query_period", "1_day")
    station_type_key = data.get("station_type") or s.get("birdweather_query_station_type", "all")
    raw_region_index = data.get("region_index")
    target_region_index = None
    if raw_region_index is not None and str(raw_region_index).strip() != "":
        try:
            target_region_index = int(raw_region_index)
        except (ValueError, TypeError):
            return jsonify({"success": False, "msg": "Ungültiger Gebiets-Index übergeben."})

    # Auswahl persistent in settings.json speichern
    save_setting("birdweather_query_period", str(period_key))
    save_setting("birdweather_query_station_type", str(station_type_key))

    period_obj, period_label = parse_period_selection(period_key)
    station_types_arr, station_type_label = parse_station_type_selection(station_type_key)

    regions = normalize_birdweather_regions(s.get("birdweather_regions"))

    gql_detections_query = """
    query GetRegionDetections(
      $period: InputDuration,
      $ne: InputLocation,
      $sw: InputLocation,
      $speciesIds: [ID!],
      $confidenceGt: Float,
      $stationTypes: [String!],
      $first: Int,
      $after: String
    ) {
      detections(
        period: $period,
        ne: $ne,
        sw: $sw,
        speciesIds: $speciesIds,
        confidenceGt: $confidenceGt,
        stationTypes: $stationTypes,
        first: $first,
        after: $after
      ) {
        totalCount
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          id
          timestamp
          confidence
          speciesId
          species {
            id
            commonName
            scientificName
          }
          station {
            id
            name
            type
            coords {
              lat
              lon
            }
          }
        }
      }
    }
    """

    region_results = []
    for idx, reg in enumerate(regions, start=1):
        if target_region_index is not None and idx != target_region_index:
            continue
        name = reg.get("name", "").strip()
        sw_str = reg.get("sw", "").strip()
        ne_str = reg.get("ne", "").strip()
        sp_str = reg.get("species", "").strip()
        conf_pct = int(reg.get("confidence", 70))

        # Überspringe komplett leere Gebietsobjekte
        if not (name or sw_str or ne_str or sp_str):
            continue

        reg_entry = {
            "index": idx,
            "name": name or f"Gebiet {idx}",
            "sw": sw_str,
            "ne": ne_str,
            "confidence": conf_pct,
            "configured_species": sp_str,
            "error": None,
            "warnings": [],
            "total_detections": 0,
            "total_stations": 0,
            "species_results": []
        }

        sw_coord, sw_err = parse_lat_lon_pair(sw_str)
        ne_coord, ne_err = parse_lat_lon_pair(ne_str)
        if sw_err or ne_err:
            reg_entry["error"] = sw_err or ne_err
            region_results.append(reg_entry)
            continue

        reg_entry["sw_coords"] = sw_coord
        reg_entry["ne_coords"] = ne_coord

        raw_species_list = [sp.strip() for sp in sp_str.split(",") if sp.strip()]
        if not raw_species_list:
            reg_entry["error"] = "Keine Vogelarten für dieses Gebiet konfiguriert."
            region_results.append(reg_entry)
            continue

        resolved_map = {}
        for sp_name in raw_species_list:
            sp_info = resolve_birdweather_species(sp_name)
            if sp_info:
                resolved_map[sp_info["id"]] = sp_info
            else:
                reg_entry["warnings"].append(f"Vogelart '{sp_name}' konnte bei BirdWeather nicht aufgelöst werden.")

        if not resolved_map:
            reg_entry["error"] = "Keine der angegebenen Vogelarten konnte in der BirdWeather-Datenbank gefunden werden."
            region_results.append(reg_entry)
            continue

        species_ids = list(resolved_map.keys())
        conf_float = round(max(0.0, min(1.0, conf_pct / 100.0)), 4)

        # Aggregationsstruktur pro Art vorbereiten
        species_agg = {}
        for sid, sinfo in resolved_map.items():
            species_agg[sid] = {
                "species_id": sid,
                "de_name": sinfo["de_name"],
                "common_name": sinfo["common_name"],
                "scientific_name": sinfo["scientific_name"],
                "icon": sinfo["icon"],
                "detection_count": 0,
                "stations_map": {}
            }

        # Paginierter Abruf der Detections (bis zu 5 Seiten à 100 = 500 Detections pro Gebiet)
        after_cursor = None
        max_pages = 5
        api_total_count = 0
        all_stations_set = set()

        try:
            for page_i in range(max_pages):
                variables = {
                    "period": period_obj,
                    "ne": ne_coord,
                    "sw": sw_coord,
                    "speciesIds": species_ids,
                    "confidenceGt": conf_float,
                    "first": 100,
                    "after": after_cursor
                }
                if station_types_arr:
                    variables["stationTypes"] = station_types_arr

                resp = requests.post(
                    BIRDWEATHER_GRAPHQL_URL,
                    json={"query": gql_detections_query, "variables": variables},
                    headers={"Content-Type": "application/json"},
                    timeout=15
                )
                if resp.status_code != 200:
                    reg_entry["error"] = f"BirdWeather API HTTP-Fehler {resp.status_code}"
                    break

                payload = resp.json()
                if payload.get("errors"):
                    err_msgs = "; ".join([str(e.get("message", "")) for e in payload["errors"]])
                    reg_entry["error"] = f"GraphQL Fehler: {err_msgs}"
                    break

                det_conn = (payload.get("data") or {}).get("detections") or {}
                if page_i == 0:
                    api_total_count = int(det_conn.get("totalCount") or 0)

                nodes = det_conn.get("nodes") or []
                for node in nodes:
                    sp_node = node.get("species") or {}
                    sid = str(node.get("speciesId") or sp_node.get("id") or "")
                    if sid not in species_agg:
                        # Fallback falls ID als String abweicht
                        de_fallback = sp_node.get("commonName") or "Unbekannt"
                        species_agg[sid] = {
                            "species_id": sid,
                            "de_name": de_fallback,
                            "common_name": sp_node.get("commonName") or "",
                            "scientific_name": sp_node.get("scientificName") or "",
                            "icon": "/static/feather.png",
                            "detection_count": 0,
                            "stations_map": {}
                        }

                    sp_bucket = species_agg[sid]
                    sp_bucket["detection_count"] += 1

                    st_node = node.get("station") or {}
                    st_id = str(st_node.get("id") or "").strip()
                    st_name = str(st_node.get("name") or f"Station {st_id}").strip()
                    st_type = str(st_node.get("type") or "").strip()
                    coords = st_node.get("coords") or {}
                    det_conf = float(node.get("confidence") or 0.0)
                    det_ts = str(node.get("timestamp") or "")

                    if st_id:
                        all_stations_set.add(st_id)
                    st_key = st_id or st_name
                    if st_key not in sp_bucket["stations_map"]:
                        sp_bucket["stations_map"][st_key] = {
                            "station_id": st_id,
                            "station_name": st_name,
                            "station_type": st_type,
                            "lat": coords.get("lat"),
                            "lon": coords.get("lon"),
                            "url": f"https://app.birdweather.com/stations/{st_id}" if st_id else None,
                            "count": 0,
                            "max_confidence": 0,
                            "latest_timestamp": ""
                        }
                    st_entry = sp_bucket["stations_map"][st_key]
                    st_entry["count"] += 1
                    conf_pct_node = int(round(det_conf * 100))
                    if conf_pct_node > st_entry["max_confidence"]:
                        st_entry["max_confidence"] = conf_pct_node
                    if det_ts and (not st_entry["latest_timestamp"] or det_ts > st_entry["latest_timestamp"]):
                        st_entry["latest_timestamp"] = det_ts

                page_info = det_conn.get("pageInfo") or {}
                if page_info.get("hasNextPage") and page_info.get("endCursor"):
                    after_cursor = page_info.get("endCursor")
                else:
                    break
        except Exception as e:
            reg_entry["error"] = f"Abfragefehler: {e}"

        # Ergebnisse pro Vogelart aufbereiten
        total_counted = 0
        for sid, sp_bucket in species_agg.items():
            stations_list = sorted(
                sp_bucket["stations_map"].values(),
                key=lambda x: (x["count"], x["latest_timestamp"]),
                reverse=True
            )
            total_counted += sp_bucket["detection_count"]
            reg_entry["species_results"].append({
                "species_id": sp_bucket["species_id"],
                "de_name": sp_bucket["de_name"],
                "common_name": sp_bucket["common_name"],
                "scientific_name": sp_bucket["scientific_name"],
                "icon": sp_bucket["icon"],
                "detection_count": sp_bucket["detection_count"],
                "station_count": len(stations_list),
                "stations": stations_list
            })

        reg_entry["total_detections"] = max(api_total_count, total_counted)
        reg_entry["total_stations"] = len(all_stations_set)
        if api_total_count > total_counted:
            reg_entry["warnings"].append(
                f"Hinweis: Insgesamt {api_total_count} Erkennungen im Gebiet vorhanden; es wurden die neuesten {total_counted} Detail-Erkennungen ausgewertet."
            )
        region_results.append(reg_entry)

    return jsonify({
        "success": True,
        "queried_at": datetime.datetime.now().strftime("%d.%m.%Y %H:%M:%S"),
        "period_key": period_key,
        "period_label": period_label,
        "station_type_key": station_type_key,
        "station_type_label": station_type_label,
        "regions": region_results
    })

def send_pushover_message(app_token, user_key, message, title=None):
    if not app_token or not user_key:
        return
    url = "https://api.pushover.net/1/messages.json"
    payload = {
        "token": app_token,
        "user": user_key,
        "message": message,
    }
    if title:
        payload["title"] = title
    try:
        requests.post(url, data=payload, timeout=10)
    except Exception as e:
        update_log(f"Fehler beim Senden der Pushover-Nachricht: {e}")

pushover_last_sent = {}

MAX_RADAR_ESTIMATED_DISTANCE_M = 3000.0

def calculate_distance(snr, max_snr, reference_distance, air_absorption_db_per_km=7.0):
    try:
        snr_val = float(snr)
        max_snr_val = float(max_snr)
        ref_dist_val = float(reference_distance)
        if not math.isfinite(ref_dist_val) or ref_dist_val <= 0:
            ref_dist_val = 1.9
        if not math.isfinite(snr_val) or not math.isfinite(max_snr_val):
            return None

        try:
            alpha = float(air_absorption_db_per_km) if air_absorption_db_per_km is not None else 7.0
            if not math.isfinite(alpha) or alpha < 0.0:
                alpha = 7.0
        except (ValueError, TypeError):
            alpha = 7.0

        delta_l = max_snr_val - snr_val

        # Ohne Luftabsorption (alpha == 0): Exakt bisherige Kugelwellen-Formel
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

        def loss_at(d):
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
                if math.isfinite(spherical_lo) and min_d < spherical_lo < hi and loss_at(spherical_lo) <= delta_l:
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

def check_species_match(species, rules_str, is_new_species=False, allow_wildcards=True):
    if not rules_str:
        return False, None
        
    rules = [r.strip().lower() for r in rules_str.split(',') if r.strip()]
    
    includes = []
    excludes = []
    
    for r in rules:
        if r.startswith('-'):
            ex_tok = r[1:].strip()
            if not allow_wildcards and ex_tok in ("alle", "neu"):
                continue
            excludes.append(ex_tok)
        else:
            if not allow_wildcards and r in ("alle", "neu"):
                continue
            includes.append(r)
            
    species_lower = species.lower()
    
    # Check exclusions first.
    for ex in excludes:
        if ex in species_lower:
            return False, None
            
    # Check inclusions.
    if not includes:
        return False, None
        
    for inc in includes:
        if allow_wildcards and inc == "alle":
            return True, species_lower
        elif allow_wildcards and inc == "neu" and is_new_species:
            return True, species_lower
        elif inc.startswith('*'):
            group_name = inc[1:]
            if group_name in species_lower:
                return True, inc
        elif inc != "neu" and inc != "alle":
            if inc in species_lower:
                return True, species_lower
                
    return False, None

def check_and_send_pushover(species, confidence, is_new_species=False):
    po = load_pushover_settings()
    if not po.get('pushover_active', False):
        return
    
    birds_str = po.get('pushover_birds', '')
    if not birds_str:
        return
    
    match_found, match_key = check_species_match(species, birds_str, is_new_species)
    is_neu_match = False
    
    # For pushover notification title ("Neuer Vogel in DB" if it was because of "neu" rule)
    if match_found:
        rules = [r.strip().lower() for r in birds_str.split(',') if r.strip()]
        if "neu" in rules and is_new_species:
            is_neu_match = True

    if match_found:
        cooldown = int(po.get('pushover_cooldown', 300))
        current_time = time.time()
        block_key = match_key if match_key else species.lower()
        
        if cooldown > 0:
            last_sent = pushover_last_sent.get(block_key, 0)
            if current_time - last_sent < cooldown:
                return # Blocked by cooldown
                
        pushover_last_sent[block_key] = current_time

        if is_neu_match:
            title = f"Neuer Vogel in DB: {species}"
            message = f"Die KI hat einen neuen Vogel erkannt: {species} mit einer Konfidenz von {confidence*100:.1f}%!"
        else:
            title = f"Seltener Vogel erkannt: {species}"
            message = f"Die KI hat einen {species} mit einer Konfidenz von {confidence*100:.1f}% erkannt!"
            
        # Senden
        app_token = po.get('pushover_api_token', '')
        user_key = po.get('pushover_user_key', '')
        send_pushover_message(app_token, user_key, message, title)

def check_and_send_blocklist_pushover(species, confidence):
    po = load_pushover_settings()
    app_token = po.get('pushover_api_token', '').strip()
    user_key = po.get('pushover_user_key', '').strip()
    if not app_token or not user_key:
        return

    cooldown = int(po.get('pushover_cooldown', 300))
    current_time = time.time()
    block_key = f"blocklist_{species.lower()}"

    if cooldown > 0:
        last_sent = pushover_last_sent.get(block_key, 0)
        if current_time - last_sent < cooldown:
            return  # Blocked by cooldown

    pushover_last_sent[block_key] = current_time

    title = f"Blocklist: {species}"
    message = f"Blocklist: Die KI hat eine {species} mit einer Konfidenz von {confidence*100:.0f}% erkannt"
    send_pushover_message(app_token, user_key, message, title)

@app.route('/api/pushover/test', methods=['POST'])
def api_pushover_test():
    data = request.json
    app_token = data.get("pushover_api_token", "").strip()
    if app_token == "****":
        app_token = load_pushover_settings().get("pushover_api_token", "")
    user_key = data.get("pushover_user_key", "").strip()
    if user_key == "****":
        user_key = load_pushover_settings().get("pushover_user_key", "")
    if not app_token or not user_key:
        return jsonify({"success": False, "msg": "API Token oder User Key fehlen."})
    
    url = "https://api.pushover.net/1/messages.json"
    payload = {
        "token": app_token,
        "user": user_key,
        "message": "Dies ist eine Testnachricht von deinem Bird AI Sound Classifier!",
        "title": "Test Erfolgreich!"
    }
    try:
        r = requests.post(url, data=payload, timeout=10)
        resp_data = r.json()
        if r.status_code == 200 and resp_data.get("status") == 1:
            return jsonify({"success": True, "msg": "Testnachricht erfolgreich gesendet!"})
        else:
            err_msg = ", ".join(resp_data.get("errors", ["Unbekannter Fehler"]))
            return jsonify({"success": False, "msg": f"Fehler von Pushover: {err_msg}"})
    except Exception as e:
        return jsonify({"success": False, "msg": f"Fehler bei der Verbindung: {e}"})

@app.route('/api/gemini/test', methods=['POST'])
def api_gemini_test():
    data = request.json or {}
    api_key = data.get("gemini_api_key", "").strip()
    model = data.get("gemini_model", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    if api_key == "****":
        api_key = load_gemini_settings().get("gemini_api_key", "").strip()
    if not api_key:
        return jsonify({"success": False, "msg": "Bitte zuerst einen Gemini API Key eintragen."})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": "Antworte nur mit dem Wort: Bereit"}]}],
        "generationConfig": {"maxOutputTokens": 20}
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code == 200:
            return jsonify({"success": True, "msg": f"Verbindung erfolgreich! API-Key und Modell ({model}) sind einsatzbereit."})
        else:
            try:
                err_msg = r.json().get("error", {}).get("message", r.text[:200])
            except Exception:
                err_msg = r.text[:200]
            return jsonify({"success": False, "msg": f"Fehler von Gemini API (HTTP {r.status_code}): {err_msg}"})
    except Exception as e:
        return jsonify({"success": False, "msg": f"Netzwerkfehler bei der Verbindung zu Gemini: {e}"})

@app.route('/api/control/apply_dictionary', methods=['POST'])
def api_control_apply_dictionary():
    bird_dict = get_bird_dictionary()
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    updated_count = 0
    renamed_files_count = 0
    try:
        archive_dir = os.path.join(AUDIO_DIR, "archive")
        if os.path.exists(archive_dir):
            archive_files = os.listdir(archive_dir)
        else:
            archive_files = []

        highscore_dir = os.path.join(archive_dir, "highscore")
        if os.path.exists(highscore_dir):
            highscore_files = os.listdir(highscore_dir)
        else:
            highscore_files = []

        latest_dir = os.path.join(AUDIO_DIR, "latest")
        for eng, trans in bird_dict.items():
            if eng != trans and trans.strip():
                # DB Update
                c.execute("UPDATE detections SET species = ? WHERE species = ?", (trans, eng))
                updated_count += c.rowcount
                
                # Archive Renaming
                safe_eng = eng.replace(" ", "_").replace("/", "_")
                safe_trans = trans.replace(" ", "_").replace("/", "_")
                prefix = f"{safe_eng}_"
                new_prefix = f"{safe_trans}_"
                
                for f in archive_files:
                    if f.startswith(prefix) and f.endswith(".wav"):
                        old_path = os.path.join(archive_dir, f)
                        new_name = f.replace(prefix, new_prefix, 1)
                        new_path = os.path.join(archive_dir, new_name)
                        try:
                            os.rename(old_path, new_path)
                            renamed_files_count += 1
                        except Exception as e:
                            print(f"Fehler beim Umbenennen von {f}: {e}")

                for f in highscore_files:
                    if f.startswith(prefix) and f.endswith(".wav"):
                        old_path = os.path.join(highscore_dir, f)
                        new_name = f.replace(prefix, new_prefix, 1)
                        new_path = os.path.join(highscore_dir, new_name)
                        try:
                            os.rename(old_path, new_path)
                            renamed_files_count += 1
                        except Exception as e:
                            print(f"Fehler beim Umbenennen von Highscore {f}: {e}")

                if os.path.exists(latest_dir):
                    old_latest = os.path.join(latest_dir, f"{safe_eng}.wav")
                    new_latest = os.path.join(latest_dir, f"{safe_trans}.wav")
                    if os.path.exists(old_latest):
                        try:
                            os.replace(old_latest, new_latest)
                        except Exception:
                            pass
                            
        # Re-list files if needed for subsequent operations, but not strictly necessary here.
        conn.commit()
    except Exception as e:
        conn.rollback()
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()
    return jsonify({"msg": f"Wörterbuch angewendet. {updated_count} DB-Einträge und {renamed_files_count} Dateien aktualisiert."})

@app.route('/api/control/delete_single_occurrences', methods=['POST'])
def api_control_delete_single_occurrences():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    deleted_count = 0
    deleted_files = 0
    try:
        c.execute("""
            SELECT species, timestamp FROM detections 
            WHERE species IN (
                SELECT species FROM detections 
                GROUP BY species 
                HAVING COUNT(*) = 1
            )
        """)
        rows = c.fetchall()

        c.execute("""
            DELETE FROM detections 
            WHERE species IN (
                SELECT species FROM detections 
                GROUP BY species 
                HAVING COUNT(*) = 1
            )
        """)
        deleted_count = c.rowcount
        conn.commit()

        archive_dir = os.path.join(AUDIO_DIR, "archive")
        highscore_dir = os.path.join(archive_dir, "highscore")
        latest_dir = os.path.join(AUDIO_DIR, "latest")
        for species, ts in rows:
            safe_species = species.replace(" ", "_").replace("/", "_")
            prefix = f"{safe_species}_"
            if os.path.exists(archive_dir):
                for filename in os.listdir(archive_dir):
                    if filename.startswith(prefix) and filename.endswith(".wav"):
                        filepath = os.path.join(archive_dir, filename)
                        if os.path.isfile(filepath):
                            try:
                                os.remove(filepath)
                                deleted_files += 1
                            except:
                                pass
            if os.path.exists(highscore_dir):
                for filename in os.listdir(highscore_dir):
                    if filename.startswith(prefix) and filename.endswith(".wav"):
                        filepath = os.path.join(highscore_dir, filename)
                        if os.path.isfile(filepath):
                            try:
                                os.remove(filepath)
                                deleted_files += 1
                            except:
                                pass
            if os.path.exists(latest_dir):
                latest_fp = os.path.join(latest_dir, f"{safe_species}.wav")
                if os.path.exists(latest_fp):
                    try:
                        os.remove(latest_fp)
                    except:
                        pass

    except Exception as e:
        conn.rollback()
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()
    return jsonify({"msg": f"{deleted_count} einzelne Vogelarten und {deleted_files} Dateien wurden gelöscht."})

@app.route('/api/control/bulk_delete_species', methods=['POST'])
def api_control_bulk_delete_species():
    data = request.json
    species = data.get("species")
    if not species:
        return jsonify({"error": "Keine Vogelart angegeben."}), 400
        
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    deleted_count = 0
    deleted_files = 0
    try:
        c.execute("SELECT timestamp FROM detections WHERE species = ?", (species,))
        rows = c.fetchall()

        c.execute("DELETE FROM detections WHERE species = ?", (species,))
        deleted_count = c.rowcount
        conn.commit()

        safe_species = species.replace(" ", "_").replace("/", "_")
        prefix = f"{safe_species}_"
        archive_dir = os.path.join(AUDIO_DIR, "archive")
        if os.path.exists(archive_dir):
            for filename in os.listdir(archive_dir):
                if filename.startswith(prefix) and filename.endswith(".wav"):
                    filepath = os.path.join(archive_dir, filename)
                    if os.path.isfile(filepath):
                        try:
                            os.remove(filepath)
                            deleted_files += 1
                        except:
                            pass

        highscore_dir = os.path.join(archive_dir, "highscore")
        if os.path.exists(highscore_dir):
            for filename in os.listdir(highscore_dir):
                if filename.startswith(prefix) and filename.endswith(".wav"):
                    filepath = os.path.join(highscore_dir, filename)
                    if os.path.isfile(filepath):
                        try:
                            os.remove(filepath)
                            deleted_files += 1
                        except:
                            pass

        latest_fp = os.path.join(AUDIO_DIR, "latest", f"{safe_species}.wav")
        if os.path.exists(latest_fp):
            try:
                os.remove(latest_fp)
            except:
                pass

    except Exception as e:
        conn.rollback()
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()
    return jsonify({"success": True, "msg": f"{deleted_count} Einträge und {deleted_files} Dateien für '{species}' wurden gelöscht."})

@app.route('/api/control/bulk_rename_species', methods=['POST'])
def api_control_bulk_rename_species():
    data = request.json
    old_species = data.get("old_species")
    new_species = data.get("new_species")
    if not old_species or not new_species:
        return jsonify({"error": "Vogelarten nicht vollständig angegeben."}), 400
        
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    updated_count = 0
    renamed_files = 0
    try:
        c.execute("SELECT timestamp FROM detections WHERE species = ?", (old_species,))
        rows = c.fetchall()

        c.execute("UPDATE detections SET species = ? WHERE species = ?", (new_species, old_species))
        updated_count = c.rowcount
        conn.commit()

        safe_old_species = old_species.replace(" ", "_").replace("/", "_")
        safe_new_species = new_species.replace(" ", "_").replace("/", "_")
        archive_dir = os.path.join(AUDIO_DIR, "archive")

        if os.path.exists(archive_dir):
            for filename in os.listdir(archive_dir):
                if filename.startswith(safe_old_species + "_") and filename.endswith(".wav"):
                    old_filepath = os.path.join(archive_dir, filename)
                    if os.path.isfile(old_filepath):
                        new_filename = filename.replace(safe_old_species + "_", safe_new_species + "_", 1)
                        new_filepath = os.path.join(archive_dir, new_filename)
                        try:
                            os.rename(old_filepath, new_filepath)
                            renamed_files += 1
                        except Exception as fe:
                            print(f"Failed to rename {filename}: {fe}")

        highscore_dir = os.path.join(archive_dir, "highscore")
        if os.path.exists(highscore_dir):
            for filename in os.listdir(highscore_dir):
                if filename.startswith(safe_old_species + "_") and filename.endswith(".wav"):
                    old_filepath = os.path.join(highscore_dir, filename)
                    if os.path.isfile(old_filepath):
                        new_filename = filename.replace(safe_old_species + "_", safe_new_species + "_", 1)
                        new_filepath = os.path.join(highscore_dir, new_filename)
                        try:
                            os.rename(old_filepath, new_filepath)
                            renamed_files += 1
                        except Exception as fe:
                            print(f"Failed to rename highscore {filename}: {fe}")

        latest_dir = os.path.join(AUDIO_DIR, "latest")
        if os.path.exists(latest_dir):
            old_latest = os.path.join(latest_dir, f"{safe_old_species}.wav")
            new_latest = os.path.join(latest_dir, f"{safe_new_species}.wav")
            if os.path.exists(old_latest):
                try:
                    os.replace(old_latest, new_latest)
                except Exception:
                    pass
        _apply_live_radar_event({"action": "clear_species", "species": old_species})

    except Exception as e:
        conn.rollback()
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()
    return jsonify({"success": True, "msg": f"{updated_count} Einträge und {renamed_files} Dateien wurden von '{old_species}' in '{new_species}' umbenannt."})

@app.route('/api/model_labels')
def api_model_labels():
    try:
        catalog = load_v3_aves_catalog()
        return jsonify({
            "labels": catalog["api_labels_list"],
            "labels_de": catalog["api_labels_de"]
        })
    except FileNotFoundError:
        return jsonify({"error": "Label-Datei nicht gefunden."}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/status')
def api_status():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM detections")
    total_count = c.fetchone()[0]
    
    # Heute
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    c.execute("SELECT COUNT(*) FROM detections WHERE timestamp LIKE ?", (f"{today}%",))
    today_count = c.fetchone()[0]
    
    conn.close()

    uptime_seconds = int(time.time() - START_TIME)
    days = uptime_seconds // 86400
    hours = (uptime_seconds % 86400) // 3600
    uptime_str = f"{days}d {hours}h"

    rt_status = read_model_runtime_status()
    return jsonify({
        "status": "Online (Mikrofon aktiv)" if (monitor_running_event.is_set() if monitor_running_event else False) else "Offline (Gestoppt)",
        "total_detections": total_count,
        "today_detections": today_count,
        "effective_occurrence_threshold": get_effective_occurrence_threshold(),
        "uptime": uptime_str,
        "active_model": rt_status.get("active_model", BIRDNET_MODEL_VERSION),
        "model_fallback_active": bool(rt_status.get("fallback_active", False))
    })

@app.route('/api/model/environment_status')
def api_model_environment_status():
    try:
        return jsonify({"success": True, **inspect_v3_environment()})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/model/auto_setup', methods=['POST'])
def api_model_auto_setup():
    s = load_settings()
    if s.get('settings_password', '') == 'admin' and not session.get('authenticated'):
        return jsonify({'success': False, 'msg': 'Nicht authentifiziert.'}), 401
    started, msg = start_v3_auto_setup_async(reason="manual", force_switch_to_auto=True)
    return jsonify({"success": True, "started": started, "msg": msg})

@app.route('/api/check_model_update')
def check_model_update():
    current_version = read_model_runtime_status().get("active_model", BIRDNET_MODEL_VERSION)
    try:
        import urllib.request
        import re
        req = urllib.request.Request(
            'https://api.github.com/repos/birdnet-team/BirdNET-Analyzer/releases/latest',
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())
            latest_version = data.get('tag_name', '')
            html_url = data.get('html_url', 'https://github.com/birdnet-team/BirdNET-Analyzer/releases')

            def _ver_tuple(v_str):
                nums = re.findall(r'\d+', str(v_str).split('-')[0])
                parts = [int(x) for x in nums[:3]]
                while len(parts) < 3:
                    parts.append(0)
                return tuple(parts)

            cur_t = _ver_tuple(current_version)
            lat_t = _ver_tuple(latest_version)
            is_newer = bool(latest_version) and (lat_t > cur_t)

            return jsonify({
                "success": True,
                "current_version": current_version,
                "latest_version": latest_version,
                "is_newer": is_newer,
                "download_url": html_url
            })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

def _check_github_app_update_internal():
    current_version = APP_VERSION
    try:
        import urllib.request
        import json
        req = urllib.request.Request(
            'https://api.github.com/repos/mobifu1/birds_ai_sound_classifier/tags',
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
            if not data:
                return {
                    "success": False,
                    "current_version": current_version,
                    "error": "Keine Tags/Versionen auf GitHub gefunden."
                }
                
            latest_version = data[0].get('name', '')
            html_url = f"https://github.com/mobifu1/birds_ai_sound_classifier/releases/tag/{latest_version}"
            
            cur_norm = current_version.lower().replace('v', '').split('-')[0].strip()
            lat_norm = latest_version.lower().replace('v', '').split('-')[0].strip()
            
            is_newer = False
            if lat_norm and cur_norm:
                try:
                    lat_parts = [int(x) for x in lat_norm.split('.')]
                    cur_parts = [int(x) for x in cur_norm.split('.')]
                    
                    # Pad lists if lengths differ
                    while len(lat_parts) < max(len(lat_parts), len(cur_parts)): lat_parts.append(0)
                    while len(cur_parts) < max(len(lat_parts), len(cur_parts)): cur_parts.append(0)
                        
                    for l, c in zip(lat_parts, cur_parts):
                        if l > c:
                            is_newer = True
                            break
                        elif l < c:
                            is_newer = False
                            break
                    else:
                        if '-' in current_version and '-' not in latest_version:
                            is_newer = True
                        elif current_version.lower().strip() != latest_version.lower().strip() and latest_version.lower().strip() > current_version.lower().strip():
                            is_newer = True
                except ValueError:
                    # Fallback
                    if lat_norm != cur_norm and lat_norm > cur_norm:
                        is_newer = True
                
            return {
                "success": True,
                "current_version": current_version,
                "latest_version": latest_version,
                "is_newer": is_newer,
                "download_url": html_url
            }
    except Exception as e:
        return {
            "success": False,
            "current_version": current_version,
            "error": str(e)
        }


@app.route('/api/check_app_update')
def check_app_update():
    return jsonify(_check_github_app_update_internal())


def _create_db_backup_internal():
    try:
        import shutil
        base_dir = os.path.dirname(os.path.abspath(__file__))
        backup_dir = "backup_db"
        abs_backup_dir = os.path.join(base_dir, backup_dir)
        os.makedirs(abs_backup_dir, exist_ok=True)
        filename = f"birds_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
        rel_backup_file = os.path.join(backup_dir, filename)
        abs_backup_file = os.path.join(abs_backup_dir, filename)
        abs_db_file = DB_FILE if os.path.isabs(DB_FILE) else os.path.join(base_dir, DB_FILE)
        if os.path.exists(abs_db_file):
            shutil.copy2(abs_db_file, abs_backup_file)
            update_log(f"DB-Backup erstellt: {rel_backup_file}")
            return {"success": True, "backup_file": rel_backup_file, "msg": f"Backup erstellt: {rel_backup_file}"}
        else:
            return {"success": False, "backup_file": None, "msg": f"Fehler beim Backup: {DB_FILE} nicht gefunden."}
    except Exception as e:
        return {"success": False, "backup_file": None, "msg": f"Fehler beim Backup: {e}"}


def _get_pythonw_exe():
    """Ermittelt zuverlässig den Pfad zu 'pythonw.exe' für den fensterlosen Start von .pyw-Skripten."""
    import sys
    import shutil
    candidates = []
    if sys.executable:
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        candidates.append(os.path.join(exe_dir, "pythonw.exe"))
    for prefix in (getattr(sys, "prefix", None), getattr(sys, "base_prefix", None)):
        if prefix:
            candidates.append(os.path.join(os.path.abspath(prefix), "pythonw.exe"))
            candidates.append(os.path.join(os.path.abspath(prefix), "Scripts", "pythonw.exe"))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    found = shutil.which("pythonw.exe") or shutil.which("pythonw")
    if found:
        return found
    return sys.executable or "pythonw.exe"


def _start_or_restart_monitor_pyw(base_dir=None, force_restart=True):
    """Startet 'autostart_monitor.pyw' (App3).
    Wenn force_restart=True (nach einem Update), werden evtl. laufende Instanzen von
    'autostart_monitor.pyw' / 'autostart_monitor.py' zuerst beendet und anschließend mit dem
    neuen Code frisch gestartet.
    Wenn force_restart=False (beim Anwendungsstart), wird geprüft, ob noch die alte
    'autostart_monitor.exe' (App1) läuft oder im Ordner liegt; falls ja, wird 'autostart_monitor.pyw'
    gestartet, damit App3 die alte App1 beendet, löscht und die Überwachung übernimmt."""
    import subprocess
    try:
        import psutil
    except ImportError:
        psutil = None

    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))

    monitor_pyw_path = os.path.join(base_dir, "autostart_monitor.pyw")
    monitor_py_path = os.path.join(base_dir, "autostart_monitor.py")

    # Falls nach einem Update von einer älteren Version autostart_monitor.pyw / .py
    # noch nicht im Installationsordner liegen, diese automatisch von GitHub nachladen
    for fname, fpath in (("autostart_monitor.pyw", monitor_pyw_path), ("autostart_monitor.py", monitor_py_path)):
        if not os.path.isfile(fpath):
            try:
                raw_url = f"https://raw.githubusercontent.com/mobifu1/birds_ai_sound_classifier/main/{fname}"
                resp = requests.get(raw_url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=15)
                if resp.status_code == 200 and "TARGET_APP" in resp.text:
                    raw_bytes = resp.content
                    if os.name == 'nt':
                        raw_bytes = raw_bytes.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
                    with open(fpath, 'wb') as f:
                        f.write(raw_bytes)
                    print(f"Migration: '{fname}' erfolgreich von GitHub heruntergeladen.")
            except Exception as dl_err:
                print(f"Hinweis beim Nachladen von '{fname}': {dl_err}")

    if not os.path.isfile(monitor_pyw_path) and os.path.isfile(monitor_py_path):
        try:
            import shutil
            shutil.copy2(monitor_py_path, monitor_pyw_path)
        except Exception:
            monitor_pyw_path = monitor_py_path
    if not os.path.isfile(monitor_pyw_path):
        return False

    my_pid = os.getpid()
    running_py_monitors = []
    legacy_exe_running = False
    legacy_exe_exists = os.path.isfile(os.path.join(base_dir, "autostart_monitor.exe"))

    if psutil is not None:
        for p in psutil.process_iter(['pid', 'name', 'cmdline', 'exe']):
            try:
                if p.info['pid'] == my_pid:
                    continue
                p_name = (p.info.get('name') or '').lower()
                p_exe = os.path.basename(p.info.get('exe') or '').lower()
                cmdline = p.info.get('cmdline') or []
                cmd_str = ' '.join(cmdline).lower()

                if p_name == 'autostart_monitor.exe' or p_exe == 'autostart_monitor.exe' or (
                    'autostart_monitor.exe' in cmd_str and 'python' not in p_name
                ):
                    legacy_exe_running = True
                elif ('python' in p_name or p_name in ('py.exe', 'pyw.exe')) and (
                    'autostart_monitor.pyw' in cmd_str or 'autostart_monitor.py' in cmd_str
                ):
                    running_py_monitors.append(p)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass

    if not force_restart:
        # Beim normalen Start nur eingreifen, wenn noch die alte autostart_monitor.exe aktiv/vorhanden ist
        if not ((legacy_exe_running or legacy_exe_exists) and (legacy_exe_running or not running_py_monitors)):
            return False

    # Falls bereits alte Instanzen von autostart_monitor.pyw / .py laufen, diese beenden
    if running_py_monitors and psutil is not None:
        for p in running_py_monitors:
            try:
                p.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        try:
            _, alive = psutil.wait_procs(running_py_monitors, timeout=3)
            for p in alive:
                try:
                    p.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if alive:
                psutil.wait_procs(alive, timeout=1)
        except Exception:
            pass

    # Neue Instanz von autostart_monitor.pyw starten (unter Windows primär via os.startfile / Windows-Shell,
    # exakt wie beim manuellen Doppelklick im Explorer, völlig losgelöst von der Konsole)
    launched = False
    if os.name == 'nt' and hasattr(os, 'startfile'):
        try:
            os.startfile(monitor_pyw_path)
            launched = True
        except Exception:
            launched = False

    if not launched:
        pythonw_exe = _get_pythonw_exe()
        creation_flags = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0x00000200) if os.name == 'nt' else 0
        subprocess.Popen(
            [pythonw_exe, monitor_pyw_path],
            cwd=base_dir,
            creationflags=creation_flags,
            close_fds=True
        )
    return True


def _perform_app_update_internal(update_source='release', replace_dict=False, requested_tag=''):
    import zipfile
    import shutil
    import py_compile

    base_dir = os.path.dirname(os.path.abspath(__file__))
    update_temp_dir = os.path.join(base_dir, "update_temp")

    try:
        # 0. Automatisches Datenbank-Backup vor dem Start des Updates erstellen
        backup_res = _create_db_backup_internal()
        backup_info_str = f"Vorab-DB-Backup erstellt ({backup_res['backup_file']}). " if backup_res.get("success") else f"Hinweis zum DB-Backup: {backup_res.get('msg', '')}. "

        # 1. Ziel-URL für das GitHub-ZIP bestimmen
        if update_source == 'release':
            target_tag = requested_tag
            if not target_tag:
                tags_resp = requests.get(
                    "https://api.github.com/repos/mobifu1/birds_ai_sound_classifier/tags",
                    headers={'User-Agent': 'Mozilla/5.0'},
                    timeout=10
                )
                if tags_resp.status_code != 200 or not tags_resp.json():
                    return {
                        'success': False,
                        'msg': f'Konnte letzte Release-Version nicht von GitHub abrufen (Status: {tags_resp.status_code}).'
                    }
                target_tag = tags_resp.json()[0].get('name', '').strip()
                if not target_tag:
                    return {'success': False, 'msg': 'Kein gültiger Release-Tag auf GitHub gefunden.'}

            zip_urls = [
                f"https://github.com/mobifu1/birds_ai_sound_classifier/archive/refs/tags/{target_tag}.zip",
                f"https://api.github.com/repos/mobifu1/birds_ai_sound_classifier/zipball/{target_tag}"
            ]
            version_label = f"Release-Version ({target_tag})"
        else:
            zip_urls = [
                "https://github.com/mobifu1/birds_ai_sound_classifier/archive/refs/heads/main.zip",
                "https://api.github.com/repos/mobifu1/birds_ai_sound_classifier/zipball/main"
            ]
            version_label = "Entwicklungsstand (main-Branch)"

        # 2. ZIP-Archiv herunterladen
        zip_content = None
        last_status = None
        for url in zip_urls:
            try:
                resp = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=60)
                last_status = resp.status_code
                if resp.status_code == 200 and len(resp.content) > 1000:
                    zip_content = resp.content
                    break
            except Exception:
                continue

        if not zip_content:
            return {
                'success': False,
                'msg': f'Fehler beim Herunterladen des Update-Pakets von GitHub (Status: {last_status}).'
            }

        # 3. In temporären Ordner entpacken
        if os.path.exists(update_temp_dir):
            shutil.rmtree(update_temp_dir, ignore_errors=True)
        os.makedirs(update_temp_dir, exist_ok=True)

        with zipfile.ZipFile(io.BytesIO(zip_content)) as zf:
            zf.extractall(update_temp_dir)

        entries = [os.path.join(update_temp_dir, e) for e in os.listdir(update_temp_dir)]
        subdirs = [e for e in entries if os.path.isdir(e)]
        extracted_root = subdirs[0] if len(subdirs) == 1 else update_temp_dir

        # 4. Integritäts- und Syntax-Check vor dem Überschreiben
        new_main_py = os.path.join(extracted_root, "birds_ai_sound_classifier.py")
        new_templates_dir = os.path.join(extracted_root, "templates")

        if not os.path.isfile(new_main_py) or not os.path.isdir(new_templates_dir):
            shutil.rmtree(update_temp_dir, ignore_errors=True)
            return {
                'success': False,
                'msg': 'Update-Paket unvollständig: birds_ai_sound_classifier.py oder Ordner templates fehlt.'
            }

        try:
            py_compile.compile(new_main_py, doraise=True)
        except Exception as syn_err:
            shutil.rmtree(update_temp_dir, ignore_errors=True)
            return {
                'success': False,
                'msg': f'Sicherheitsabbruch: Heruntergeladene Programmdatei enthält einen Syntaxfehler ({syn_err}).'
            }

        # Hilfsfunktion zum Aktualisieren von Dateien und Verzeichnissen
        # (wandelt unter Windows LF -> CRLF bei Textdateien um, damit git status sauber bleibt)
        text_exts = ('.py', '.pyw', '.html', '.css', '.js', '.json', '.txt', '.md')

        def copy_update_file(src_file, dst_file):
            if os.name == 'nt' and src_file.lower().endswith(text_exts):
                try:
                    with open(src_file, 'rb') as f:
                        raw_bytes = f.read()
                    normalized = raw_bytes.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
                    with open(dst_file, 'wb') as f:
                        f.write(normalized)
                    shutil.copystat(src_file, dst_file)
                    return
                except Exception:
                    pass
            shutil.copy2(src_file, dst_file)

        def copy_dir_contents(src_dir, dst_dir):
            os.makedirs(dst_dir, exist_ok=True)
            for root_path, dirs, files in os.walk(src_dir):
                rel_path = os.path.relpath(root_path, src_dir)
                target_dir = dst_dir if rel_path == '.' else os.path.join(dst_dir, rel_path)
                os.makedirs(target_dir, exist_ok=True)
                for file_name in files:
                    src_file = os.path.join(root_path, file_name)
                    dst_file = os.path.join(target_dir, file_name)
                    copy_update_file(src_file, dst_file)

        # 5. Dateien kontrolliert aktualisieren
        #    Geschützte lokale Dateien (Datenbank, Audio-Records, settings.json, auto_season_lowering.json,
        #    birdweather.json, pushover.json, gemini.json, blocklist-log.txt) werden NIEMALS überschrieben!
        updated_items = []

        # a) templates/ aktualisieren
        copy_dir_contents(new_templates_dir, os.path.join(base_dir, "templates"))
        updated_items.append("templates/")

        # b) static/ aktualisieren (neue Icons, Sounds, Assets)
        new_static_dir = os.path.join(extracted_root, "static")
        if os.path.isdir(new_static_dir):
            copy_dir_contents(new_static_dir, os.path.join(base_dir, "static"))
            updated_items.append("static/")

        # c) auto_season_lowering.json ist als benutzerspezifische Datei geschützt
        #    (wird nur angelegt, falls sie lokal noch überhaupt nicht existiert)
        new_lowering_file = os.path.join(extracted_root, "auto_season_lowering.json")
        local_lowering_file = os.path.join(base_dir, "auto_season_lowering.json")
        if os.path.isfile(new_lowering_file) and not os.path.exists(local_lowering_file):
            copy_update_file(new_lowering_file, local_lowering_file)
            updated_items.append("auto_season_lowering.json (initial angelegt)")

        # d) autostart_monitor.py und autostart_monitor.pyw aktualisieren
        new_monitor_py = os.path.join(extracted_root, "autostart_monitor.py")
        new_monitor_pyw = os.path.join(extracted_root, "autostart_monitor.pyw")
        if os.path.isfile(new_monitor_py):
            copy_update_file(new_monitor_py, os.path.join(base_dir, "autostart_monitor.py"))
            updated_items.append("autostart_monitor.py")
        if os.path.isfile(new_monitor_pyw):
            copy_update_file(new_monitor_pyw, os.path.join(base_dir, "autostart_monitor.pyw"))
            updated_items.append("autostart_monitor.pyw")
        elif os.path.isfile(new_monitor_py):
            copy_update_file(new_monitor_py, os.path.join(base_dir, "autostart_monitor.pyw"))
            updated_items.append("autostart_monitor.pyw")

        # e) PDF-Dokumentationen im Hauptverzeichnis (z. B. Einstellungen_Beschreibung.pdf) aktualisieren
        for item_name in os.listdir(extracted_root):
            if item_name.lower().endswith(".pdf"):
                src_pdf = os.path.join(extracted_root, item_name)
                if os.path.isfile(src_pdf):
                    copy_update_file(src_pdf, os.path.join(base_dir, item_name))
                    updated_items.append(item_name)

        # f) dictionary.json NUR ersetzen, wenn vom Nutzer explizit per Checkbox c) gewünscht (kein Merge!)
        if replace_dict:
            new_dict_file = os.path.join(extracted_root, "dictionary.json")
            if os.path.isfile(new_dict_file):
                copy_update_file(new_dict_file, os.path.join(base_dir, DICTIONARY_FILE))
                updated_items.append("dictionary.json (vollständig ersetzt)")

        # g) Hauptprogramm birds_ai_sound_classifier.py aktualisieren
        copy_update_file(new_main_py, os.path.join(base_dir, "birds_ai_sound_classifier.py"))
        updated_items.insert(0, "birds_ai_sound_classifier.py")

        # Temporäres Verzeichnis aufräumen
        shutil.rmtree(update_temp_dir, ignore_errors=True)

        if os.path.isfile(os.path.join(base_dir, "autostart_monitor.pyw")):
            updated_items.append("autostart_monitor.pyw (wird neu gestartet)")

        # 6. Verzögertes sauberes Beenden des Webservers + Neustart von autostart_monitor.pyw + Schließen des CMD-Fensters
        def delayed_server_exit():
            # Konsolen-Signale (CTRL+C / CTRL+BREAK) während des Update-Shutdowns ignorieren,
            # damit der Hauptthread nicht vorzeitig abbricht und cmd.exe nicht "Batchvorgang abbrechen (J/N)?" fragt
            try:
                import signal as py_signal
                py_signal.signal(py_signal.SIGINT, py_signal.SIG_IGN)
                if hasattr(py_signal, 'SIGBREAK'):
                    py_signal.signal(py_signal.SIGBREAK, py_signal.SIG_IGN)
            except Exception:
                pass

            time.sleep(1.5)
            try:
                update_log(f"Update auf {version_label} installiert. Beende Prozess für Neustart durch autostart_monitor...")
            except Exception:
                pass

            # Mikrofon / Audio-Prozess sauber beenden, damit kein Kindprozess übrig bleibt
            try:
                if monitor_running_event is not None:
                    monitor_running_event.clear()
                if monitor_process is not None and monitor_process.is_alive():
                    monitor_process.terminate()
                    monitor_process.join(timeout=2)
            except Exception as e:
                print(f"Fehler beim Beenden des Audio-Prozesses: {e}")

            # mDNS / Zeroconf abmelden
            try:
                if zc is not None:
                    if zc_info is not None:
                        zc.unregister_service(zc_info)
                    zc.close()
            except Exception as e:
                print(f"Fehler beim Beenden von mDNS/Zeroconf: {e}")

            # autostart_monitor.pyw (App3) mit dem aktualisierten Code (neu) starten:
            # Falls App3 bereits läuft, wird der alte Prozess beendet und neu gestartet.
            # App3 prüft beim Start auf eine evtl. noch laufende autostart_monitor.exe (App1),
            # beendet diese, löscht sie aus dem Installationsordner und startet anschließend App2 neu.
            try:
                _start_or_restart_monitor_pyw(base_dir=base_dir, force_restart=True)
            except Exception as mon_err:
                print(f"Hinweis beim Starten/Neustarten von autostart_monitor.pyw: {mon_err}")

            # Eltern-CMD-Fenster (start.bat -> inkl. Schutz gegen "Batchvorgang abbrechen (J/N)?") zuverlässig schließen,
            # damit das alte Konsolenfenster nicht offen stehen bleibt
            try:
                import psutil
                import subprocess
                curr_proc = psutil.Process(os.getpid())
                cmd_pids = []

                # a) Über psutil.parents() suchen
                try:
                    for anc in curr_proc.parents():
                        if anc.name().lower() == 'cmd.exe' and anc.pid not in cmd_pids:
                            cmd_pids.append(anc.pid)
                except Exception:
                    pass

                # b) Direkt über ppid-Kette suchen (unabhängig von create_time / NTP-Zeitsynchronisation)
                try:
                    p_iter = curr_proc
                    for _ in range(6):
                        ppid = p_iter.ppid()
                        if not ppid or ppid <= 0:
                            break
                        par = psutil.Process(ppid)
                        if par.name().lower() == 'cmd.exe' and par.pid not in cmd_pids:
                            cmd_pids.append(par.pid)
                        p_iter = par
                except Exception:
                    pass

                # c) Über das eigene Konsolenfenster (Win32 API) prüfen
                if os.name == 'nt':
                    try:
                        import ctypes
                        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
                        if hwnd:
                            win_pid = ctypes.c_ulong(0)
                            ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(win_pid))
                            if win_pid.value and win_pid.value not in cmd_pids:
                                w_proc = psutil.Process(win_pid.value)
                                if w_proc.name().lower() == 'cmd.exe':
                                    cmd_pids.append(win_pid.value)
                    except Exception:
                        pass

                # Alle gefundenen cmd.exe-Prozesse hart beenden (ohne /T, damit die entkoppelte autostart_monitor.pyw unberührt bleibt)
                for c_pid in cmd_pids:
                    try:
                        psutil.Process(c_pid).kill()
                    except Exception:
                        try:
                            subprocess.Popen(
                                ["taskkill", "/F", "/PID", str(c_pid)],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000)
                            )
                        except Exception:
                            pass
            except Exception as e:
                print(f"Hinweis beim Schließen des CMD-Fensters: {e}")

            os._exit(0)

        threading.Thread(target=delayed_server_exit, daemon=False).start()

        dict_info = "Dictionary wurde durch Repository-Version ersetzt." if replace_dict else "Lokales Dictionary wurde unverändert beibehalten."
        return {
            'success': True,
            'msg': f'{backup_info_str}Update ({version_label}) erfolgreich installiert ({", ".join(updated_items)}). {dict_info} Der Webserver wird nun beendet und durch autostart_monitor.py (innerhalb von max. 60 Sekunden) automatisch neu gestartet...'
        }

    except Exception as e:
        if os.path.exists(update_temp_dir):
            shutil.rmtree(update_temp_dir, ignore_errors=True)
        traceback.print_exc()
        return {'success': False, 'msg': f'Fehler beim Update: {str(e)}'}


@app.route('/api/control/perform_app_update', methods=['POST'])
def perform_app_update():
    s = load_settings()
    if s.get('settings_password', '') == 'admin' and not session.get('authenticated'):
        return jsonify({'success': False, 'msg': 'Nicht authentifiziert.'}), 401

    req_data = request.get_json(silent=True) or {}
    update_source = req_data.get('source', 'release')  # 'release' oder 'dev'
    replace_dict = bool(req_data.get('replace_dictionary', False))
    requested_tag = str(req_data.get('tag', '')).strip()

    res = _perform_app_update_internal(
        update_source=update_source,
        replace_dict=replace_dict,
        requested_tag=requested_tag
    )
    return jsonify(res)


from flask import Response
import matplotlib.cm as cm
from PIL import Image

def generate_waterfall_stream():
    import matplotlib.cm as cm
    cmap = matplotlib.colormaps['viridis']
    while True:
        if shared_waterfall_global is not None:
            with shared_waterfall_global.get_lock():
                data = np.frombuffer(shared_waterfall_global.get_obj(), dtype=np.float32).reshape((WATERFALL_HEIGHT, max_bin)).copy()
        else:
            global latest_waterfall_data
            data = latest_waterfall_data.copy()
        mapped = cmap(data)
        img_data = (mapped[:, :, :3] * 255).astype(np.uint8)
        img = Image.fromarray(img_data)
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=80)
        frame = buf.getvalue()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.05)

@app.route('/api/waterfall_feed')
def waterfall_feed():
    return Response(generate_waterfall_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/audio_level')
def api_audio_level():
    lvl = shared_audio_level_global.value if shared_audio_level_global is not None else latest_audio_level
    ql = shared_queue_length_global.value if shared_queue_length_global is not None else latest_queue_length
    return jsonify({
        "level": lvl,
        "queue_length": ql
    })

@app.route('/api/latest_logs')
def api_latest_logs():
    return jsonify(list(log_messages))

@app.route('/api/live_audio')
def api_live_audio():
    if os.path.exists(TEMP_WAV):
        return send_file(TEMP_WAV, mimetype="audio/wav")
    return abort(404)


def run_audio_process(running_event, log_q, shared_al, shared_ql, shared_wf, reload_event=None, live_radar_q=None):
    global log_queue_global, live_radar_queue_global, shared_audio_level_global, shared_queue_length_global, shared_waterfall_global
    global analyzer, reload_analyzer_event

    log_queue_global = log_q
    live_radar_queue_global = live_radar_q
    shared_audio_level_global = shared_al
    shared_queue_length_global = shared_ql
    shared_waterfall_global = shared_wf
    reload_analyzer_event = reload_event

    print("Initialisiere KI-Modell (BirdNET V3.0.0 mit automatischem V2.4-Sicherheits-Fallback)...")
    analyzer = create_best_available_analyzer()
    print(f"OK: KI-Modell {analyzer.active_model_version} bereit ({analyzer.species_count} Arten aktiv).")

    monitor = AudioMonitor()

    update_log("Audio-Prozess gestartet. Warte auf Start-Signal...")

    was_running = False

    while True:
        if not was_running and reload_analyzer_event is not None and reload_analyzer_event.is_set():
            reload_analyzer_event.clear()
            try:
                analyzer = create_best_available_analyzer()
            except Exception as rel_err:
                update_log(f"Fehler beim Nachladen des KI-Modells: {rel_err}")

        is_set = running_event.is_set()
        if is_set and not was_running:
            monitor.start()
            was_running = True
        elif not is_set and was_running:
            monitor.stop()
            was_running = False

        time.sleep(0.5)

# --- CONTROL ROUTEN ---
@app.route('/api/control/start', methods=['POST'])
def api_control_start():
    if monitor_running_event:
        monitor_running_event.set()
        return jsonify({"msg": "Gestartet"})
    return jsonify({"error": "Process event not initialized"})

@app.route('/api/control/stop', methods=['POST'])
def api_control_stop():
    if monitor_running_event:
        monitor_running_event.clear()
    return jsonify({"msg": "Gestoppt"})

@app.route('/api/control/dbsync', methods=['POST'])
def api_control_dbsync():
    # Einfache Sortierung der DB nach Timestamp
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("CREATE TABLE detections_temp AS SELECT * FROM detections ORDER BY timestamp ASC")
        c.execute("DROP TABLE detections")
        c.execute("ALTER TABLE detections_temp RENAME TO detections")
        conn.commit()
        conn.close()
        return jsonify({"msg": "Datenbank zeitlich sortiert!"})
    except Exception as e:
        return jsonify({"msg": f"Fehler: {e}"})

@app.route('/api/control/dbreset', methods=['POST'])
def api_control_dbreset():
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("DELETE FROM detections")
        conn.commit()
        conn.close()
        _apply_live_radar_event({"action": "clear_all"})
        
        deleted_files = 0
        for sub in ("archive", os.path.join("archive", "highscore"), "latest"):
            sub_dir = os.path.join(AUDIO_DIR, sub)
            if os.path.exists(sub_dir):
                for f in os.listdir(sub_dir):
                    if f.endswith(".wav"):
                        filepath = os.path.join(sub_dir, f)
                        if os.path.isfile(filepath):
                            try:
                                os.remove(filepath)
                                deleted_files += 1
                            except:
                                pass

        return jsonify({"msg": f"Datenbank wurde erfolgreich geleert! {deleted_files} Dateien wurden gelöscht."})
    except Exception as e:
        return jsonify({"msg": f"Fehler beim Leeren: {e}"})

@app.route('/api/control/dbbackup', methods=['POST'])
def api_control_dbbackup():
    res = _create_db_backup_internal()
    return jsonify({"msg": res["msg"]})

@app.route('/api/top_species')
def api_top_species():
    drain_live_radar_queue()
    s = load_settings()
    max_birds = int(s.get("radar_max_birds", 10))
    radar_time_range = int(s.get("radar_time_range", 24))
    try:
        radar_snr_max = float(s.get("radar_snr_max", 20.0))
    except (ValueError, TypeError):
        radar_snr_max = 20.0
    try:
        radar_snr_max_distance = float(s.get("radar_snr_max_distance", 1.9))
        if not math.isfinite(radar_snr_max_distance) or radar_snr_max_distance <= 0:
            radar_snr_max_distance = 1.9
    except (ValueError, TypeError):
        radar_snr_max_distance = 1.9
    try:
        raw_air_abs = s.get("radar_air_absorption", 7.0)
        radar_air_absorption = float(raw_air_abs) if raw_air_abs is not None else 7.0
        if not math.isfinite(radar_air_absorption) or radar_air_absorption < 0.0:
            radar_air_absorption = 7.0
    except (ValueError, TypeError):
        radar_air_absorption = 7.0
    radar_distance_species = sanitize_radar_distance_species(s.get("radar_distance_species", ""))
    
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        SELECT species
        FROM detections
        GROUP BY species
        HAVING date(MIN(timestamp)) = date('now', 'localtime')
        ORDER BY MIN(timestamp) DESC
    """)
    new_today_rows = c.fetchall()
    new_record_species = new_today_rows[0][0] if new_today_rows else None
    new_species_today_set = {row[0] for row in new_today_rows}

    query = f"""
        SELECT d1.species, COUNT(*) as count,
               (SELECT snr FROM detections d2 WHERE d2.species = d1.species ORDER BY timestamp DESC LIMIT 1) as snr,
               (SELECT confidence FROM detections d2 WHERE d2.species = d1.species ORDER BY timestamp DESC LIMIT 1) as confidence,
               (SELECT timestamp FROM detections d2 WHERE d2.species = d1.species ORDER BY timestamp DESC LIMIT 1) as timestamp,
               (SELECT geo_prob FROM detections d2 WHERE d2.species = d1.species ORDER BY timestamp DESC LIMIT 1) as geo_prob
        FROM detections d1
        WHERE date(timestamp) = date('now', 'localtime')
          AND timestamp >= datetime('now', '-{radar_time_range} hours', 'localtime')
        GROUP BY species
        ORDER BY count DESC
        LIMIT {max_birds}
    """
    c.execute(query)
    raw_data = c.fetchall()
    with live_radar_lock:
        live_snapshot = dict(live_radar_telemetry)
    top_data = []
    for r in raw_data:
        snr_val = r[2]
        if isinstance(snr_val, bytes):
            import struct
            try:
                if len(snr_val) == 8:
                    snr_val = struct.unpack('d', snr_val)[0]
                elif len(snr_val) == 4:
                    snr_val = struct.unpack('f', snr_val)[0]
                else:
                    snr_val = 0.0
            except:
                snr_val = 0.0
        elif snr_val is None:
            snr_val = 0.0
            
        conf_val = r[3]
        if isinstance(conf_val, bytes):
            import struct
            try:
                if len(conf_val) == 8:
                    conf_val = struct.unpack('d', conf_val)[0]
                elif len(conf_val) == 4:
                    conf_val = struct.unpack('f', conf_val)[0]
                else:
                    conf_val = 0.0
            except:
                conf_val = 0.0
        elif conf_val is None:
            conf_val = 0.0
        conf_val = float(conf_val)
        if conf_val > 1.0:
            conf_val = min(conf_val / 100.0, 1.0)
            
        ts_val = r[4]

        geo_prob_val = r[5] if len(r) > 5 and r[5] is not None else 0.0
        if isinstance(geo_prob_val, bytes):
            import struct
            try:
                if len(geo_prob_val) == 8:
                    geo_prob_val = struct.unpack('d', geo_prob_val)[0]
                elif len(geo_prob_val) == 4:
                    geo_prob_val = struct.unpack('f', geo_prob_val)[0]
                else:
                    geo_prob_val = 0.0
            except:
                geo_prob_val = 0.0

        est_dist = None
        if radar_distance_species:
            dist_match, _ = check_species_match(r[0], radar_distance_species, is_new_species=False, allow_wildcards=False)
            if dist_match:
                live_entry = live_snapshot.get(r[0])
                if live_entry is not None:
                    live_ts = str(live_entry.get("timestamp", "")).split(".")[0]
                    db_ts = str(ts_val or "").split(".")[0]
                    if not db_ts or (live_ts and live_ts >= db_ts):
                        snr_val = float(live_entry.get("snr", snr_val))
                        live_conf = float(live_entry.get("confidence", conf_val))
                        if live_conf > 1.0:
                            live_conf = min(live_conf / 100.0, 1.0)
                        conf_val = live_conf
                        if live_ts:
                            ts_val = live_ts
                        geo_prob_val = float(live_entry.get("geo_prob", geo_prob_val))
                calc_d = calculate_distance(float(snr_val), radar_snr_max, radar_snr_max_distance, radar_air_absorption)
                if calc_d is not None and math.isfinite(calc_d):
                    est_dist = round(calc_d, 2)

        top_data.append({
            "species": r[0], 
            "count": r[1], 
            "snr": float(snr_val),
            "confidence": float(conf_val),
            "timestamp": ts_val,
            "geo_prob": float(geo_prob_val),
            "estimated_distance": est_dist
        })

    
    c.execute("SELECT species, rowid, timestamp FROM detections ORDER BY timestamp DESC LIMIT 1")
    last = c.fetchone()
    latest_species = last[0] if last else None
    latest_id = last[1] if last else None
    
    seconds_since_latest = None
    if last and last[2]:
        try:
            # Handle potential fractional seconds or different formats
            ts_str = last[2].split(".")[0]
            ts = datetime.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
            diff = (datetime.datetime.now() - ts).total_seconds()
            seconds_since_latest = max(0, int(diff))
        except Exception as e:
            print(f"Error parsing timestamp {last[2]}: {e}")
            pass
    
    c.execute(f"SELECT COUNT(DISTINCT species) FROM detections WHERE date(timestamp) = date('now', 'localtime') AND timestamp >= datetime('now', '-{radar_time_range} hours', 'localtime')")
    unique_count = c.fetchone()[0]
    
    c.execute("SELECT COUNT(*) FROM detections WHERE timestamp >= datetime('now', '-1 hours', 'localtime')")
    last_hour_count = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM detections WHERE timestamp >= datetime('now', '-24 hours', 'localtime')")
    last_24h_count = c.fetchone()[0]
    
    c.execute("SELECT COUNT(*) FROM detections WHERE date(timestamp) = date('now', 'localtime')")
    today_total_count = c.fetchone()[0]
    
    conn.close()
    return jsonify({
        "top": top_data, 
        "latest": latest_species, 
        "latest_id": latest_id, 
        "unique_species_count": unique_count, 
        "last_hour_count": last_hour_count,
        "last_24h_count": last_24h_count,
        "seconds_since_latest": seconds_since_latest,
        "new_record_species": new_record_species,
        "today_total_count": today_total_count,
        "radar_time_range": radar_time_range,
        "waiting_count": len(get_waiting_files_list())
    })

# --- DATENBANK MANAGEMENT ROUTEN ---
@app.route('/api/detections/by_date')
def api_detections_by_date():
    start_date = request.args.get('start_date', '').strip() or request.args.get('date', '').strip()
    end_date = request.args.get('end_date', '').strip() or start_date
    species = request.args.get('species', '').strip()

    if not start_date or not end_date:
        return jsonify({"success": False, "error": "Bitte einen vollständigen Zeitraum (Von / Bis) auswählen."})
    if not species:
        return jsonify({"success": False, "error": "Bitte eine Vogelart auswählen."})
    if start_date > end_date:
        return jsonify({"success": False, "error": "Das Startdatum darf nicht nach dem Enddatum liegen."})

    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        start_ts = f"{start_date} 00:00:00"
        end_ts = f"{end_date} 23:59:59"
        c.execute(
            "SELECT rowid, timestamp, species, confidence FROM detections WHERE timestamp >= ? AND timestamp <= ? AND species = ? ORDER BY timestamp DESC",
            (start_ts, end_ts, species)
        )
        rows = c.fetchall()
        conn.close()
        entries = [{"id": r[0], "timestamp": r[1], "species": r[2], "confidence": r[3]} for r in rows]
        return jsonify({"success": True, "entries": entries})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/api/detections/delete', methods=['POST'])
def api_detections_delete():
    data = request.json
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        
        c.execute("SELECT species, timestamp FROM detections WHERE rowid = ?", (data['id'],))
        row = c.fetchone()
        
        c.execute("DELETE FROM detections WHERE rowid = ?", (data['id'],))
        conn.commit()
        
        remaining_count = 1
        if row:
            c.execute("SELECT COUNT(*) FROM detections WHERE species = ?", (row[0],))
            remaining_count = c.fetchone()[0]
        conn.close()
        
        if row:
            old_species, old_ts = row
            _apply_live_radar_event({"action": "clear_species", "species": old_species})
            try:
                dt = datetime.datetime.strptime(old_ts, "%Y-%m-%d %H:%M:%S")
                fn_ts = dt.strftime("%y-%m-%d-%H-%M-%S")
                safe_species = old_species.replace(" ", "_").replace("/", "_")
                old_filename = f"{safe_species}_{fn_ts}.wav"
                old_filepath = os.path.join(AUDIO_DIR, "archive", old_filename)
                
                if os.path.exists(old_filepath):
                    os.remove(old_filepath)
                    update_log(f"Zugehörige Audiodatei gelöscht: {old_filename}")

                highscore_dir = os.path.join(AUDIO_DIR, "archive", "highscore")
                if os.path.exists(highscore_dir):
                    hs_prefix = f"{safe_species}_"
                    hs_suffix = f"_{fn_ts}.wav"
                    for hs_file in os.listdir(highscore_dir):
                        if hs_file.startswith(hs_prefix) and hs_file.endswith(hs_suffix):
                            hs_filepath = os.path.join(highscore_dir, hs_file)
                            if os.path.isfile(hs_filepath):
                                os.remove(hs_filepath)
                                update_log(f"Zugehörige Highscore-Audiodatei gelöscht: {hs_file}")

                if remaining_count == 0:
                    latest_filepath = os.path.join(AUDIO_DIR, "latest", f"{safe_species}.wav")
                    if os.path.exists(latest_filepath):
                        os.remove(latest_filepath)
            except Exception as fe:
                update_log(f"Fehler beim Löschen der Audiodatei: {fe}")
                
        return jsonify({"success": True, "msg": "Eintrag gelöscht."})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/api/detections/update', methods=['POST'])
def api_detections_update():
    data = request.json
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        
        c.execute("SELECT species, timestamp FROM detections WHERE rowid = ?", (data['id'],))
        row = c.fetchone()
        
        c.execute("UPDATE detections SET species = ? WHERE rowid = ?", (data['species'], data['id']))
        conn.commit()
        conn.close()
        
        if row:
            old_species, old_ts = row
            _apply_live_radar_event({"action": "clear_species", "species": old_species})
            new_species = data['species']
            if old_species != new_species:
                try:
                    dt = datetime.datetime.strptime(old_ts, "%Y-%m-%d %H:%M:%S")
                    fn_ts = dt.strftime("%y-%m-%d-%H-%M-%S")
                    
                    safe_old_species = old_species.replace(" ", "_").replace("/", "_")
                    old_filename = f"{safe_old_species}_{fn_ts}.wav"
                    old_filepath = os.path.join(AUDIO_DIR, "archive", old_filename)
                    
                    safe_new_species = new_species.replace(" ", "_").replace("/", "_")
                    new_filename = f"{safe_new_species}_{fn_ts}.wav"
                    new_filepath = os.path.join(AUDIO_DIR, "archive", new_filename)
                    
                    if os.path.exists(old_filepath):
                        os.rename(old_filepath, new_filepath)
                        update_log(f"Audiodatei umbenannt: {old_filename} -> {new_filename}")

                    highscore_dir = os.path.join(AUDIO_DIR, "archive", "highscore")
                    if os.path.exists(highscore_dir):
                        hs_prefix = f"{safe_old_species}_"
                        hs_suffix = f"_{fn_ts}.wav"
                        for hs_file in os.listdir(highscore_dir):
                            if hs_file.startswith(hs_prefix) and hs_file.endswith(hs_suffix):
                                old_hs_path = os.path.join(highscore_dir, hs_file)
                                if os.path.isfile(old_hs_path):
                                    new_hs_file = hs_file.replace(hs_prefix, f"{safe_new_species}_", 1)
                                    new_hs_path = os.path.join(highscore_dir, new_hs_file)
                                    os.rename(old_hs_path, new_hs_path)
                                    update_log(f"Highscore-Audiodatei umbenannt: {hs_file} -> {new_hs_file}")
                except Exception as fe:
                    update_log(f"Fehler beim Umbenennen der Audiodatei: {fe}")
                    
        return jsonify({"success": True, "msg": "Eintrag aktualisiert."})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/api/detections/add', methods=['POST'])
def api_detections_add():
    data = request.json
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("INSERT INTO detections (species, timestamp, confidence) VALUES (?, ?, ?)", 
                  (data['species'], data['timestamp'], 1.0))
        conn.commit()
        conn.close()
        _apply_live_radar_event({"action": "clear_species", "species": data['species']})
        return jsonify({"success": True, "msg": "Eintrag manuell hinzugefügt."})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/api/recent_events')
def api_recent_events():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT species, timestamp, confidence FROM detections ORDER BY timestamp DESC LIMIT 20")
    data = c.fetchall()
    conn.close()
    
    events = []
    for row in data:
        events.append({
            "species": row[0],
            "time": row[1].split()[1],
            "date": row[1].split()[0],
            "confidence": f"{row[2]:.0%}"
        })
    return jsonify(events)

@app.route('/api/export/weekly_csv')
def export_weekly_csv():
    from flask import Response
    year_str = request.args.get('year')
    tf = _normalize_weekly_time_filter(request.args.get('time_filter', 'all'))

    target_year_filter = None
    if year_str:
        try:
            target_year_filter = int(year_str)
        except (ValueError, TypeError):
            target_year_filter = None

    conn = sqlite3.connect(DB_FILE, timeout=10)
    try:
        join_clause, where_clause, extra_where, params = _prepare_weekly_time_filter_sql(conn, year_str, tf)
        query = f"""
        SELECT 
            CASE WHEN d.species = 'IGNORED_LOW_CONFIDENCE' THEN 'Unbekannt' ELSE d.species END as species,
            substr(d.timestamp, 1, 10) as date_str,
            COUNT(*) as counts
        FROM detections d
        {join_clause}
        {where_clause}
        {extra_where}
        GROUP BY species, date_str
        """
        cur = conn.cursor()
        cur.execute(query, params)
        raw_rows = cur.fetchall()
    except Exception:
        raw_rows = []
    finally:
        conn.close()

    agg_counts = {}
    for sp_val, d_str, cnt_val in raw_rows:
        yw = _date_str_to_iso_yw(d_str)
        if yw is None:
            continue
        iso_y, iso_w = yw
        if target_year_filter is not None and iso_y != target_year_filter:
            continue
        col_label = f"{iso_w:02d}" if target_year_filter is not None else f"{iso_y:04d}-KW{iso_w:02d}"
        key = (sp_val, col_label)
        agg_counts[key] = agg_counts.get(key, 0) + int(cnt_val)

    if not agg_counts:
        return "Keine Daten vorhanden für dieses Jahr.", 404

    grouped = pd.DataFrame([
        {'species': sp_val, 'week': col_label, 'counts': cnt_val}
        for (sp_val, col_label), cnt_val in agg_counts.items()
    ]).sort_values('week')

    pivot_counts = grouped.pivot(index='species', columns='week', values='counts').fillna(0).astype(int)
    if target_year_filter is not None:
        all_cols = [f"{w:02d}" for w in range(1, _iso_weeks_in_year(target_year_filter) + 1)]
        pivot_counts = pivot_counts.reindex(columns=all_cols, fill_value=0).astype(int)
    csv_data = pivot_counts.to_csv(sep=';')
    
    suffix = f"_{tf}" if tf in ('day', 'night') else ""
    filename = f"weekly_export_{year_str if year_str else 'all'}{suffix}.csv"
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-disposition": f"attachment; filename={filename}"}
    )

@app.route('/api/export/blocklist_log')
def export_blocklist_log():
    try:
        return send_file('blocklist-log.txt', as_attachment=True)
    except Exception as e:
        return f"Fehler beim Herunterladen: {e}", 404

@app.route('/api/control/clear_blocklist_log', methods=['POST'])
def clear_blocklist_log():
    try:
        open('blocklist-log.txt', 'w').close()
        return jsonify({'success': True, 'msg': 'Blocklist-Log wurde erfolgreich gelöscht.'})
    except Exception as e:
        return jsonify({'success': False, 'msg': f'Fehler beim Löschen: {e}'})

@app.route('/api/control/update_bird_icons', methods=['POST'])
def update_bird_icons():
    try:
        response = requests.get("https://api.github.com/repos/mobifu1/birds_ai_sound_classifier/contents/static/bird_icons", timeout=10)
        if response.status_code != 200:
            return jsonify({'success': False, 'msg': f'Fehler beim Abrufen der Github-Daten. Statuscode: {response.status_code}'})
        
        files = response.json()
        downloaded = 0
        icon_dir = os.path.join("static", "bird_icons")
        os.makedirs(icon_dir, exist_ok=True)
        
        for file in files:
            if file.get("type") == "file":
                file_name = file.get("name")
                download_url = file.get("download_url")
                local_path = os.path.join(icon_dir, file_name)
                
                if not os.path.exists(local_path) and download_url:
                    img_resp = requests.get(download_url, timeout=10)
                    if img_resp.status_code == 200:
                        with open(local_path, "wb") as f:
                            f.write(img_resp.content)
                        downloaded += 1
                        
        return jsonify({'success': True, 'msg': f'Update abgeschlossen. {downloaded} neue Icons heruntergeladen.'})
    except Exception as e:
        return jsonify({'success': False, 'msg': f'Fehler: {str(e)}'})

@app.route('/api/control/update_dictionary', methods=['POST'])
def update_dictionary():
    try:
        response = requests.get("https://raw.githubusercontent.com/mobifu1/birds_ai_sound_classifier/main/dictionary.json", timeout=10)
        if response.status_code != 200:
            return jsonify({'success': False, 'msg': f'Fehler beim Abrufen der Dictionary-Daten. Statuscode: {response.status_code}'})
        
        new_dict = response.json()
        local_dict = load_dictionary()
        existing_de = {
            str(v.get("translation", "")).strip().lower()
            for v in local_dict.values()
            if isinstance(v, dict) and str(v.get("translation", "")).strip()
        }
        added = 0

        for key, value in new_dict.items():
            canon_key = canonicalize_v3_eng_name(key)
            val_de = str(value.get("translation", "")).strip().lower() if isinstance(value, dict) else str(value).strip().lower()
            if canon_key not in local_dict and key not in local_dict and (not val_de or val_de not in existing_de):
                local_dict[canon_key] = value
                if val_de:
                    existing_de.add(val_de)
                added += 1
                
        if added > 0:
            save_dictionary(local_dict)
            
        total_entries = len(local_dict)
        return jsonify({'success': True, 'msg': f'Update abgeschlossen. {added} neue Vögel hinzugefügt. (Gesamt: {total_entries} Einträge im Wörterbuch)'})
    except Exception as e:
        return jsonify({'success': False, 'msg': f'Fehler: {str(e)}'})

@app.route('/api/weekly_probability', methods=['POST'])
def weekly_probability_route():
    try:
        data = request.json
        target_species_key = data.get('species_key')

        if not target_species_key:
            return jsonify({'success': False, 'msg': 'Keine Vogelart angegeben.'})

        local_settings = load_settings()
        lat = float(local_settings.get('gps_lat', 0.0))
        lon = float(local_settings.get('gps_lon', 0.0))

        v3_entry = resolve_v3_aves_entry(target_species_key, allow_de=True)
        sci_name_target = v3_entry["scientific_name"] if v3_entry else (target_species_key.split('_', 1)[0] if '_' in target_species_key else "")
        com_name_target = v3_entry["common_name"] if v3_entry else target_species_key

        req_year = data.get('year') if isinstance(data, dict) else None
        try:
            current_year = int(req_year) if req_year is not None else datetime.date.today().isocalendar()[0]
        except (ValueError, TypeError):
            current_year = datetime.date.today().isocalendar()[0]
        num_weeks = _iso_weeks_in_year(current_year)

        weekly_probs = []
        weekly_thresholds = []

        full_bird_dict = load_dictionary()
        _, species_info = lookup_dict_entry(target_species_key, full_bird_dict)
        if species_info is None:
            species_info = {}
        is_forced = species_info.get("force_active", False)
        is_blocklisted = species_info.get("blocklist", False)

        ind_occt_val = None
        ind_occt_str = species_info.get("ind_occt")
        if ind_occt_str is not None and str(ind_occt_str).strip() != "":
            try:
                ind_occt_val = float(ind_occt_str)
            except (ValueError, TypeError):
                pass

        auto_season_lowering_active = local_settings.get("auto_season_lowering", False)
        global_occt = float(local_settings.get("occurrence_threshold", 0.03))

        lowering_weeks = {}
        lowering_default = global_occt
        lowering_file = "auto_season_lowering.json"
        if os.path.exists(lowering_file):
            try:
                with open(lowering_file, "r", encoding="utf-8") as f:
                    data_lowering = json.load(f)
                lowering_weeks = data_lowering.get("weeks", {})
                lowering_default = float(data_lowering.get("default", global_occt))
            except Exception:
                pass

        geo_adapter = get_geo_model_adapter()
        weekly_lowering = []
        for week in range(1, num_weeks + 1):
            d = datetime.date.fromisocalendar(current_year, week, 1)
            geo_res = geo_adapter.predict(lat=lat, lon=lon, dt=d)
            prob = float(geo_res.get_prob(com_name_target, sci_name_target))
            weekly_probs.append(round(prob * 100, 2))

            week_thresh = global_occt
            raw_lowering = lowering_default
            if auto_season_lowering_active:
                cw_str = str(week)
                if cw_str in lowering_weeks:
                    try:
                        raw_lowering = float(lowering_weeks[cw_str])
                    except Exception:
                        pass

            weekly_lowering.append(round(raw_lowering * 100, 2))

            if is_forced:
                week_thresh = 0.0
            elif is_blocklisted:
                week_thresh = 1.0  # Max probability is 1.0
            elif ind_occt_val is not None:
                week_thresh = ind_occt_val
            else:
                if auto_season_lowering_active:
                    week_thresh = raw_lowering

            weekly_thresholds.append(round(week_thresh * 100, 2))
                
        settings_info = {
            "global_occt": global_occt,
            "auto_season_lowering_active": auto_season_lowering_active,
            "is_forced": is_forced,
            "is_blocklisted": is_blocklisted,
            "ind_occt_val": ind_occt_val
        }
        
        return jsonify({'success': True, 'weeks': list(range(1, num_weeks + 1)), 'probabilities': weekly_probs, 'thresholds': weekly_thresholds, 'settings_info': settings_info, 'lowering_values': weekly_lowering})
    except Exception as e:
        return jsonify({'success': False, 'msg': str(e)})

@app.route('/probability_check')
def probability_check_page():
    s = load_settings()
    if s.get('settings_password', '') == 'admin' and not session.get('authenticated'):
        return redirect(url_for('login_page'))
    return render_template('probability_check.html')

@app.route('/api/probability_check', methods=['POST'])
def api_probability_check():
    s = load_settings()
    if s.get('settings_password', '') == 'admin' and not session.get('authenticated'):
        return jsonify({'success': False, 'msg': 'Nicht authentifiziert.'}), 401
        
    try:
        req_data = request.get_json(silent=True) or {}
        threshold_pct = float(req_data.get('threshold_pct', 50.0))
        if threshold_pct < 0 or threshold_pct > 100:
            threshold_pct = 50.0
            
        local_settings = load_settings()
        lat = float(local_settings.get('gps_lat', 0.0))
        lon = float(local_settings.get('gps_lon', 0.0))
        
        if not os.path.exists(DICTIONARY_FILE):
            return jsonify({'success': False, 'msg': 'dictionary.json existiert nicht.'})
        with open(DICTIONARY_FILE, 'r', encoding='utf-8') as f:
            dictionary = json.load(f)
            
        current_year = datetime.date.today().isocalendar()[0]
        # Echte Anzahl Kalenderwochen des laufenden ISO-Wochenjahres (ISO 8601, z. B. 53 für 2026)
        num_weeks = _iso_weeks_in_year(current_year)
        
        auto_season_lowering_active = bool(local_settings.get("auto_season_lowering", False))
        global_occt_raw = local_settings.get("occurrence_threshold")
        global_occt = None
        if global_occt_raw is not None and str(global_occt_raw).strip() != "":
            try:
                parsed_global = float(global_occt_raw)
                if parsed_global > 0:
                    global_occt = parsed_global
            except (ValueError, TypeError):
                pass
                
        lowering_weeks = {}
        lowering_default = global_occt if global_occt is not None else 0.03
        lowering_file = "auto_season_lowering.json"
        if os.path.exists(lowering_file):
            try:
                with open(lowering_file, "r", encoding="utf-8") as f:
                    data_lowering = json.load(f)
                lowering_weeks = data_lowering.get("weeks", {})
                lowering_default = float(data_lowering.get("default", lowering_default))
            except Exception:
                pass

        # Labels aus BirdNET V3.0 CSV-Katalog (nur taxon_group == 'Aves') laden
        load_v3_aves_catalog()

        def resolve_model_species(name):
            entry = resolve_v3_aves_entry(name, allow_de=False)
            if entry is not None:
                return (entry["scientific_name"], entry["common_name"])
            return None

        # Wöchentliche Wahrscheinlichkeiten für alle KW einmalig über GeoModelAdapter berechnen
        geo_adapter = get_geo_model_adapter()
        weekly_preds = {}
        for week in range(1, num_weeks + 1):
            d = datetime.date.fromisocalendar(current_year, week, 1)
            weekly_preds[week] = geo_adapter.predict(lat=lat, lon=lon, dt=d)

        def get_species_weekly_probs(model_info, raw_key):
            sci = model_info[0] if model_info and model_info[0] else ""
            com = model_info[1] if model_info and model_info[1] else raw_key
            return [float(weekly_preds[week].get_prob(com, sci)) for week in range(1, num_weeks + 1)]

        results = []
        dict_index = 0

        # Iteration in originaler Dictionary-Reihenfolge
        for eng_name, props in dictionary.items():
            dict_index += 1
            if not isinstance(props, dict):
                props = {"translation": str(props)}

            de_name = props.get("translation", "")
            if not str(de_name).strip():
                de_name = eng_name

            is_blocked = bool(props.get("blocklist", False))
            is_forced = bool(props.get("force_active", False))

            ind_occt_val = None
            ind_occt_str = props.get("ind_occt")
            if ind_occt_str is not None and str(ind_occt_str).strip() != "":
                try:
                    ind_occt_val = float(ind_occt_str)
                except (ValueError, TypeError):
                    pass

            model_info = resolve_model_species(eng_name)

            # 1. Blocked Prüfung
            if is_blocked:
                if model_info:
                    probs = get_species_weekly_probs(model_info, eng_name)
                    max_p = max(probs) if probs else 0.0
                    max_prob_str = f"{max_p * 100:.2f} %"
                    
                    if ind_occt_val is not None:
                        w_under = sum(1 for p in probs if p < ind_occt_val)
                        used_th = f"Blocked (OccT {ind_occt_val * 100:.2f} %)"
                    elif auto_season_lowering_active:
                        w_under = sum(1 for w, p in enumerate(probs, 1) if p < float(lowering_weeks.get(str(w), lowering_default)))
                        used_th = "Blocked (Auto Season Lowering)"
                    elif global_occt is not None:
                        w_under = sum(1 for p in probs if p < global_occt)
                        used_th = f"Blocked (Global {global_occt * 100:.2f} %)"
                    else:
                        w_under = num_weeks
                        used_th = "Blocked"
                    weeks_under_str = f"{w_under}/{num_weeks}"
                else:
                    weeks_under_str = "–"
                    max_prob_str = "–"
                    used_th = "Blocked"

                results.append({
                    "dict_index": dict_index,
                    "english_name": eng_name,
                    "german_name": de_name,
                    "reason": "Blocked",
                    "used_threshold": used_th,
                    "weeks_under": weeks_under_str,
                    "max_prob": max_prob_str
                })
                continue

            # 2. Modell-Prüfung
            if not model_info:
                results.append({
                    "dict_index": dict_index,
                    "english_name": eng_name,
                    "german_name": de_name,
                    "reason": "Nicht im Modell gefunden",
                    "used_threshold": "–",
                    "weeks_under": "–",
                    "max_prob": "–"
                })
                continue

            # 3. Force Prüfung
            if is_forced:
                # Force rettet die Vogelart -> Prüfung Ende, nicht auf Result-Liste
                continue

            probs = get_species_weekly_probs(model_info, eng_name)
            max_p = max(probs) if probs else 0.0
            max_prob_str = f"{max_p * 100:.2f} %"

            # 4. Individuelles OccT
            if ind_occt_val is not None:
                weeks_under = sum(1 for p in probs if p < ind_occt_val)
                pct_under = (weeks_under / num_weeks) * 100.0
                if pct_under > threshold_pct:
                    results.append({
                        "dict_index": dict_index,
                        "english_name": eng_name,
                        "german_name": de_name,
                        "reason": "strong individual OccT",
                        "used_threshold": f"OccT {ind_occt_val * 100:.2f} %",
                        "weeks_under": f"{weeks_under}/{num_weeks}",
                        "max_prob": max_prob_str
                    })
                continue

            # 5. Globales Auto Season Lowering
            if auto_season_lowering_active:
                weeks_under = 0
                lowering_vals = []
                for w, p in enumerate(probs, 1):
                    cw_str = str(w)
                    try:
                        th = float(lowering_weeks.get(cw_str, lowering_default))
                    except:
                        th = lowering_default
                    lowering_vals.append(th)
                    if p < th:
                        weeks_under += 1
                pct_under = (weeks_under / num_weeks) * 100.0
                if pct_under > threshold_pct:
                    min_low = min(lowering_vals) * 100.0
                    max_low = max(lowering_vals) * 100.0
                    low_th_str = f"Lowering {min_low:.1f}–{max_low:.1f} %" if abs(min_low - max_low) > 0.01 else f"Lowering {min_low:.1f} %"
                    results.append({
                        "dict_index": dict_index,
                        "english_name": eng_name,
                        "german_name": de_name,
                        "reason": "strong global Auto Season Lowering",
                        "used_threshold": low_th_str,
                        "weeks_under": f"{weeks_under}/{num_weeks}",
                        "max_prob": max_prob_str
                    })
                continue

            # 6. Globaler Occurrence Threshold
            if global_occt is not None:
                weeks_under = sum(1 for p in probs if p < global_occt)
                pct_under = (weeks_under / num_weeks) * 100.0
                if pct_under > threshold_pct:
                    results.append({
                        "dict_index": dict_index,
                        "english_name": eng_name,
                        "german_name": de_name,
                        "reason": "strong global Occurrence Threshold",
                        "used_threshold": f"Global OccT {global_occt * 100:.2f} %",
                        "weeks_under": f"{weeks_under}/{num_weeks}",
                        "max_prob": max_prob_str
                    })
                continue

        return jsonify({
            'success': True,
            'year': current_year,
            'total_weeks': num_weeks,
            'threshold_pct': threshold_pct,
            'total_species': len(dictionary),
            'filtered_species_count': len(results),
            'results': results
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'msg': f"Fehler bei der Berechnung: {str(e)}"})

@app.route('/api/control/check_probability', methods=['GET'])
def check_probability_route():
    try:
        local_settings = load_settings()
        lat = float(local_settings.get('gps_lat', 0.0))
        lon = float(local_settings.get('gps_lon', 0.0))

        threshold_val = get_effective_occurrence_threshold()

        if not os.path.exists(DICTIONARY_FILE):
            return jsonify({'success': False, 'msg': 'dictionary.json existiert nicht.'})
        with open(DICTIONARY_FILE, 'r', encoding='utf-8') as f:
            dictionary = json.load(f)

        geo_res = get_geo_model_adapter().predict(lat=lat, lon=lon, dt=datetime.datetime.now())

        results = []
        for vogel_name, props in dictionary.items():
            trans = props.get("translation", "") if isinstance(props, dict) else str(props)
            translated_name = trans if str(trans).strip() != "" else vogel_name
            v3_entry = resolve_v3_aves_entry(vogel_name, allow_de=False)
            sci_name = v3_entry["scientific_name"] if v3_entry else (vogel_name.split('_', 1)[0] if '_' in vogel_name else "")
            com_name = v3_entry["common_name"] if v3_entry else vogel_name
            prob = float(geo_res.get_prob(com_name, sci_name))
            results.append((vogel_name, translated_name, prob))
                
        results.sort(key=lambda x: x[2], reverse=True)
        
        data = {}
        for eng_name, trans_name, prob in results:
            data[eng_name] = prob
            
        return jsonify({'success': True, 'data': data, 'global_threshold': threshold_val})
        
    except Exception as e:
        return jsonify({'success': False, 'msg': f'Fehler: {str(e)}'})

@app.route('/api/control/check_dictionary', methods=['GET'])
def check_dictionary_route():
    issues = []
    if not os.path.exists(DICTIONARY_FILE):
        return jsonify({'success': False, 'msg': 'dictionary.json existiert nicht.'})
        
    with open(DICTIONARY_FILE, 'r', encoding='utf-8') as f:
        content = f.read()
        
    seen_keys = set()
    duplicates_keys = set()
    
    def object_pairs_hook(pairs):
        for key, value in pairs:
            if key in seen_keys:
                duplicates_keys.add(key)
            else:
                seen_keys.add(key)
        return dict(pairs)
        
    try:
        parsed = json.loads(content, object_pairs_hook=object_pairs_hook)
    except Exception as e:
        return jsonify({'success': False, 'msg': f'Fehler beim Parsen der JSON: {e}'})
        
    if duplicates_keys:
        issues.append(f"Doppelte englische Begriffe (Keys): {', '.join(duplicates_keys)}")
        
    translation_to_keys = {}
    for key, value in parsed.items():
        if isinstance(value, dict):
            trans = value.get("translation", "").strip()
        else:
            trans = str(value).strip()
            
        if trans:
            if trans not in translation_to_keys:
                translation_to_keys[trans] = []
            translation_to_keys[trans].append(key)
            
    dup_trans = {t: ks for t, ks in translation_to_keys.items() if len(ks) > 1}
    for t, ks in dup_trans.items():
        issues.append(f"Doppelte Übersetzung '{t}' verwendet bei: {', '.join(ks)}")
        
    total_entries = len(seen_keys)
    info_msg = f"Das Wörterbuch besitzt {total_entries} Einträge (Schlüsselwörter).\n\n"

    if not issues:
        return jsonify({'success': True, 'msg': info_msg + 'Keine doppelten Einträge gefunden. Alles in Ordnung!'})
    else:
        return jsonify({'success': True, 'msg': info_msg + 'Folgende mögliche Probleme wurden gefunden:\n\n' + '\n'.join(issues)})


@app.route('/api/community_versions')
def api_community_versions():
    """Gibt die Community-Versionsverteilung von CounterAPI.dev zurueck."""
    try:
        headers = {"Authorization": f"Bearer {COUNTERAPI_TOKEN}"}
        resp = requests.get(COUNTERAPI_URL, headers=headers, timeout=5)
        if resp.status_code == 200:
            payload = resp.json()
            data = payload.get("data", {}) if isinstance(payload, dict) else {}
            up_count = int(data.get("up_count", 0) or 0)
            down_count = int(data.get("down_count", 0) or 0)
            count = max(0, up_count - down_count)
            versions_dict = {APP_VERSION: count}
            return jsonify({'success': True, 'versions': versions_dict, 'current_version': APP_VERSION})
    except Exception:
        pass
    return jsonify({'success': False, 'versions': {}, 'current_version': APP_VERSION})


def report_version_update_thread():
    """Prueft beim Start, ob die aktuelle APP_VERSION neuer als die zuletzt gemeldete ist, und meldet das Update an CounterAPI.dev."""
    try:
        time.sleep(3)
        s = load_settings()
        last_reported = s.get("last_reported_version")
        if last_reported != APP_VERSION:
            try:
                url = f"{COUNTERAPI_URL}/up"
                headers = {"Authorization": f"Bearer {COUNTERAPI_TOKEN}"}
                resp = requests.get(url, headers=headers, timeout=5)
                if resp.status_code in [200, 201]:
                    save_setting("last_reported_version", APP_VERSION)
                    update_log(f"Community-Statistik: Version {APP_VERSION} erfolgreich gemeldet.")
            except Exception:
                pass
    except Exception:
        pass


def log_reader_thread():
    while True:
        drain_live_radar_queue()
        if log_queue_global is not None:
            try:
                # get_nowait can throw queue.Empty from stdlib queue, but log_queue_global is multiprocessing.Queue
                # so we can use queue.Empty (since queue is imported)
                msg = log_queue_global.get(timeout=1.0)
                log_messages.appendleft(msg)
            except queue.Empty:
                pass
        else:
            time.sleep(1)


def auto_update_scheduler_thread():
    """Prüft täglich um 02:00 Uhr nachts auf ein neues GitHub-Release und installiert dieses automatisch, sofern auto_app_update aktiv ist."""
    last_check_date = None
    while True:
        try:
            time.sleep(30)
            s = load_settings()
            if not s.get("auto_app_update", True):
                continue

            now = datetime.datetime.now()
            today_str = now.strftime("%Y-%m-%d")

            # Täglich um 02:00 Uhr nachts prüfen (Zeitfenster 02:00 - 02:04 Uhr, maximal 1x pro Kalendertag)
            if now.hour == 2 and now.minute < 5 and last_check_date != today_str:
                last_check_date = today_str
                update_log("Auto-Update (02:00 Uhr): Prüfe auf neues GitHub-Release...")
                check_res = _check_github_app_update_internal()
                if not check_res.get("success"):
                    update_log(f"Auto-Update Prüfung fehlgeschlagen: {check_res.get('error', 'Unbekannter Fehler')}")
                elif check_res.get("is_newer"):
                    latest_ver = check_res.get("latest_version", "")
                    update_log(f"Auto-Update: Neues Release {latest_ver} gefunden (aktuell: {APP_VERSION}). Starte automatische Installation...")
                    upd_res = _perform_app_update_internal(
                        update_source='release',
                        replace_dict=False,
                        requested_tag=latest_ver
                    )
                    if not upd_res.get("success"):
                        update_log(f"Auto-Update Installation fehlgeschlagen: {upd_res.get('msg', 'Unbekannter Fehler')}")
                else:
                    update_log(f"Auto-Update Prüfung: Version {APP_VERSION} ist bereits auf dem neuesten Stand (GitHub: {check_res.get('latest_version', '')}).")
        except Exception as e:
            try:
                update_log(f"Fehler im Auto-Update-Scheduler: {e}")
            except Exception:
                pass

if __name__ == '__main__':
    mp.freeze_support()
    init_db()

    # Falls nach einem Update von einer älteren Version noch die alte autostart_monitor.exe (App1)
    # läuft oder im Installationsordner existiert (oder autostart_monitor.pyw noch fehlt),
    # wird autostart_monitor.pyw (App3) ggf. nachgeladen und gestartet, damit App3 die alte App1
    # sofort automatisch beendet, löscht und die Überwachung übernimmt.
    try:
        if _start_or_restart_monitor_pyw(force_restart=False):
            print("Migration: autostart_monitor.pyw gestartet, um autostart_monitor.exe abzulösen.")
    except Exception as e:
        print(f"Hinweis bei der Prüfung auf autostart_monitor.exe: {e}")
    
    # Run migration/pruning on startup to enforce the new 50% limit
    try:
        archive_dir = os.path.join(AUDIO_DIR, "archive")
        if os.path.exists(archive_dir):
            local_settings = load_settings()
            max_archive_files = int(local_settings.get("max_archive_files", 0))
            if max_archive_files > 0:
                half_max = max(1, max_archive_files // 2)
                files = [f for f in os.listdir(archive_dir) if f.endswith('.wav') and os.path.isfile(os.path.join(archive_dir, f))]
                species_dict = {}
                for f in files:
                    parts = f.rsplit('_', 1)
                    if len(parts) == 2:
                        sp = parts[0]
                        species_dict.setdefault(sp, []).append(f)
                        
                for sp, sp_files in species_dict.items():
                    if len(sp_files) > half_max:
                        sp_files.sort(key=lambda x: os.path.getmtime(os.path.join(archive_dir, x)))
                        to_del = sp_files[:len(sp_files) - half_max]
                        for f in to_del:
                            try:
                                os.remove(os.path.join(archive_dir, f))
                            except:
                                pass
    except Exception as e:
        print("Fehler beim Pruning des Archivs beim Start:", e)
    
    # Initialize shared multiprocessing variables
    log_queue_global = mp.Queue()
    live_radar_queue_global = mp.Queue()
    shared_audio_level_global = mp.Value('i', 0)
    shared_queue_length_global = mp.Value('i', 0)
    shared_waterfall_global = mp.Array('f', WATERFALL_HEIGHT * max_bin)
    monitor_running_event = mp.Event()
    reload_analyzer_event = mp.Event()

    # Start log reader thread
    t = threading.Thread(target=log_reader_thread, daemon=True)
    t.start()

    # Zero-Touch Migration beim Start: Falls V3.0-Dateien bereits vorhanden sind, lokales V2.4-Wörterbuch sofort migrieren
    startup_pref = str(load_settings().get("preferred_birdnet_model", "auto")).strip().lower()
    startup_env = inspect_v3_environment()
    if startup_pref != "v2.4":
        if startup_env.get("v3_ready"):
            if not startup_env["checks"].get("dict_v3_ok", True):
                auto_migrate_dictionary_to_v3()
        else:
            print("Zero-Touch Setup: BirdNET V3.0 Voraussetzungen/Modelldateien fehlen noch -> Starte mit sicherem V2.4-Fallback und richte V3.0 im Hintergrund ein...")

    # Start daily auto-update scheduler thread (02:00 AM check & install)
    t_auto_upd = threading.Thread(target=auto_update_scheduler_thread, daemon=True)
    t_auto_upd.start()

    # Start thread to report updated app version to community stats if changed
    t_comm_upd = threading.Thread(target=report_version_update_thread, daemon=True)
    t_comm_upd.start()

    # Start audio process (läuft sofort an – entweder mit V3.0.0 oder unterbrechungsfrei mit V2.4-Fallback)
    monitor_process = mp.Process(target=run_audio_process, args=(
        monitor_running_event,
        log_queue_global,
        shared_audio_level_global,
        shared_queue_length_global,
        shared_waterfall_global,
        reload_analyzer_event,
        live_radar_queue_global
    ))
    monitor_process.daemon = True
    monitor_process.start()

    # Falls BirdNET V3.0 gewünscht ist, aber Pakete oder Modelldateien nach einem Update von V1.4.x noch fehlen:
    # Vollautomatisch im Hintergrund nachladen und danach im laufenden Betrieb auf V3.0 umschalten!
    if startup_pref != "v2.4" and not startup_env.get("v3_ready"):
        start_v3_auto_setup_async(reason="startup_auto_upgrade")
    
    # Automatically start monitoring
    monitor_running_event.set()
    
    print(f"Starte Webserver auf http://127.0.0.1:{FLASK_PORT}")
    
    # --- mDNS (Zeroconf) Setup ---
    zc = None
    try:
        from zeroconf import ServiceInfo, Zeroconf
        import socket
        
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(('10.255.255.255', 1))
            local_ip = s.getsockname()[0]
        except Exception:
            local_ip = '127.0.0.1'
        finally:
            s.close()
            
        local_settings = load_settings()
        raw_hostname = local_settings.get('device_hostname', 'bird-ai-sound-classifier')
        import re
        safe_hostname = re.sub(r'[^a-zA-Z0-9-]', '-', raw_hostname).strip('-').lower()
        if not safe_hostname:
            safe_hostname = "bird-ai-sound-classifier"

        desc = {'path': '/'}
        info = ServiceInfo(
            "_http._tcp.local.",
            f"Birds AI Sound Classifier - {safe_hostname}._http._tcp.local.",
            addresses=[socket.inet_aton(local_ip)],
            port=FLASK_PORT,
            properties=desc,
            server=f"{safe_hostname}.local."
        )
        
        zc_info = info
        zc = Zeroconf()
        zc.register_service(info)
        print(f"mDNS Broadcasting gestartet: http://{safe_hostname}.local:{FLASK_PORT}")
    except Exception as e:
        print(f"Fehler beim Starten von mDNS/Zeroconf: {e}")

    try:
        serve(app, host='0.0.0.0', port=FLASK_PORT)
    except KeyboardInterrupt:
        if zc is not None:
            zc.unregister_service(info)
            zc.close()
        monitor_running_event.clear()
        monitor_process.join(timeout=2)
        print("Server beendet.")
