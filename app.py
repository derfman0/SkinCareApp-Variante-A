"""
SkinCareApp (Variante A: eigenes Modell mit Teachable Machine)
KI-Hautanalyse, Pflegeplan, Tagebuch, Statistik,
Wirkstoff-Lexikon, Quiz und Inhaltsstoffe-Check.
"""

import io
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

# ============================================================
# EINSTELLUNGEN UND DATEN
# ============================================================

BASE_DIR = Path(__file__).parent
MODEL_FILE = "keras_model.h5"   # aus dem Teachable-Machine-Export
LABELS_FILE = "labels.txt"      # aus dem Teachable-Machine-Export
MAX_FILE_MB = 5
MAX_IMAGE_SIZE = 1024  # Bilder werden für die Analyse verkleinert (spart Speicher)
CONFIDENCE_THRESHOLD = 0.60  # darunter: "nicht sicher"
UNCLEAR_LABEL = "Unklar"     # Name der "Unklar"-Klasse in labels.txt

DISCLAIMER = (
    "Die SkinCareApp ist eine Lern-App zur Hautpflege. "
    "Sie stellt keine medizinische Diagnose und ersetzt keine ärztliche Beratung."
)

# ---- Hier kannst du deine eigenen Angaben eintragen (nur echte Zahlen!) ----
TRAINING_SOURCE = (
    "Die Trainingsbilder stammen (u. a.) aus dem Kaggle-Datensatz "
    "„Facial Skin (Acne, Pigmentation, Pores, Wrinkles)“ von shijo96john."
)
TEST_RESULT_TEXT = ""  # z. B. "Von 40 eigenen Testbildern wurden 31 richtig erkannt (78 %)."

NOT_SUPPORTED = ["Pigmentierung", "Trockene Haut"]

# Merkmal: (Erklärung, Pflegetipps)
CARE = {
    "Rötungen": ("Sichtbare Rötungen der Haut.", [
        "Milde und möglichst parfümfreie Produkte verwenden.",
        "Sehr heißes Wasser und grobe Peelings vermeiden.",
        "Die Routine einfach halten.",
        "Bei anhaltender Rötung ärztlich abklären lassen."]),
    "Hautunreinheiten": ("Sichtbare Unreinheiten wie Pickel oder Mitesser.", [
        "Zweimal täglich sanft reinigen.",
        "Nicht ausdrücken, das kann die Haut reizen.",
        "Nicht komedogene Pflege bevorzugen.",
        "Bei starken oder schmerzhaften Unreinheiten Hautarzt fragen."]),
    "Sichtbare Poren": ("Poren sind kleine Hautöffnungen. Wie groß sie wirken, ist zum großen Teil erblich bedingt.", [
        "Sanft reinigen und nicht schrubben.",
        "Leichte, nicht komedogene Feuchtigkeitspflege verwenden.",
        "Täglich Sonnenschutz verwenden.",
        "Keine Pflege kann Poren garantiert verkleinern."]),
}

# Name: (Symbol, Kategorie, Beschreibung, Eigenschaften, Tipp)
ACTIVES = {
    "Niacinamid": ("💧", "Beruhigend",
        "Niacinamid ist eine Form von Vitamin B3 und wird häufig in Pflegeprodukten eingesetzt.",
        ["Unterstützt die Hautbarriere", "Kann Rötungen beruhigen", "Kann das Hautbild ausgleichen"],
        "Interessant bei unreiner oder empfindlicher Haut."),
    "Hyaluronsäure": ("💦", "Feuchtigkeit",
        "Hyaluronsäure bindet Feuchtigkeit und steckt in vielen Feuchtigkeitsprodukten.",
        ["Unterstützt die Feuchtigkeitsversorgung", "Kann die Haut geschmeidiger wirken lassen",
         "Passt zu vielen Hauttypen"],
        "Gut mit einer anschließenden Creme kombinierbar."),
    "Retinol": ("✨", "Anti-Aging",
        "Retinol gehört zu den Vitamin-A-Derivaten und wird in der Hautpflege eingesetzt.",
        ["Unterstützt die Hauterneuerung", "Kann das Hautbild verbessern",
         "Häufig in Anti-Aging-Pflege"],
        "Langsam einführen und tagsüber konsequent Sonnenschutz verwenden."),
    "Salicylsäure": ("🫧", "BHA",
        "Salicylsäure ist eine Beta-Hydroxysäure und wird oft bei unreiner Haut eingesetzt.",
        ["Kann Poren von überschüssigem Talg befreien", "Wird häufig bei Unreinheiten eingesetzt",
         "Kann die Hautoberfläche glätten"],
        "Bei empfindlicher Haut langsam und vorsichtig einsetzen."),
    "Panthenol": ("🌿", "Beruhigend",
        "Panthenol wird häufig in beruhigenden und pflegenden Produkten verwendet.",
        ["Unterstützt die Hautpflege", "Kann beruhigend wirken",
         "Hilft bei trockener oder beanspruchter Haut"],
        "Beliebt in beruhigenden Pflegeprodukten."),
    "Ceramide": ("🛡️", "Hautbarriere",
        "Ceramide sind natürliche Bestandteile der Hautbarriere und kommen auch in Pflegeprodukten vor.",
        ["Unterstützen die Hautbarriere", "Helfen, Feuchtigkeit in der Haut zu halten",
         "Interessant bei trockener Haut"],
        "Eine gute Ergänzung für eine einfache Barriereroutine."),
    "Glycerin": ("💧", "Feuchtigkeit",
        "Glycerin ist ein Feuchthaltemittel und kommt in vielen Cremes und Lotionen vor.",
        ["Bindet Feuchtigkeit", "Unterstützt ein geschmeidiges Hautgefühl",
         "Wird von vielen Hauttypen gut vertragen"],
        "Ein sehr häufiger und vielseitiger Pflegebestandteil."),
}

INGREDIENTS = {
    "parfum": ("⚠️", "Duftstoff: kann empfindliche Haut reizen."),
    "fragrance": ("⚠️", "Duftstoff: kann empfindliche Haut reizen."),
    "limonene": ("⚠️", "Duftstoff-Allergen: kann bei empfindlicher Haut reizen."),
    "linalool": ("⚠️", "Duftstoff-Allergen: kann bei empfindlicher Haut reizen."),
    "alcohol denat": ("⚠️", "Vergällter Alkohol: kann austrocknend oder reizend wirken."),
    "sodium lauryl sulfate": ("⚠️", "Starkes Reinigungsmittel: kann die Haut austrocknen."),
    "menthol": ("⚠️", "Kann bei empfindlicher Haut reizen."),
    "retinol": ("ℹ️", "Starker Wirkstoff: langsam einführen, tagsüber Sonnenschutz verwenden."),
    "salicylic acid": ("ℹ️", "BHA-Säure: hilft oft bei Unreinheiten, kann aber auch reizen."),
    "glycolic acid": ("ℹ️", "AHA-Säure: kann die Haut sonnenempfindlicher machen."),
    "niacinamide": ("✅", "Wird meist gut vertragen."),
    "glycerin": ("✅", "Feuchtigkeitsspendender Inhaltsstoff."),
    "hyaluronic": ("✅", "Feuchtigkeitsspendender Inhaltsstoff."),
    "ceramide": ("✅", "Unterstützt die Hautbarriere."),
    "panthenol": ("✅", "Beruhigend und pflegend."),
}

QUIZ = [
    {"q": "Welcher Schritt gehört morgens besonders zur Basisroutine?",
     "options": ["Sonnenschutz", "Sehr starkes Peeling", "Parfüm auf die Haut",
                 "Gesicht mit heißem Wasser waschen"],
     "answer": "Sonnenschutz",
     "why": "Sonnenschutz ist ein wichtiger Teil einer allgemeinen Morgenroutine."},
    {"q": "Welcher Wirkstoff wird häufig mit Feuchtigkeitspflege verbunden?",
     "options": ["Hyaluronsäure", "Parfum", "Menthol", "Alkohol Denat."],
     "answer": "Hyaluronsäure",
     "why": "Hyaluronsäure wird häufig als feuchtigkeitsbindender Wirkstoff eingesetzt."},
    {"q": "Was ist bei empfindlicher Haut grundsätzlich sinnvoll?",
     "options": ["Milde Pflege verwenden", "Jeden Tag stark peelen",
                 "Sehr heißes Wasser benutzen", "Möglichst viele Produkte gleichzeitig"],
     "answer": "Milde Pflege verwenden",
     "why": "Eine einfache, milde Routine hilft, unnötige Reizung zu vermeiden."},
    {"q": "Welcher Wirkstoff gehört zur Vitamin-A-Gruppe?",
     "options": ["Retinol", "Glycerin", "Hyaluronsäure", "Panthenol"],
     "answer": "Retinol",
     "why": "Retinol gehört zu den Vitamin-A-Derivaten."},
    {"q": "Was sollte man bei einem schmerzhaften Hautproblem tun?",
     "options": ["Bei Bedarf ärztlich abklären lassen", "Immer selbst ausdrücken",
                 "Sehr stark schrubben", "Das Problem ignorieren"],
     "answer": "Bei Bedarf ärztlich abklären lassen",
     "why": "Starke oder schmerzhafte Hautprobleme sollten professionell abgeklärt werden."},
]

# ============================================================
# SEITE EINRICHTEN, DESIGN, HILFSFUNKTIONEN
# ============================================================

st.set_page_config(page_title="SkinCareApp", page_icon="🌸", layout="wide",
                   initial_sidebar_state="expanded")


def html(body, sidebar=False):
    """Zeigt HTML an. Entfernt vorher Einrückungen und Leerzeilen,
    damit Streamlit den Text nicht als Code darstellt."""
    cleaned = "\n".join(line.strip() for line in str(body).splitlines() if line.strip())
    (st.sidebar if sidebar else st).markdown(cleaned, unsafe_allow_html=True)


def space():
    html("<div style='height:1rem'></div>")


def hero(title, subtitle, small=False):
    size = "2rem" if small else "2.6rem"
    html(f"""
    <div class="hero">
    <div class="hero-title" style="font-size:{size};">{title}</div>
    <div class="hero-subtitle">{subtitle}</div>
    </div>
    """)


def card(content):
    html(f'<div class="section-card">{content}</div>')


def empty_state(icon, title, text):
    card(f"""
    <div style="text-align:center; padding:1rem;">
    <div style="font-size:2.8rem;">{icon}</div>
    <div style="font-weight:650; color:#4A3328;">{title}</div>
    <div class="small">{text}</div>
    </div>
    """)


def divider():
    html('<div class="divider"><span>✦</span></div>')


def section_title(text):
    html(f'<div class="section-title">{text}</div>')


def score_bar(name, score, top=False):
    """Eigener Balken für die Modellwerte."""
    width = max(1, round(min(max(score, 0.0), 1.0) * 100))
    css = "bar-fill top" if top else "bar-fill"
    html(f"""
    <div class="bar-row">
    <div class="bar-label"><span>{name}</span><b>{score:.0%}</b></div>
    <div class="bar-track"><div class="{css}" style="width:{width}%;"></div></div>
    </div>
    """)


html("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
:root {--rose: #D8A7A0; --rose-dark: #B77F76; --brown: #4A3328; --text: #5D463C; --muted: #947C70;}

/* ---------- Hintergrund: Farbverlauf + Blätter-Muster + schwebende Farbflächen ---------- */
[data-testid="stAppViewContainer"] {
    background-color: #FBF8F3;
    background-image:
        radial-gradient(circle at 8% 12%, rgba(232,193,187,0.38), transparent 32%),
        radial-gradient(circle at 92% 18%, rgba(244,224,206,0.55), transparent 30%),
        radial-gradient(circle at 70% 92%, rgba(216,167,160,0.22), transparent 34%),
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140' viewBox='0 0 140 140'%3E%3Cg fill='none' stroke='%23D8A7A0' stroke-opacity='0.22' stroke-width='1.2'%3E%3Cpath d='M22 34c10-15 28-15 32 0-13 11-28 11-32 0z'/%3E%3Cpath d='M22 34l24-7'/%3E%3Ccircle cx='100' cy='30' r='3'/%3E%3Cpath d='M92 100c10-15 28-15 32 0-13 11-28 11-32 0z'/%3E%3Cpath d='M92 100l24-7'/%3E%3Ccircle cx='30' cy='108' r='3'/%3E%3Ccircle cx='70' cy='70' r='1.6'/%3E%3C/g%3E%3C/svg%3E");
    background-size: 100% 100%, 100% 100%, 100% 100%, 140px 140px;
    background-attachment: fixed, fixed, fixed, scroll;
}
[data-testid="stAppViewContainer"]::before {
    content: ""; position: fixed; top: -140px; right: -120px; width: 460px; height: 460px;
    border-radius: 50%; pointer-events: none; z-index: 0; filter: blur(8px);
    background: radial-gradient(circle, rgba(216,167,160,0.32), transparent 68%);
    animation: floaty 20s ease-in-out infinite alternate;
}
[data-testid="stAppViewContainer"]::after {
    content: ""; position: fixed; bottom: -160px; left: 12%; width: 520px; height: 520px;
    border-radius: 50%; pointer-events: none; z-index: 0; filter: blur(10px);
    background: radial-gradient(circle, rgba(236,214,196,0.5), transparent 68%);
    animation: floaty 26s ease-in-out infinite alternate-reverse;
}
@keyframes floaty {
    from {transform: translate(0, 0) scale(1);}
    to {transform: translate(-45px, 35px) scale(1.1);}
}
@media (prefers-reduced-motion: reduce) {
    [data-testid="stAppViewContainer"]::before, [data-testid="stAppViewContainer"]::after {animation: none;}
}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1100px; padding-top: 2rem; padding-bottom: 4rem; position: relative; z-index: 1;}

/* ---------- Seitenleiste ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #F4E9E1 0%, #FBF8F3 55%, #F7EEE8 100%);
    border-right: 1px solid rgba(130,90,80,0.10);
}
[data-testid="stSidebar"] [role="radiogroup"] {gap: 0.25rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 0.55rem 0.9rem; border-radius: 14px; width: 100%;
    transition: background 0.2s ease, transform 0.2s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(216,167,160,0.18); transform: translateX(3px);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(135deg, rgba(216,167,160,0.38), rgba(246,228,222,0.85));
    box-shadow: 0 4px 14px rgba(93,60,50,0.09);
}
.logo-badge {
    width: 58px; height: 58px; margin: 0 auto 0.6rem auto; border-radius: 50%;
    display: flex; align-items: center; justify-content: center; font-size: 1.8rem;
    background: linear-gradient(135deg, #FFFFFF, #F4D9D2);
    box-shadow: 0 8px 22px rgba(183,127,118,0.28);
}
.logo-name {font-family: Georgia, 'Times New Roman', serif; font-size: 1.35rem; font-weight: 700; color: #4A3328;}
.logo-tag {color: #967D72; font-size: 0.74rem; letter-spacing: 0.04em;}

/* ---------- Typografie ---------- */
h1, h2, h3, h4 {
    color: #4A3328 !important; font-weight: 600 !important; letter-spacing: -0.01em;
    font-family: Georgia, 'Times New Roman', serif !important;
}
p, label {color: #5D463C;}
.small {color: #947C70; font-size: 0.86rem;}
.section-title {
    font-family: Georgia, 'Times New Roman', serif; font-size: 1.55rem; color: #4A3328;
    margin: 0.4rem 0 1rem 0; padding-left: 0.9rem; border-left: 4px solid #D8A7A0;
}
.divider {display: flex; align-items: center; gap: 0.8rem; margin: 1.6rem 0; color: #D8A7A0;}
.divider:before, .divider:after {content: ""; flex: 1; height: 1px; background: linear-gradient(90deg, transparent, #E5CFC8, transparent);}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 999px; border: 1px solid #D8A7A0;
    background: linear-gradient(135deg, #E2B5AE, #D8A7A0);
    color: white; font-weight: 600; padding: 0.55rem 1.4rem;
    box-shadow: 0 6px 16px rgba(183,127,118,0.25);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(135deg, #D8A7A0, #C99189); border-color: #C99189; color: white;
    transform: translateY(-2px); box-shadow: 0 10px 22px rgba(183,127,118,0.32);
}
.stButton > button:disabled {background: #E9D6D2; border-color: #E9D6D2; color: #fff; box-shadow: none;}
.stProgress > div > div > div > div {background-color: #D8A7A0;}

/* ---------- Eingabe-Elemente ---------- */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,0.85); border: 2px dashed #D8A7A0; border-radius: 22px;
}
[data-testid="stCameraInput"] {border-radius: 22px; overflow: hidden;}
[data-testid="stImage"] img {border-radius: 22px; box-shadow: 0 14px 34px rgba(93,60,50,0.16);}
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.88); border: 1px solid rgba(140,100,90,0.12) !important;
    border-radius: 18px; overflow: hidden; box-shadow: 0 6px 18px rgba(93,60,50,0.04);
}
[data-testid="stAlert"] {border-radius: 16px;}
[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #EEDDD7; border-radius: 16px; padding: 0.7rem 1rem;
}
div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div, div[data-baseweb="select"] > div {
    border-radius: 14px !important; border-color: #E6D4CD !important; background: rgba(255,255,255,0.9) !important;
}

/* ---------- Karten ---------- */
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(135deg, #FFFFFF 0%, #FCEFEA 55%, #F6DDD5 100%);
    border: 1px solid rgba(150,105,95,0.14); border-radius: 30px;
    padding: 2.3rem 2.5rem; box-shadow: 0 18px 50px rgba(93,60,50,0.10); margin-bottom: 1.3rem;
}
.hero:before {
    content: ""; position: absolute; right: -70px; top: -70px; width: 260px; height: 260px; border-radius: 50%;
    background: radial-gradient(circle at 30% 30%, rgba(255,255,255,0.95), rgba(216,167,160,0.38));
}
.hero:after {content: "✿"; position: absolute; right: 42px; bottom: 6px; font-size: 5.5rem; color: rgba(216,167,160,0.35);}
.hero > div {position: relative; z-index: 1;}
.hero-eyebrow {font-size: 0.74rem; letter-spacing: 0.18em; color: #B77F76; font-weight: 700; margin-bottom: 0.6rem;}
.hero-title {
    font-family: Georgia, 'Times New Roman', serif; font-weight: 700; margin-bottom: 0.5rem;
    background: linear-gradient(90deg, #4A3328 30%, #B77F76 100%); -webkit-background-clip: text;
    background-clip: text; -webkit-text-fill-color: transparent; color: #4A3328;
}
.hero-subtitle {font-size: 1.05rem; color: #846D62; max-width: 640px; line-height: 1.75;}
.section-card {
    background: rgba(255,255,255,0.82); backdrop-filter: blur(6px);
    border: 1px solid rgba(140,100,90,0.12); border-top: 3px solid #E5C2BB;
    border-radius: 22px; padding: 1.3rem; box-shadow: 0 10px 30px rgba(93,60,50,0.06); margin-bottom: 1rem;
}
.feature-card {
    background: rgba(255,255,255,0.9); border: 1px solid rgba(140,100,90,0.12);
    border-radius: 22px; padding: 1.2rem; min-height: 170px; margin-bottom: 1rem;
    box-shadow: 0 8px 24px rgba(93,60,50,0.05);
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
}
.feature-card:hover {transform: translateY(-5px); box-shadow: 0 18px 38px rgba(93,60,50,0.13); border-color: #D8A7A0;}
.feature-icon {
    width: 46px; height: 46px; border-radius: 15px; display: flex; align-items: center; justify-content: center;
    font-size: 1.35rem; margin-bottom: 0.75rem; background: linear-gradient(135deg, #FBE9E4, #F2D3CB);
}
.feature-title {color: #4A3328; font-weight: 650; font-size: 1.05rem; font-family: Georgia, 'Times New Roman', serif;}
.feature-text {color: #89736A; font-size: 0.88rem; line-height: 1.55; margin-top: 0.35rem;}
.badge {
    display: inline-block; background: #F4E0DA; color: #7E554C; border-radius: 999px;
    padding: 0.3rem 0.75rem; font-size: 0.75rem; font-weight: 600; margin-right: 0.3rem;
}
.badge-green {background: #E6EFE5; color: #55704F;}
.badge-blue {background: #E7EEF2; color: #566D78;}
.badge-purple {background: #EEE7F2; color: #6E5D78;}
.stat-strip {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.8rem; margin-bottom: 0.5rem;}
.stat-chip {
    background: rgba(255,255,255,0.85); border: 1px solid rgba(140,100,90,0.12); border-radius: 18px;
    padding: 0.9rem 1rem; text-align: center; box-shadow: 0 6px 18px rgba(93,60,50,0.05);
}
.stat-chip b {display: block; font-family: Georgia, 'Times New Roman', serif; font-size: 1.8rem; color: #B77F76;}
.stat-chip span {color: #8D756A; font-size: 0.78rem;}
.stat-card {
    background: rgba(255,255,255,0.9); border: 1px solid rgba(140,100,90,0.12);
    border-radius: 20px; padding: 1.1rem; text-align: center; box-shadow: 0 7px 22px rgba(93,60,50,0.05);
}
.stat-number {font-family: Georgia, 'Times New Roman', serif; font-size: 2rem; font-weight: 700; color: #4A3328;}
.stat-label {color: #967D72; font-size: 0.8rem; margin-top: 0.15rem;}
.step {
    background: #FFFDFC; border: 1px solid #EEDDD7; border-left: 4px solid #D8A7A0; border-radius: 16px;
    padding: 0.85rem 1rem; margin-bottom: 0.6rem; color: #4A3328;
}
.step-desc {color: #927A70; font-size: 0.84rem;}
.quote {
    background: linear-gradient(135deg, #F5E5DF, #FAF4EF); border-radius: 20px;
    padding: 1.1rem 1.3rem; color: #76594E; font-style: italic; border-left: 4px solid #D8A7A0;
}
.bar-row {margin-bottom: 0.75rem;}
.bar-label {display: flex; justify-content: space-between; font-size: 0.9rem; color: #5D463C; margin-bottom: 0.28rem;}
.bar-track {height: 11px; border-radius: 999px; background: #F1E4DE; overflow: hidden;}
.bar-fill {height: 100%; border-radius: 999px; background: linear-gradient(90deg, #EBCBC5, #D8A7A0);}
.bar-fill.top {background: linear-gradient(90deg, #D8A7A0, #B77F76);}
.site-footer {margin-top: 3rem; padding: 1.4rem; text-align: center; color: #9B8278; font-size: 0.76rem; line-height: 1.7;}
</style>
""")

# ============================================================
# SESSION STATE (Daten gelten nur für den aktuellen Besucher)
# ============================================================

DEFAULTS = {
    "history": [], "result": None, "reset_count": 0,
    "diary": [], "diary_next_id": 1,
    "quiz_index": 0, "quiz_score": 0, "quiz_checked": False, "quiz_correct": False,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ============================================================
# KI-MODELL
# ============================================================


def find_file(name):
    """Sucht die Datei im Hauptordner oder im Unterordner 'model'."""
    for folder in (BASE_DIR, BASE_DIR / "model"):
        if (folder / name).exists():
            return folder / name
    return None


def read_labels():
    """Liest labels.txt (Zeilen wie '0 Rötungen'). Gibt eine Liste der Namen zurück."""
    path = find_file(LABELS_FILE)
    if path is None:
        return []
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        names.append(parts[1] if len(parts) == 2 and parts[0].isdigit() else line)
    return names


def model_files_ready():
    return find_file(MODEL_FILE) is not None and find_file(LABELS_FILE) is not None


def show_setup_help():
    card("""
    <h3>🛠️ Modell-Dateien fehlen noch</h3>
    <p>Lege diese zwei Dateien aus dem Teachable-Machine-Export in den Hauptordner
    deines GitHub-Repositorys (neben <code>app.py</code>):</p>
    <p><b>keras_model.h5</b> und <b>labels.txt</b></p>
    <p class="small">Danach startet die App neu und die Analyse funktioniert.</p>
    """)


@st.cache_resource(show_spinner="Dein KI-Modell wird geladen. Der erste Start kann etwas dauern ...")
def load_model():
    # tf_keras ist die ältere Keras-Version, mit der Teachable-Machine-Modelle noch laden.
    import tf_keras as keras

    class FixedDepthwiseConv2D(keras.layers.DepthwiseConv2D):
        """Teachable-Machine-Modelle enthalten eine Einstellung ('groups'),
        die neuere Versionen nicht mehr kennen. Wir entfernen sie beim Laden."""

        def __init__(self, **kwargs):
            kwargs.pop("groups", None)
            super().__init__(**kwargs)

    model = keras.models.load_model(
        str(find_file(MODEL_FILE)),
        compile=False,
        custom_objects={"DepthwiseConv2D": FixedDepthwiseConv2D},
    )
    return model, read_labels()


def classify(image):
    """Gibt eine Liste (Name, Name, Score) zurück, sortiert nach Score."""
    model, labels = load_model()

    # Wie bei Teachable Machine: Bild quadratisch zuschneiden, 224x224, Werte von -1 bis 1
    fitted = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    array = np.asarray(fitted, dtype=np.float32) / 127.5 - 1.0
    probabilities = model.predict(array[np.newaxis, ...], verbose=0)[0]

    if len(labels) != len(probabilities):
        raise ValueError(
            f"labels.txt hat {len(labels)} Klassen, das Modell gibt aber {len(probabilities)} Werte aus."
        )
    results = [(name, name, float(score)) for name, score in zip(labels, probabilities)]
    return sorted(results, key=lambda r: r[2], reverse=True)

# ============================================================
# BILD-FUNKTIONEN
# ============================================================


def load_valid_image(file):
    """Prüft Größe und Format. Gibt (Bild, Fehlertext) zurück."""
    data = file.getvalue()
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        return None, f"Die Datei ist größer als {MAX_FILE_MB} MB."
    try:
        Image.open(io.BytesIO(data)).verify()  # prüft, ob es ein echtes Bild ist
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        image.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE))
        return image, None
    except (UnidentifiedImageError, OSError, ValueError):
        return None, "Diese Datei konnte nicht als Bild gelesen werden."


def check_photo_quality(image):
    """Grobe Prüfung von Helligkeit und Schärfe. Gibt eine Liste von Hinweisen zurück."""
    gray = np.asarray(image.convert("L").resize((256, 256)), dtype=float)
    laplace = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
               + gray[1:-1, :-2] + gray[1:-1, 2:])
    hints = []
    if gray.mean() < 70:
        hints.append("Das Foto ist ziemlich dunkel. Tageslicht wäre besser.")
    if gray.mean() > 200:
        hints.append("Das Foto ist sehr hell. Vermeide grelles Licht.")
    if laplace.var() < 30:
        hints.append("Das Foto wirkt unscharf. Halte die Kamera ruhiger.")
    return hints


def reset_image():
    """Neue Widget-Keys leeren Upload und Kamera."""
    st.session_state.reset_count += 1
    st.session_state.result = None


def build_report(results):
    top_name, _, top_score = results[0]
    lines = [
        "SkinCareApp - Analysebericht",
        datetime.now().strftime("Datum: %d.%m.%Y %H:%M"),
        "",
        f"Wahrscheinlichstes Merkmal: {top_name} ({top_score:.0%})",
        "",
        "Alle Modellwerte:",
    ]
    lines += [f"- {name}: {score:.0%}" for name, _, score in results]
    lines += ["", "Modell: eigenes Modell (Google Teachable Machine)", "", DISCLAIMER]
    return "\n".join(lines)

# ============================================================
# SEITE: STARTSEITE
# ============================================================


def page_home():
    html("""
    <div class="hero">
    <div class="hero-eyebrow">✦ SKINCARE · KI · LERNPROJEKT</div>
    <div class="hero-title" style="font-size:3rem;">Hallo, schön dass du da bist 🌸</div>
    <div class="hero-subtitle">
    Willkommen in deiner persönlichen SkinCare-Welt. Analysiere sichtbare
    Hautmerkmale, erstelle deine Routine und beobachte deine Hautentwicklung.
    </div>
    <div style="margin-top:1.1rem;">
    <span class="badge">KI-Analyse</span>
    <span class="badge badge-green">Pflegeplan</span>
    <span class="badge badge-blue">Tagebuch</span>
    <span class="badge badge-purple">Statistik</span>
    </div>
    </div>
    """)

    html(f"""
    <div class="stat-strip">
    <div class="stat-chip"><b>{len(read_labels()) or '–'}</b><span>Kategorien in deiner KI</span></div>
    <div class="stat-chip"><b>{len(PAGES)}</b><span>Bereiche zum Entdecken</span></div>
    <div class="stat-chip"><b>{len(ACTIVES)}</b><span>Wirkstoffe im Lexikon</span></div>
    <div class="stat-chip"><b>0</b><span>gespeicherte Fotos</span></div>
    </div>
    """)

    divider()
    section_title("Deine SkinCare-Welt")
    features = [
        ("🤖", "KI-Hautanalyse", "Selfie hochladen und sichtbare Merkmale analysieren."),
        ("🧴", "Pflegeplan", "Deine Morgen- und Abendroutine zum Abhaken."),
        ("📔", "Tagebuch", "Hautzustand und Veränderungen festhalten."),
        ("📊", "Statistik", "Deine Entwicklung als Diagramm."),
        ("🧪", "Wirkstoff-Lexikon", "Wichtige Wirkstoffe einfach erklärt."),
        ("🎯", "Hautpflege-Quiz", "Teste dein Wissen rund um Hautpflege."),
        ("🔎", "Inhaltsstoffe", "INCI-Liste auf bekannte Stoffe prüfen."),
        ("ℹ️", "Info", "Projekt, KI-Modell und Datenschutz."),
    ]
    columns = st.columns(4)
    for index, (icon, title, text) in enumerate(features):
        with columns[index % 4]:
            html(f"""
            <div class="feature-card">
            <div class="feature-icon">{icon}</div>
            <div class="feature-title">{title}</div>
            <div class="feature-text">{text}</div>
            </div>
            """)

    divider()
    card("""
    <div style="color:#4A3328; font-size:1.2rem; font-weight:650; font-family:Georgia,serif;">✨ Dein heutiger Fokus</div>
    <div style="color:#927A70; margin-top:0.45rem; line-height:1.6;">
    Eine gute Routine muss nicht kompliziert sein. Kleine, regelmäßige Schritte
    sind wichtiger als viele Produkte.
    </div>
    <div class="quote" style="margin-top:1rem;">
    „Weniger, aber bewusst: das ist die Idee hinter deiner Routine.“
    </div>
    """)
    st.info("Tipp: Starte mit der KI-Hautanalyse oder hake deinen Pflegeplan ab.")


# ============================================================
# SEITE: KI-HAUTANALYSE
# ============================================================


def page_analysis():
    hero("🤖 KI-Hautanalyse",
         "Lade ein Selfie hoch oder nutze deine Kamera. Die KI ordnet das Bild "
         "einem sichtbaren Hautmerkmal zu. Das Modell wurde von uns selbst trainiert.")
    card("""
    <span class="badge">KI-Analyse</span>
    <span class="badge badge-green">Privatsphäre</span>
    <p style="margin:0.8rem 0 0 0;">
    Dein Foto wird nur in dieser App verarbeitet, nicht gespeichert und
    nicht an einen externen KI-Dienst gesendet.
    </p>
    """)

    if not model_files_ready():
        show_setup_help()
        return

    n = st.session_state.reset_count
    source = st.radio("Bildquelle", ["📁 Foto hochladen", "📷 Selfie aufnehmen"],
                      horizontal=True, label_visibility="collapsed")

    # Nur EINE Quelle ist aktiv, damit nie zwei Bilder gleichzeitig analysiert werden.
    if source == "📁 Foto hochladen":
        file = st.file_uploader("Selfie hochladen (JPG, JPEG, PNG)",
                                type=["jpg", "jpeg", "png"], key=f"upload_{n}")
    else:
        st.caption("Dein Browser fragt eventuell nach der Erlaubnis für die Kamera. "
                   "Falls sie nicht funktioniert, nutze den Foto-Upload.")
        file = st.camera_input("Selfie aufnehmen", key=f"camera_{n}")

    if file is None:
        empty_state("📸", "Bereit für deine Analyse?", "Lade ein Foto hoch oder öffne deine Kamera.")
        return

    image, error = load_valid_image(file)
    if error:
        st.error(error)
        return

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Dein Foto")
    with col2:
        card("""
        <div style="font-weight:650; color:#4A3328; font-size:1.1rem;">Foto-Qualität</div>
        <p class="small" style="margin-bottom:0;">Für bessere Ergebnisse sollte dein Gesicht
        gut sichtbar, mittig im Bild und ausreichend beleuchtet sein. Das Bild wird quadratisch zugeschnitten.</p>
        """)
        for hint in check_photo_quality(image):
            st.warning(hint)

    col1, col2 = st.columns(2)
    col1.button("Bild entfernen", on_click=reset_image)
    analyze = col2.button("✨ Haut analysieren")

    if analyze:
        try:
            with st.spinner("Deine Haut wird analysiert ..."):
                results = classify(image)
            st.session_state.result = results
            st.session_state.history.append({
                "Zeit": datetime.now().strftime("%H:%M:%S"),
                "Ergebnis": results[0][0],
                "Sicherheit": f"{results[0][2]:.0%}",
            })
        except Exception as error_info:  # keine Bilddaten in Fehlermeldungen
            st.session_state.result = None
            st.error("Das KI-Modell konnte nicht geladen oder ausgeführt werden.")
            with st.expander("Technische Details"):
                st.code(f"{type(error_info).__name__}: {error_info}")

    if st.session_state.result:
        show_results(st.session_state.result)

    if st.session_state.history:
        with st.expander("Verlauf dieser Sitzung (ohne Fotos)"):
            st.table(st.session_state.history)


def show_results(results):
    space()
    hero("Analyse abgeschlossen ✨", "Hier siehst du die wichtigsten Ergebnisse.", small=True)
    top_name, _, top_score = results[0]

    if top_name == UNCLEAR_LABEL or top_score < CONFIDENCE_THRESHOLD:
        st.warning("Wir konnten dieses Bild nicht sicher auswerten. Bitte versuche ein anderes Foto.")
        st.caption(f"Kategorie: Unklar / keine Erkennung (höchster Modellwert: {top_name} mit "
                   f"{top_score:.0%}, Schwelle {CONFIDENCE_THRESHOLD:.0%}).")
    else:
        explanation, tips = CARE.get(top_name, ("", []))
        card(f"""
        <span class="badge badge-green">Höchster Modellwert</span>
        <h3 style="margin-top:0.7rem;">{top_name}</h3>
        <p>{explanation}</p>
        <div style="font-size:1.8rem; font-weight:700; color:#4A3328;">{top_score:.0%}</div>
        <div class="small">Modell-Sicherheit</div>
        """)
        if tips:
            st.markdown("### 💡 Allgemeine Pflegetipps")
            for tip in tips:
                html(f'<div class="step">🌿 {tip}</div>')

    st.markdown("### 📊 Alle Modellwerte")
    for position, (name, _, score) in enumerate(results):
        score_bar(name, score, top=(position == 0))

    st.caption(f"Das Modell wählt eine Kategorie pro Bild und erkennt nicht mehrere Merkmale gleichzeitig. "
               f"Nicht erkannt: {', '.join(NOT_SUPPORTED)}. Hohe Werte bedeuten nicht automatisch, dass das "
               f"Ergebnis stimmt. Die Werte sind keine medizinischen Messwerte.")
    st.download_button("📄 Analysebericht herunterladen (ohne Foto)", build_report(results),
                       file_name="skincare_bericht.txt", mime="text/plain")

# ============================================================
# SEITE: PFLEGEPLAN
# ============================================================


def page_routine():
    hero("🧴 Persönlicher Pflegeplan", "Eine einfache Morgen- und Abendroutine zum Abhaken.")

    skin_tips = {
        "Noch nicht sicher": "Beobachte, wie sich deine Haut mittags anfühlt, das zeigt oft den Hauttyp.",
        "Normal": "Eine einfache Basispflege genügt meist.",
        "Trocken": "Eine reichhaltigere Creme und mildes Reinigen mit lauwarmem Wasser helfen oft.",
        "Ölig": "Leichte Gel-Cremes passen oft gut. Trotzdem eincremen.",
        "Mischhaut": "Eine leichte Creme für das ganze Gesicht ist meist ein guter Start.",
        "Empfindlich": "Wenige, milde Produkte. Neues immer einzeln testen.",
    }
    focus_tips = {
        "Ausgeglichene Pflege": "Reinigen, eincremen, Sonnenschutz: mehr braucht es für den Anfang nicht.",
        "Feuchtigkeit": "Eine Creme mit Glycerin oder Hyaluronsäure kann sinnvoll sein.",
        "Unreinheiten": "Nicht komedogene Produkte wählen und nicht an Unreinheiten drücken.",
        "Rötungen": "Milde, parfümfreie Produkte bevorzugen und Reizstoffe meiden.",
        "Hautbarriere": "Auf Produkte mit Ceramiden achten und nicht zu oft peelen.",
        "Sonnenschutz": "Täglich Sonnenschutz, auch bei bewölktem Wetter.",
    }
    skin_type = st.selectbox("Welcher Hauttyp passt am ehesten zu dir?", list(skin_tips))
    focus = st.selectbox("Was möchtest du besonders berücksichtigen?", list(focus_tips))

    space()
    routines = [
        ("morning", '<span class="badge">☀️ MORGEN</span>', "Deine Morgenroutine", [
            ("Sanfte Reinigung", "Entfernt Schweiß und überschüssiges Hautfett."),
            ("Feuchtigkeit", "Eine Creme passend zu deinem Hautgefühl."),
            ("Sonnenschutz", "Der wichtigste Schritt am Morgen.")]),
        ("evening", '<span class="badge badge-purple">🌙 ABEND</span>', "Deine Abendroutine", [
            ("Reinigung", "Entfernt Make-up, Schmutz und Sonnenschutz."),
            ("Wirkstoff (optional)", "Nur, wenn er zu deiner Routine passt."),
            ("Feuchtigkeitspflege", "Unterstützt die Haut über Nacht.")]),
    ]
    for column, (prefix, badge, title, steps) in zip(st.columns(2), routines):
        with column:
            html(f'<div class="section-card">{badge}<h3>{title}</h3></div>')
            done = 0
            for step_title, description in steps:
                if st.checkbox(step_title, key=f"{prefix}_{step_title}"):
                    done += 1
                st.caption(description)
            st.progress(done / len(steps), text=f"{done} von {len(steps)} erledigt")

    space()
    html(f"""
    <div class="quote">
    <b>Dein Fokus:</b> {focus}<br>
    <span style="font-size:0.9rem;">{focus_tips[focus]}</span><br>
    <span style="font-size:0.9rem;">Hauttyp {skin_type}: {skin_tips[skin_type]}</span>
    </div>
    """)
    space()
    st.info("Die Routine ist eine allgemeine Orientierung und keine individuelle Behandlung.")

# ============================================================
# SEITE: TAGEBUCH
# ============================================================


def save_diary_entry(entry):
    entry["id"] = st.session_state.diary_next_id
    st.session_state.diary_next_id += 1
    st.session_state.diary.append(entry)


def delete_diary_entry(entry_id):
    st.session_state.diary = [e for e in st.session_state.diary if e["id"] != entry_id]


def page_diary():
    hero("📔 Pflege-Tagebuch",
         "Halte fest, wie sich deine Haut anfühlt, und entdecke Veränderungen. "
         "Die Einträge gelten nur für diese Sitzung und werden nicht gespeichert.")

    col1, col2 = st.columns(2)
    with col1:
        entry_date = st.date_input("Datum", value=date.today())
        skin_score = st.slider("Wie zufrieden bist du heute mit deiner Haut?", 1, 5, 3)
        dryness = st.slider("Trockenheit", 1, 5, 1)
    with col2:
        redness = st.slider("Rötungen", 1, 5, 1)
        impurities = st.slider("Unreinheiten", 1, 5, 1)
        note = st.text_area("Notiz", placeholder="Wie fühlt sich deine Haut heute an?", height=100)

    if st.button("💾 Tagebucheintrag speichern"):
        save_diary_entry({
            "Datum": str(entry_date), "Hautbewertung": skin_score,
            "Trockenheit": dryness, "Rötungen": redness,
            "Unreinheiten": impurities, "Notiz": note,
        })
        st.success("Dein Tagebucheintrag wurde gespeichert.")

    st.markdown("### Deine Einträge")
    diary = st.session_state.diary
    if not diary:
        st.info("Noch keine Einträge vorhanden.")
        return

    for entry in sorted(diary, key=lambda e: (e["Datum"], e["id"]), reverse=True)[:10]:
        with st.expander(f"📅 {entry['Datum']} · Hautgefühl {entry['Hautbewertung']}/5"):
            c1, c2, c3 = st.columns(3)
            c1.metric("Trockenheit", f"{entry['Trockenheit']}/5")
            c2.metric("Rötungen", f"{entry['Rötungen']}/5")
            c3.metric("Unreinheiten", f"{entry['Unreinheiten']}/5")
            if entry["Notiz"]:
                st.write(entry["Notiz"])
            st.button("Eintrag löschen", key=f"delete_{entry['id']}",
                      on_click=delete_diary_entry, args=(entry["id"],))

# ============================================================
# SEITE: STATISTIK
# ============================================================


def stat_card(number, label):
    html(f"""
    <div class="stat-card">
    <div class="stat-number">{number}</div>
    <div class="stat-label">{label}</div>
    </div>
    """)


def page_statistics():
    hero("📊 Haut-Statistik", "Dein Überblick über die Werte aus deinem Tagebuch.")

    diary = st.session_state.diary
    if not diary:
        st.info("Für deine Statistik brauchst du zuerst Tagebucheinträge.")
        empty_state("📈", "Deine Statistik entsteht hier",
                    "Je mehr Einträge du sammelst, desto interessanter wird dein Verlauf.")
        return

    df = pd.DataFrame(diary).drop(columns=["id", "Notiz"])
    df["Datum"] = pd.to_datetime(df["Datum"])
    df = df.sort_values("Datum")

    col1, col2, col3 = st.columns(3)
    with col1:
        stat_card(f"{df['Hautbewertung'].mean():.1f}/5", "Durchschnittliche Hautbewertung")
    with col2:
        stat_card(len(df), "Tagebucheinträge")
    with col3:
        stat_card(f"{df['Hautbewertung'].iloc[-1]}/5", "Letzte Bewertung")

    space()
    st.markdown("### 📈 Entwicklung deiner Hautbewertung")
    st.line_chart(df.set_index("Datum")[["Hautbewertung"]])
    st.markdown("### 🔎 Weitere Werte")
    st.line_chart(df.set_index("Datum")[["Trockenheit", "Rötungen", "Unreinheiten"]])
    st.caption("Die Statistik basiert nur auf deinen eigenen Tagebucheinträgen dieser Sitzung.")

# ============================================================
# SEITE: WIRKSTOFF-LEXIKON
# ============================================================


def page_actives():
    hero("🧪 Wirkstoff-Lexikon",
         "Entdecke wichtige Wirkstoffe der Hautpflege und erfahre, wofür sie eingesetzt werden.")

    search = st.text_input("Wirkstoff suchen", placeholder="z. B. Niacinamid oder Feuchtigkeit").strip().lower()
    selected = [(name, data) for name, data in ACTIVES.items()
                if not search or search in name.lower() or search in data[1].lower()]
    if not selected:
        st.info("Keinen passenden Wirkstoff gefunden.")
        return

    for name, (icon, category, description, benefits, tip) in selected:
        with st.expander(f"{icon} {name} · {category}"):
            html(f'<span class="badge">{category}</span><p style="margin-top:0.8rem;">{description}</p>')
            st.markdown("**Typische Eigenschaften**")
            for benefit in benefits:
                st.markdown(f"✓ {benefit}")
            st.info(f"💡 {tip}")

# ============================================================
# SEITE: QUIZ
# ============================================================


def quiz_check():
    question = QUIZ[st.session_state.quiz_index]
    answer = st.session_state.get(f"quiz_{st.session_state.quiz_index}")
    st.session_state.quiz_checked = True
    st.session_state.quiz_correct = answer == question["answer"]
    if st.session_state.quiz_correct:
        st.session_state.quiz_score += 1


def quiz_next():
    st.session_state.quiz_index += 1
    st.session_state.quiz_checked = False


def quiz_restart():
    for key in ("quiz_index", "quiz_score"):
        st.session_state[key] = 0
    st.session_state.quiz_checked = False


def page_quiz():
    hero("🎯 Hautpflege-Quiz", "Teste dein Wissen über Hautpflege und Wirkstoffe.")
    total = len(QUIZ)
    index = st.session_state.quiz_index

    if index >= total:
        card(f"""
        <div style="text-align:center;">
        <div style="font-size:3rem;">🏆</div>
        <div style="font-size:1.7rem; font-weight:700; color:#4A3328;">Quiz abgeschlossen!</div>
        <div style="font-size:1.1rem; color:#8D756A; margin-top:0.5rem;">
        Dein Ergebnis: <b>{st.session_state.quiz_score} / {total}</b>
        </div>
        </div>
        """)
        st.button("Quiz neu starten", on_click=quiz_restart)
        return

    question = QUIZ[index]
    st.progress(index / total, text=f"Frage {index + 1} von {total}")
    card(f"""
    <span class="badge">Frage {index + 1}</span>
    <h3 style="margin:0.8rem 0 0 0;">{question["q"]}</h3>
    """)

    checked = st.session_state.quiz_checked
    answer = st.radio("Antwort auswählen", question["options"], index=None,
                      key=f"quiz_{index}", label_visibility="collapsed", disabled=checked)

    if not checked:
        st.button("Antwort prüfen", on_click=quiz_check, disabled=answer is None)
        return

    if st.session_state.quiz_correct:
        st.success(f"Richtig! {question['why']}")
    else:
        st.error(f"Nicht ganz. Richtig ist: {question['answer']}. {question['why']}")
    st.button("Weiter" if index + 1 < total else "Ergebnis ansehen", on_click=quiz_next)

# ============================================================
# SEITE: INHALTSSTOFFE-CHECK
# ============================================================


def page_ingredients():
    hero("🔎 Inhaltsstoffe-Check",
         "Füge eine INCI-Liste ein und finde bekannte Wirkstoffe und ausgewählte Hinweise.")

    text = st.text_area("Zutatenliste", height=170,
                        placeholder="Aqua, Glycerin, Niacinamide, Parfum, Panthenol ...")
    if not text.strip():
        empty_state("🧪", "Zutatenliste hier einfügen",
                    "Die App sucht anschließend nach bekannten Begriffen.")
        return

    lowered = text.lower()
    found = [(keyword, icon, note) for keyword, (icon, note) in INGREDIENTS.items()
             if keyword in lowered]

    st.markdown("### Ergebnis")
    if not found:
        st.info("Keine Stoffe aus unserer kleinen Stichwortliste gefunden. "
                "Das heißt nicht, dass das Produkt für dich passt.")
        return

    for keyword, icon, note in found:
        html(f"""
        <div class="step">
        <div style="font-weight:650;">{icon} {keyword.title()}</div>
        <div class="step-desc">{note}</div>
        </div>
        """)
    st.caption("⚠️ möglicher Reizstoff · ℹ️ Wirkstoff mit Hinweisen · ✅ pflegend. "
               "Nur eine einfache Stichwortsuche, keine vollständige Produktbewertung.")

# ============================================================
# SEITE: INFO
# ============================================================


def page_about():
    hero("ℹ️ Über die SkinCareApp", "Informationen über Projekt, KI-Modell und Datenschutz.")
    card("""
    <h3>🌸 Unser Projekt</h3>
    <p>Die SkinCareApp ist ein Schulprojekt rund um Hautpflege, künstliche Intelligenz
    und digitale Gesundheitsbildung.</p>
    <p>Die App verbindet eine KI-Hautanalyse mit praktischen Funktionen wie Pflegeplan,
    Tagebuch, Statistik, Wirkstoff-Lexikon und Quiz.</p>
    """)
    classes = ", ".join(read_labels()) or "siehe labels.txt"
    test_line = f"<b>Testergebnis:</b> {TEST_RESULT_TEXT}<br>" if TEST_RESULT_TEXT else ""
    card(f"""
    <h3>🤖 Unser eigenes KI-Modell</h3>
    <p>Das Modell wurde von uns mit <b>Google Teachable Machine</b> selbst trainiert
    (Bildklassifikation, Transfer Learning auf Basis von MobileNet).</p>
    <p class="small">
    <b>Klassen:</b> {classes}<br>
    <b>Trainingsdaten:</b> {TRAINING_SOURCE}<br>
    {test_line}
    <b>Grenzen:</b> Das Modell wählt nur eine Kategorie pro Bild, erkennt Pigmentierung und trockene Haut
    nicht und kann bei ungewöhnlichen Fotos falsch liegen. Es ist keine medizinische Diagnose.
    </p>
    """)
    card("""
    <h3>🔒 Datenschutz</h3>
    <p>Fotos werden nur im Arbeitsspeicher verarbeitet, nicht gespeichert und nicht an externe
    KI-Dienste gesendet. Das Modell läuft in der App selbst. Tagebuch, Verlauf und Quiz-Stand
    gelten nur für deine Sitzung und sind beim Schließen der Seite weg.</p>
    """)
    st.warning(DISCLAIMER)

# ============================================================
# NAVIGATION UND START
# ============================================================


# ============================================================
# ERWEITERUNGEN: mehr Wirkstoffe, farbige Überschriften, Animationen, Navigation
# ============================================================
import re

# ---------- Weitere Wirkstoffe für das Lexikon ----------
# Name: (Symbol, Kategorie, Beschreibung, Eigenschaften, Tipp)
ACTIVES.update({
    "Vitamin C": ("🍊", "Antioxidans",
        "Vitamin C (Ascorbinsäure) ist ein Antioxidans und steckt häufig in Seren für ein ebenmäßigeres Hautbild.",
        ["Kann die Haut vor Umwelteinflüssen schützen", "Kann das Hautbild frischer und ebenmäßiger wirken lassen",
         "Wird oft morgens verwendet"],
        "Reine Ascorbinsäure ist empfindlich gegenüber Licht und Luft und kann reizen. "
        "Langsam einführen und tagsüber Sonnenschutz nicht vergessen."),
    "Azelainsäure": ("🌾", "Unreinheiten",
        "Azelainsäure kommt in Pflegeprodukten vor, die bei unreiner Haut und bei Rötungen eingesetzt werden.",
        ["Wird bei unreiner Haut eingesetzt", "Kann Rötungen beruhigen", "Kann das Hautbild ausgleichen"],
        "Anfangs kann sie leicht brennen oder jucken. In höherer Konzentration wird sie ärztlich verordnet. "
        "Bei starken Beschwerden bitte zum Hautarzt."),
    "Glykolsäure": ("🍋", "AHA",
        "Glykolsäure ist eine Alpha-Hydroxysäure (AHA) und wird in Peelings und Seren eingesetzt.",
        ["Löst abgestorbene Hautschüppchen an der Oberfläche", "Kann die Haut glatter wirken lassen",
         "Wird häufig in Peelings verwendet"],
        "Macht die Haut sonnenempfindlicher: tagsüber Sonnenschutz verwenden. "
        "Nicht zu oft anwenden, sonst kann die Haut gereizt werden."),
    "Milchsäure": ("🥛", "AHA",
        "Milchsäure gehört ebenfalls zu den AHAs und gilt als eher mild. Sie bindet außerdem etwas Feuchtigkeit.",
        ["Kann die Hautoberfläche sanft glätten", "Bindet Feuchtigkeit", "Wird oft für den Einstieg in Säuren gewählt"],
        "Auch hier gilt: tagsüber Sonnenschutz und nicht übertreiben."),
    "Harnstoff (Urea)": ("💧", "Feuchtigkeit",
        "Harnstoff ist ein Feuchthaltemittel, das auch natürlich in der Haut vorkommt und oft in Pflege für trockene Haut steckt.",
        ["Bindet Feuchtigkeit", "Beliebt bei trockener, rauer Haut", "In höherer Konzentration glättend"],
        "Bei sehr empfindlicher oder eingerissener Haut kann er brennen. Dann eine niedrigere Konzentration wählen."),
    "Squalan": ("🫒", "Pflegeöl",
        "Squalan ist ein leichtes Pflegeöl, das in vielen Cremes vorkommt und meist gut vertragen wird.",
        ["Macht die Haut geschmeidig", "Zieht meist schnell ein", "Passt zu vielen Hauttypen"],
        "Wenig genügt. Es passt oft auch zu Mischhaut."),
    "Mineralische UV-Filter": ("☀️", "Sonnenschutz",
        "Zinkoxid und Titandioxid sind mineralische UV-Filter, die in Sonnencremes verwendet werden.",
        ["Schützen vor UV-Strahlung", "Liegen auf der Hautoberfläche", "Werden oft bei empfindlicher Haut gewählt"],
        "Sie können einen weißlichen Film hinterlassen. Sonnenschutz braucht genug Menge und muss erneuert werden."),
    "Allantoin": ("🌼", "Beruhigend",
        "Allantoin ist ein milder Pflegewirkstoff und kommt in vielen beruhigenden Produkten vor.",
        ["Kann die Haut beruhigen", "Unterstützt ein geschmeidiges Hautgefühl", "Wird meist gut vertragen"],
        "Oft in Produkten für empfindliche oder beanspruchte Haut zu finden."),
    "Centella Asiatica (Cica)": ("🌱", "Beruhigend",
        "Centella asiatica, oft „Cica“ genannt, ist ein Pflanzenextrakt in beruhigender Pflege.",
        ["Wird in beruhigender Pflege eingesetzt", "Beliebt bei empfindlicher, geröteter Haut",
         "Passt gut in einfache Routinen"],
        "Die Wirkung hängt stark vom Produkt ab. Bei Pflanzenstoffen sind Allergien möglich: "
        "Neues zuerst an einer kleinen Stelle testen."),
    "Aloe Vera": ("🪴", "Feuchtigkeit",
        "Aloe Vera ist ein Pflanzenextrakt, der Feuchtigkeit spendet und sich kühlend anfühlt.",
        ["Spendet Feuchtigkeit", "Fühlt sich angenehm kühlend an", "Steckt in vielen Gels und Lotionen"],
        "Allergien sind möglich. Ein Aloe-Gel ersetzt keinen Sonnenschutz."),
    "Benzoylperoxid": ("🧴", "Unreinheiten",
        "Benzoylperoxid wird bei Pickeln eingesetzt und wirkt gegen Bakterien auf der Haut.",
        ["Wird gezielt bei Pickeln eingesetzt", "Kann die Haut austrocknen und reizen",
         "Gibt es in verschiedenen Konzentrationen"],
        "Niedrig anfangen und sparsam auftragen. Es kann Textilien bleichen. "
        "Bei starken Unreinheiten bitte Hautarzt fragen."),
    "Bakuchiol": ("🌸", "Anti-Aging",
        "Bakuchiol ist ein pflanzlicher Wirkstoff, der oft als sanftere Alternative zu Retinol beworben wird.",
        ["Wird in Anti-Aging-Pflege eingesetzt", "Wird oft von empfindlicher Haut besser vertragen als Retinol",
         "Zur Wirkung gibt es bisher weniger Daten als bei Retinol"],
        "Wer Retinol nicht verträgt, kann es ausprobieren. Die Wirkung ist aber weniger gut belegt."),
    "Peptide": ("🔗", "Anti-Aging",
        "Peptide sind kurze Ketten aus Aminosäuren und kommen in vielen Anti-Aging-Cremes vor.",
        ["Werden in Pflege für reifere Haut eingesetzt", "Meist gut verträglich",
         "Die Wirkung hängt stark vom Produkt ab"],
        "Kein Produkt kann Falten garantiert entfernen."),
    "Vitamin E (Tocopherol)": ("🌻", "Antioxidans",
        "Vitamin E ist ein Antioxidans und steckt in vielen Cremes und Ölen.",
        ["Pflegt und macht die Haut geschmeidig", "Wird oft zusammen mit Vitamin C verwendet",
         "Hilft, Öle in Produkten haltbar zu machen"],
        "Bei zu Unreinheiten neigender Haut können reichhaltige Vitamin-E-Öle zu schwer sein."),
    "Sheabutter": ("🌰", "Reichhaltige Pflege",
        "Sheabutter ist ein pflanzliches Fett, das viele reichhaltige Cremes enthalten.",
        ["Pflegt trockene, raue Haut", "Macht die Haut geschmeidig", "Bildet einen schützenden Film"],
        "Für fettige oder zu Unreinheiten neigende Haut kann sie zu reichhaltig sein."),
    "Teebaumöl": ("🍃", "Unreinheiten",
        "Teebaumöl ist ein ätherisches Öl, das in Produkten gegen Unreinheiten vorkommt.",
        ["Wird bei unreiner Haut eingesetzt", "Hat antibakterielle Eigenschaften",
         "In Pflegeprodukten nur in niedriger Konzentration"],
        "Nie unverdünnt auftragen. Es kann Allergien und Reizungen auslösen."),
})

# Weitere Stichwörter für den Inhaltsstoffe-Check
INGREDIENTS.update({
    "ascorbic": ("ℹ️", "Vitamin C: Antioxidans, kann reizen. Tagsüber Sonnenschutz verwenden."),
    "azelaic acid": ("ℹ️", "Azelainsäure: wird bei unreiner Haut eingesetzt, kann anfangs brennen."),
    "lactic acid": ("ℹ️", "Milchsäure (AHA): mild, macht die Haut aber sonnenempfindlicher."),
    "benzoyl peroxide": ("⚠️", "Kann stark austrocknen und reizen. Niedrig anfangen."),
    "tea tree": ("⚠️", "Teebaumöl: kann Allergien und Reizungen auslösen."),
    "melaleuca": ("⚠️", "Teebaumöl: kann Allergien und Reizungen auslösen."),
    "urea": ("✅", "Harnstoff: bindet Feuchtigkeit, gut bei trockener Haut."),
    "squalane": ("✅", "Leichtes Pflegeöl, meist gut verträglich."),
    "zinc oxide": ("✅", "Mineralischer UV-Filter, oft bei empfindlicher Haut gewählt."),
    "titanium dioxide": ("✅", "Mineralischer UV-Filter."),
    "allantoin": ("✅", "Beruhigend und pflegend."),
    "centella": ("✅", "Beruhigender Pflanzenextrakt (Cica)."),
    "aloe": ("✅", "Spendet Feuchtigkeit, fühlt sich kühlend an."),
    "bakuchiol": ("ℹ️", "Pflanzliche Retinol-Alternative, Wirkung weniger gut belegt."),
    "tocopherol": ("✅", "Vitamin E: Antioxidans, pflegend."),
    "shea": ("✅", "Reichhaltige Pflege, für sehr fettige Haut eher zu schwer."),
})

# ---------- Überschriften: Text mit Farbverlauf, Emojis behalten ihre eigene Farbe ----------
_html_ohne_titel_fix = html


def _titel_aufteilen(treffer):
    """Trennt Emojis und Satzzeichen am Rand vom Titeltext. Nur der Text bekommt den Farbverlauf."""
    attribute, text = treffer.group(1), treffer.group(2).strip()
    teile = re.match(r"^([\W\u2139]*)(.*?)(\W*)$", text, re.S)  # \u2139 = Symbol "i" (Info)
    vorne, mitte, hinten = teile.groups()
    return (f'<div class="hero-title"{attribute}><span class="emoji">{vorne}</span>'
            f'<span class="grad">{mitte}</span><span class="emoji">{hinten}</span></div>')


def html(body, sidebar=False):
    """Wie vorher, aber Überschriften werden vorher passend aufgeteilt."""
    body = re.sub(r'<div class="hero-title"([^>]*)>(.*?)</div>', _titel_aufteilen, str(body), flags=re.S)
    _html_ohne_titel_fix(body, sidebar)


# ============================================================
# BLOCK 3 (ab hier ersetzen): Einwilligung, Verknüpfungen, Quiz, Menü
# ============================================================
import random

import streamlit.components.v1 as components


def go_to(name):
    """Wechselt die Seite (für Menü-Kacheln und Link-Buttons)."""
    st.session_state.page = name
    st.session_state.scroll_top = True


def open_routine(focus):
    """Öffnet den Pflegeplan mit vorausgewähltem Fokus."""
    st.session_state["routine_focus"] = focus
    st.session_state.page = "Pflegeplan"
    st.session_state.scroll_top = True


def scroll_to_top():
    """Scrollt nach einem Seitenwechsel wieder nach oben."""
    skript = ("<script>const m = window.parent.document.querySelector('[data-testid=\"stMain\"]');"
              "if (m) {m.scrollTo({top: 0, behavior: 'smooth'});}</script>")
    if hasattr(st, "iframe"):
        st.iframe(skript, height=1)  # neuere Streamlit-Versionen
    else:
        components.html(skript, height=0)  # ältere Streamlit-Versionen


# ---------- KI-Analyse mit Einwilligung ----------
def set_consent():
    st.session_state.consent_given = st.session_state.consent_box


def page_analysis():
    hero("🤖 KI-Hautanalyse",
         "Lade ein Selfie hoch oder nutze deine Kamera. Die KI ordnet das Bild "
         "einem sichtbaren Hautmerkmal zu. Das Modell wurde von uns selbst trainiert.")
    card("""
    <span class="badge">KI-Analyse</span>
    <span class="badge badge-green">Privatsphäre</span>
    <p style="margin:0.8rem 0 0 0;">
    Wir speichern dein Foto nicht und senden es an keinen externen KI-Dienst. Die App läuft auf
    Streamlit Community Cloud: Dein Foto wird dorthin übertragen und nur für die Analyse im
    Arbeitsspeicher verarbeitet.
    </p>
    """)

    if not model_files_ready():
        show_setup_help()
        return

    # Ohne Einwilligung gibt es weder Upload noch Kamera
    consent = st.checkbox(
        "Ich bin einverstanden, dass mein Foto zur Analyse verarbeitet wird. Die App läuft auf "
        "Streamlit Community Cloud, das Foto wird dorthin übertragen und von uns nicht gespeichert.",
        value=st.session_state.get("consent_given", False), key="consent_box", on_change=set_consent)
    if not consent:
        empty_state("🔒", "Zuerst deine Einwilligung",
                    "Setze das Häkchen, dann kannst du ein Foto hochladen oder aufnehmen.")
        return

    n = st.session_state.reset_count
    source = st.radio("Bildquelle", ["📁 Foto hochladen", "📷 Selfie aufnehmen"],
                      horizontal=True, label_visibility="collapsed")

    # Nur EINE Quelle ist aktiv, damit nie zwei Bilder gleichzeitig analysiert werden.
    if source == "📁 Foto hochladen":
        file = st.file_uploader("Selfie hochladen (JPG, JPEG, PNG)",
                                type=["jpg", "jpeg", "png"], key=f"upload_{n}")
    else:
        st.caption("Dein Browser fragt eventuell nach der Erlaubnis für die Kamera. "
                   "Falls sie nicht funktioniert, nutze den Foto-Upload.")
        file = st.camera_input("Selfie aufnehmen", key=f"camera_{n}")

    if file is None:
        empty_state("📸", "Bereit für deine Analyse?", "Lade ein Foto hoch oder öffne deine Kamera.")
        return

    image, error = load_valid_image(file)
    if error:
        st.error(error)
        return

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Dein Foto")
    with col2:
        card("""
        <div style="font-weight:650; color:#4A3328; font-size:1.1rem;">Foto-Qualität</div>
        <p class="small" style="margin-bottom:0;">Für bessere Ergebnisse sollte dein Gesicht
        gut sichtbar, mittig im Bild und ausreichend beleuchtet sein. Das Bild wird quadratisch zugeschnitten.</p>
        """)
        for hint in check_photo_quality(image):
            st.warning(hint)

    col1, col2 = st.columns(2)
    col1.button("Bild entfernen", on_click=reset_image)
    analyze = col2.button("✨ Haut analysieren")

    if analyze:
        try:
            with st.spinner("Deine Haut wird analysiert ..."):
                results = classify(image)
            st.session_state.result = results
            st.session_state.history.append({
                "Zeit": datetime.now().strftime("%H:%M:%S"),
                "Ergebnis": results[0][0],
                "Sicherheit": f"{results[0][2]:.0%}",
            })
        except Exception as error_info:  # keine Bilddaten in Fehlermeldungen
            st.session_state.result = None
            st.error("Das KI-Modell konnte nicht geladen oder ausgeführt werden.")
            with st.expander("Technische Details"):
                st.code(f"{type(error_info).__name__}: {error_info}")

    if st.session_state.result:
        show_results(st.session_state.result)

    if st.session_state.history:
        with st.expander("Verlauf dieser Sitzung (ohne Fotos)"):
            st.table(st.session_state.history)


# ---------- Ergebnis mit dem Rest der App verknüpfen ----------
# Die Namen der Klassen kommen aus labels.txt. Hier steht, welche Klassen eine besondere Bedeutung haben.
LABEL_OK = "Alles in Ordnung"
LABEL_KEIN_GESICHT = "Kein Gesicht erkannt"
LABEL_ANZEIGE = {"Sichtbareporen": "Sichtbare Poren"}  # schönere Schreibweise für die Anzeige

TRAINING_SOURCE = (
    "Rötungen (600 Bilder), Hautunreinheiten (1215) und Sichtbare Poren (600): Kaggle-Datensatz "
    "„Facial Skin (Acne, Pigmentation, Pores, Wrinkles)“ von shijo96john. "
    "Alles in Ordnung (1028): Kaggle-Datensatz „Human Faces Dataset“ von kaustubhdhote. "
    "Kein Gesicht erkannt (4630): Kaggle-Datensatz „Random Image Sample Dataset“ von pankajkumar2002."
)


def read_labels():
    """Liest labels.txt (Zeilen wie '0 Rötungen'). Gibt eine Liste der Namen zurück."""
    path = find_file(LABELS_FILE)
    if path is None:
        return []
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        name = parts[1] if len(parts) == 2 and parts[0].isdigit() else line
        names.append(LABEL_ANZEIGE.get(name, name))
    return names


# Erklärung und Tipps, wenn das Modell keine der drei Auffälligkeiten sieht
CARE_OK = ("Das Modell erkennt auf deinem Foto keine der drei Auffälligkeiten "
           "(Rötungen, Hautunreinheiten, sichtbare Poren). Das ist keine Garantie und keine Diagnose.", [
    "Eine einfache Basispflege genügt meist: reinigen, eincremen, Sonnenschutz.",
    "Täglich Sonnenschutz verwenden.",
    "Bei Beschwerden oder auffälligen Veränderungen der Haut ärztlichen Rat holen."])

# Klasse: (Fokus im Pflegeplan, passende Wirkstoffe aus dem Lexikon)
VERKNUEPFUNG = {
    "Rötungen": ("Rötungen", ["Niacinamid", "Centella Asiatica (Cica)", "Panthenol"]),
    "Hautunreinheiten": ("Unreinheiten", ["Salicylsäure", "Niacinamid", "Azelainsäure"]),
    "Sichtbare Poren": ("Ausgeglichene Pflege", ["Niacinamid", "Salicylsäure", "Hyaluronsäure"]),
}


def show_connections(results):
    """Zeigt nach einem sicheren Ergebnis passende Wirkstoffe und Links zu den anderen Seiten."""
    top_name, _, top_score = results[0]
    if top_score < CONFIDENCE_THRESHOLD or top_name not in VERKNUEPFUNG:
        return
    focus, names = VERKNUEPFUNG[top_name]
    names = [name for name in names if name in ACTIVES]

    divider()
    section_title("Wie geht es weiter?")
    st.markdown(f"Zu **{top_name}** werden in der Pflege häufig diese Wirkstoffe genannt. "
                "Das ist keine Empfehlung und keine Behandlung.")
    for column, name in zip(st.columns(len(names)), names):
        icon, category, _, benefits, _ = ACTIVES[name]
        with column:
            html(f"""
            <div class="feature-card">
            <div class="feature-icon">{icon}</div>
            <div class="feature-title">{name}</div>
            <div class="feature-text">{category}: {benefits[0]}</div>
            </div>
            """)

    col1, col2, col3 = st.columns(3)
    col1.button("Wirkstoffe ansehen", key="link_actives", on_click=go_to, args=("Wirkstoffe",))
    col2.button(f"Pflegeplan: Fokus {focus}", key="link_routine", on_click=open_routine, args=(focus,))
    col3.button("Produkt prüfen", key="link_ingredients", on_click=go_to, args=("Inhaltsstoffe",))


def show_results(results):
    """Zeigt das Ergebnis: kein Gesicht, unsicher, alles in Ordnung oder eine Auffälligkeit."""
    space()
    hero("Analyse abgeschlossen ✨", "Hier siehst du die wichtigsten Ergebnisse.", small=True)
    top_name, _, top_score = results[0]

    if top_name == LABEL_KEIN_GESICHT:
        st.warning("Auf diesem Foto wurde kein Gesicht erkannt. Bitte lade ein Selfie hoch, "
                   "auf dem dein Gesicht gut sichtbar ist.")
        st.caption(f"Höchster Modellwert: {top_name} mit {top_score:.0%}.")
    elif top_score < CONFIDENCE_THRESHOLD:
        st.warning("Wir konnten dieses Bild nicht sicher auswerten. Bitte versuche ein anderes Foto.")
        st.caption(f"Höchster Modellwert: {top_name} mit {top_score:.0%}, "
                   f"Schwelle {CONFIDENCE_THRESHOLD:.0%}.")
    else:
        explanation, tips = CARE_OK if top_name == LABEL_OK else CARE.get(top_name, ("", []))
        card(f"""
        <span class="badge badge-green">Höchster Modellwert</span>
        <h3 style="margin-top:0.7rem;">{top_name}</h3>
        <p>{explanation}</p>
        <div style="font-size:1.8rem; font-weight:700; color:#4A3328;">{top_score:.0%}</div>
        <div class="small">Modell-Sicherheit</div>
        """)
        if tips:
            st.markdown("### 💡 Allgemeine Pflegetipps")
            for tip in tips:
                html(f'<div class="step">🌿 {tip}</div>')

    st.markdown("### 📊 Alle Modellwerte")
    for position, (name, _, score) in enumerate(results):
        score_bar(name, score, top=(position == 0))

    st.caption(f"Das Modell wählt eine Kategorie pro Bild und erkennt nicht mehrere Merkmale gleichzeitig. "
               f"Nicht erkannt: {', '.join(NOT_SUPPORTED)}. Hohe Werte bedeuten nicht automatisch, dass das "
               f"Ergebnis stimmt. Die Werte sind keine medizinischen Messwerte.")
    st.download_button("📄 Analysebericht herunterladen (ohne Foto)", build_report(results),
                       file_name="skincare_bericht.txt", mime="text/plain")
    show_connections(results)


# ---------- Pflegeplan: Fokus kann vom Ergebnis vorausgewählt werden ----------
def page_routine():
    hero("🧴 Persönlicher Pflegeplan", "Eine einfache Morgen- und Abendroutine zum Abhaken.")

    skin_tips = {
        "Noch nicht sicher": "Beobachte, wie sich deine Haut mittags anfühlt, das zeigt oft den Hauttyp.",
        "Normal": "Eine einfache Basispflege genügt meist.",
        "Trocken": "Eine reichhaltigere Creme und mildes Reinigen mit lauwarmem Wasser helfen oft.",
        "Ölig": "Leichte Gel-Cremes passen oft gut. Trotzdem eincremen.",
        "Mischhaut": "Eine leichte Creme für das ganze Gesicht ist meist ein guter Start.",
        "Empfindlich": "Wenige, milde Produkte. Neues immer einzeln testen.",
    }
    focus_tips = {
        "Ausgeglichene Pflege": "Reinigen, eincremen, Sonnenschutz: mehr braucht es für den Anfang nicht.",
        "Feuchtigkeit": "Eine Creme mit Glycerin oder Hyaluronsäure kann sinnvoll sein.",
        "Unreinheiten": "Nicht komedogene Produkte wählen und nicht an Unreinheiten drücken.",
        "Rötungen": "Milde, parfümfreie Produkte bevorzugen und Reizstoffe meiden.",
        "Hautbarriere": "Auf Produkte mit Ceramiden achten und nicht zu oft peelen.",
        "Sonnenschutz": "Täglich Sonnenschutz, auch bei bewölktem Wetter.",
    }
    skin_type = st.selectbox("Welcher Hauttyp passt am ehesten zu dir?", list(skin_tips))
    focus = st.selectbox("Was möchtest du besonders berücksichtigen?", list(focus_tips), key="routine_focus")

    space()
    routines = [
        ("morning", '<span class="badge">☀️ MORGEN</span>', "Deine Morgenroutine", [
            ("Sanfte Reinigung", "Entfernt Schweiß und überschüssiges Hautfett."),
            ("Feuchtigkeit", "Eine Creme passend zu deinem Hautgefühl."),
            ("Sonnenschutz", "Der wichtigste Schritt am Morgen.")]),
        ("evening", '<span class="badge badge-purple">🌙 ABEND</span>', "Deine Abendroutine", [
            ("Reinigung", "Entfernt Make-up, Schmutz und Sonnenschutz."),
            ("Wirkstoff (optional)", "Nur, wenn er zu deiner Routine passt."),
            ("Feuchtigkeitspflege", "Unterstützt die Haut über Nacht.")]),
    ]
    for column, (prefix, badge, title, steps) in zip(st.columns(2), routines):
        with column:
            html(f'<div class="section-card">{badge}<h3>{title}</h3></div>')
            done = 0
            for step_title, description in steps:
                if st.checkbox(step_title, key=f"{prefix}_{step_title}"):
                    done += 1
                st.caption(description)
            st.progress(done / len(steps), text=f"{done} von {len(steps)} erledigt")

    space()
    html(f"""
    <div class="quote">
    <b>Dein Fokus:</b> {focus}<br>
    <span style="font-size:0.9rem;">{focus_tips[focus]}</span><br>
    <span style="font-size:0.9rem;">Hauttyp {skin_type}: {skin_tips[skin_type]}</span>
    </div>
    """)
    space()
    st.info("Die Routine ist eine allgemeine Orientierung und keine individuelle Behandlung.")


# ---------- Quiz: 20 Fragen, jede Runde 8 zufällige, gemischte Antworten ----------
QUIZ_RUNDE = 8

QUIZ = [
    {"cat": "Routine", "q": "Welcher Schritt gehört morgens besonders zur Basisroutine?",
     "options": ["Sonnenschutz", "Sehr starkes Peeling", "Parfüm auf die Haut", "Gesicht mit heißem Wasser waschen"],
     "answer": "Sonnenschutz",
     "why": "Sonnenschutz ist ein wichtiger Teil einer allgemeinen Morgenroutine."},
    {"cat": "Wirkstoffe", "q": "Welcher Wirkstoff wird häufig mit Feuchtigkeitspflege verbunden?",
     "options": ["Hyaluronsäure", "Parfum", "Menthol", "Alkohol Denat."],
     "answer": "Hyaluronsäure",
     "why": "Hyaluronsäure wird häufig als feuchtigkeitsbindender Wirkstoff eingesetzt."},
    {"cat": "Hauttypen", "q": "Was ist bei empfindlicher Haut grundsätzlich sinnvoll?",
     "options": ["Milde Pflege verwenden", "Jeden Tag stark peelen", "Sehr heißes Wasser benutzen",
                 "Möglichst viele Produkte gleichzeitig"],
     "answer": "Milde Pflege verwenden",
     "why": "Eine einfache, milde Routine hilft, unnötige Reizung zu vermeiden."},
    {"cat": "Wirkstoffe", "q": "Welcher Wirkstoff gehört zur Vitamin-A-Gruppe?",
     "options": ["Retinol", "Glycerin", "Hyaluronsäure", "Panthenol"],
     "answer": "Retinol",
     "why": "Retinol gehört zu den Vitamin-A-Derivaten."},
    {"cat": "Gesundheit", "q": "Was sollte man bei einem schmerzhaften Hautproblem tun?",
     "options": ["Bei Bedarf ärztlich abklären lassen", "Immer selbst ausdrücken", "Sehr stark schrubben",
                 "Das Problem ignorieren"],
     "answer": "Bei Bedarf ärztlich abklären lassen",
     "why": "Starke oder schmerzhafte Hautprobleme sollten professionell abgeklärt werden."},
    {"cat": "Sonnenschutz", "q": "Wie oft sollte man bei längerem Aufenthalt in der Sonne nachcremen?",
     "options": ["Etwa alle 2 Stunden und nach dem Schwimmen", "Nur einmal morgens", "Nur bei Sonnenbrand",
                 "Gar nicht, wenn man LSF 50 benutzt"],
     "answer": "Etwa alle 2 Stunden und nach dem Schwimmen",
     "why": "Der Schutz lässt durch Schwitzen, Abrieb und Wasser nach. Deshalb regelmäßig nachcremen."},
    {"cat": "Sonnenschutz", "q": "Braucht man auch an bewölkten Tagen Sonnenschutz?",
     "options": ["Ja, UV-Strahlung dringt auch durch Wolken", "Nein, nur bei strahlendem Sonnenschein",
                 "Nur im Winter", "Nur am Strand"],
     "answer": "Ja, UV-Strahlung dringt auch durch Wolken",
     "why": "Ein großer Teil der UV-Strahlung kommt auch bei Bewölkung an."},
    {"cat": "Sonnenschutz", "q": "Wofür steht die Abkürzung LSF?",
     "options": ["Lichtschutzfaktor", "Langzeit-Schutz-Formel", "Leichter Sonnen-Film", "Luft-Schutz-Filter"],
     "answer": "Lichtschutzfaktor",
     "why": "Der Lichtschutzfaktor gibt an, wie stark ein Produkt vor UVB-Strahlung schützt."},
    {"cat": "Reinigung", "q": "Welches Wasser ist für die Gesichtsreinigung meist am besten?",
     "options": ["Lauwarmes Wasser", "Sehr heißes Wasser", "Eiskaltes Wasser", "Gar kein Wasser"],
     "answer": "Lauwarmes Wasser",
     "why": "Sehr heißes Wasser kann die Haut austrocknen und reizen. Lauwarm ist meist angenehmer."},
    {"cat": "Reinigung", "q": "Warum sollte man Peelings nicht zu oft anwenden?",
     "options": ["Sie können die Hautbarriere reizen", "Sie machen die Haut dauerhaft glatter",
                 "Sie ersetzen den Sonnenschutz", "Sie lassen Poren verschwinden"],
     "answer": "Sie können die Hautbarriere reizen",
     "why": "Zu häufiges Peelen kann die Haut empfindlich machen und austrocknen."},
    {"cat": "Hauttypen", "q": "Welche Haut glänzt oft an Stirn und Nase, ist an den Wangen aber normal oder trocken?",
     "options": ["Mischhaut", "Trockene Haut", "Normale Haut", "Sehr empfindliche Haut"],
     "answer": "Mischhaut",
     "why": "Bei Mischhaut ist die T-Zone (Stirn, Nase, Kinn) oft fettiger als der Rest des Gesichts."},
    {"cat": "Hauttypen", "q": "Was bedeutet „nicht komedogen“ auf einem Pflegeprodukt?",
     "options": ["Es soll die Poren möglichst nicht verstopfen", "Es enthält keine Duftstoffe", "Es ist vegan",
                 "Es ist wasserfest"],
     "answer": "Es soll die Poren möglichst nicht verstopfen",
     "why": "Komedogene Produkte können Mitesser begünstigen. Nicht komedogene sind darauf ausgelegt, das zu vermeiden."},
    {"cat": "Wirkstoffe", "q": "Wofür steht die Abkürzung AHA in der Hautpflege?",
     "options": ["Alpha-Hydroxysäure", "Anti-Haut-Alterung", "Aktiver Haut-Aufbau", "Allergie-Hemmender Wirkstoff"],
     "answer": "Alpha-Hydroxysäure",
     "why": "AHAs wie Glykolsäure oder Milchsäure werden in Peelings und Seren verwendet."},
    {"cat": "Wirkstoffe", "q": "Was sollte man nach der Anwendung von AHA-Säuren tagsüber besonders beachten?",
     "options": ["Sonnenschutz verwenden", "Mehr Parfüm auftragen", "Heißer duschen", "Nichts Besonderes"],
     "answer": "Sonnenschutz verwenden",
     "why": "AHAs können die Haut sonnenempfindlicher machen."},
    {"cat": "Wirkstoffe", "q": "Welcher Stoff ist ein mineralischer UV-Filter?",
     "options": ["Zinkoxid", "Niacinamid", "Glycerin", "Panthenol"],
     "answer": "Zinkoxid",
     "why": "Zinkoxid und Titandioxid sind mineralische UV-Filter und liegen auf der Hautoberfläche."},
    {"cat": "Wirkstoffe", "q": "Wie führt man Retinol am besten ein?",
     "options": ["Langsam, an wenigen Abenden pro Woche, tagsüber mit Sonnenschutz",
                 "Sofort jeden Tag in hoher Konzentration", "Nur mittags", "Zusammen mit mehreren Säuren am selben Abend"],
     "answer": "Langsam, an wenigen Abenden pro Woche, tagsüber mit Sonnenschutz",
     "why": "So kann sich die Haut daran gewöhnen. Retinol kann reizen und die Haut sonnenempfindlicher machen."},
    {"cat": "Hautbarriere", "q": "Welche Stoffe unterstützen die Hautbarriere?",
     "options": ["Ceramide", "Menthol", "Alkohol Denat.", "Parfum"],
     "answer": "Ceramide",
     "why": "Ceramide sind natürliche Bestandteile der Hautbarriere und kommen auch in Pflegeprodukten vor."},
    {"cat": "Routine", "q": "In welcher Reihenfolge trägt man Pflegeprodukte meist auf?",
     "options": ["Von dünnflüssig (z. B. Serum) zu reichhaltig (z. B. Creme)", "Erst Creme, dann Serum",
                 "Alles zusammen mischen", "Erst Sonnenschutz, dann Reinigung"],
     "answer": "Von dünnflüssig (z. B. Serum) zu reichhaltig (z. B. Creme)",
     "why": "Dünne Produkte ziehen leichter ein. Der Sonnenschutz kommt morgens als letzter Schritt."},
    {"cat": "Gesundheit", "q": "Warum sollte man Pickel nicht ausdrücken?",
     "options": ["Es kann Entzündungen und Narben fördern", "Sie wachsen dann immer nach", "Es ist verboten",
                 "Die Haut wird dadurch dauerhaft trocken"],
     "answer": "Es kann Entzündungen und Narben fördern",
     "why": "Durch Ausdrücken können Bakterien tiefer in die Haut gelangen und die Haut wird gereizt."},
    {"cat": "Hauttypen", "q": "Was ist sinnvoll, wenn man ein neues Produkt bei empfindlicher Haut ausprobiert?",
     "options": ["Zuerst an einer kleinen Stelle testen", "Mehrere neue Produkte gleichzeitig verwenden",
                 "Sofort das ganze Gesicht eincremen", "Nur nachts verwenden"],
     "answer": "Zuerst an einer kleinen Stelle testen",
     "why": "So erkennt man mögliche Reaktionen früh. Neue Produkte am besten einzeln einführen."},
]


def quiz_start():
    """Startet eine neue Runde mit zufälligen Fragen und gemischten Antworten."""
    state = st.session_state
    state.quiz_round = state.get("quiz_round", 0) + 1
    order = random.sample(range(len(QUIZ)), min(QUIZ_RUNDE, len(QUIZ)))
    state.quiz_order = order
    state.quiz_options = {i: random.sample(QUIZ[i]["options"], len(QUIZ[i]["options"])) for i in order}
    state.quiz_index = 0
    state.quiz_score = 0
    state.quiz_checked = False
    state.quiz_correct = False
    state.quiz_wrong = []


def quiz_check():
    state = st.session_state
    question_id = state.quiz_order[state.quiz_index]
    answer = state.get(f"quiz_{state.quiz_round}_{state.quiz_index}")
    state.quiz_checked = True
    state.quiz_correct = answer == QUIZ[question_id]["answer"]
    if state.quiz_correct:
        state.quiz_score += 1
    else:
        state.quiz_wrong.append((question_id, answer))


def quiz_next():
    st.session_state.quiz_index += 1
    st.session_state.quiz_checked = False


def quiz_result(total):
    score = st.session_state.quiz_score
    if score / total >= 0.9:
        title, text = "Hautpflege-Profi", "Wow, du kennst dich richtig gut aus!"
    elif score / total >= 0.6:
        title, text = "Gut dabei", "Solides Wissen. Ein paar Dinge kannst du noch vertiefen."
    else:
        title, text = "Noch Luft nach oben", "Schau ins Wirkstoff-Lexikon und probiere eine neue Runde."
    card(f"""
    <div style="text-align:center;">
    <div style="font-size:3rem;">🏆</div>
    <div style="font-size:1.7rem; font-weight:700; color:#9C4A5C; font-family:Georgia,serif;">{title}</div>
    <div style="font-size:1.1rem; color:#8D756A; margin-top:0.5rem;">
    Dein Ergebnis: <b>{score} / {total}</b><br>{text}
    </div>
    </div>
    """)

    wrong = st.session_state.quiz_wrong
    if wrong:
        st.markdown("### Das kannst du dir noch einmal ansehen")
        for question_id, given in wrong:
            question = QUIZ[question_id]
            with st.expander(question["q"]):
                st.write(f"Deine Antwort: {given}")
                st.write(f"Richtig: {question['answer']}")
                st.info(question["why"])
    else:
        st.success("Alle Fragen richtig!")

    col1, col2 = st.columns(2)
    col1.button("Neue Runde", on_click=quiz_start)
    col2.button("Wirkstoff-Lexikon öffnen", key="quiz_to_actives", on_click=go_to, args=("Wirkstoffe",))


def page_quiz():
    hero("🎯 Hautpflege-Quiz",
         f"Teste dein Wissen über Hautpflege. Jede Runde hat {QUIZ_RUNDE} zufällige Fragen "
         f"aus {len(QUIZ)}, die Antworten sind gemischt.")
    if "quiz_order" not in st.session_state:
        quiz_start()

    order = st.session_state.quiz_order
    total = len(order)
    index = st.session_state.quiz_index
    if index >= total:
        quiz_result(total)
        return

    question_id = order[index]
    question = QUIZ[question_id]
    st.progress(index / total, text=f"Frage {index + 1} von {total} · Punkte: {st.session_state.quiz_score}")
    card(f"""
    <span class="badge">{question["cat"]}</span>
    <h3 style="margin:0.8rem 0 0 0;">{question["q"]}</h3>
    """)

    checked = st.session_state.quiz_checked
    answer = st.radio("Antwort auswählen", st.session_state.quiz_options[question_id], index=None,
                      key=f"quiz_{st.session_state.quiz_round}_{index}",
                      label_visibility="collapsed", disabled=checked)

    if not checked:
        st.button("Antwort prüfen", on_click=quiz_check, disabled=answer is None)
        return

    if st.session_state.quiz_correct:
        st.success(f"Richtig! {question['why']}")
    else:
        st.error(f"Nicht ganz. Richtig ist: {question['answer']}. {question['why']}")
    st.button("Weiter" if index + 1 < total else "Ergebnis ansehen", on_click=quiz_next)


PAGES = {
    "Start": ("home", page_home),
    "KI-Analyse": ("psychology", page_analysis),
    "Pflegeplan": ("spa", page_routine),
    "Tagebuch": ("menu_book", page_diary),
    "Statistik": ("bar_chart", page_statistics),
    "Wirkstoffe": ("science", page_actives),
    "Quiz": ("quiz", page_quiz),
    "Inhaltsstoffe": ("fact_check", page_ingredients),
    "Info": ("info", page_about),
}

# ---------- Design: Farben, Menü-Kacheln, Buttons, Animationen ----------
html("""
<style>
/* Seitenleiste ausblenden: die Navigation steht oben */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {
    display: none !important;
}

/* ----- Farbige Überschriften ----- */
.hero-title {
    background: none !important; -webkit-background-clip: border-box !important; background-clip: border-box !important;
    -webkit-text-fill-color: initial !important; color: #4A3328;
}
.grad {
    background: linear-gradient(90deg, #9C4A5C, #D4768A, #E39A7B, #D4768A, #9C4A5C);
    background-size: 200% auto;
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; color: transparent;
    animation: shimmer 9s linear infinite;
}
.hero-title .emoji {-webkit-text-fill-color: initial; color: initial;}
@keyframes shimmer {
    from {background-position: 0% center;}
    to {background-position: 200% center;}
}
h2, h3 {color: #9C4A5C !important;}
.section-title {
    border-left: 4px solid #D4768A;
    background: linear-gradient(90deg, #9C4A5C, #D4768A); -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; color: transparent;
}
.hero-eyebrow {color: #D4768A;}
.stat-chip b {color: #D4768A;}

/* ----- Kopfzeile ----- */
.brand {display: flex; align-items: center; justify-content: center; gap: 0.9rem; margin-bottom: 1.2rem;}
.brand .logo-badge {margin: 0; width: 50px; height: 50px; font-size: 1.5rem;}
.brand-name {font-family: Georgia, 'Times New Roman', serif; font-size: 1.7rem; font-weight: 700; line-height: 1.1;}
.brand-tag {color: #967D72; font-size: 0.72rem; letter-spacing: 0.14em;}

/* ----- Menü: quadratische Kacheln ----- */
.st-key-menu {
    display: grid !important; grid-template-columns: repeat(3, minmax(0, 120px));
    justify-content: center; gap: 0.8rem; margin-bottom: 1.8rem;
}
.st-key-menu > div {width: 100% !important;}
.st-key-menu .stButton {width: 100%;}
.st-key-menu button {
    width: 100%; aspect-ratio: 1 / 1; height: auto; min-height: 0; padding: 0.5rem;
    border-radius: 22px; border: 1.5px solid rgba(216,167,160,0.55);
    background: rgba(255,255,255,0.88); color: #7A5F54;
    box-shadow: 0 8px 20px rgba(93,60,50,0.09);
    transition: transform 0.3s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.25s ease, background 0.25s ease;
}
.st-key-menu button > div {width: 100%; height: 100%;}
.st-key-menu button > div > span {
    width: 100%; height: 100%; flex-direction: column; align-items: center; justify-content: center; gap: 0.45rem;
}
.st-key-menu button [data-testid="stIconMaterial"] {font-size: 2.1rem !important; color: #D4768A; transition: color 0.2s ease;}
.st-key-menu button p {margin: 0; font-size: 0.86rem; font-weight: 700; letter-spacing: 0.01em; color: #7A5F54;}
.st-key-menu button:hover {
    transform: translateY(-7px) rotate(-2.5deg) scale(1.05);
    box-shadow: 0 18px 34px rgba(183,127,118,0.28); background: #FFFFFF; border-color: #D4768A;
}
.st-key-menu button:hover [data-testid="stIconMaterial"] {animation: iconhop 0.55s ease;}
@keyframes iconhop {
    0%, 100% {transform: translateY(0);}
    35% {transform: translateY(-8px) scale(1.15);}
    65% {transform: translateY(0) scale(0.95);}
}
.st-key-menu button:active {
    transform: scale(0.84) !important; box-shadow: 0 0 0 10px rgba(212,118,138,0.28) !important;
}
@keyframes tilepop {
    0% {transform: scale(0.78) rotate(-8deg);}
    55% {transform: translateY(-6px) scale(1.12) rotate(3deg);}
    100% {transform: translateY(-4px) scale(1) rotate(0);}
}
@media (min-width: 1000px) {
    .st-key-menu {grid-template-columns: repeat(9, minmax(0, 1fr)); gap: 0.6rem;}
    .st-key-menu button {padding: 0.3rem;}
    .st-key-menu button [data-testid="stIconMaterial"] {font-size: 1.9rem !important;}
    .st-key-menu button p {font-size: 0.78rem;}
}
@media (max-width: 640px) {
    .st-key-menu {grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.6rem;}
    .st-key-menu button [data-testid="stIconMaterial"] {font-size: 1.7rem !important;}
    .st-key-menu button p {font-size: 0.74rem;}
    .hero-title {font-size: 1.9rem !important;}
    .hero {padding: 1.6rem 1.4rem;}
}

/* ----- Andere Buttons: Glanz beim Darüberfahren, deutlicher Drück-Effekt mit Ring ----- */
.stButton > button, .stDownloadButton > button {position: relative; overflow: hidden;}
.stButton > button:before, .stDownloadButton > button:before {
    content: ""; position: absolute; top: 0; left: -120%; width: 70%; height: 100%;
    background: linear-gradient(120deg, transparent, rgba(255,255,255,0.55), transparent);
    transform: skewX(-20deg); transition: left 0.7s ease; pointer-events: none;
}
.stButton > button:hover:before, .stDownloadButton > button:hover:before {left: 150%;}
.stButton > button:active, .stDownloadButton > button:active {
    transform: scale(0.9); box-shadow: 0 0 0 8px rgba(216,167,160,0.38);
}

/* ----- Einblend-Animationen: Seiten und Ergebnisse gleiten sanft herein ----- */
@keyframes fadeup {
    from {opacity: 0; transform: translateY(16px);}
    to {opacity: 1; transform: translateY(0);}
}
.hero, .section-card, .feature-card, .stat-chip, .stat-card, .step, .bar-row, .quote {
    animation: fadeup 0.55s ease backwards;
}
/* Ergebnis-Balken wachsen von links nach rechts */
@keyframes grow {from {transform: scaleX(0);}}
.bar-fill {transform-origin: left center; animation: grow 0.9s cubic-bezier(0.2, 0.8, 0.2, 1) backwards;}

@media (prefers-reduced-motion: reduce) {
    .grad, .hero, .section-card, .feature-card, .stat-chip, .stat-card, .step, .bar-row, .quote, .bar-fill,
    .st-key-menu button:hover [data-testid="stIconMaterial"] {animation: none;}
    .st-key-menu button, .stButton > button, .stDownloadButton > button {transition: none;}
    .stButton > button:before, .stDownloadButton > button:before {display: none;}
}
</style>
""")

if "page" not in st.session_state:
    st.session_state.page = "Start"


html("""
<div class="brand">
<div class="logo-badge">🌸</div>
<div>
<div class="brand-name"><span class="grad">SkinCareApp</span></div>
<div class="brand-tag">DEINE PERSÖNLICHE SKINCARE-WELT</div>
</div>
</div>
""")

# Menü: eine quadratische Kachel pro Seite (Symbole sind Material-Icons, keine Emojis)
with st.container(key="menu"):
    for index, (name, (icon, _)) in enumerate(PAGES.items()):
        st.button(name, key=f"navbtn_{index}", icon=f":material/{icon}:", on_click=go_to, args=(name,))

# Die aktive Kachel bekommt Farbe, Schatten und eine Pop-Animation
aktiv = list(PAGES).index(st.session_state.page)
html("""
<style>
.st-key-navbtn_AKTIV button {
    background: linear-gradient(135deg, #D4768A, #E39A7B) !important; border-color: transparent !important;
    box-shadow: 0 16px 32px rgba(212,118,138,0.45) !important;
    transform: translateY(-4px); animation: tilepop 0.5s cubic-bezier(0.34, 1.56, 0.64, 1);
}
.st-key-navbtn_AKTIV button p, .st-key-navbtn_AKTIV button [data-testid="stIconMaterial"] {color: #FFFFFF !important;}
</style>
""".replace("AKTIV", str(aktiv)))

if st.session_state.pop("scroll_top", False):
    scroll_to_top()

PAGES[st.session_state.page][1]()

divider()
html(f"""
<div class="site-footer">
🌸 SkinCareApp · Schulprojekt<br>
{DISCLAIMER}
</div>
""")
