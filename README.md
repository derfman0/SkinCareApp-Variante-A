# SkinCareApp (Variante A: eigenes Modell mit Teachable Machine)

Streamlit-App, die ein Selfie mit einem **selbst trainierten** KI-Modell einer sichtbaren
Hautmerkmal-Kategorie zuordnet. Schulprojekt, keine medizinische Diagnose.

Live-App: (hier den Streamlit-Link einfügen)

## Funktionen
KI-Hautanalyse (Upload oder Kamera) mit Foto-Qualitätscheck, Pflegeplan, Tagebuch, Statistik,
Wirkstoff-Lexikon, Quiz, Inhaltsstoffe-Check.

## Eigenes Modell
- Erstellt mit Google Teachable Machine (Image Project, Standard image model), Export als Keras (`keras_model.h5`)
- Klassen (`labels.txt`): Rötungen, Hautunreinheiten, Sichtbare Poren, Unklar
- Eingabe: 224 x 224 Pixel, Bild wird quadratisch zugeschnitten, Werte von -1 bis 1
- Nicht erkannt: Pigmentierung, trockene Haut

### Trainingsdaten (bitte selbst ausfüllen, nur echte Angaben)
- Quelle der Bilder: Kaggle, "Facial Skin (Acne, Pigmentation, Pores, Wrinkles)" von shijo96john
  (https://www.kaggle.com/datasets/shijo96john/facial-skin-acne-pigmentation-pores-wrinkles)
- Lizenz des Datensatzes: (auf der Kaggle-Seite unter "License" nachsehen und hier eintragen)
- Weitere Quellen (z. B. für die Klasse "Unklar"): (eintragen)
- Anzahl Trainingsbilder pro Klasse: Rötungen ___ / Hautunreinheiten ___ / Sichtbare Poren ___ / Unklar ___
- Trainingseinstellungen (Epochen, Batch-Größe, Lernrate): ___
- Genauigkeit laut Teachable Machine ("Under the hood"): ___

### Eigener Test (nur Bilder, die nicht im Training waren)
| Klasse | Testbilder | richtig erkannt |
|---|---|---|
| Rötungen | ___ | ___ |
| Hautunreinheiten | ___ | ___ |
| Sichtbare Poren | ___ | ___ |
| Unklar | ___ | ___ |

## Technischer Hinweis
Teachable-Machine-Modelle (`.h5`) lassen sich mit neuem Keras 3 nicht direkt laden
(Fehler bei `DepthwiseConv2D` / `groups`). Die App nutzt deshalb `tf-keras` (Keras 2) und entfernt
beim Laden die unbekannte Einstellung `groups`.

## Lokal starten
```
pip install -r requirements.txt
streamlit run app.py
```
`keras_model.h5` und `labels.txt` müssen im selben Ordner wie `app.py` liegen.

## Datenschutz
Das Modell läuft in der App selbst. Fotos werden nur im Arbeitsspeicher verarbeitet,
nicht gespeichert und nicht an externe KI-Dienste gesendet.

## Deployment
GitHub-Repository -> share.streamlit.io -> Hauptdatei app.py -> Deploy (Python 3.11 oder 3.12).
