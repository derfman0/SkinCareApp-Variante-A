# SkinCareApp (Variante A: eigenes Modell mit Teachable Machine)

Streamlit-App, die ein Selfie mit einem **selbst trainierten** KI-Modell einer sichtbaren
Hautmerkmal-Kategorie zuordnet. Schulprojekt, keine medizinische Diagnose.

Live-App: https://github.com/derfman0/SkinCareApp-Variante-A

## Funktionen
- KI-Hautanalyse (Upload oder Kamera) mit Einwilligung vor der Analyse und Foto-Qualitätscheck
- Ergebnis mit passenden Wirkstoffen aus dem Lexikon und Link zum Pflegeplan (Fokus wird vorausgewählt)
- Pflegeplan, Tagebuch, Statistik, Wirkstoff-Lexikon (23 Wirkstoffe), Inhaltsstoffe-Check
- Quiz mit 20 Fragen (jede Runde 8 zufällige Fragen)

## Dateien im Repository
| Datei | Zweck |
|---|---|
| `app.py` | die Streamlit-App |
| `keras_model.h5` | das trainierte Modell (Export aus Teachable Machine) |
| `labels.txt` | die Namen der Klassen |
| `requirements.txt` | benötigte Python-Pakete |
| `evaluate.py` | Auswertung des Modells mit eigenen Testbildern |
| `.streamlit/config.toml` | Farben und Einstellungen der App |

## Eigenes Modell
- Erstellt mit Google Teachable Machine (Image Project, Standard image model), Export als Keras (`keras_model.h5`)
- Klassen (`labels.txt`): Hautunreinheiten, Rötungen, Sichtbare Poren, Kein Gesicht erkannt, Alles in Ordnung
- Aufbau (aus der Modelldatei ausgelesen): MobileNetV2-Basis mit einem Kopf aus 100 Neuronen und 5 Ausgängen,
  538.808 Parameter
- Eingabe: 224 x 224 Pixel, Bild wird quadratisch zugeschnitten, Werte von -1 bis 1
- Nicht erkannt: Pigmentierung, trockene Haut

## Trainingsdaten
Quelle aller Bilder: Kaggle. Die Lizenz steht jeweils auf der Kaggle-Seite unter "License".

| Klasse | Bilder | Datensatz |
|---|---|---|
| Rötungen | 600 | [Facial Skin (Acne, Pigmentation, Pores, Wrinkles)](https://www.kaggle.com/datasets/shijo96john/facial-skin-acne-pigmentation-pores-wrinkles) (shijo96john) |
| Hautunreinheiten | 1215 | derselbe Datensatz |
| Sichtbare Poren | 600 | derselbe Datensatz |
| Alles in Ordnung | 1028 | [Human Faces Dataset](https://www.kaggle.com/datasets/kaustubhdhote/human-faces-dataset?select=Human+Faces+Dataset) (kaustubhdhote) |
| Kein Gesicht erkannt | 4630 | [Random Image Sample Dataset](https://www.kaggle.com/datasets/pankajkumar2002/random-image-sample-dataset) (pankajkumar2002) |

Lizenz des ersten Datensatzes: Apache 2.0 (Angabe des Projektteams, auf der Kaggle-Seite zu prüfen).

Hinweis zu den Klassennamen: Beim Export war die Zuordnung der Namen "Alles in Ordnung" und
"Kein Gesicht erkannt" zu den Bildern vertauscht. Die Namen in `labels.txt` wurden deshalb so
angepasst, dass sie zu den tatsächlich verwendeten Trainingsbildern passen (Gesichter = "Alles in Ordnung",
Zufallsbilder = "Kein Gesicht erkannt").

## Grenzen
- Das Modell wählt genau eine Klasse pro Bild und erkennt nicht mehrere Merkmale gleichzeitig.
- Die Klassen sind unterschiedlich groß (600 bis 4630 Bilder), das kann das Ergebnis verzerren.
- Hohe Prozentwerte bedeuten nicht, dass das Ergebnis stimmt: Bei eigenen Stichproben wurden z. B. ein
  Katzenfoto und Bildrauschen mit sehr hoher Sicherheit als "Hautunreinheiten" eingeordnet.
- "Alles in Ordnung" heißt nur, dass keine der drei Auffälligkeiten erkannt wurde. Es ist keine Diagnose.

## Auswertung mit eigenen Testbildern
Mit `evaluate.py` lässt sich das Modell mit Bildern prüfen, die nicht im Training waren.
Pro Klasse einen Ordner mit dem Klassennamen anlegen und starten:
```
python evaluate.py testbilder
```
Das Skript gibt eine Tabelle (richtig erkannt pro Klasse) und eine Verwechslungsmatrix aus.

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
Das Modell läuft in der App selbst. Fotos werden nur im Arbeitsspeicher verarbeitet, nicht von uns
gespeichert und nicht an externe KI-Dienste gesendet. Die App läuft auf Streamlit Community Cloud,
das Foto wird dorthin übertragen. Vor der Analyse muss der Nutzer einwilligen.

## Deployment
GitHub-Repository -> share.streamlit.io -> Hauptdatei app.py -> Deploy (Python 3.11 oder 3.12).
