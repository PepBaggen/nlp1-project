# Project 3: LLMs als classifier op ISEAR

Nummers tussen haakjes verwijzen naar de vragen uit "Get to work" in `part3/project.ipynb`.
Opdracht en tutorial staan in `part3/` (komt van de course-repo, daar niets in aanpassen; eigen code hier in `project3/`).

## Opzet

- **Data:** ISEAR, 7 emoties (`joy, fear, anger, sadness, disgust, shame, guilt`), via `project1.data.load_data` (zelfde split en folds als project 1 en 2)
- **Baselines uit project 1 en 2 (accuracy, 3 seeds × 5 folds):**
  - project 1: ~0,55
  - project 2 beste: emb-lstm-fasttext300 mean=0.5993 std=0.0206 (frozen)
  - project 2 embed-and-pool GloVe 50d: mean=0.5545 std=0.0198
- **Compute:** Snellius (A100, scripts in `part3/*.sh`) of Modal (zoals `project2/modal_run.py`)

## Let op bij het overnemen van `part3/utils`

- `generate.py` en `fine_tuning.py` zijn geschreven voor AG News: 4 klassen, letters A–D, instructie over nieuws. Voor ISEAR aanpassen naar 7 emoties.
- `parse_generated_string` kijkt of "A" *ergens* in het antwoord staat en checkt A eerst; bij een antwoord als "Answer: D" wordt dat A. Bij 7 labels sowieso herschrijven.
- Paden in de `.sh`-bestanden wijzen naar `/home/eilia/...` (de docent).

## (1) 0-shot en few-shot prompting

- Model en waarom:
- Framing (label genereren / meerkeuze / anders):
- Effect van de instructie:
- Effect van aantal, volgorde en keuze van de voorbeelden:
- Effect van sampling-parameters:

## (2) Fine-tuning

- Methode en waarom (intuïtief: waarom is dit goedkoper?):
- Onderzochte hyperparameters, effect op resources en op F1, gekozen trade-off:

## (3) Vergelijkingen

- LLM-varianten onderling (met onzekerheid: seeds, folds, std):
- Tegen project 1 en 2:
- Resources vs winst:

## (4) Wat kunnen LLMs wat eerdere modellen niet kunnen?

- Domain shift (OOD-data: bron, keuze, kwaliteit):
- Parafrases (methode, gecheckt?, effect):
- Eigen stresstest (welke, waarom, hoe, resultaat):

## (5) Ideeën om (4) te verbeteren

- Idee en onderbouwing:

## Extra mile (optioneel)

-
