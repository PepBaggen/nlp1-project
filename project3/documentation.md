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

### Keuzes en waarom

- **Model: Qwen2.5-0.5B-Instruct.** Klein en snel, en het model uit de tutorial. Instruct-versie, zodat het een instructie volgt.
- **Framing: label genereren.** De prompt noemt de 7 emoties en vraagt alleen de emotie terug.
- **Parser: streng.** Het antwoord telt als het eerste emotiewoord dat erin staat. Geen van de 7 labels in het antwoord (bv. "sad") telt als fout, want de taak is één van de 7 labels noemen.
- **Metriek: accuracy**, gemiddelde ± std over de 5 folds, net als in project 1 en 2.
- **Testopzet:** eerst verkend in `notebooks/project3.ipynb` op 100 teksten, daarna dezelfde keuzes volledig gedraaid op alle 5 folds (6012 teksten) op Modal (`project3/utils/full_eval.py`, `project3/utils/modal_run.py`). Startpunt: Qwen, simpele instructie, 0-shot, greedy. Elke test verandert één ding.

### Resultaten

**1.3 Instructie**

| Instructie | Accuracy |
|---|---|
| **baseline** (simpele instructie) | **0,415 ± 0,012** |
| definitions (uitleg per emotie) | 0,406 ± 0,013 |
| expert_role ("expert psychologist") | 0,373 ± 0,013 |
| other_language (Nederlands) | 0,370 ± 0,016 |
| opties in andere volgorde (4 varianten) | 0,333 – 0,367 |
| no_role (zonder "You are a bot...") | 0,318 ± 0,019 |

De simpele instructie werkt het best. Andere volgorde van de opties of de rolzin weglaten kost tot 0,10.

**1.4 Voorbeelden (few-shot)**

| Voorbeelden per emotie | Accuracy |
|---|---|
| 0 | 0,415 ± 0,012 |
| 1 | 0,449 ± 0,018 |
| 2 | 0,423 ± 0,016 |
| **4** | **0,465 ± 0,013** |
| 8 | 0,463 ± 0,007 |

4 voorbeelden per emotie geeft +0,05. Meer helpt niet. Voorbeelden komen uit het trainingsdeel van de fold, nooit uit de geteste teksten.

**1.5 Sampling**

| Setting | Accuracy |
|---|---|
| greedy | 0,415 ± 0,012 |
| temperature 0,3 / 0,7 / 1,0 / 1,5 | 0,414 / 0,393 / 0,366 / 0,308 |
| top_p 0,3 / 0,7 | 0,420 / 0,397 |

Hogere temperature maakt het slechter. Lage temperature of lage top_p scoort gelijk aan greedy (verschil binnen de std), dus greedy is de simpelste goede keuze.

**1.6 Ander model**

| Model | Accuracy |
|---|---|
| Qwen2.5-0.5B-Instruct | 0,415 ± 0,012 |
| **Llama-3.2-1B-Instruct** | **0,471 ± 0,018** |

Llama is +0,056 beter dan Qwen met dezelfde 0-shot prompt, en dat geldt in alle 5 folds. Wel is het 2× zo groot.

### Conclusie

- Beste keuzes: simpele instructie, 4 voorbeelden per emotie, greedy. Llama 1B is beter dan Qwen 0,5B.
- Llama 0-shot (0,471) en Qwen met 4 voorbeelden (0,465) zijn even goed: het verschil valt binnen de std en wisselt per fold. Llama met 4 voorbeelden is niet getest.
- Beste resultaat: rond 0,47 accuracy. Project 2 haalde 0,599, dus prompting van een klein model is duidelijk slechter.

## (2) Fine-tuning

- Methode en waarom (intuïtief: waarom is dit goedkoper?):
- Onderzochte hyperparameters, effect op resources en op accuracy, gekozen trade-off:

## (3) Vergelijkingen

- LLM-varianten onderling (met onzekerheid: seeds, folds, std):
- Tegen project 1 en 2:
- Resources vs winst:

## (4) Wat kunnen LLMs wat eerdere modellen niet kunnen?

- Domain shift (OOD-data: bron, keuze, kwaliteit):

### Domain shift: enISEAR

- **Data:** enISEAR. 1001 Engelse gebeurtenisbeschrijvingen, 143 per emotie, met dezelfde 7 labels als ISEAR. 
- **Hoe verzameld:** deelnemers kregen een emotie en vulden "I felt [EMOTIE] when/because ..." aan. In de vrijgegeven tekst is het emotiewoord vervangen door "...".
- **Validators:** elke tekst is daarna door 5 andere deelnemers gelezen, zonder emotiewoord, met de vraag welke emotie het was. Dit bestaat alleen in enISEAR; ISEAR heeft alleen het label van de schrijver zelf.
- **Wat verschuift t.o.v. ISEAR:**
  - tijd (jaren '90 → 2018)
  - populatie (studenten uit 37 landen → Britse crowdworkers)
  - vorm (vrije beschrijving → vast sjabloon met gemaskeerd emotiewoord)
  
  Taak, labels en teksttype blijven gelijk, dus dit is een milde ("near-OOD") shift.

- **Kwaliteit van de data:** de meerderheid van de validators koos in 79,6% van de teksten het label. Per klasse: joy 100%, disgust 60%, shame 45%. Er is dus labelruis, en ~0,80 is een realistisch menselijk plafond.

- **Sjabloon als extra verandering:** "I felt ... when" komt in ISEAR niet voor. Daarom testen we twee varianten: `ood_enisear` (tekst zoals vrijgegeven) en `ood_enisear_clean` (sjabloon aan het begin weggehaald).

- **Waarom interessant voor LLM vs. project 1/2:** 23,5% van de ISEAR-teksten bevat het eigen emotiewoord (bv. "angry"). In enISEAR is dat woord gemaskeerd, dus modellen die op trefwoorden leunen, zouden hier extra moeten dalen.

- **Opzet:**
  - Testset = heel enISEAR, voor elke fold.
  - Few-shot-voorbeelden komen uit de ISEAR-training. Geen enkel model ziet dus enISEAR vóór de test.
  - LoRA: elke fold-adapter wordt op enISEAR getest (5 metingen).
  - Basismodel 0-shot: 1 run, want greedy decoding en dezelfde testset geven elke fold hetzelfde resultaat.
  - Script: `project3/scripts/generate-ood.sh`.

- **Analyse:**
  - accuracy/macro-F1 in-domain vs. enISEAR, voor alle aanpakken
  - raw vs. clean
  - per klasse
  - ook op de 797 teksten waar validators het met het label eens waren (`data/ood_enisear_meta.csv`)
  
- **Resultaten:** (nog in te vullen)


- Parafrases (methode, gecheckt?, effect):
- Eigen stresstest (welke, waarom, hoe, resultaat):

## (5) Ideeën om (4) te verbeteren

- Idee en onderbouwing:

## Extra mile (optioneel)



## Trainen op GPU

Concreet aangeraden volgorde:

- install_env → fine-tune → de drie generate-scripts (0-shot, few-shot, ft). Dat geeft je de ruggengraat voor secties 1–3.
- Daarna, goedkoop: ablaties op 1 fold — bijv. twee instructie-varianten, --num_examples_per_class 1/3/5, een paar temperaturen. - Antwoordt de "does X affect performance?"-vragen uit punt 1.
- Fine-tune-hyperparams (punt 2): varieer een paar (bijv. LoRA-rank r=8 vs 16, learning rate) op 1 fold — geen volledige grid.
- Robuustheid (punt 4): OOD + paraphrases, die je getrainde modellen hergebruiken. Hier heb je wél nog nieuwe data/scripts nodig.
