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

### Methode: LoRA

- **Wat:** het basismodel (Qwen2.5-0.5B-Instruct) blijft bevroren. Naast de attention-lagen (q, k, v, o) komen kleine extra matrices van lage rang *r*, en alleen die worden getraind.
- **Waarom goedkoper:** je traint 0,05–0,9% van de parameters in plaats van 100%. Er zijn dus veel minder gradiënten en optimizer-states nodig, en een adapter is een paar MB in plaats van een heel model.
- **Opzet:** 1 epoch, batch 64, lr 2e-4, 5 folds. Daarna 0-shot voorspellen met dezelfde prompt als in (1). Scripts: `project3/scripts/fine-tuning.sh` en `submit_sweep.sh`.
- **Baseline:** r=8, alpha=16. Elke andere run verandert precies één ding.

### Resultaten

| Run | Wat anders | Trainbare params | Train-tijd/fold | Piek GPU | Accuracy |
|---|---|---|---|---|---|
| r2 | rang 2 | 270k (0,05%) | 38 s | 5,3 GiB | 0,457 ± 0,011 |
| lr5e-5 | lagere learning rate | 1,08M (0,22%) | 38 s | 5,3 GiB | 0,477 ± 0,011 |
| baseline | r=8 | 1,08M (0,22%) | 40 s | 5,3 GiB | 0,498 ± 0,006 |
| r32 | rang 32 | 4,3M (0,87%) | 38 s | 5,4 GiB | 0,573 ± 0,008 |

- Rang: hoe hoger, hoe beter (0,457 → 0,498 → 0,573). Het model heeft blijkbaar meer capaciteit nodig dan r=8 voor 7 emoties.
- Learning rate: 5e-5 is te laag voor 1 epoch (−0,02 t.o.v. baseline).
- Resources: train-tijd en GPU-geheugen blijven bijna gelijk. Het geheugen gaat vooral naar het bevroren model en de activaties, niet naar de adapter. Bij dit model kost een hogere rang dus bijna niets.
- **Gekozen trade-off: r32.** Beste accuracy voor praktisch dezelfde kosten. r=64 is niet getest; misschien is er nog winst.
- Let op: `fine_tuning.py` geeft `--seed` niet door aan de Trainer. Alle runs gebruiken dus seed 42, en de std komt alleen van de folds.

## (3) Vergelijkingen

| Aanpak | Accuracy (5 folds) |
|---|---|
| Qwen 0,5B 0-shot | 0,415 ± 0,012 |
| Qwen 0,5B few-shot (4/emotie) | 0,465 ± 0,013 |
| Llama 1B 0-shot | 0,471 ± 0,018 |
| Qwen 0,5B + LoRA r8 | 0,498 ± 0,006 |
| Qwen 0,5B + LoRA r32 | 0,573 ± 0,008 |
| Project 1 | ~0,55 |
| Project 2 GloVe embed-and-pool | 0,555 ± 0,020 |
| Project 2 LSTM + fastText | 0,599 ± 0,021 |

- **LLM-varianten onderling:** fine-tuning wint duidelijk van prompting (+0,11 t.o.v. few-shot). Few-shot en Llama 0-shot liggen binnen elkaars std.
- **Tegen project 1 en 2:** alleen LoRA r32 haalt het niveau van project 1 en 2. Het beste LSTM uit project 2 blijft net beter (0,599 vs 0,573), al ligt het verschil binnen ongeveer 1 std van project 2.
- **Resources vs winst:**
  - Prompting vraagt geen training, maar het LLM (0,5–1B parameters) moet voor elke tekst draaien. Few-shot maakt elke prompt veel langer (28 voorbeelden), dus trager.
  - LoRA kost ~40 s training per fold op een A100, plus hetzelfde grote model bij voorspellen.
  - Het LSTM uit project 2 is veel kleiner en sneller en scoort minstens zo goed. Puur voor in-domain accuracy op ISEAR loont een LLM dus niet.

## (4) Wat kunnen LLMs wat eerdere modellen niet kunnen?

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
  
- **Resultaten** (accuracy; details in `project3/results/results_ood.txt`):

| Aanpak | ISEAR | enISEAR raw | enISEAR clean | Op 797 "eens"-teksten (clean) |
|---|---|---|---|---|
| Qwen 0-shot | 0,415 | 0,292 | 0,315 | 0,319 |
| Qwen few-shot (4/emotie) | 0,465 | 0,322 ± 0,017 | 0,362 ± 0,014 | 0,408 |
| LoRA r32 | 0,573 | 0,428 ± 0,008 | 0,463 ± 0,017 | 0,536 |

- Alle aanpakken dalen 0,10–0,15 op enISEAR. De volgorde blijft gelijk: LoRA > few-shot > 0-shot.
- Het sjabloon weghalen (clean) helpt overal (+0,02 tot +0,04). Een deel van de daling komt dus door het "I felt ... when"-sjabloon, niet door de inhoud.
- Op de teksten waar mensen het eens waren scoren de modellen hoger. Een deel van de "fouten" zit dus in de labelruis van enISEAR.
- Het basismodel valt terug op één label: Qwen 0-shot raw voorspelt in 75% van de gevallen "shame" (echt: 14%). Few-shot schuift naar "sadness" (42%). LoRA is het best verdeeld.
- Zwakke klassen: anger en disgust (F1 0,1–0,3). Joy gaat altijd goed (F1 ~0,85).
- **Project 1 en 2 op enISEAR:** opnieuw getraind op dezelfde 5 folds (seed 0) en getest op heel enISEAR (`project3/utils/modal_old_models.py`, samenvatting in `project3/results/results_robustness.txt`). De in-domain scores komen overeen met project 1 en 2 (0,559 en 0,596), dus de modellen zijn goed nagebouwd.

| Aanpak | ISEAR | enISEAR raw | enISEAR clean | Daling (clean) |
|---|---|---|---|---|
| Qwen 0-shot | 0,415 | 0,292 | 0,315 | −0,100 |
| Qwen few-shot (4/emotie) | 0,465 | 0,322 | 0,362 | −0,103 |
| LoRA r32 | 0,573 | 0,428 | 0,463 | −0,110 |
| Project 1: MLP + BPE-indicator | 0,559 | 0,441 | 0,468 | −0,091 |
| Project 2: LSTM + fastText | 0,596 | 0,519 | 0,522 | −0,074 |

- **Conclusie domain shift:** de LLMs zijn hier niet robuuster. Het LSTM uit project 2 daalt het minst (−0,07) en scoort op enISEAR ruim beter dan LoRA (0,52 vs 0,46). Een klein LLM (0,5B) dat fine-getuned is, generaliseert dus niet beter naar nieuwe data dan een LSTM met goede pretrained embeddings.

### Parafrases

- **Methode:** DIPPER (T5-XXL, 11B) herschrijft 700 teksten uit fold 0 (100 per emotie), met lex 40, order 20 en top_p 0,75 (`project3/utils/paraphrase.py`, gedraaid op Modal via `modal_paraphrase.py`). Daarna voorspellen we op het origineel én op de parafrase, en vergelijken we per tekst.
- **Gecheckt?** Steekproef met de hand. De meeste parafrases houden dezelfde gebeurtenis en emotie. Soms verandert DIPPER details of inhoud:
  - *"insulting her"* → *"spitting on her"*
  - *"Robert Blake Secondary School"* → *"Robert Blane College"*
  - *"A few weeks ago"* erbij verzonnen

  De emotie blijft in deze voorbeelden gelijk, maar niet elke parafrase is exact hetzelfde verhaal. Een deel van de daling kan dus door de parafrase zelf komen.
- **Resultaten** (zelfde 700 teksten, fold 0):

| Aanpak | Origineel | Parafrase | Verschil | Zelfde voorspelling | goed→fout / fout→goed |
|---|---|---|---|---|---|
| Qwen 0-shot | 0,386 | 0,366 | −0,020 | 73% | 57 / 43 |
| Qwen few-shot (4/emotie) | 0,451 | 0,413 | −0,038 | 75% | 56 / 29 |
| LoRA r32 | 0,564 | 0,530 | −0,034 | 76% | 63 / 39 |

- 0-shot: kleine daling, niet significant (McNemar p ≈ 0,19).
- Few-shot en LoRA: duidelijke daling, wel significant (few-shot p ≈ 0,005, LoRA p ≈ 0,02).
- Bij alle drie verandert de voorspelling bij ongeveer 1 op de 4 teksten, terwijl de betekenis (bijna) gelijk blijft. De modellen zijn dus gevoelig voor de formulering. Fine-tuning maakt het model beter, maar niet stabieler.
- **LoRA:** de adapter is opnieuw getraind op Modal (fold 0, r32, dezelfde instellingen), omdat de Snellius-adapters niet in de repo staan (`modal_lora_paraphrases.py`). Check: op heel fold 0 haalt hij 0,571, tegen 0,584 voor de Snellius-adapter, dus vergelijkbaar.

### Eigen stresstest: emotiewoord gemaskeerd

- **Welke:** in fold 0 van ISEAR vervangen we expliciete emotiewoorden door "..." (bv. *"I felt very guilty"* → *"I felt very ..."*). Dat gebeurt met een vaste lijst woordvormen per emotie (`angry, ashamed, guilty, afraid, happy, sad, disgusted`, …), in `project3/utils/make_stress_masked.py`.
- **Waarom:** 312 van de 1203 teksten (26%) noemen hun emotie letterlijk. We willen weten of een model de situatie begrijpt of vooral het trefwoord leest. Dit is ook precies wat enISEAR doet, dus het verklaart (4) deels.
- **Hoe:** alle vijf de aanpakken voorspellen op de gemaskeerde fold 0. We vergelijken op de 312 teksten die veranderd zijn, met dezelfde modellen als op het origineel. Trainingsdata zijn niet aangepast. Scripts: `modal_stress.py` (LLMs) en `modal_old_models.py` (project 1/2).
- **Resultaat** (accuracy op de 312 teksten met een emotiewoord):

| Aanpak | Origineel | Gemaskeerd | Verschil | Ter vergelijking: teksten zonder emotiewoord |
|---|---|---|---|---|
| Qwen 0-shot | 0,766 | 0,224 | −0,54 | 0,275 |
| Qwen few-shot (4/emotie) | 0,869 | 0,266 | −0,60 | 0,321 |
| LoRA r32 | 0,891 | 0,391 | −0,50 | 0,459 |
| Project 1: MLP | 0,795 | 0,404 | −0,39 | 0,485 |
| Project 2: LSTM | 0,814 | 0,420 | −0,39 | 0,497 |

  Alle dalingen zijn significant (McNemar p < 0,001).

- **Conclusie:**
  - Alle modellen leunen sterk op het trefwoord. Teksten mét emotiewoord zijn makkelijk (0,77–0,89). Zonder dat woord zakt elk model ongeveer naar zijn niveau op "moeilijke" teksten, en de LLM-basismodellen zelfs daaronder.
  - De LLMs leunen er het meest op: ze dalen 0,50–0,60, project 1/2 0,39. Een LLM begrijpt hier de situatie dus niet beter dan een BoW-model.
  - Dit verklaart een deel van de daling op enISEAR, waar het emotiewoord altijd gemaskeerd is.

### Antwoord op (4)

Met deze kleine LLMs (0,5–1B) vinden we geen robuustheid die project 1 en 2 niet hebben:
- Domain shift (enISEAR): het LSTM uit project 2 daalt het minst en scoort het best.
- Parafrases: ongeveer 1 op de 4 voorspellingen slaat om, ook na fine-tuning.
- Emotiewoord gemaskeerd: de LLMs leunen méér op het trefwoord dan de oude modellen.

Het voordeel van een LLM is dat het zonder training al iets kan (0-shot 0,415). Om oude modellen te verslaan is het hier te klein.

## (5) Ideeën om (4) te verbeteren

- Antwoord kiezen in plaats van vrij genereren: bereken voor elk van de 7 labels de kans dat het model dat woord zegt, en kies het hoogste. Dan geen ongeldige antwoorden meer, en je kunt corrigeren voor de voorkeur voor één label (zoals "shame" op enISEAR).
- Trainen met parafrases: laat DIPPER ook de trainingsdata herschrijven en train LoRA op origineel + parafrase. Het model leert dan dat de formulering niet uitmaakt, wat moet helpen tegen de 25% omgeslagen voorspellingen.
- Variatie in de trainingsdata: train met een deel teksten in sjabloon-vorm of met het emotiewoord weggehaald. Zo leunt het model minder op trefwoorden als "angry", die in enISEAR gemaskeerd zijn.
- Groter model: Llama 1B was al +0,056 beter dan Qwen 0,5B in-domain. Een groter model met LoRA is waarschijnlijk ook robuuster.

## Extra mile (optioneel)



## Trainen op GPU

Concreet aangeraden volgorde:

- install_env → fine-tune → de drie generate-scripts (0-shot, few-shot, ft). Dat geeft je de ruggengraat voor secties 1–3.
- Daarna, goedkoop: ablaties op 1 fold — bijv. twee instructie-varianten, --num_examples_per_class 1/3/5, een paar temperaturen. - Antwoordt de "does X affect performance?"-vragen uit punt 1.
- Fine-tune-hyperparams (punt 2): varieer een paar (bijv. LoRA-rank r=8 vs 16, learning rate) op 1 fold — geen volledige grid.
- Robuustheid (punt 4): OOD + paraphrases, die je getrainde modellen hergebruiken. Hier heb je wél nog nieuwe data/scripts nodig.
