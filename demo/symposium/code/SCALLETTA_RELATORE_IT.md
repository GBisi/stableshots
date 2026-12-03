# Scaletta del relatore — StableShots (20 minuti, di cui ~2 di buffer/Q&A)

**Pubblico:** ricercatori di Service-Oriented Computing. **Prerequisito:** una breve introduzione a circuiti quantistici e misure. **Slide:** inglese; **note e scaletta:** italiano (le note del PowerPoint ripetono questi punti slide per slide). I tempi includono l'interazione dal vivo con Streamlit.

**Prima del talk, sostituire i segnaposto** `[Speaker name] · [Affiliation] · [Event, date]` (slide 1) e `[Your e-mail or contact]` (slide 12).

## Timeline

| Orologio | Slide | Contenuto | Durata |
| --- | --- | --- | --- |
| 0:00–0:30 | 1 | Titolo e promessa | 0:30 |
| 0:30–2:30 | 2 | Shot come decisione di risorsa; fisso vs adattivo | 2:00 |
| 2:30–5:00 | 3 | La regola: P(t) vs P(t−L), TVD, streak | 2:30 |
| 5:00–6:30 | 4 | Vista SOC: controller accanto al servizio, lettura MAPE-K | 1:30 |
| 6:30–7:30 | 5 | Manopole come leve di policy / SLO | 1:00 |
| 7:30–9:00 | 6 | **Demo ①** early-stability (400 shot) | 1:30 |
| 9:00–11:00 | 7 | **Demo ②** noisy-stationary + Compare (extra) | 2:00 |
| 11:00–12:30 | 8 | **Demo ③** late-stability (cap, 1000 shot) | 1:30 |
| 12:30–15:00 | 9 | **Demo ④** audit-walkthrough (250 shot, tamper) | 2:30 |
| 15:00–16:30 | 10 | Evidenza, scopo, limiti | 1:30 |
| 16:30–17:30 | 11 | Takeaway + domande aperte SOC | 1:00 |
| 17:30–18:00 | 12 | Risorse; la slide resta durante le domande | 0:30 |
| 18:00–20:00 | 12 | **Buffer / discussione** (assorbe ritardi di demo) | 2:00 |

Se si è in ritardo: saltare la demo ② (lasciare la slide) o la tab Explain della demo ④.

## 0:00–0:30 — Slide 1. Il problema

«Dopo la panoramica sul quantum computing, spostiamo l'attenzione dalla *programmazione del circuito* alla *gestione dell'esecuzione*. Il circuito non restituisce un'unica risposta deterministica: spesso acquisiamo una distribuzione con misure ripetute. Chi decide quando ne abbiamo fatte abbastanza?»

## 0:30–2:30 — Slide 2. Shot come decisione di risorsa

«Uno shot è un'esecuzione con misura; ripetendoli otteniamo conteggi e frequenze empiriche. Questo istogramma non è la distribuzione teorica: cambia mentre arrivano le misure.» Collegamento SOC: il numero di shot è una leva su costo, attesa e quota. **Non** affermare che meno shot = meno tempo end-to-end (scheduling, round trip, code, prezzi). Domanda al pubblico: «Come lo definireste in termini di adaptive resource management?»

## 2:30–5:00 — Slide 3. La regola

«Dopo ogni batch confronto la distribuzione cumulativa corrente con quella di L batch prima: *cumulativo contro cumulativo*, non batch contro batch. La distanza è la Total Variation Distance, metà della somma delle differenze assolute. Se Δ ≤ ε il controllo passa; servono k passaggi consecutivi, altrimenti la streak riparte da zero. Il primo controllo esiste solo dopo L+1 batch.»

Precisazione essenziale: «È un'euristica di *rendimenti decrescenti*. Una piccola variazione osservata non certifica la distanza dalla distribuzione vera, che è ignota.»

## 5:00–6:30 — Slide 4. Vista SOC

«Questo è uno schema *concettuale*, non un'API HTTP né un orchestratore già implementati: il repository offre controller, adapter replay/QSimBench, UI e audit.» La lettura MAPE-K è nostra, per il pubblico: Monitor = conteggi per batch; Analyze = TVD vs lookback; Plan = streak ≥ k o cap; Execute = prossimo batch o stop; Knowledge = conteggi cumulativi + audit. Il controller vede solo conteggi, quindi è separabile dal provider.

## 6:30–7:30 — Slide 5. Manopole = leve di policy

Percorrere la tabella: b = intervallo di monitoraggio; L = finestra di confronto; k = isteresi; ε = leva qualità/costo **solo come proxy**; `max_shots` = unico vero vincolo di budget. Configurazione di ricerca: `b=50, L=3, k=5, ε=0.005`. Domanda: «Quali di queste finirebbero in un SLA?»

## Setup della demo (prima del talk)

Aprire tre tab del browser su `http://localhost:8501`, ciascuna con uno scenario già eseguito (risparmia un minuto di click e protegge da errori). Zoom del browser 125%.

Click path (verificato sul codice di `webapp.py`):

1. Sidebar → **Trace source: Bundled replay** → **Replay scenario** (menu a tendina).
2. Premere **Run execution** (bottone primario in sidebar). **Dopo ogni cambio di scenario bisogna premerlo di nuovo**: senza, la UI mostra solo «click Run execution».
3. Le tab sono **Execute / Explain / Compare / Audit**. Nel grafico la linea rossa tratteggiata è lo stop (`STOP · stable · 400 shots`), la linea gialla tratteggiata è ε.

## 7:30–9:00 — Slide 6. Demo ①: early-stability

Scenario `early-stability`, tab **Execute**.

«Scenario sintetico deterministico: ogni batch di 50 contiene 30 `00` e 20 `11`, quindi la TVD è esattamente zero dal primo confronto (200 shot). La streak arriva a cinque e ci si ferma a **400 shot**: il 60% in meno del cap di 1000 *in questo scenario*, non un risparmio medio. È idealizzato: manca il rumore di campionamento. Il prossimo scenario lo aggiunge.»

Se la UI non parte: `uv run python tutorial_walkthrough.py --scenario early-stability` oppure `python offline_rehearsal.py --scenario early-stability`.

## 9:00–11:00 — Slide 7. Demo ②: noisy-stationary (extra)

Scenario **extra del kit**, non presente in upstream: copiare `code/replays/noisy-stationary.jsonl` in `src/stableshot/demo_data/` del clone, riavviare la demo e controllare che compaia nel menu (se no: usare lo script, vedi sotto). Configurazione raccomandata: `b=50, L=3, k=5, ε=0.005, cap=3000`.

«Con rumore binomiale vero, la configurazione raccomandata si ferma a **1200 shot**, non a 400. Cambiando ε nella sidebar e rieseguendo: 0.02 → 700, 0.01 → 850, 0.0025 → raggiunge il cap a 3000. Nel grafico (simulazione di 500 flussi con p noto) la mediana passa da 600 a 2250 shot: ε regola il compromesso.»

Poi tab **Compare** (valori attesi, calcolati con `offline_rehearsal.py`): Fixed-500 TVD post hoc 0.0137, Fixed-1000 0.0057, Fixed-2000 0.0037, StableShots (1200) 0.0053. **Attenzione:** su un solo replay la TVD post hoc è a sua volta rumorosa (con ε = 0.01 ci si ferma a 850 con 0.0048). Il trend sta nella simulazione, non nella singola traccia; la reference non entra mai nella decisione online.

Backup da terminale: `uv run python tutorial_walkthrough.py --replay-file replays/noisy-stationary.jsonl --sweep-epsilon 0.02,0.01,0.005,0.0025` (oppure `python offline_rehearsal.py --scenario noisy-stationary --sweep-epsilon 0.02,0.01,0.005,0.0025`).

## 11:00–12:30 — Slide 8. Demo ③: late-stability

Cambiare scenario su `late-stability` e **premere di nuovo Run execution**.

«La sequenza alterna blocchi di zeri e di uni. La TVD scende ma non completa cinque controlli consecutivi sotto soglia, quindi si arriva a `max_budget`, **1000 shot**. Una policy adattiva *non promette* di fermarsi prima. Onestà: qui un budget fisso di 500 shot avrebbe TVD post hoc zero contro la reference 50/50, quindi StableShots è il caso peggiore; ma il controller non conosce la reference. Il cap è la garanzia di consumo.»

## 12:30–15:00 — Slide 9. Demo ④: audit-walkthrough

Scenario `audit-walkthrough` (`b=50, L=1, k=3, ε=0.025, cap=350`); aprire **Explain**, poi **Audit**.

«Prima verifica fallita a 100 shot (TVD `0.15`), poi tre riuscite: 150 → `0.01`, 200 → `0.01`, 250 → `0.006`. Stop a **250 shot**.»

«Il log contiene `run_started`, `batch_accepted`, `stability_check`, `stop_decision`; ogni evento incorpora l'hash SHA-256 dell'evento precedente. Esporto il JSONL (**Download complete audit JSONL**), poi premo **Create tampered copy**: la verifica fallisce. Questo **non** è firma digitale o non-ripudio: chi può sostituire l'intero file non viene fermato. Serve un'àncora esterna fidata, ed è una domanda di ricerca aperta.»

Backup da terminale: `uv run python tutorial_walkthrough.py --scenario audit-walkthrough --show-audit --tamper`, poi `uv run stableshot audit verify tutorial_audits/audit-walkthrough.audit.jsonl`. Facoltativo: la tab Compare qui dà Fixed-100/150/250 = 0.030/0.020/0.004 e StableShots a 250 = 0.004.

## 15:00–16:30 — Slide 10. Cosa dimostra e cosa no

«Circuiti statici; reference approssimata con 20.000 shot di backend rumorosi simulati; nessuna garanzia formale; code e drift di QPU reali fuori scopo; la reference è empirica e finita. I numeri 400/1200/250/1000 sono di repliche sintetiche.» Bundled replay = zero rete dopo il setup; QSimBench = più realistico ma dipende da rete e cache.

## 16:30–17:30 — Slide 11. Takeaway e domande aperte

«Il contributo è spostare il numero di shot da scelta rigida a *execution policy* adattiva, basata su evidenza online e ricostruibile. Per i ricercatori SOC il punto è la separazione tra acquisizione, controllo e audit.» Tre domande aperte: dove vive la policy (client, facade, provider)? Quali SLO (shot, tempo in coda, costo, proxy di qualità)? Come ancorare l'audit oltre la hash chain, tra organizzazioni?

## 17:30–20:00 — Slide 12. Risorse e discussione

Lasciare la slide durante le domande (QR a repository e paper). Domanda finale: «Dove collochereste una policy del genere nello stack di un quantum service e quali SLO vorreste monitorare?»

---

## Backup operativo

1. Verificare **prima** dell'intervento: `uv run stableshot self-check` (3 PASS attesi; 4 se si è aggiunto `noisy-stationary`).
2. Tenere aperti terminale e browser su `http://localhost:8501`, con le tre tab già eseguite.
3. Scaricare in anticipo il video upstream `demo/StableShots-ICSOC2026.mp4` e registrare una breve cattura schermo delle demo.
4. Se la UI fallisce: `tutorial_walkthrough.py` (API reali); se mancano le dipendenze: `offline_rehearsal.py` (solo regola didattica, niente audit reale; `--self-test` per un controllo rapido).
5. Non usare QSimBench senza aver testato rete e cache; non digitare token in pubblico.

## Fonti

- Repository e documentazione: https://github.com/GBisi/stableshots
- Controller: https://github.com/GBisi/stableshots/blob/main/src/stableshot/main.py
- Audit: https://github.com/GBisi/stableshots/blob/main/src/stableshot/audit.py
- Fondamenti teorici: https://doi.org/10.1145/3841468
