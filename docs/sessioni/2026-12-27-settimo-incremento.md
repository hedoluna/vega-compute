# Registro di sessione — 27 dicembre 2026, settimo incremento

Sessione svolta sul P14s (Ryzen 7 PRO 4750U, Windows build 10.0.26200), repository
`C:/dev/vega-compute`, ramo `main`, nessun commit eseguito (vietato senza richiesta
esplicita). Il registro tecnico delle misure è in [PLAN.md](../../PLAN.md), sezione
«Settimo incremento» con le sottosezioni «Conferma a alimentatore» e «Validazione su
applicazione reale». Questo documento traccia cosa volevamo fare, chi ha detto cosa,
cosa è riuscito e cosa no, per riprendere il lavoro senza rileggere la conversazione.

## Richieste dell'operatore e esiti

1. «Proceed with open step 1: more thread-sweep reps with power and thermal logging.
   se devi cercare parametri e altre ottimizzazioni ricordati di usare optuna».
   Esito: completato. Calibrazione a 27 giri A/B (ordine invertito), monitor di
   sessione `environment` (AC/batteria, carico, sensori), nuovo modulo
   `vega_compute.tune` con Optuna 5.1.0 e ricerca TPE a 30 prove per forma.
   Sessioni eseguite a batteria (69% → 66%): stabili all'interno, ma con livelli
   che variano 10–15% fra sessioni; nessun vincitore riproducibile. Dichiarate
   esplorative in PLAN.
2. «Ho collegato l'alimentatore e ora forse puoi avviare tu LibreHardwareMonitor:
   ripeti le sessioni per metodo». Esito: completato con riserva. LHM 0.9.6
   installato via winget e avviato con elevazione; il namespace WMI
   `root/LibreHardwareMonitor` NON è mai stato pubblicato dalla GUI (assunzione
   iniziale falsa). Letture termiche ottenute con il nuovo helper elevato
   `benchmarks/lhm_live.ps1` (carica `LibreHardwareMonitorLib.dll` + driver
   WinRing0) che scrive un istantaneo JSON letto da `monitor.lhm_snapshot_reader`
   tramite `--snapshot`. Sensori validi: temperatura «Core (Tctl/Tdie)», potenza
   «Package». Sessioni a alimentatore ripetute per entrambi i metodi.
3. «Ok, ora valida la politica dei thread su un'applicazione reale, però prima
   controlla il mouse perché da quando hai installato LHM non si muove più se provo
   a muoverlo». Esito: mouse NON ripristinato (vedi incidente); validazione
   completata su `calculate_slope` di gold-digger con esito decisivo: la politica
   dei 6 thread delle catene 1D non si trasferisce (il lavoro reale preferisce
   12–16 thread, stabile in A/B, 4,5–8,5× contro NumPy).
4. «quanto manca? c'è un ETA? a che ora finiremo? cosa stiamo facendo ora?» alle
   22:35. Risposta: scout al lavoro sui tre progetti, ETA 23:00–23:15.
5. Questa richiesta di documentazione.

Risposte raccolte tramite modulo (strumento di domanda): primo modulo — TrackPoint
non si muove, mouse esterno non si muove, riavvio rifiutato; secondo modulo —
puntatore ancora morto, ibernazione rifiutata, riavvio classico rifiutato. La
domanda «tenere o disinstallare LHM» è rimasta senza risposta (modulo respinto
dallo strumento per via di un controllo non ammesso): vale il consiglio dato di
default — pacchetto tenuto, GUI mai più avviata su questa macchina, solo helper
CPU-only per le temperature.

## Cosa ha funzionato

- `src/vega_compute/monitor.py`: alimentazione (GetSystemPowerStatus), carico
  (GetSystemTimes), monitor sincrono o in thread separato, letture non finite
  scartate, errori lettore conteggiati senza propagazione.
- `src/vega_compute/tune.py`: ricerca TPE deterministica per seed, maschera Numba
  ripristinata in ogni prova anche in errore, extra `tune = ["optuna==5.1.0"]`.
- Lettura sensori via file istantaneo con controllo di freschezza (10 s) e
  gestione BOM di PowerShell 5.1 (`utf-8-sig`).
- Sessioni a alimentatore con sensori attivi: condizioni registrate in ogni report
  (66 °C media, 75 °C max, 10,4–10,5 W pacchetto), vincitori riproducibili.
- Validazione su codice reale: `benchmarks/validate_slope.py` estrae
  `calculate_slope` verbatim via AST (commit gold-digger b9f49a0) senza eseguire
  rasterio/shapely/scipy; kernel fuso numericamente entro 1e-6/1e-5
  (errore max 7,6e-06, ulp di arctan FP32).
- Suite finale: 107 test (da 92 a inizio giornata), Ruff check/format puliti,
  Pyright 0 errori, pip check pulito.

## Cosa non ha funzionato

- L'assunzione che la GUI LHM pubblichi il namespace WMI: falsa su questa
  installazione; le query sono restituite «Spazio dei nomi non valido».
- Incidente interfaccia di puntamento: dopo l'uso di LHM (GUI con polling
  mainboard/EC) TrackPoint e touchpad bloccati con dispositivi PnP sani, log
  sistema pulito, carico CPU normale — blocco dell'EC tipico dei ThinkPad. Ciclo
  disable/enable elevato dei dispositivi eseguito senza effetto. Ripristino
  possibile solo con power cycle; l'operatore ha rimandato sia ibernazione sia
  riavvio (due volte). Stato: puntatore non funzionante a fine sessione.
- Sessioni a batteria: livelli assoluti instabili (10–15%) e vincitori non
  riproducibili; sostituite da quelle a alimentatore per le decisioni.
- Artefatto di misura: la baseline NumPy peggiora nei processi figlio a 12/16
  thread (13,8 → 22,4 ms su 1024², entrambe le sessioni), compatibile con attesa
  attiva OpenMP; da separare in processo neutro o con OMP_WAIT_POLICY=PASSIVE.
- Errori di implementazione corretti in itinere: duplicazione di righe nel
  catalogo PLAN/README da inserzioni ripetute (corrette), bug `list(args.threads)`
  sul parent dell'harness, merge tupla nel figlio, tipo `Reader` non covariante,
  violazioni ruff (S102 con noqa motivato, I001, S110/BLE001) e un errore Pyright
  su `compile(segment)`, tutti risolti; suite verde a fine lavoro.
- L'ultima richiesta modulare «LHM tieni o disinstalla» è rimasta senza risposta
  (vedi sopra): decisione rimandata all'operatore.

## Decisioni registrate

- Nessuna politica universale dei thread. Catene 1D senza riuso: 6 thread a 8,39M
  elementi, 1–4 a 1,05M (solo a alimentatore). Stencil 2D reale gold-digger:
  12 thread fino a 4,19M elementi, 16 a 16,78M — da confermare su DEM reali e in
  `analyze_river` prima di integrare in un solo chiamante con opzione
  disattivabile.
- Regimi di misura non confrontabili fra loro: rotazione completa vs blocchi
  consecutivi (divario fino al 25% a parità di thread); Optuna misura il regime
  dedicato, la calibrazione quello a rotazione.
- LHM: GUI vietata su questa macchina; misure termiche solo via
  `benchmarks/lhm_live.ps1` CPU-only con snapshot file.
- Confronti solo a alimentatore collegato; le sessioni a batteria restano
  esplorative.

## Lezioni riutilizzabili

- Le politiche di thread sono specifiche per forma di carico: streaming 1D e
  stencil 2D hanno muri diversi (riuso di riga contro muro di banda).
- Misurare sempre con alimentazione registrata; a batteria i vincitori non sono
  riproducibili su questa macchina.
- Estrazione via AST: eseguire codice reale di altri progetti senza importarne le
  dipendenze, mantenendo il venv di misura minimale.
- Su ThinkPad non usare polling EC/mainboard (GUI LHM o simili): rischio blocco
  input; l'helper CPU-only non ha causato problemi nell'uso osservato.
- Le versioni dei tipi dell'alias `Reader` richiedono `Mapping` covariante che
  ammetta `None`; su Windows `sys.platform` dentro le funzioni genera hint Pyright
  statici (accettabili, CLI resta a 0).

## Ambiente e versioni osservate

NumPy 2.5.5, Numba 0.68.1 (layer OpenMP, 8 thread iniziali, massimo 16),
wgpu 0.33.0, Optuna 5.1.0, LibreHardwareMonitor 0.9.6 (winget id
`LibreHardwareMonitor.LibreHardwareMonitor`), PowerShell 7.7.1 presente, venv
creato con Python 3.13 come da README. Batteria: 69% → 66% (fase a batteria),
76% → 78% in carica (fase a alimentatore).

## Riferimenti esterni citati in PLAN

- [TPESampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)
- [GetSystemPowerStatus](https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-getsystempowerstatus)
- [GetSystemTimes](https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemtimes)
- [Numba caching](https://numba.readthedocs.io/en/stable/developer/caching.html)
- [Numba threading layer](https://numba.readthedocs.io/en/stable/user/threading-layer.html)

## Prossimi passi concordati

1. Power cycle per ripristinare il puntamento (ibernazione consigliata; scelta
   dell'operatore).
2. Conferma della politica 12/16 thread su DEM reali in `analyze_river`, poi
   integrazione in un solo chiamante con opzione esplicita.
3. Ancora aperte da PLAN: profilazione OCR DirectML su pagine reali; misure del
   selettore a freddo e costi di cambio forma; ulteriori giri del thread sweep
   solo se serve una policy 1D definitiva.
