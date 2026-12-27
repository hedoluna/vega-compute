# Vega Compute

Libreria Python per scegliere fra NumPy e Vulkan sul P14s. La prima operazione disponibile è il prodotto matriciale 2D, anche ripetuto con il secondo operando costante.

## Avvio in PowerShell

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[vulkan,dev]"
.venv\Scripts\python.exe -m vega_compute --sizes 128 512 1024 2048 4096
.venv\Scripts\python.exe -m vega_compute --steps 6 --sizes 512 1024 2048
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check src tests benchmarks
.venv\Scripts\ruff.exe format --check src tests benchmarks
.venv\Scripts\pyright.exe --pythonpath .venv\Scripts\python.exe
```

Per il solo percorso CPU basta `pip install -e .`. Da un altro ambiente si può installare il pacchetto con `python -m pip install -e "C:\dev\vega-compute[vulkan]"`. Ripetere le misure nell'ambiente di destinazione.

```python
import numpy as np
from vega_compute import compute

rng = np.random.default_rng(42)
a = rng.standard_normal((2048, 2048), dtype=np.float32)
b = rng.standard_normal(a.shape, dtype=np.float32) / np.float32(np.sqrt(len(a)))
c = compute.matmul(a, b)
d = compute.matmul(a, b, steps=6)  # sei prodotti successivi a destra per b
```

## Criteri e limiti

- `backend="cpu"` usa NumPy. `backend="vulkan"` richiede due matrici quadrate FP32 contigue in ordine C, lato multiplo di 128 da 128 a 4096. Il parametro `tile` accetta 4 o 8. Errori espliciti in modalità forzata.
- `backend="auto"` usa solo misure della stessa dimensione e dello stesso numero di passi. In assenza di misure compatibili o in caso di errore GPU usa la CPU. Le operazioni FP32 possono differire per arrotondamento.
- Profilo in `%LOCALAPPDATA%\vega-compute\matmul.json`. Le sessioni aggiornano le combinazioni misurate e conservano le altre a parità di macchina, dispositivo, driver e versioni NumPy e wgpu. Usare `--output` e `profile=` per separare profili di alimentazione o ambienti. Evitare calibrazioni simultanee.
- Mediana di nove misure dopo un giro di riscaldamento. Ordine dei tre candidati ruotato. Sono inclusi upload, esecuzione e copia finale in NumPy. Sono esclusi avvio a freddo, selezione del profilo e verifica numerica. La GPU deve ridurre la mediana di oltre il 10% e battere la CPU in almeno il 75% dei giri abbinati. Se esiste una misura precedente per la stessa forma, si ricalcola la scelta sui suoi campioni. In caso di disaccordo si usa CPU fino alla prossima calibrazione. Alla prima misura basta il controllo sui giri. Queste sono euristiche di prestazione, da verificare sui carichi reali. Errore relativo sulla norma di Frobenius massimo ammesso 1e-5 sui dati sintetici. Nessuna garanzia di identità bit per bit.
- I buffer GPU sono condivisi e le chiamate serializzate. I risultati intermedi restano sul dispositivo. Il generatore WGSL in `kernel.py` deriva dal file locale `lenovo-p14s-audit/gpu-bench/matmul_kernel.py`. I gruppi hanno 16×16 thread e ciascun invio elabora fino a 512 righe.
- Per ripetere l'inventario statico eseguire `.venv\Scripts\python.exe benchmarks\inventory.py C:\dev`. Conta file Python tracciati contenenti import riconosciuti, con esclusioni per test e dipendenze. Non esegue codice dei progetti.

Vedere [misure e piano](PLAN.md). Catalogo SHA256 dei dati e registro di sessione in [docs/indice.md](docs/indice.md).


## Diagnosi della scelta automatica

Il profilo conserva per ogni forma il numero di vittorie per configurazione (`wins`), la scelta della sessione (`session_tile`), quella precedente quando disponibile (`previous_tile`) e la scelta effettiva (`tile`). Zero indica la CPU. Le vecchie voci vengono aggiornate quando si ripete la misura della forma corrispondente.

Il selettore conserva in memoria fino a otto profili e controlla i metadati del file a ogni chiamata. La sostituzione atomica aggiorna la cache. Il percorso CPU evita il blocco usato per proteggere i buffer GPU. Per misurare il costo della selezione eseguire `.venv\Scripts\python.exe benchmarks\dispatch.py` con un profilo già calibrato. Il programma riporta la migliore media di quattro serie da cento chiamate a caldo.

## Diagnostica SAXPY

In un processo PowerShell eseguire il modulo con l'extra Vulkan installato. Scegliere un file di destinazione nuovo per ogni sessione.

```powershell
.venv\Scripts\python.exe -m vega_compute.saxpy --reps 12 --sizes 256 65536 1048576 8388608 --output profiles\saxpy-local.json
```

Per ogni vettore FP32 il programma calcola z = 1,25 x + y. Il JSON riporta tempi in nanosecondi. Il campo cpu misura NumPy, full include il caricamento di entrambi gli input e resident usa input già sulla GPU. Entrambi i percorsi Vulkan restituiscono una copia completa in NumPy. Le allocazioni iniziali e la compilazione restano fuori dai tempi a caldo. L'ordine ruota a ogni giro. La verifica fuori dal timer controlla forma, tipo, valori finiti e risultato con tolleranze assoluta 1e-6 e relativa 1e-5.

Il campo gpu_pass_ns usa invii separati con timer normalizzati nel processo diagnostico. Un valore nullo indica timer assente o intervallo non positivo. Evitare di sottrarre direttamente questi valori dalle misure host. Il comando non cambia il profilo di matmul.

## Catene SAXPY dipendenti

```powershell
.venv\Scripts\python.exe -m vega_compute.chain --sizes 65536 1048576 8388608 --steps 1 2 4 6 --reps 12 --output profiles\chain-local.json
```

Per ciascuna dimensione si generano due vettori FP32 con seed 42. A ogni passo si calcola x successivo = 1,25 × x corrente + y. Ogni giro ricomincia dagli stessi dati. La modalità diagnostica accetta da 1 a 16 passi. Usare giri multipli di quattro per bilanciare l'ordine dei candidati.

| Campo JSON | Percorso cronometrato per K passi |
|---|---|
| cpu | NumPy con un solo vettore di uscita riutilizzato e operazioni out= |
| roundtrip | K invii di calcolo, caricamento di entrambi gli input e lettura completa a ogni passo |
| separate | Due input caricati una volta, K invii con buffer alternati e una lettura finale |
| batched | Stessi trasferimenti di separate, K dispatch raggruppati in un unico invio di calcolo |

Il JSON contiene i tempi host in nanosecondi per l'intera catena. Sono inclusi i trasferimenti iniziali e la copia finale in NumPy. I buffer Vulkan e la pipeline sono preparati prima delle misure. Ogni candidato ha un giro di riscaldamento. La validazione confronta il risultato completo con una ricorrenza NumPy separata. Il confronto usa le stesse tolleranze della diagnostica SAXPY. Su altre architetture la fusione di moltiplicazione e somma può produrre differenze di arrotondamento da indagare. Nessuna delle prove modifica il profilo attivo.

## Misura dei trasferimenti

```powershell
.venv\Scripts\python.exe -m vega_compute.transfers --reps 12 --output profiles\transfers-local.json
```

Per ogni dimensione in elementi FP32 il comando alterna due vettori deterministici, controlla il contenuto bit per bit fuori dal timer e scarta un giro di riscaldamento. I campioni sono in ns. Il campo GB_s divide i byte utili per la mediana in ns e conta due volte il vettore per il viaggio completo. Rappresenta la velocità effettiva del percorso software. La fase empty invia una lista vuota e attende il completamento, upload include la stessa sincronizzazione, read legge dati già caricati, copy misura la copia NumPy del buffer letto. La fase roundtrip va dalla scrittura alla copia finale senza attesa esplicita intermedia. Le fasi sono in ordine fisso.

### Confronto della copia finale

```powershell
.venv\Scripts\python.exe -m vega_compute.transfers --compare-readback --reps 30 --output profiles\readback-local.json
```

La modalità readback alterna l'ordine di due viaggi completi. Entrambi includono la scrittura e la lettura wgpu. Il percorso copy aggiunge una copia esplicita NumPy, mentre view mantiene vivo il buffer host indipendente restituito da read_buffer. La seconda modalità richiede una vista scrivibile e segnala se il backend impone una copia. Usare un numero pari di ripetizioni per bilanciare l'ordine. I risultati contengono i campioni e le mediane in ns. La prova non elimina il trasferimento GPU e non modifica il contratto di matmul.

## Fusione delle catene SAXPY

```powershell
.venv\Scripts\python.exe -m vega_compute.fusion --sizes 1048576 8388608 --steps 1 6 12 16 --reps 10 --output profiles\fusion-local.json
```

La diagnostica confronta NumPy con quattro percorsi Vulkan. L'ordine ruota fra cinque candidati e il numero di ripetizioni deve essere un multiplo positivo di cinque. Ogni candidato viene riscaldato prima delle misure. Il report contiene campioni in ns, mediana ed errore assoluto massimo sul vettore completo rispetto alla ricorrenza NumPy FP32.

| Variante | Esecuzione di K passi | Lettura dopo wgpu |
|---|---|---|
| batched_copy | K dispatch in un invio e due buffer alternati | Copia NumPy |
| batched_view | K dispatch in un invio e due buffer alternati | Vista scrivibile |
| fused_copy | Un dispatch, K passi per elemento e una scrittura finale | Copia NumPy |
| fused_view | Un dispatch, K passi per elemento e una scrittura finale | Vista scrivibile |

Tutte le varianti includono due caricamenti e una lettura completa. La vista usa il buffer host indipendente di read_buffer e richiede memoria scrivibile. La compilazione dello shader specifico per K, l'allocazione GPU e la verifica numerica sono fuori dal cronometro. Il test copre vettori FP32 contigui da 1 a 16.776.960 elementi e da 1 a 16 passi. La fusione qui sfrutta l'indipendenza fra elementi e non si estende automaticamente a filtri che leggono pixel vicini.

Per isolare il beneficio della fusione confrontare batched e fused con lo stesso suffisso. Per misurare il costo della copia confrontare copy e view con lo stesso prefisso. Il profilo automatico matmul resta separato.

## Confronto con CPU compilata

Per la diagnostica completa installare gli extra nel venv del progetto. Su questo portatile la prova usa Python 3.13, NumPy 2.5.5 e Numba 0.68.1. NumPy rimane l'unica dipendenza obbligatoria. Per i soli test CPU compilati bastano gli extra jit e dev.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[jit,vulkan,dev]"
$env:NUMBA_NUM_THREADS = "8"
.venv\Scripts\python.exe -m vega_compute.fusion --compare-cpu --steps 1 6 16 --output profiles\cpu-a.json
.venv\Scripts\python.exe -m vega_compute.fusion --compare-cpu --reverse --steps 16 6 1 --sizes 8388608 1048576 --output profiles\cpu-b.json
.venv\Scripts\python.exe -m vega_compute.fusion --compare-cpu --steps 6 16 --sizes 8388608 --reps 30 --output profiles\cpu-confirm.json
```

Impostare il numero di thread prima di avviare Python, in una sessione PowerShell dedicata. L'opzione --compare-cpu sostituisce le due varianti GPU a dispatch multipli con jit_serial e jit_parallel. Gli altri candidati sono NumPy e Vulkan fuso con copia o vista. L'opzione --reverse inverte l'ordine iniziale dei candidati prima delle rotazioni. Il report registra il numero di thread configurato e il runtime di parallelizzazione. Non misura l'affinità o l'utilizzo istantaneo dei core.

Il codice compilato specializza il numero di passi, alloca un risultato per invocazione e mantiene la ricorrenza FP32 con fastmath disattivato. La compilazione al primo uso avviene nel riscaldamento. La cache delle funzioni compilate vive nel processo. Per lavori occasionali occorre misurare anche il costo del primo avvio. Il confronto richiede Vulkan e non modifica il selettore automatico.

## Calibrazione dei thread CPU

Richiede l'extra jit e funziona anche senza Vulkan. Usare un processo PowerShell senza limiti NUMBA_NUM_THREADS inferiori al numero di thread da provare.

```powershell
.venv\Scripts\python.exe -m vega_compute.threads --output profiles\threads-a.json
.venv\Scripts\python.exe -m vega_compute.threads --reverse --steps 16 6 --sizes 8388608 1048576 --output profiles\threads-b.json
```

La prova confronta NumPy, JIT seriale e JIT parallelo a 1, 2, 4, 6, 8, 12 e 16 thread, entro il massimo configurato. Per restringere i candidati usare ad esempio --threads 4 8. Il numero di giri deve essere un multiplo del numero di candidati inclusi NumPy e seriale. Il cambio di maschera Numba precede il timer. Il ripristino avviene anche in caso di errore. Verificare i candidati migliori in processi con un solo numero di thread attivo perché il cambio di maschera può influire sulla chiamata successiva.

Ogni report contiene un blocco `environment`: linea AC e percentuale di batteria, occupazione CPU aggregata della sessione e letture dei sensori. Con `--sensors lhm` il programma interroga prima i sensori CPU di LibreHardwareMonitor tramite WMI e, se il namespace non è pubblicato, legge il file istantaneo indicato con `--snapshot`, scritto da `benchmarks/lhm_live.ps1` avviato con elevazione (driver WinRing0). `--poll-secs` regola l'intervallo del monitor, che campiona fuori dal percorso cronometrato; il file istantaneo più vecchio di dieci secondi è considerato assente.

## Ricerca del numero di thread con Optuna

Richiede gli extra tune e jit. Per ogni combinazione di dimensione e passi la ricerca TPE sceglie numeri di thread da 1 al massimo configurato e minimizza la mediana dei giri a caldo del kernel fuso.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[jit,tune,dev]"
$env:NUMBA_NUM_THREADS = "16"
.venv\Scripts\python.exe -m vega_compute.tune --trials 30 --reps 5 --seed 42 --output profiles\tune-a.json
.venv\Scripts\python.exe -m vega_compute.tune --trials 30 --reps 5 --seed 7 --output profiles\tune-b.json
```

Il report riporta per forma `best_threads`, `best_median_ns` e i singoli tentativi con mediana ed errore massimo. Ogni prova ripristina la maschera Numba anche in caso di errore e il monitor di sessione registra alimentazione e carico come nella calibrazione dei thread. I tentativi eseguono i giri in blocco consecutivo per candidato: misurano un regime a caldo dedicato, non confrontabile con le mediane della calibrazione a rotazione. Ripetere la ricerca con un altro seed prima di qualunque decisione.

## Validazione su un'applicazione reale

```powershell
.venv\Scripts\python.exe benchmarks\validate_slope.py --output benchmarks\threads-app-a.json
.venv\Scripts\python.exe benchmarks\validate_slope.py --reverse --output benchmarks\threads-app-b.json
```

Il programma misura `calculate_slope` di gold-digger, estratta verbatim dal sorgente tramite AST senza eseguire le importazioni del modulo, con DEM sintetici deterministici (seed 42). Confronta il codice NumPy reale con un kernel Numba fuso a 1, 2, 4, 6, 8, 12 e 16 thread, un processo per numero di thread; `--reverse` inverte l'ordine dei candidati. Ogni figlio registra `environment` come nelle altre diagnostiche. La funzione estratta deve restare identica al sorgente originale: qualunque modifica a `calculate_slope` rende le misure non confrontabili.
