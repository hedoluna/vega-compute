# Vega Compute sul P14s

## Decisione proposta

Ottimizzare il tempo complessivo dei lavori ricorrenti sotto C:\dev. Partire da due misure collegate. La prima individua dove si perde tempo sul P14s. La seconda misura quanto quel costo incide su una pagina OCR reale. Mantenere NumPy come riferimento numerico e RapidOCR con DirectML come riferimento applicativo. Usare Vulkan per gli esperimenti e valutare OpenCL con una prova circoscritta.

La priorità di ciascun intervento dipende dai minuti risparmiati per settimana. Stimare il valore moltiplicando la frequenza dei lavori per la differenza di tempo totale osservata su ciascun lotto. Le frequenze di utilizzo sono ancora da raccogliere.

## Evidenze disponibili

- [Seconda calibrazione](benchmarks/p14s-stability.json) con nove giri a caldo. Per sei prodotti da 2048 la mediana CPU è 228,51 ms contro 170,67 ms su Vulkan con tile 8. Il risparmio è del 25,3%. Per un solo prodotto da 2048 la CPU impiega 36,49 ms contro 43,96 ms. Il numero di riusi cambia la scelta.
- Sul prodotto singolo da 4096 Vulkan vince 9 giri su 9, ma il margine è appena il 10,4%. Ripetere a freddo e sotto carico prima di estendere la scelta ad altri ambienti.
- La verifica locale con clinfo rileva una piattaforma OpenCL 2.1 e un dispositivo OpenCL 2.0 gfx90c, 7 unità di calcolo, 32 KiB di memoria locale, massimo 256 elementi per gruppo e multiplo preferito 64. Compilatore disponibile. La memoria unificata dichiarata non garantisce l'assenza di copie.
- Su Vulkan, wgpu permette di creare un dispositivo con timestamp-query e shader-f16. Il dispositivo ordinario della libreria non attiva queste opzioni. Il limite dichiarato è 32 KiB di memoria condivisa e 1024 invocazioni per gruppo. I limiti dichiarati non misurano l'occupazione effettiva.
- L'inventario rileva 36 file Python con import docuvision in genealogia e 26 con import cv2 in cameretta. Occorre misurare i tempi dei lavori effettivi. Escludere sempre le pagine di conferma h001–h020 e conservare immagini, testo e percorsi privati fuori dal repository.

## Opzioni e criteri di scelta

Le stime indicano giornate di lavoro per un prototipo sul P14s, escluso il rilascio nei progetti. Le alternative si sovrappongono e le stime non vanno sommate.

| Opzione | Costo stimato | Beneficio da verificare | Rischio e condizione per proseguire |
|---|---:|---|---|
| Profilazione Vulkan e CPU | 0,5–1 g | Attribuire i costi a invio, calcolo, copie e attese | Se i timer GPU non sono utilizzabili, conservare tempi host sincronizzati |
| Profilazione OCR DirectML e CPU | 1 g | Identificare la fase dominante su dati reali | Usare pagine di sviluppo con risultati confrontabili |
| Riutilizzo dei buffer e invii raggruppati | 1–2 g | Ridurre sincronizzazioni e passaggi per la RAM | Mantenere invii brevi su Windows e un limite di memoria misurato |
| OpenCL contro Vulkan | 1–2 g | Verificare costo di mappatura e accesso alla memoria condivisa | Fermarsi al prototipo se il vantaggio scompare leggendo il risultato completo |
| OpenCV su CPU e kernel Vulkan fusi | 2–3 g | Ridurre passaggi su immagini grandi | Procedere solo se il preprocessing incide sul tempo totale e il risultato resta equivalente |
| Nuovi kernel WGSL e FP16 | 2–4 g | Aumentare il lavoro utile per invio e ridurre la banda richiesta | FP16 solo esplicito, con tolleranze definite dal progetto. Conservare FP64 dove richiesto |
| ROCm su Linux nativo | Da stimare separatamente | Verificare un percorso alternativo per carichi incompatibili con Windows | Richiede un ambiente distinto e un caso applicativo che giustifichi il cambio di piattaforma |

## Primo ciclo di lavoro

### 1. Separare i costi sul dispositivo

- Riprendere submit_overhead.py e tune_matmul.py da lenovo-p14s-audit/gpu-bench. La vecchia sincronizzazione legge solo 4 byte. Aggiungere una misura separata che restituisca l'intero risultato a NumPy.
- Confrontare SAXPY su vettori da 256 a 8 milioni di elementi e prodotti FP32 con lato 512, 1024 e 2048. Usare 4096 come controllo finale. Confrontare 1, 2, 4 e 6 riusi con dati residenti e con trasferimenti a ogni passo.
- Registrare separatamente avvio del processo, creazione del dispositivo, compilazione, allocazione, caricamento, invio, durata GPU e lettura finale. Cronometrare anche la chiamata pubblica completa. Evitare di sommare intervalli sovrapposti.
- Produrre uno script ripetibile e un JSON con campioni grezzi. Presentare per ogni dimensione il primo numero di riusi misurato che rende conveniente la GPU. Lasciare le forme non misurate sulla CPU.

### 2. Verificare il peso nell'applicazione

- Selezionare almeno 12 pagine di sviluppo, distribuite fra stampe pulite, scansioni degradate e pagine dense. Se il campione è più piccolo, classificare il risultato come esplorativo.
- Misurare rendering, preprocessing, rilevamento, orientamento, riconoscimento e postprocessing. Confrontare CPU e DirectML nello stesso ambiente, tenendo fissi modello, DPI e ordine delle pagine. Separare letture da cache e inferenze reali.
- Registrare tempo per pagina, pagine al minuto, memoria di picco e differenze del testo. Per modifiche puramente esecutive chiedere testo identico. Per cambi di precisione o modello misurare CER su trascrizioni affidabili e sottoporre le differenze a revisione.
- Stimare il limite del beneficio prima di scrivere codice. Se il preprocessing occupa il 10% del totale, dimezzarne il tempo risparmia il 5% sul lotto. In quel caso privilegiare il riconoscimento se domina il profilo.
- Per un secondo caso scegliere una funzione NumPy o SciPy eseguita frequentemente. Rilevare forme, tipo, riuso, frequenza e tempo complessivo. Escludere conversioni silenziose di precisione.

### 3. Scegliere un solo prototipo in base ai risultati

| Risultato osservato | Esperimento successivo |
|---|---|
| Prevalgono trasferimenti e letture | Confrontare buffer residenti Vulkan e buffer mappati OpenCL sullo stesso SAXPY |
| Prevalgono gli invii | Raggruppare dispatch mantenendo invariato il calcolo e verificare latenza e stabilità |
| Prevale il kernel matriciale | Confrontare 64, 128 e 256 thread con generatori compatibili. Il generatore attuale presume 16×16 e va adattato prima di variare il gruppo |
| Prevale il riconoscimento OCR | Profilare batch e operatori ONNX. Riprendere i risultati di strategie/RESOCONTO.md prima di ripetere prove già sfavorevoli |
| Prevalgono I/O o lavoro CPU | Ottimizzare letture, riuso e parallelismo CPU prima di introdurre un altro backend |

### 4. Validare e integrare

1. Ripetere il confronto in due sessioni indipendenti. Registrare driver, librerie, thread BLAS, alimentazione, carico concorrente e temperatura se disponibile. Separare alimentatore e batteria con profili distinti.
2. Misurare almeno nove giri abbinati a caldo con ordine alternato. Su un candidato finale raccogliere almeno 30 osservazioni per valutare la coda della distribuzione e tre avvii a freddo in processi distinti.
3. Per matmul mantenere il criterio esistente di riduzione della mediana superiore al 10%, vittorie in almeno il 75% dei giri e accordo con la sessione precedente quando presente. La soglia sintetica di errore relativo 1e-5 non sostituisce le verifiche di dominio.
4. Per il primo pilota applicativo proporre almeno il 10% di tempo totale risparmiato in entrambe le sessioni, con p95 entro il 5% di regressione e qualità invariata. Sono soglie di progetto provvisorie. Se il vantaggio è limitato ai lotti lunghi, abilitare solo quel caso.
5. Introdurre l'integrazione in un solo chiamante con opzione esplicita, confronto CPU e possibilità di disattivarla. Prima di ampliare il rilascio misurare errori, memoria e tempo su un lotto indipendente.

## Storico\n\n## Misure del 27 dicembre 2026

Radeon Vega 7, PCI 1002:1636, Vulkan tramite wgpu 0.33.0. Tempi mediani in ms dell'ultima calibrazione su dati sintetici. Il [registro](benchmarks/p14s-2026-12-27.json) riporta i singoli campioni, gli errori numerici e il driver. Il nome della macchina è stato rimosso.

| Lato | Prodotti | NumPy | Vulkan tile 4 | Vulkan tile 8 | Scelta |
|---:|---:|---:|---:|---:|---|
|128|1|0,29|1,47|1,73|CPU|
|512|1|2,10|7,71|7,06|CPU|
|1024|1|10,47|26,37|14,70|CPU|
|2048|1|72,10|117,59|90,05|CPU|
|4096|1|558,96|545,30|405,96|GPU|
|512|6|9,89|12,16|8,94|CPU|
|1024|6|55,99|56,93|38,32|GPU|
|2048|6|458,08|344,38|277,91|GPU|

La variabilità è significativa. In una precedente sessione con sei prodotti da 1024 la CPU ha vinto con 111 ms contro 168 ms. A 2048 la GPU ha vinto in entrambe le sessioni (639 contro 865 ms nella prima). Prima di adottare il profilo nei progetti misurare a carico controllato, con alimentazione e temperatura registrate. Ripetere anche a freddo.

## Costo del selettore e stabilità

Sul P14s la lettura del profilo per 128×128 costava 181 µs prima della cache e circa 15–16 µs dopo. Per lo stesso prodotto, il percorso automatico completo è passato da 377 a 122–134 µs. Anche la CPU diretta è variata da 107 a 86–90 µs. Misure sintetiche a caldo con il metodo di `benchmarks/dispatch.py`.

La calibrazione ora verifica le vittorie nei giri abbinati e la concordanza tra due sessioni successive. Per capire l'effetto sul lavoro reale, la prossima misura deve includere le latenze a freddo e il costo del passaggio da una dimensione alla successiva.


## Primo incremento consolidato — SAXPY FP32

Due processi distinti, 12 giri ciascuno dopo riscaldamento. Mediane in ms con risultati A / B. Campioni [A](benchmarks/saxpy-p14s-a.json) e [B](benchmarks/saxpy-p14s-b.json).

| Elementi | NumPy | Vulkan completo | Input residenti e lettura completa | Solo pass GPU |
|---:|---:|---:|---:|---:|
|256|0,006 / 0,005|0,882 / 0,808|0,821 / 0,679|0,009 / 0,015|
|65.536|0,036 / 0,042|1,108 / 1,153|0,830 / 0,872|0,020 / 0,020|
|1.048.576|2,531 / 2,149|8,762 / 7,931|5,609 / 5,215|1,100 / 0,354|
|8.388.608|16,451 / 15,708|43,795 / 38,844|24,630 / 23,887|2,975 / 4,203|

Per SAXPY isolato con risultato in RAM mantenere NumPy. I timer separati indicano dove approfondire, ma non distinguono il costo di lettura dalla sincronizzazione e dalle copie host. Nessuna modifica al selettore. Alimentazione e temperatura non registrate, avvio a freddo escluso. Sono misure esplorative sul P14s.

Prossimo test da scrivere: una catena di 1, 2, 4 e 6 aggiornamenti con dipendenza reale dal risultato precedente. Confrontare CPU, lettura dopo ogni passo e due buffer alternati con una sola lettura finale. Verificare anche la parità del numero di passi e il risultato completo. Solo dopo decidere se provare OpenCL. Restano aperte la profilazione OCR e la separazione dei costi di trasferimento.

Verifica del punto di ripresa: 23 test superati inclusi i test Vulkan. Ruff e Pyright puliti. Metodo di lavoro in [AGENTS.md](AGENTS.md). Riferimenti consultati per [TDD](https://martinfowler.com/bliki/TestDrivenDevelopment.html) e [misure temporali WebGPU](https://webgpufundamentals.org/webgpu/lessons/webgpu-timing.html).

## Secondo incremento — catene dipendenti

Le sessioni [A](benchmarks/chain-p14s-a.json) e [B](benchmarks/chain-p14s-b.json) confrontano quattro percorsi su tre dimensioni e 1, 2, 4 e 6 passi. Per ciascuna combinazione sono stati eseguiti 12 giri misurati dopo riscaldamento. Le mediane CPU sono inferiori a quelle Vulkan in tutte le combinazioni di entrambe le sessioni.

| Sei passi, ms A / B | CPU | Ritorni intermedi | Invii separati | Un invio |
|---|---:|---:|---:|---:|
|65.536|0,113 / 0,136|5,933 / 4,789|1,970 / 1,530|1,105 / 0,920|
|1.048.576|5,675 / 7,619|38,992 / 57,113|9,936 / 14,698|8,978 / 14,796|
|8.388.608|47,335 / 56,739|266,233 / 296,486|74,571 / 91,671|66,615 / 88,547|

Il vantaggio principale tra le varianti GPU proviene dal riuso dei dati. Su 8.388.608 elementi, eliminare le copie intermedie con invii separati riduce il tempo del 72% e del 69%. Raggruppare gli invii riduce ulteriormente il tempo di circa l'11% e il 3%. Il confronto include il risparmio sul caricamento ripetuto di y e sulle sincronizzazioni. La CPU usa un solo vettore di lavoro e quindi ha una base di confronto diversa dalla prima diagnostica.

Verifiche di sviluppo in ordine temporale. Base iniziale di 23 test, fallimento dell'import della nuova catena, 29 test superati. Il test della CLI ha poi rilevato il report mancante. Dopo l'implementazione sono passati tutti i 30 test con controllo dei risultati, degli input invariati e del numero di invii logici. Ruff, Pyright e pip check puliti.

Riferimenti tecnici consultati per gli [ambiti di utilizzo dei buffer WebGPU](https://gpuweb.github.io/gpuweb/#resource-usages) e il [riuso degli output NumPy](https://numpy.org/doc/stable/reference/ufuncs.html).

### Verifica delle catene lunghe

Il [campione esplorativo](benchmarks/chain-long-p14s.json) da quattro giri ha suggerito un vantaggio a 12 e 16 passi. La [conferma](benchmarks/chain-long-confirm-p14s.json) è stata eseguita in un altro processo con 12 giri. La tabella riporta solo la conferma.

| Elementi | Passi | CPU ms | Un invio Vulkan ms | Risparmio | Vittorie GPU |
|---|---:|---:|---:|---:|---:|
|1.048.576|12|12,654|10,442|17,5%|10/12|
|1.048.576|16|17,037|11,812|30,7%|12/12|
|8.388.608|12|105,352|75,834|28,0%|12/12|
|8.388.608|16|137,356|88,637|35,5%|11/12|

Il primo caso favorevole osservato è a 12 passi per queste due forme. Mancano misure fra 7 e 11 passi. Temperatura, alimentazione e carico concorrente non sono stati registrati. Nessuna estensione del selettore alle catene sintetiche. Prima di introdurre un nuovo backend, misurare separatamente scrittura e lettura e confrontare un kernel fuso con gli invii raggruppati. Mantenere invariato l'ordine delle operazioni FP32 e includere un caso applicativo reale.

## Terzo incremento — trasferimenti isolati

Due sessioni da 12 giri su Vulkan, [A](benchmarks/transfers-p14s-a.json) e [B](benchmarks/transfers-p14s-b.json). Per 32 MiB i tempi mediani in ms sono i seguenti.

| Percorso | A | B |
|---|---:|---:|
| Invio vuoto e attesa | 0,475 | 0,503 |
| Scrittura con invio e attesa | 12,223 | 12,829 |
| Lettura sincronizzata wgpu | 13,487 | 13,452 |
| Copia esplicita NumPy | 5,773 | 5,530 |
| Andata e ritorno misurati direttamente | 31,949 | 31,303 |

Il percorso completo sincronizza alla lettura. Non sommare le mediane delle prove isolate e non sottrarre il costo dell'invio vuoto. Le misure riflettono anche le allocazioni e le copie della libreria Python. Il costo della copia finale giustifica una verifica sperimentale di una vista NumPy sul risultato restituito da wgpu. Conservare la semantica dei risultati pubblici durante il confronto.

Punto di controllo con 39 test passati, Ruff e Pyright senza errori. I test verificano ordine delle chiamate, esclusione del riscaldamento, byte finali, troncamenti, dati obsoleti e lettura Vulkan reale. Riferimento per invio e attesa nella [documentazione della coda wgpu](https://docs.rs/wgpu/latest/wgpu/struct.Queue.html).

### Esperimento sulla seconda copia host

Confronto abbinato in due processi da 30 giri, ordine alternato. Report [A](benchmarks/readback-p14s-a.json) e [B](benchmarks/readback-p14s-b.json). Mediane per un vettore inviato e riletto integralmente. Questi tempi sono confrontabili all'interno di ciascuna sessione.

| Dimensione | Copia ms A / B | Vista ms A / B | Vittorie vista A / B |
|---|---:|---:|---:|
|1 KiB|0,498 / 0,559|0,494 / 0,523|16 / 16|
|256 KiB|0,675 / 0,719|0,642 / 0,717|20 / 17|
|4 MiB|4,416 / 4,504|3,151 / 3,391|25 / 27|
|32 MiB|28,030 / 26,438|20,926 / 19,853|30 / 30|

A 32 MiB il p95 passa da 33,41 a 25,39 ms nella sessione A e da 33,58 a 24,41 ms nella B. Sui vettori piccoli il risparmio è incostante. Le 44 prove automatiche includono la sopravvivenza della vista dopo una seconda lettura e la distruzione del buffer GPU, l'indipendenza dei risultati e la scrivibilità. Ruff, Pyright e pip check puliti.

Decisione: conservare il comportamento corrente delle API pubbliche. Una vista ha OWNDATA falso e non supporta tutte le operazioni di ridimensionamento di una copia proprietaria. Confrontarla nella diagnostica SAXPY completa prima di introdurre un'opzione esplicita. Per ogni applicazione verificare prestazioni a freddo, carico, temperatura e vincoli di proprietà dei dati. Questi dati riguardano il trasferimento isolato, senza kernel e senza misure termiche.

## Quarto incremento — fusione della ricorrenza SAXPY

Due sessioni [A](benchmarks/fusion-p14s-a.json) e [B](benchmarks/fusion-p14s-b.json), 10 giri misurati per forma dopo riscaldamento. La ricorrenza applica 1,25 × valore + y nello stesso ordine del riferimento, senza formula chiusa. Il kernel fuso mantiene una variabile locale per elemento. La posizione fisica dei valori nei registri non è stata misurata.

| Elementi | Passi | CPU ms A / B | Fusione con vista ms A / B | Vittorie GPU su 20 |
|---|---:|---:|---:|---:|
|1.048.576|1|1,53 / 1,54|5,98 / 7,21|0|
|1.048.576|6|5,36 / 5,59|6,27 / 6,80|4|
|1.048.576|12|10,19 / 10,36|5,69 / 6,58|19|
|1.048.576|16|13,56 / 13,57|7,16 / 7,14|20|
|8.388.608|1|11,10 / 11,08|29,88 / 29,20|0|
|8.388.608|6|47,03 / 45,37|40,74 / 30,30|20|
|8.388.608|12|91,17 / 88,87|30,11 / 31,91|20|
|8.388.608|16|114,55 / 113,10|32,97 / 30,32|20|

Per 8.388.608 elementi e 16 passi, a parità di copia finale, la fusione riduce la mediana da 81,40 a 39,21 ms in A e da 79,63 a 37,41 ms in B. Passare alla vista dopo la fusione fa risparmiare altri 6,24 e 7,09 ms. I dati non dimostrano un guadagno su un singolo passo. La CPU di confronto usa NumPy con buffer riutilizzato e due operazioni vettoriali per passo. Un kernel CPU compilato e fuso è ancora da confrontare.

Entrambe le sessioni hanno errore assoluto massimo osservato pari a zero. Conservare il controllo numerico a ogni esecuzione. Riferimenti consultati per le [regole delle operazioni in virgola mobile WGSL](https://www.w3.org/TR/WGSL/#floating-point-evaluation) e la [vista sul buffer NumPy](https://numpy.org/doc/stable/reference/generated/numpy.frombuffer.html).

### Conferma e punto di ripresa

[Terza sessione](benchmarks/fusion-p14s-confirm.json), 30 giri per 8.388.608 elementi. Mediana e p95 in millisecondi.

| Passi | CPU | Raggruppato con copia | Raggruppato con vista | Fuso con copia | Fuso con vista |
|---|---:|---:|---:|---:|---:|
|6|45,17 / 48,36|50,76 / 71,12|42,96 / 70,30|34,46 / 46,93|27,24 / 39,15|
|16|117,32 / 134,65|133,42 / 152,18|118,42 / 147,15|58,88 / 60,94|51,92 / 58,65|

A sei e sedici passi la fusione con vista ha vinto rispettivamente 30 e 30 giri, con errore assoluto massimo osservato pari a zero. Il tempo a 16 passi è sensibilmente più alto delle prime due sessioni. Non sono stati registrati temperatura e alimentazione. Le misure a caldo descrivono questa ricorrenza sintetica e non autorizzano una soglia generale.

Controlli completati. Da 44 a 56 test dopo il kernel, poi 58 dopo la CLI. Inclusi casi di cancellazione, gruppi parziali, parità, proprietà e indipendenza degli array. Pyright, Ruff e pip check puliti. Nessuna modifica al profilo attivo. Prossimo confronto consigliato con CPU fusa, quindi profilazione di una pipeline reale prima di valutare un'integrazione.

## Quinto incremento — confronto CPU fusa e Vulkan fuso

Decisione per SAXPY con input e risultato in RAM: per lotti ripetuti sul P14s privilegiare il kernel CPU compilato parallelo. Il vantaggio precedente di Vulkan rispetto a NumPy dipende dalla base di confronto. La fusione CPU evita i passaggi in memoria fra operazioni e non richiede trasferimenti Vulkan. Questo risultato non valuta matrici, OCR o catene con input già residenti sulla GPU.

Implementazione opzionale Numba 0.68.1, llvmlite 0.50.0, NumPy 2.5.5, OpenMP configurato con 8 thread sul Ryzen 7 PRO 4750U. Il kernel seriale e quello parallelo eseguono la stessa ricorrenza del kernel Vulkan con specializzazione del numero di passi. Le misure includono l'allocazione dell'output CPU. Il riscaldamento esclude la prima compilazione. Riferimenti per [prange e fastmath](https://numba.readthedocs.io/en/stable/user/performance-tips.html) e [configurazione dei thread](https://numba.readthedocs.io/en/stable/user/threading-layer.html).

Le sessioni [A](benchmarks/cpu-fused-p14s-a.json) e [B](benchmarks/cpu-fused-p14s-b.json) hanno 10 giri, ordine dei candidati, passi e dimensioni invertiti fra sessioni. In tutte le sei forme per sessione il codice parallelo ha battuto Vulkan con vista in ogni giro. A 8.388.608 elementi e 16 passi le mediane parallele sono 6,391 e 6,606 ms contro 56,852 e 55,701 ms per Vulkan con vista.

[Conferma](benchmarks/cpu-fused-p14s-confirm.json) su 8.388.608 elementi, 30 giri. Mediana e p95 in millisecondi.

| Passi | NumPy | JIT seriale | JIT parallelo | Vulkan copia | Vulkan vista |
|---|---:|---:|---:|---:|---:|
|6|47,388 / 54,162|9,087 / 12,699|5,750 / 7,317|40,613 / 47,781|31,900 / 43,315|
|16|117,306 / 142,551|12,759 / 14,843|6,976 / 9,258|46,009 / 64,441|35,224 / 57,173|

Il percorso parallelo ha vinto tutti i 60 confronti della conferma contro ciascun altro percorso. Errore massimo osservato zero nelle tre sessioni. Non sono stati controllati carico termico, alimentazione o affinità. Nessuna modifica alla selezione automatica. Prima di adottare JIT in un'applicazione misurare latenza a freddo e numero di riusi per ammortizzare l'avvio. Per la prossima scelta GPU profilare una pipeline reale con operazioni consecutive che mantengono dati residenti.

Controlli TDD. Da 58 a 73 test con il kernel, poi 74 con il confronto abbinato. Inclusi import pigri, validazione prima dell'accesso compilato, cancellazione numerica e confronto esatto FP32 su input di prova. Pyright, Ruff e pip check puliti.

## Sesto incremento — sweep thread e cache JIT (27/12/2026)

Aggiunti `threads.py` per confrontare NumPy, JIT seriale e `prange` con 1, 2, 4, 6, 8, 12 e 16 thread. Il cambio maschera è fuori dal timer e viene ripristinato con `finally`. Misure bilanciate, ripetibili in ordine inverso e senza Vulkan.

Sessioni iniziali A/B. Su 8.388.608 elementi, sei passi, il miglior tempo cambia fra 4 thread (6,09 ms) e 16 (6,92 ms), ma otto thread è vicino (6,25 e 7,44 ms). A 16 passi risultano migliori 8 thread in A (12,19 ms) e 12 in B (7,55 ms), con ampie differenze di frequenza fra sessioni. Per 1.048.576 elementi spesso bastano 2–4 thread. Non fissare un valore universale.

Prove aggiuntive in processi con thread fissi. Mediane a caldo. Con 8 thread, 8.388.608 elementi, sei passi 5,43 ms, sedici passi 6,10 ms. Con 12 thread 5,47 e 5,83 ms. Con 4 thread 6,08 e 7,30 ms. Otto è un buon riferimento locale provvisorio per sei passi. Dodici può convenire per sedici. Raccogliere altri giri e registrare alimentazione e carico prima di farne una policy.

Cache Numba su disco abilitata solo quando richiesta. Il kernel cattura esplicitamente `range` o `prange` nella closure per separare le chiavi seriale/parallelo. Test in due processi verificano un miss iniziale e un hit successivo per entrambe le forme. La documentazione Numba avverte che il caching dipende dalla funzione e dalla firma e che valori globali possono non invalidare il codice. Il parametro è chiuso nella funzione specializzata.

Test TDD. Sweep: 9 test, ripristino thread anche su eccezione e hook fuori dal timer. Cache tra processi: un test. Break-even: rilevato con test il caso first < base ma hot >= base, corretto. La misura startup usa processi separati per cache disabilitata, popolamento e riuso. Tre prove su 8.388.608 elementi e 16 passi: prima chiamata JIT 1,09–1,30 s con cache disabilitata/popolata e 0,77–1,09 s da cache. Pareggio stimato 7–12 chiamate rispetto a NumPy caldo. Questa stima include la prima invocazione JIT dopo aver già preparato input e riferimento, ma non il costo di avviare Python o importare i moduli. Non equivale al cold start di un'applicazione.

Fonti: [Numba caching](https://numba.readthedocs.io/en/stable/developer/caching.html), [threading layer](https://numba.readthedocs.io/en/stable/user/threading-layer.html). Controllo completo finale (27/12/2026, hardware): 92 test superati inclusi i test Vulkan, nessun salto; Ruff check e format --check puliti; Pyright 0 errori.

## Settimo incremento — giri estesi, monitor di sessione e ricerca Optuna (27/12/2026)

Nuovi strumenti. `vega_compute.threads` registra ora un blocco `environment` per sessione: linea AC e percentuale di batteria via GetSystemPowerStatus, occupazione CPU aggregata via GetSystemTimes, e con `--sensors lhm` le letture dei sensori CPU di LibreHardwareMonitor tramite WMI con intervallo `--poll-secs`. Nuovo modulo `vega_compute.tune`: ricerca del numero di thread con Optuna 5.1.0, TPESampler con seed, extra `tune`; ogni prova esegue un riscaldamento e `reps` giri a caldo in blocco e ripristina la maschera Numba anche in errore. Verifica: da 92 a 104 test; Ruff check e format puliti; Pyright 0 errori; pip check pulito.

Fonti consultate: [TPESampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html), [GetSystemPowerStatus](https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-getsystempowerstatus), [GetSystemTimes](https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemtimes).

### Condizioni dichiarate

Tutte le sessioni sono a batteria (linea AC assente, 69% → 66%). La zona termica ACPI non espone letture e LibreHardwareMonitor non era in esecuzione: temperatura e potenza del pacchetto restano senza dati (`source: none`); il percorso `--sensors lhm` è stato esercitato ed è pronto per sessioni future. Occupazione CPU media del monitor: sweep A 39% (max 64%), B 29% (42%), tune A 70% (92%), B 57% (92%). Sessioni esplorative a batteria; nessuna modifica alla policy dei thread.

### Calibrazione a 27 giri, rotazione completa

Mediane in ms per 8.388.608 elementi, sessioni [A](benchmarks/threads-reps-p14s-a.json) e [B](benchmarks/threads-reps-p14s-b.json) con ordine invertito.

| Passi | Seriale A/B | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
|6|8,84 / 8,83|7,01 / 8,07|5,92 / 7,80|6,44 / 7,15|6,58 / 7,21|6,80 / 7,23|7,38 / 6,86|
|16|12,59 / 12,57|8,90 / 9,07|6,87 / 8,50|6,81 / 7,65|6,83 / 7,34|7,24 / 7,91|7,49 / 8,01|

Su 1.048.576 elementi i migliori restano 1–6 thread e il seriale compilato è competitivo: a sei passi il seriale fa 1,28/1,19 ms contro un migliore parallelo di 1,25/1,17 ms; a sedici 2,33/1,70 ms contro 1,35/1,46 ms. Errore assoluto massimo zero in tutte le forme.

A 8.388.608 elementi il migliore cambia fra sessioni (A: 4 thread a sei passi, 6 a sedici; B: 16 e 8) e i livelli assoluti di B sono più alti del 10–15%. Nessun numero di thread vince in entrambe le sessioni.

### Ricerca Optuna, 30 prove per forma

Report [A](benchmarks/threads-tune-p14s-a.json) (seed 42) e [B](benchmarks/threads-tune-p14s-b.json) (seed 7), 5 giri per prova, errore massimo zero.

| Forma | Migliore A | Migliore B | Secondo B |
|---|---|---|---|
|1048576 × 6|7 thread (0,63 ms)|7 (0,64)|6 (0,68)|
|1048576 × 16|6 (0,59)|5 (0,74)|10 (0,77)|
|8388608 × 6|16 (5,31)|7 (4,93)|10 (5,21)|
|8388608 × 16|12 (5,29)|8 (4,88)|12 (4,99)|

Il TPE ha campionato 13–14 dei 16 valori in 30 prove. Su 8.388.608 elementi i migliori cambiano fra seed (16 contro 7 a sei passi, 12 contro 8 a sedici), con i secondi posti entro il 4%.

### Confronto fra metodiche

Sulla stessa forma 8.388.608 × 16 della sessione A, alla stessa maschera: t6 6,81 contro 6,69 ms, t8 6,83 contro 6,42, t12 7,24 contro 5,46, t16 7,49 contro 6,29. I blocchi consecutivi della ricerca misurano un regime sostenuto fino al 25% più veloce della rotazione completa; il divario cresce sulle forme piccole. Il meccanismo (pool di thread attivo, frequenze sostenute, cache residente) è ipotesi da isolare, non misura. Le due metodiche rispondono a domande diverse e le loro mediane non vanno confrontate fra loro.

Decisione: nessun numero universale di thread. Candidati provvisori per 8.388.608 elementi: 4–8 thread a rotazione, 7–12 a blocco; per 1.048.576 elementi 1–6. Prima di adottare una policy: ripetere con alimentatore collegato, sensore attivo e due sessioni indipendenti per metodo, isolando poi il meccanismo del divario fra blocchi e rotazione.

### Conferma a alimentatore con sensori attivi (27/12/2026)

Alimentatore collegato. LibreHardwareMonitor 0.9.6 (winget) avviato con elevazione: la GUI non pubblica il namespace WMI previsto, quindi le letture passano dal nuovo helper `benchmarks/lhm_live.ps1`, che carica `LibreHardwareMonitorLib.dll` con il driver WinRing0 e scrive un istantaneo JSON ogni 2 secondi; `--sensors lhm --snapshot` lo legge con controllo di freschezza. Sensori usati: "Core (Tctl/Tdie)" per la temperatura e "Package" per la potenza. Verifica: da 104 a 107 test; Ruff, format e Pyright puliti.

Condizioni: batteria in carica (76% → 78%). Temperatura media 66 °C, massima 75 °C; potenza del pacchetto media 10,4–10,5 W, massima 11 W. Livelli stabili fra sessioni: nessun segno di riduzione di frequenza. Errore assoluto massimo zero.

Mediane in ms per 8.388.608 elementi a 27 giri con rotazione completa, [A](benchmarks/threads-ac-p14s-a.json) e [B](benchmarks/threads-ac-p14s-b.json) con ordine invertito.

| Passi | Seriale A/B | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
|6|8,85 / 8,70|6,71 / 6,33|6,02 / 5,75|5,80 / 5,72|5,91 / 5,92|5,91 / 6,38|6,54 / 6,53|
|16|12,79 / 13,07|8,27 / 8,40|6,51 / 6,47|6,04 / 6,10|6,29 / 6,47|6,31 / 6,80|7,14 / 6,70|

A 8.388.608 elementi il parallelo a 6 thread è il migliore in entrambe le sessioni per entrambe le forme, con il secondo posto entro il 4%. Su 1.048.576 elementi i migliori sono 1–4 thread a sei passi (1,16/1,15 ms) e 4–6 a sedici (1,53/1,46 ms), con il seriale compilato vicino (1,18–2,93 ms).

Ricerca Optuna a 30 prove, [A](benchmarks/threads-tune-ac-p14s-a.json) (seed 42) e [B](benchmarks/threads-tune-ac-p14s-b.json) (seed 7): miglior 7/8 thread a sei passi e 10/7 a sedici per 8.388.608 elementi, con i primi quattro candidati entro il 5%; su 1.048.576 elementi 7–8 thread nel regime a blocchi. Il divario fra blocchi consecutivi e rotazione resta (migliore a blocchi 5,0–5,4 ms contro 5,7–6,1 ms a rotazione) e conferma le due letture distinte del regime.

Decisione: candidato di politica provvisoria 6 thread per 8.388.608 elementi e 1–4 per 1.048.576 elementi, da validare su un'applicazione reale prima dell'adozione. Le condizioni termiche e di alimentazione sono ora registrate in ogni report; il profilo automatico di matmul resta separato e invariato.

### Validazione su applicazione reale: calcolo della pendenza di gold-digger (27/12/2026)

`benchmarks/validate_slope.py` misura `calculate_slope` di gold-digger (commit b9f49a0), la catena reale `gradient → square → square → add → sqrt → arctan → degrees` su DEM 2D. La funzione viene estratta verbatim dal sorgente tramite AST senza eseguire le importazioni del modulo (rasterio, shapely e scipy restano fuori dal venv di misura); un kernel Numba fuso replica la stessa matematica in un solo passaggio con le differenze finite identiche a `np.gradient` (centrate all'interno, laterali al primo ordine sui bordi). DEM sintetici deterministici (seed 42, quote O(centinaia di metri), cella 10 m), 15 giri, un processo per numero di thread con ordine ascendente in [A](benchmarks/threads-app-p14s-a.json) e discendente in [B](benchmarks/threads-app-p14s-b.json). Errore assoluto massimo 7,6e-06 in tutte le forme (ulp di arctan in FP32), entro le tolleranze 1e-6/1e-5. Alimentatore collegato; sensori non attivi dopo l'incidente dell'interfaccia puntamento (vedi sotto).

Mediane in ms della chiamata applicativa JIT completa (allocazione inclusa), sessioni A/B; in parentesi l'accelerazione contro il codice NumPy reale dello stesso processo.

| Forma (elementi) | Seriale | t6 | t8 | t12 | t16 | Migliore |
|---|---|---|---|---|---|---|
|1024² (1,05M)|12,81 / 12,87|4,14 / 3,26|3,31 / 3,45|**2,51 / 2,62** (8,1× / 8,5×)|3,24 / 3,16|12 thread|
|2048² (4,19M)|49,30 / 49,33|14,94 / 11,22|11,84 / 12,27|**9,78 / 9,20** (7,0× / 7,6×)|10,58 / 10,20|12 thread|
|4096² (16,78M)|201,96 / 194,59|50,93 / 52,16|45,43 / 45,82|35,04 / 34,30|**32,92 / 28,85** (6,5× / 7,2×)|16 thread|

Risultati. La politica dei 6 thread trovata sulle catene 1D **non si trasferisce** al carico reale: il lavoro reale preferisce 12 thread fino a 4,19 milioni di elementi e 16 thread a 16,78 milioni, in entrambe le sessioni. Ipotesi da isolare, non misura: lo stencil 2D rilegge tre righe contigue e riutilizza la cache per thread più a lungo, la catena 1D strema tre vettori senza riuso e incontra il muro di banda prima. L'accelerazione reale contro NumPy resta 4,5–8,5×.

Artefatto di misurazione registrato: la baseline NumPy dello stesso processo peggiora nei figli a 12 e 16 thread (13,8 → 22,4 ms su 1024², in entrambe le sessioni), compatibile con l'attesa attiva dei worker OpenMP fra le prove; i confronti JIT restano validi perché intraprocesso. Nelle prossime misure separare la baseline in un processo senza OpenMP o impostare OMP_WAIT_POLICY=PASSIVE.

Incidente operativamente rilevante: durante la stessa giornata il polling della GUI di LibreHardwareMonitor ha bloccato l'interfaccia di puntamento (TrackPoint e touchpad morti con dispositivi PnP sani: blocco dell'EC tipico dei ThinkPad); la GUI resta vietata su questa macchina e le letture termiche future passano solo dall'helper CPU-only. Il riavvio di ripristino è rimandato dall'operatore.

Decisione: nessuna politica universale dei thread. Per la forma reale di gold-digger il candidato è 12 thread (fino a 4,19M elementi) e 16 (16,78M), da confermare su DEM reali e dentro `analyze_river` prima di introdurre l'integrazione in un solo chiamante con opzione esplicita e disattivazione, come da ciclo di lavoro. La politica 1D (6 thread a 8,39M) resta valida solo per catene 1D senza riuso.

Registro narrativo della sessione (richieste, decisioni, successi e insuccessi) e catalogo SHA256 dei dati: [docs/sessioni/2026-12-27-settimo-incremento.md](docs/sessioni/2026-12-27-settimo-incremento.md) e [docs/indice.md](docs/indice.md).
