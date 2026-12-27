# Indice dei dati e catalogo SHA256

Catalogo degli artefatti della sessione del 27 dicembre 2026 (settimo incremento).
Lo schema dei nomi segue le convenzioni del repository: i campioni grezzi stanno in
`benchmarks/` come `<argomento>-p14s-<sessione>.json` con `<sessione>` = `a` (ordine
ascendente) o `b` (ordine discendente); il codice sta in `src/vega_compute/<modulo>.py`
con prove in `tests/test_<modulo>.py`; le script di misura in `benchmarks/`. Per
questa sessione è stata introdotta solo `docs/sessioni/` per i registri di sessione.

## Regola di unicità (anti-duplicati)

Ogni artefatto è identificato dal SHA256 completo del contenuto. Prima di aggiungere
un nuovo campione o documento, calcolarne l'hash e verificare che non esista già in
questo indice: hash identico significa contenuto identico, quindi si aggiunge un
riferimento e non una copia. Comando di ricalcolo (PowerShell o Git Bash):

```bash
sha256sum <file>   # Git Bash / busybox
```

Verifica di duplicati su un insieme:

```bash
sha256sum file1 file2 ... | awk '{print $1}' | sort | uniq -d
```

Alla generazione di questo indice la verifica su tutti gli artefatti elencati ha
restituito zero duplicati. Questo indice non include l'hash di sé stesso
(auto-riferimento); l'hash del registro di sessione si calcola dopo eventuali
aggiornamenti.

## Campioni grezzi della sessione (benchmarks/)

| File | SHA256 | Byte | Fase | Contenuto |
|---|---|---:|---|---|
| threads-reps-p14s-a.json | `0a74521572a1d1dae4a716b50ddc3c0e343a826ac9e71a556e31b756b5471074` | 27.499 | batteria | calibrazione 27 giri, ordine ascendente |
| threads-reps-p14s-b.json | `8480a36d98b83829e6d4720e9005b6a65e598491672f75a06248ef586b2e8fd8` | 27.507 | batteria | calibrazione 27 giri, ordine discendente |
| threads-tune-p14s-a.json | `fcf067fdb8a433d9a3b853a465882ee013bdaf78375603241cffb2aec2654326` | 25.328 | batteria | ricerca Optuna seed 42, 30 prove/forma |
| threads-tune-p14s-b.json | `877913c96d219291a2ccf1d88dfbd95bb5b90093e8698690598871df130e8d99` | 25.288 | batteria | ricerca Optuna seed 7 |
| threads-ac-p14s-a.json | `3a9038f7c3e5f2f7cbeeb9951c0e65653d440af5e03868b1f119b7f932cf3367` | 27.759 | alimentatore | calibrazione con sensori LHM (Tctl/Tdie, Package) |
| threads-ac-p14s-b.json | `9c090000d8591df73bc623ac6ea76a66560ac213619f28563af49a39ff903989` | 27.763 | alimentatore | calibrazione invertita con sensori |
| threads-tune-ac-p14s-a.json | `5570b488ee9c4fd0e18bae4af6228446a56008198236ae99057b03da2d1c747b` | 25.580 | alimentatore | ricerca Optuna seed 42 con sensori |
| threads-tune-ac-p14s-b.json | `431912bd92f7cd22681285aada9e5d20af42bdf19b5369122801ea0310b9a6a6` | 25.570 | alimentatore | ricerca Optuna seed 7 con sensori |
| threads-app-p14s-a.json | `ccee7af2f06a681277aada18b60feded5145424b77f6ff3810d54e7f80e5309c` | 41.515 | alimentatore | validazione su `calculate_slope` di gold-digger, ordine ascendente |
| threads-app-p14s-b.json | `f3d496a2958d595fb0a0cb8a88d1cb602a41943832d17092b394d72f00e34b5c` | 41.480 | alimentatore | validazione reale, ordine discendente |

## Campioni preesistenti citati nel piano (benchmarks/)

| File | SHA256 | Byte | Nota |
|---|---|---:|---|
| threads-p14s-a.json | `83d6ddd5ac927dbf89163c9e60bd0a8d1845942ada173b324d8cd52bab5ecf91` | 12.787 | sesta sessione precedente, 9 giri |
| threads-p14s-b.json | `4e8802624082f83779a3d71b39b3dcd9556067af5a033257d72ca2c86d298f3d` | 12.729 | sesta sessione precedente, ordine invertito |

## Codice e prove nuovi della sessione

| File | SHA256 | Byte | Ruolo |
|---|---|---:|---|
| src/vega_compute/monitor.py | `8798b16b36dfeb30570a479a7ab114ec305a30745ec4c9ebb4505b852afc7ea7` | 9.143 | alimentazione, carico, sensori (WMI o snapshot) |
| src/vega_compute/tune.py | `7045a5f40a38d6fc41144311b682edbc21a54bca239b0e302d363fe04a9b1ac8` | 4.509 | ricerca thread con Optuna |
| tests/test_monitor.py | `2ca2e4dca312676de1b885c94f4db9f2b0494bb491641fb8aedddccf4a638d42` | 5.335 | prove del monitor |
| tests/test_tune.py | `ec1d40b43d747621700837de5dc301b35c8af2e33becdf4810040f16cc5a3ac2` | 1.831 | prove della ricerca |
| benchmarks/lhm_live.ps1 | `40cecc9bc7749be501cc7a9220c9aae909975ac4a5759983125acf6453a8db0a` | 1.786 | helper elevato sensori CPU-only |
| benchmarks/validate_slope.py | `20ffd9a9208a5a658e308b4c5cde1eef7409b7b1ca1a6b30447a9a0a8b03b6f3` | 7.954 | validazione su applicazione reale |
| pyproject.toml | `2138c88eb64fc513dfb7d4cd1aeb3ad532372b72f437b793ab66b8df5f23aaef` | 523 | aggiunto extra `tune` |

## Riferimento esterno

| File | SHA256 | Byte | Nota |
|---|---|---:|---|
| C:/dev/gold-digger/src/processing.py | `0d51cc01307cf5ad65c1c3447f71f15fc4f8c83ef518650d96dbf4b69ffe65e8` | 35.306 | commit b9f49a0; `calculate_slope` estratta verbatim dall'harness: se l'hash cambia, le misure threads-app non sono più confrontabili |

## Registro di sessione

| File | SHA256 | Byte |
|---|---|---:|
| docs/sessioni/2026-12-27-settimo-incremento.md | `ba5a4f7b260276610199023895a367fdff009db6aff758313479fecd938aeacb` | 8.636 |

L'hash del registro va ricalcolato e aggiornato qui dopo ogni sua modifica. Questo
indice non include l'hash di sé stesso.

## Non indicizzati

- `profiles/` è gitignored: contiene profili locali di calibrazione e
  `lhm-live.json`, istantaneo volutamente transitorio scritto dall'helper (le
  letture sensori significative sono già dentro i JSON di `benchmarks/` sotto
  `environment.sensors`).

## Punti di ingresso della documentazione

- Piano e misure: [PLAN.md](../PLAN.md) — sezione «Settimo incremento» e relative
  sottosezioni (conferma a alimentatore, validazione su applicazione reale).
- Registro narrativo della sessione (cosa volevamo fare, chi ha detto cosa,
  successi e insuccessi):
  [docs/sessioni/2026-12-27-settimo-incremento.md](sessioni/2026-12-27-settimo-incremento.md).
- Uso dei programmi: [README.md](../README.md).

## Riferimenti esterni

URL citati nel piano e nel registro:

- https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
- https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-getsystempowerstatus
- https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemtimes
- https://numba.readthedocs.io/en/stable/developer/caching.html
- https://numba.readthedocs.io/en/stable/user/threading-layer.html

Strumenti installati in sessione: winget id `LibreHardwareMonitor.LibreHardwareMonitor`,
versione 0.9.6.
