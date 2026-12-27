# Vega Compute

- Procedere per incrementi verificabili. Prima di ogni modifica funzionale definire i casi, scrivere i test e osservare il fallimento previsto. Implementare il minimo necessario, rieseguire i test e rifattorizzare a suite verde.
- Applicare SOLID separando calcolo, misurazione, scelta del backend e persistenza. Conservare NumPy come dipendenza di base e importare le dipendenze GPU solo nei percorsi interessati.
- Usare agenti per verifiche indipendenti e revisioni mirate. Evitare benchmark concorrenti sulla stessa macchina. Consultare le fonti tecniche primarie per le API incerte e registrare i riferimenti.
- Prima del passo successivo eseguire pytest, Ruff check e format --check, Pyright con il venv locale. Per il codice GPU verificare anche sull'hardware, dichiarare eventuali test saltati e registrare i risultati nel piano.
- Conservare i campioni grezzi privi di dati privati. Separare durata del kernel, tempo sincronizzato con lettura completa e costo applicativo. Mantenere separati i profili sperimentali e quelli attivi.
- Non committare né pubblicare senza richiesta esplicita.
