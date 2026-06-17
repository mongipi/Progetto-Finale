# README - Modifiche e Miglioramenti Implementati

## Panoramica

Durante questa attività sono stati introdotti diversi miglioramenti all'applicazione, con particolare attenzione alla gestione degli output strutturati, alla localizzazione in lingua italiana dei prompt e delle descrizioni, e all'aggiunta di un nuovo tool basato su architettura RAG (Retrieval-Augmented Generation) per la ricerca dei piatti tipici di una destinazione.

---

# 1. Introduzione di StructuredOutputParser

È stato adottato `StructuredOutputParser` per standardizzare e rendere più robusta la gestione degli output generati dai modelli LLM.

## Vantaggi principali

### Definizione dichiarativa degli output

I campi attesi vengono definiti tramite `ResponseSchema`, specificando:

* nome del campo;
* descrizione in linguaggio naturale.

Esempio concettuale:

```python
ResponseSchema(
    name="price",
    description="Prezzo del volo espresso nella valuta locale"
)
```

Questo approccio rende il formato di risposta esplicito e facilmente manutenibile.

### Generazione automatica delle istruzioni di formato

Le `format_instructions` vengono generate automaticamente dal parser e iniettate nel prompt come variabile dedicata.

Vantaggi:

* maggiore leggibilità del prompt;
* minore rischio di errori nel formato di output;
* maggiore consistenza tra i diversi tool.

### Parsing separato dalla generazione

Il processo è stato reso più trasparente suddividendolo in due fasi distinte:

```python
response = chain.invoke(...)
result = output_parser.parse(response.content)
```

In questo modo:

* la generazione del contenuto rimane indipendente;
* il parsing può essere gestito e debuggato separatamente;
* gli errori risultano più semplici da identificare.

### Utilizzo nei tool flights_finder e hotels_finder

Per i tool:

* `flights_finder`
* `hotels_finder`

il modello non genera contenuto libero, ma analizza e filtra il dizionario restituito da SerpApi, estraendo esclusivamente le informazioni rilevanti.


Questo approccio riduce il rumore informativo e migliora l'affidabilità delle risposte.

---

# 2. Localizzazione in lingua italiana

È stata effettuata una traduzione completa dei principali elementi testuali utilizzati dall'applicazione.

## Traduzione delle descrizioni dei campi

Tutti i:

```python
Field(description="...")
```

sono stati tradotti in italiano.

Obiettivi:

* migliorare la comprensione dei dati generati;
* rendere coerente la documentazione interna;
* uniformare l'esperienza utente.

## Traduzione dei system prompt

Sono stati tradotti in italiano i prompt di sistema delle seguenti chain:

### chain_historical_expert

Prompt adattato per fornire risposte storiche in italiano mantenendo il comportamento originale.

### chain_travel_plan

Prompt tradotto per generare piani di viaggio completamente in italiano.

Benefici:

* maggiore coerenza linguistica;
* migliore qualità delle risposte per utenti italiani;
* riduzione delle risposte miste italiano/inglese.

---

# 3. Nuovo Tool: typical_dishes

È stato introdotto il nuovo tool `typical_dishes`, progettato per recuperare e generare informazioni sui piatti tipici di una città utilizzando una pipeline RAG completa.

## Architettura implementata

### 1. Recupero documenti

I contenuti vengono recuperati direttamente dalla Wikipedia REST API tramite `requests`.


### 2. Chunking dei documenti

I testi recuperati vengono suddivisi tramite:

```python
RecursiveCharacterTextSplitter
```

Questo permette di:

* gestire documenti lunghi;
* migliorare la qualità della ricerca semantica;
* ottimizzare il contesto inviato al modello.

### 3. Embedding

Per la vettorizzazione dei contenuti viene utilizzato:

```python
OpenAIEmbeddings
```

con modello:

```text
text-embedding-3-small
```

### 4. Vector Store

I documenti vettorizzati vengono salvati in un database vettoriale in memoria basato su:

```python
Chroma
```

È stata inoltre implementata una cache per evitare re-indicizzazioni della stessa città.

Vantaggi:

* riduzione dei tempi di risposta;
* minore utilizzo delle API;
* migliore scalabilità.

### 5. Similarity Search

La ricerca semantica viene effettuata con:

```python
k = 8
```

ovvero recuperando gli 8 chunk più rilevanti per la richiesta dell'utente.

### 6. Generazione strutturata

Le informazioni recuperate vengono elaborate dal modello e restituite tramite:

```python
PydanticOutputParser
```

garantendo:

* validazione automatica dei dati;
* struttura consistente delle risposte;
* maggiore affidabilità nell'integrazione con il resto dell'applicazione.

---

# Risultato Finale

Le modifiche introdotte hanno consentito di:

* standardizzare la gestione degli output tramite `StructuredOutputParser`;
* migliorare la leggibilità e la manutenibilità del codice;
* localizzare completamente l'applicazione in italiano;
* ottimizzare l'estrazione di dati da SerpApi per voli e hotel;
* introdurre un nuovo tool RAG avanzato (`typical_dishes`) con retrieval semantico, caching e output strutturato.

L'insieme di questi interventi ha migliorato robustezza, qualità delle risposte, esperienza utente e facilità di manutenzione del progetto.
