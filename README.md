# Travel Agent API

Agent che pianifica viaggi, risponde in italiano.

## Avvio

```bash
# Front-end Laravel (cartella separata)
cd wa/aulab/progetto-finale/web_TravelAgent/web_TravelAgent/
php artisan serve
npm run dev

# API
poetry run uvicorn travel_agent_api.main:app --reload --port 8080
```

---

## Output strutturato: `ResponseSchema` + `StructuredOutputParser`

### Cosa è stato cambiato

Tutti i tool e il servizio agente usano `ResponseSchema` e `StructuredOutputParser`
da `langchain_classic.output_parsers`.

| File | Modifica                                                                   |
|---|----------------------------------------------------------------------------|
| `chain_historical_expert` | `prompt \| model \| StructuredOutputParser`                                |
| `chain_travel_plan` | `prompt \| model \| StructuredOutputParser`                                |
| `flights_finder` | SerpApi → LLM → `StructuredOutputParser`                                   |
| `hotels_finder` | SerpApi → LLM → `StructuredOutputParser`                                   |
| `agent_service` | `format_instructions` auto-generate + parsing interno del messaggio finale |

Per `flights_finder` e `hotels_finder` l'LLM non genera il contenuto ma **analizza e
struttura** il dizionario grezzo restituito da SerpApi, estraendo solo i campi rilevanti.

In `agent_service` il parsing è **trasparente per il frontend**: `run()` restituisce
ancora una lista di messaggi; il parser lavora internamente sull'ultimo messaggio e
riassembla il contenuto in markdown pulito.

---

### Come funziona `StructuredOutputParser`

1. Si definiscono i campi attesi con `ResponseSchema` (nome + descrizione in linguaggio naturale).
2. Il parser genera automaticamente `format_instructions` da iniettare nel prompt.
3. Il modello restituisce un markdown code block JSON; il parser lo decodifica in un `dict`.
4. Il parsing è esplicito in due passi separati:

```python
response_schemas = [
    ResponseSchema(name="answer", description="Risposta dettagliata con emoji."),
    ResponseSchema(name="key_facts", description="Da 3 a 5 fatti chiave, uno per riga."),
]
output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
format_instructions = output_parser.get_format_instructions()

chain = prompt | model
response = chain.invoke({"input": "...", "format_instructions": format_instructions})
result = output_parser.parse(response.content)
# result → {"answer": "...", "key_facts": "- Fatto 1\n- Fatto 2\n..."}
```

---

### Regola fondamentale sui valori dei `ResponseSchema`

`StructuredOutputParser` gestisce solo **valori stringa semplici**. Le descrizioni
devono sempre chiedere testo o markdown — mai JSON annidato.

| Descrizione | Risultato |
|---|---|
| ✓ `"Riepilogo in markdown degli hotel..."` | stringa markdown valida |
| ✓ `"Da 3 a 5 fatti, uno per riga"` | stringa multiriga valida |
| ✗ `"Array JSON con oggetti {nome, prezzo}"` | JSON annidato → parsing fallisce |
| ✗ `"Oggetto JSON con campi andata/ritorno"` | JSON annidato → parsing fallisce |

Per strutture annidate complesse usare `PydanticOutputParser` o `with_structured_output()`.

---


## Variabili d'ambiente

Copia `.env.example` in `.env` e imposta:
- `OPENAI_API_KEY` — usata da tutti i chain LangChain/ChatOpenAI
- `SERPAPI_API_KEY` — usata da `flights_finder` e `hotels_finder` via SerpApi
