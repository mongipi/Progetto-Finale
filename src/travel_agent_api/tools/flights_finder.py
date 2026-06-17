# flights_finder.py
import os
import json
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser
from serpapi import GoogleSearch
from pydantic import BaseModel, Field
from typing import Optional

load_dotenv()


class FlightsInput(BaseModel):
    departure_airport: str = Field(description="Codice IATA dell'aeroporto di partenza.")
    arrival_airport: str = Field(description="Codice IATA dell'aeroporto di arrivo.")
    outbound_date: str = Field(description="Data di partenza (YYYY-MM-DD) es. 2024-12-13.")
    return_date: str = Field(description="Data di ritorno (YYYY-MM-DD) es. 2024-12-19.")
    adults: Optional[int] = Field(1, description="Numero di adulti. Default 1.")
    children: Optional[int] = Field(0, description="Numero di bambini. Default 0.")


class FlightsInputSchema(BaseModel):
    params: FlightsInput


response_schemas = [
    ResponseSchema(
        name="migliore_opzione",
        description=(
            "Riepilogo testuale in markdown della migliore opzione di volo: "
            "compagnia, orario partenza, orario arrivo, durata, numero di scali, "
            "prezzo totale in EUR e link di prenotazione se disponibile."
        ),
    ),
    ResponseSchema(
        name="altre_opzioni",
        description=(
            "Riepilogo testuale in markdown delle altre opzioni di volo disponibili "
            "(massimo 3), con le stesse informazioni della migliore opzione."
        ),
    ),
]

output_parser = StructuredOutputParser.from_response_schemas(response_schemas)


@tool(args_schema=FlightsInputSchema)
def flights_finder(params: FlightsInput) -> dict:
    """
    Usa l'API SerpApi Google Flights per recuperare i voli disponibili e struttura
    i risultati tramite StructuredOutputParser.

    Parameters:
        params (FlightsInput): Aeroporti IATA, date andata/ritorno, numero passeggeri.

    Returns:
        dict: Migliore opzione e altre opzioni di volo strutturate.
    """
    try:
        search_params = {
            "api_key": os.getenv("SERPAPI_API_KEY"),
            "engine": "google_flights",
            "hl": "it",
            "gl": "it",
            "currency": "EUR",
            "stops": "1",
            "departure_id": params.departure_airport,
            "arrival_id": params.arrival_airport,
            "outbound_date": params.outbound_date,
            "return_date": params.return_date,
            "adults": params.adults,
            "children": params.children,
        }
        search = GoogleSearch(search_params)
        raw_results = search.get_dict()

        format_instructions = output_parser.get_format_instructions()
        model = ChatOpenAI(model_name="gpt-4o")
        response = model.invoke(
            f"Estrai e struttura le informazioni sui voli dal seguente risultato SerpApi:\n"
            f"{json.dumps(raw_results, ensure_ascii=False)}\n\n{format_instructions}"
        )
        result = output_parser.parse(response.content)

        # Tracing
        print("*" * 80)
        print(result)
        print("flights_finder")
        print("*" * 80)

        return result
    except Exception as e:
        return str(e)
