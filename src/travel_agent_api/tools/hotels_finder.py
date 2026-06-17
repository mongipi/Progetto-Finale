# hotels_finder.py
import os
import json
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser
from serpapi import GoogleSearch
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Optional
from enum import IntEnum

load_dotenv()


class HotelClassEnum(IntEnum):
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5


class HotelsInput(BaseModel):
    q: str = Field(description="Località dell'hotel (es. 'Roma, Italia').")
    check_in_date: str = Field(description="Data di check-in (YYYY-MM-DD) es. 2024-12-13.")
    check_out_date: str = Field(description="Data di check-out (YYYY-MM-DD) es. 2024-12-19.")
    adults: Optional[int] = Field(1, description="Numero di adulti. Default 1.")
    children: Optional[int] = Field(0, description="Numero di bambini. Default 0.")
    children_ages: Optional[str] = Field("", description="Età dei bambini separate da virgola (es. '5,8'). Obbligatorio se children > 0.")
    hotel_class: Optional[int] = Field(2, description="Categoria dell'hotel da 2 a 5 stelle. Default 2.")


class HotelsInputSchema(BaseModel):
    params: HotelsInput


response_schemas = [
    ResponseSchema(
        name="hotel",
        description=(
            "Riepilogo in markdown degli hotel disponibili (massimo 5). "
            "Per ognuno: nome, descrizione, prezzo per notte in EUR, prezzo totale in EUR, "
            "valutazione, servizi inclusi e URL della foto se disponibile."
        ),
    ),
]

output_parser = StructuredOutputParser.from_response_schemas(response_schemas)


@tool(args_schema=HotelsInputSchema)
def hotels_finder(params: HotelsInput) -> dict:
    """
    Usa l'API SerpApi Google Hotels per recuperare gli hotel disponibili e struttura
    i risultati tramite StructuredOutputParser.

    Parameters:
        params (HotelsInput): Località, date check-in/check-out, numero ospiti, categoria hotel.

    Returns:
        dict: Lista degli hotel disponibili in formato strutturato (chiave hotel).
    """
    search_params = {
        "api_key": os.getenv("SERPAPI_API_KEY"),
        "engine": "google_hotels",
        "hl": "it",
        "gl": "it",
        "currency": "EUR",
        "q": params.q,
        "check_in_date": params.check_in_date,
        "check_out_date": params.check_out_date,
        "adults": params.adults,
        "children": params.children,
        "children_ages": params.children_ages,
        "hotel_class": params.hotel_class,
        "num": 5,
    }

    try:
        search = GoogleSearch(search_params)
        raw_results = search.get_dict()

        format_instructions = output_parser.get_format_instructions()
        model = ChatOpenAI(model_name="gpt-4o")
        response = model.invoke(
            f"Estrai e struttura le informazioni sugli hotel dal seguente risultato SerpApi:\n"
            f"{json.dumps(raw_results, ensure_ascii=False)}\n\n{format_instructions}"
        )
        result = output_parser.parse(response.content)

        # Tracing
        print("*" * 80)
        print("hotels_finder")
        print("*" * 80)

        return result
    except Exception as e:
        print("Errore:", e)
        return str(e)
