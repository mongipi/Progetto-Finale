# chain_travel_plan.py
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser
from pydantic import BaseModel, Field
from typing import Optional


class TravelPlanInput(BaseModel):
    start_date: str = Field(description="Data di inizio del viaggio (YYYY-MM-DD) es. 2024-12-13.")
    end_date: str = Field(description="Data di fine del viaggio (YYYY-MM-DD) es. 2024-12-19.")
    destination: str = Field(description="Destinazione del viaggio.")
    adults: Optional[int] = Field(1, description="Numero di adulti. Default 1.")
    children: Optional[int] = Field(0, description="Numero di bambini. Default 0.")
    travel_style: str = Field(description="Stile di viaggio. Es. avventura, relax, cultura, zaino in spalla, lusso, famiglia.")
    budget: Optional[int] = Field(description="Budget totale per il viaggio in EUR.")
    activities: str = Field(description="Attività preferite. Es. cultura, natura, gastronomia, shopping.")
    food_restriction: str = Field(description="Restrizioni alimentari. Es. vegetariano, senza glutine.")


class TravelPlanInputSchema(BaseModel):
    params: TravelPlanInput


response_schemas = [
    ResponseSchema(
        name="travel_plan",
        description=(
            "Piano di viaggio in markdown giorno per giorno. "
            "Per ogni giorno indica le attività di mattina, pomeriggio e sera con emoji."
        ),
    ),
]

output_parser = StructuredOutputParser.from_response_schemas(response_schemas)


@tool(args_schema=TravelPlanInputSchema)
def chain_travel_plan(params: TravelPlanInput) -> dict:
    """
    Genera un piano di viaggio completo in base ai parametri forniti dall'utente.

    Parameters:
        params (TravelPlanInput): Parametri del viaggio: date, destinazione, numero
        di viaggiatori, stile, budget, attività preferite e restrizioni alimentari.

    Returns:
        dict: Piano di viaggio strutturato giorno per giorno (chiave travel_plan).
    """
    model = ChatOpenAI(model_name="gpt-4o")

    system_prompt = f"""
    Sei un esperto di viaggi.
    Il tuo compito è creare un piano di viaggio dettagliato e personalizzato.
    Data di inizio del viaggio: {params.start_date}.
    Data di fine del viaggio: {params.end_date}.
    Destinazione: {params.destination}.
    Numero di adulti: {params.adults}.
    Numero di bambini: {params.children}.
    Stile di viaggio: {params.travel_style}.
    Budget totale: {params.budget} EUR.
    Attività preferite: {params.activities}.
    Restrizioni alimentari: {params.food_restriction}.
    Usa le emoji per rendere le risposte più coinvolgenti e amichevoli.
    Sii sempre accessibile e utile, offrendo le informazioni più accurate e complete possibili.
    """

    format_instructions = output_parser.get_format_instructions()

    prompt = ChatPromptTemplate([("human", "{input}\n\n{format_instructions}")])
    chain = prompt | model
    response = chain.invoke({"input": system_prompt, "format_instructions": format_instructions})
    result = output_parser.parse(response.content)

    # Tracing
    print("*" * 80)
    print("chain_travel_plan")
    print("*" * 80)

    return result
