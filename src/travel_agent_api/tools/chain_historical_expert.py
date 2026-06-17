# chain_historical_expert.py
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser


response_schemas = [
    ResponseSchema(
        name="answer",
        description="Risposta storica/culturale dettagliata con emoji.",
    ),
    ResponseSchema(
        name="key_facts",
        description="Da 3 a 5 fatti storici chiave sull'argomento, uno per riga.",
    ),
    ResponseSchema(
        name="further_reading",
        description="Libri o fonti consigliate per approfondire, uno per riga.",
    ),
]

output_parser = StructuredOutputParser.from_response_schemas(response_schemas)


@tool
def chain_historical_expert(input_text: str) -> dict:
    """
    Questo tool utilizza un modello di intelligenza artificiale per fornire contenuti
    approfonditi su un argomento storico specifico.

    Args:
        input_text (str): Il testo dell'argomento per il quale si vuole ottenere il contenuto.

    Returns:
        dict: Dizionario con answer, key_facts e further_reading.
    """
    model = ChatOpenAI(model_name="gpt-4o")

    system_prompt = """
    Sei un esperto di storia e cultura.
    Il tuo compito è fornire contenuti approfonditi sull'argomento richiesto,
    rispondere a domande e comportarti da assistente.
    Usa le emoji per rendere le risposte più coinvolgenti e amichevoli.
    Sii sempre accessibile e utile, offrendo le informazioni più accurate e complete possibili.
    """

    format_instructions = output_parser.get_format_instructions()

    prompt = ChatPromptTemplate([
        ("system", "{system_prompt}"),
        ("user", "{format_instructions}\n\n{input}"),
    ])

    chain = prompt | model

    response = chain.invoke({
        "input": input_text,
        "system_prompt": system_prompt,
        "format_instructions": format_instructions,
    })
    result = output_parser.parse(response.content)

    # Tracing
    print("*" * 80)
    print("chain_historical_expert")
    print("*" * 80)

    return result
