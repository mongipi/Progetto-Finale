from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser
from langgraph.prebuilt import create_react_agent
# Tools
from travel_agent_api.tools.flights_finder import flights_finder
from travel_agent_api.tools.hotels_finder import hotels_finder
from travel_agent_api.tools.chain_historical_expert import chain_historical_expert
from travel_agent_api.tools.chain_travel_plan import chain_travel_plan
from travel_agent_api.tools.typical_dishes import typical_dishes


response_schemas = [
    ResponseSchema(
        name="voli",
        description=(
            "Riepilogo in markdown dei voli trovati: compagnia, orari, durata, "
            "prezzo e link di prenotazione. Scrivi null se non sono stati cercati voli."
        ),
    ),
    ResponseSchema(
        name="hotel",
        description=(
            "Riepilogo in markdown degli hotel trovati: nome, descrizione, "
            "prezzo per notte, prezzo totale, valutazione e servizi inclusi. "
            "Scrivi null se non sono stati cercati hotel."
        ),
    ),
    ResponseSchema(
        name="itinerario",
        description=(
            "Piano di viaggio giorno per giorno in markdown: per ogni giorno "
            "indica le attività di mattina, pomeriggio e sera. "
            "Scrivi null se non è stato generato un itinerario."
        ),
    ),
    ResponseSchema(
        name="risposta",
        description=(
            "Risposta generale, storica o culturale in markdown per tutto ciò "
            "che non rientra nelle categorie precedenti. "
            "Scrivi null se non applicabile."
        ),
    ),
]

output_parser = StructuredOutputParser.from_response_schemas(response_schemas)


class Agent:
    def __init__(self):
        self.current_datetime = datetime.now()
        self.model = ChatOpenAI(model_name="gpt-4o")
        self.tools = [
            chain_historical_expert,
            flights_finder,
            hotels_finder,
            chain_travel_plan,
            typical_dishes,
        ]
        self.agent_executor = create_react_agent(self.model, self.tools)

    def run(self, messages: list) -> list:
        format_instructions = output_parser.get_format_instructions()

        SYSTEM_PROMPT = f"""
            Sei un travel planner. Il tuo compito è organizzare il viaggio per l'utente.
            Aggiungi delle emoji per rendere il tuo output più interessante.
            La data di oggi è {self.current_datetime}.
            {format_instructions}
            """

        conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
        response = self.agent_executor.invoke({"messages": conversation_history})

        all_messages = response["messages"][1:]

        try:
            parsed = output_parser.parse(all_messages[-1].content)
            content = "\n\n".join(
                v.strip() for v in parsed.values()
                if v and v.strip().lower() not in ("null", "none", "")
            )
            all_messages = list(all_messages[:-1]) + [AIMessage(content=content)]
        except Exception:
            pass

        return all_messages
