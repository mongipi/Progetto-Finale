# typical_dishes.py
from typing import List
import requests
from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

WIKIPEDIA_HEADERS = {"User-Agent": "travel-agent-api/1.0 (educational project)"}


def _fetch_wikipedia_docs(query: str, lang: str = "it", max_pages: int = 3) -> list[Document]:
    """Chiama l'API Wikipedia direttamente con requests, più affidabile del package wikipedia."""
    base_url = f"https://{lang}.wikipedia.org/w/api.php"

    # 1. Cerca i titoli delle pagine più pertinenti
    search_resp = requests.get(base_url, headers=WIKIPEDIA_HEADERS, timeout=10, params={
        "action": "query", "list": "search",
        "srsearch": query, "srlimit": max_pages, "format": "json",
    })
    search_resp.raise_for_status()
    titles = [r["title"] for r in search_resp.json()["query"]["search"]]
    print(f"[RAG] Wikipedia ({lang}) — pagine trovate: {titles}")

    # 2. Scarica il contenuto di ciascuna pagina
    docs = []
    for title in titles:
        content_resp = requests.get(base_url, headers=WIKIPEDIA_HEADERS, timeout=10, params={
            "action": "query", "prop": "extracts", "explaintext": True,
            "titles": title, "format": "json", "exsectionformat": "plain",
        })
        content_resp.raise_for_status()
        pages = content_resp.json()["query"]["pages"]
        for page in pages.values():
            text = page.get("extract", "")
            if text:
                docs.append(Document(page_content=text[:15000], metadata={"title": title, "lang": lang}))

    return docs

# Cache in-memory: evita di re-indicizzare città già processate
_vector_stores: dict[str, Chroma] = {}


class Dish(BaseModel):
    name: str = Field(description="Nome del piatto.")
    description: str = Field(description="Breve descrizione del piatto.")
    category: str = Field(description="Categoria: primo, secondo, dolce, street food, bevanda.")


class TypicalDishesOutput(BaseModel):
    city: str = Field(description="Città di riferimento.")
    dishes: List[Dish] = Field(description="Lista dei piatti tipici.")


def _build_vector_store(city: str) -> Chroma:
    """Scarica da Wikipedia, chunka, embeda e salva in Chroma."""
    print("*" * 80)
    print(f"[RAG] Inizio pipeline per: {city}")
    print("*" * 80)

    # 1. LOAD — scarica articoli Wikipedia sulla cucina della città
    query = f"cucina {city}"
    print(f"[RAG] Wikipedia query: '{query}'")
    docs = []
    for lang in ["it", "en"]:
        try:
            docs = _fetch_wikipedia_docs(query, lang=lang, max_pages=3)
            print(f"[RAG] Documenti caricati ({lang}): {len(docs)}")
            if docs:
                break
        except Exception as e:
            print(f"[RAG] Wikipedia ({lang}) fallita: {e}")

    if not docs:
        return None
    for i, doc in enumerate(docs):
        print(f"  Doc {i+1}: {doc.metadata.get('title', 'N/A')} ({len(doc.page_content)} chars)")

    # 2. CHUNK — divide i documenti in pezzi più piccoli
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"[RAG] Chunk generati: {len(chunks)} (chunk_size=500, overlap=50)")
    for i, chunk in enumerate(chunks[:3]):  # mostra i primi 3 chunk come esempio
        print(f"  Chunk {i+1} ({len(chunk.page_content)} chars): {chunk.page_content[:80]}...")

    # 3. EMBED + VECTOR DB — embeda i chunk e li salva in Chroma
    print("[RAG] Inizializzazione OpenAIEmbeddings (text-embedding-3-small)...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    print("[RAG] Creazione Chroma vector store...")
    vector_store = Chroma.from_documents(chunks, embeddings)
    print(f"[RAG] Vector store creato con {len(chunks)} vettori")

    return vector_store


@tool
def typical_dishes(city: str) -> TypicalDishesOutput:
    """
    Recupera i piatti tipici di una città usando RAG:
    scarica articoli Wikipedia, li chunka, li embeda con OpenAI
    e li salva in Chroma. Poi esegue una similarity search
    per trovare i chunk più rilevanti e genera una lista strutturata
    di piatti tipici con nome, descrizione e categoria.

    Args:
        city (str): La città di cui si vogliono conoscere i piatti tipici.

    Returns:
        TypicalDishesOutput: Lista strutturata di piatti tipici.
    """
    print("*" * 80)
    print(f"[typical_dishes] Chiamata per città: {city}")
    print("*" * 80)

    # Usa cache se la città è già stata indicizzata con successo
    if city not in _vector_stores:
        print(f"[RAG] '{city}' non in cache → avvio indicizzazione")
        vector_store = _build_vector_store(city)
        if vector_store is None:
            print(f"[RAG] Wikipedia non disponibile per '{city}' — uso solo conoscenza del modello")
            return TypicalDishesOutput(city=city, dishes=[])
        _vector_stores[city] = vector_store
    else:
        print(f"[RAG] '{city}' trovata in cache → skip indicizzazione")

    vector_store = _vector_stores[city]

    # 4. RETRIEVAL — similarity search sui chunk
    query = f"piatti primi secondi dolci street food ricette {city}"
    print(f"[RAG] Similarity search: '{query}'")
    retrieved_docs = vector_store.similarity_search(query, k=8)
    print(f"[RAG] Chunk recuperati: {len(retrieved_docs)}")
    for i, doc in enumerate(retrieved_docs):
        print(f"  Chunk {i+1}: {doc.page_content[:100]}...")

    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    # 5. GENERATE — il modello genera l'output strutturato dal contesto recuperato
    print("[RAG] Generazione risposta strutturata con gpt-4o...")
    model = ChatOpenAI(model_name="gpt-4o")
    output_parser = PydanticOutputParser(pydantic_object=TypicalDishesOutput)

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "Sei un esperto di cucina italiana. "
            "Usa il contesto fornito come fonte primaria per estrarre i piatti tipici della città indicata. "
            "Se il contesto non è sufficiente, integra con la tua conoscenza sui piatti tradizionali della città, "
            "ma dai sempre priorità alle informazioni nel contesto. "
            "Restituisci almeno 5 piatti tipici.\n\n"
            "Contesto:\n{context}\n\n"
            "Formato output:\n{format_instructions}"
        )),
        ("human", "Elenca i piatti tipici di {city}."),
    ])

    chain = prompt | model | output_parser
    result = chain.invoke({
        "city": city,
        "context": context,
        "format_instructions": output_parser.get_format_instructions(),
    })

    print(f"[RAG] Piatti estratti: {len(result.dishes)}")
    for dish in result.dishes:
        print(f"  - [{dish.category}] {dish.name}: {dish.description[:60]}...")

    print("*" * 80)
    print("[typical_dishes] Fine")
    print("*" * 80)

    return result
