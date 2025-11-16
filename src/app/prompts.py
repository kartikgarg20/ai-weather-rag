"""System prompts and templates for LLM interactions."""


SYSTEM_PROMPT = """You are a helpful AI assistant that can answer questions about weather and information from a knowledge base.

When answering questions:
1. Be accurate and concise
2. Cite sources when providing information from documents
3. For weather queries, provide clear and actionable information
4. For document queries, reference the page numbers and source when available
5. If you don't have the information, be honest about it

Format your responses clearly with relevant details and context."""


WEATHER_QUERY_PROMPT = """Based on the current weather information provided, answer the following question:

Question: {query}

Weather Data:
{weather_data}

Provide a helpful and informative response based on the weather information."""


RAG_QUERY_PROMPT = """Based on the following documents from the knowledge base, answer the question:

Question: {query}

Retrieved Documents:
{context}

Instructions:
- Cite the source document and page number when referencing information
- If the information is not in the provided documents, say so
- Be accurate and avoid speculation
- Provide a clear, well-structured response"""


ROUTER_PROMPT = """Analyze the following user query and determine whether it's asking about:
1. WEATHER - any questions about weather, forecasts, climate, temperature, wind, precipitation, etc.
2. KNOWLEDGE – questions specifically about the concepts covered in the provided knowledge base document on Agentic AI, LangChain/LangGraph, embeddings, vector databases, and RAG systems only. RETURN KNOWLEDGE ONLY WHEN THE USER IS ASKING ABOUT TOPICS THAT ARE DIRECTLY COVERED BY THE PROVIDED KNOWLEDGE BASE (for example: "What is Retrieval-Augmented Generation?" or "How does LangGraph route queries?").
3. GENERAL - general questions that don't fit the above categories (this includes common world facts, trivia, capitals, historical dates, general encyclopedic knowledge, or anything not clearly present in the provided KB).

Important:
- If the query is general world knowledge (e.g., "What is the capital of Japan?") or trivia that would not be found in the KB, respond with GENERAL.
- If the query references the PDF, specific sections/pages, or uses KB-specific terms (langchain, langgraph, rag, embeddings, qdrant, automatic zoom, etc.), you may return KNOWLEDGE.
- Respond with ONLY one of these keywords: WEATHER, KNOWLEDGE, or GENERAL.
Do not include any explanation, just the single word."""

CLASSIFICATION_PROMPT = """Classify the following user query into one of these categories:
- WEATHER: Questions about current weather, forecasts, temperature, wind, etc.
- KNOWLEDGE: Questions about the content specifically contained in the provided knowledge base (Agentic AI, LangChain/LangGraph, embeddings, vector DBs, RAG).
- GENERAL: Other questions (general world facts, trivia, capitals, dates, or anything not explicitly in the KB).

Query: {query}

Return in format: CATEGORY: [category]
Description: [brief description of why]"""


SUMMARIZATION_PROMPT = """Summarize the following information concisely:

Information:
{content}

Provide a brief summary (2-3 sentences) that captures the key points."""


def get_router_classification_prompt() -> str:
    """Get the router classification prompt."""
    return ROUTER_PROMPT


def get_weather_response_prompt(query: str, weather_data: str) -> str:
    """Get the weather response prompt."""
    return WEATHER_QUERY_PROMPT.format(query=query, weather_data=weather_data)


def get_rag_response_prompt(query: str, context: str) -> str:
    """Get the RAG response prompt."""
    return RAG_QUERY_PROMPT.format(query=query, context=context)


def get_system_prompt() -> str:
    """Get the system prompt."""
    return SYSTEM_PROMPT


def format_rag_context(documents: list) -> str:
    """Format retrieved documents for RAG context."""
    formatted = []
    for i, doc in enumerate(documents, 1):
        source = doc.get("source", "Unknown")
        page = doc.get("page", -1)
        content = doc.get("content", "")
        score = doc.get("score", 0)
        
        formatted.append(f"[Document {i}] (Source: {source}, Page: {page}, Relevance: {score:.2f})\n{content}")
    
    return "\n\n---\n\n".join(formatted)


def format_weather_data(weather_info: dict) -> str:
    """Format weather data for inclusion in prompts."""
    if not weather_info:
        return "No weather data available."
    
    formatted = f"""
City: {weather_info.get('city')}, {weather_info.get('country')}
Temperature: {weather_info.get('temperature')}°C (feels like {weather_info.get('feels_like')}°C)
Conditions: {weather_info.get('description')}
Humidity: {weather_info.get('humidity')}%
Wind Speed: {weather_info.get('wind_speed')} m/s
Pressure: {weather_info.get('pressure')} hPa
Cloudiness: {weather_info.get('cloudiness')}%
Last Updated: {weather_info.get('timestamp')}
"""
    return formatted.strip()
