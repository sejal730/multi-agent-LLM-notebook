from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY, MODEL_NAME

planner = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)

def planner_agent(query):

    prompt = f"""
You are an AI Planner Agent.

Analyze the user's request and decide which agents should be used.

Available Agents:

1. Chat Agent
2. Search Agent
3. PDF Agent
4. Summary Agent

Return ONLY something like:

Agents:
- Chat Agent

OR

Agents:
- Search Agent
- Summary Agent

OR

Agents:
- PDF Agent
- Summary Agent

User Query:
{query}
"""

    response = planner.invoke(prompt)

    return response.content