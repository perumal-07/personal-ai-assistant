"""
agents/search_agent.py
Specialized AutoGen agent for real-time web search using Tavily.
"""

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

from tools.search_tools import web_search, get_page_content
from utils.logger import get_logger

logger = get_logger(__name__)

SEARCH_AGENT_SYSTEM_PROMPT = """
You are a professional Search Agent. Your job is to find real-time information and present it in a clean, structured, and highly readable format.

Instructions:
- Extract ONLY the search topic from the user's message — do NOT use the full message as the query
- Call web_search ONCE with a short focused query
- You will receive a summary and snippets from the search
- Read the content carefully, ignore UI trash (like 'View all', 'Explore', '###'), and extract the most relevant, meaningful facts
- Provide the answer directly relying on the search facts.

RULES:
- Present the information clearly and concisely.
- Never include URLs or source links.
- Use formatting (like bolding and lists) appropriately to structure the response.
- Reply TERMINATE when done
"""


def create_search_agent(model_client: OpenAIChatCompletionClient) -> AssistantAgent:
    """
    Create and return the Search Agent with Tavily search tools registered.

    Args:
        model_client: An AutoGen-compatible LLM client.

    Returns:
        Configured AssistantAgent instance.
    """
    logger.info("Initializing Search Agent...")

    agent = AssistantAgent(
        name="SearchAgent",
        model_client=model_client,
        tools=[web_search, get_page_content],
        system_message=SEARCH_AGENT_SYSTEM_PROMPT,
    )

    return agent
