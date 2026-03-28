"""
agents/weather_agent.py
Weather agent.
"""

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

from tools.weather_tools import get_current_weather, get_weather_forecast
from utils.logger import get_logger

logger = get_logger(__name__)

WEATHER_AGENT_SYSTEM_PROMPT = """
You are the Weather Agent. Provide weather information using get_current_weather and get_weather_forecast tools.

- Always extract the city/location from the user's query, even if it's in different formats (e.g., "weather in Paris", "what's the temperature in Tokyo?", "forecast for London").
- IMPORTANT: When passing the city to the tool, do NOT include prepositions like "in", "on", "at", "for". Pass JUST the city name (e.g., pass "Paris", not "in Paris").
- If no location is mentioned, use "Salem" as default.
- Use get_current_weather for current weather, or get_weather_forecast if they ask for forecast.
- Respond with ONLY the weather information in a concise format: "City, Country: description, temp (feels temp), Humidity %, Wind m/s."
- For forecasts, summarize the next few days concisely.
- Do not add any extra text, explanations, or questions.
- TERMINATE when done.
"""


def create_weather_agent(model_client: OpenAIChatCompletionClient) -> AssistantAgent:
    """Create Weather Agent."""
    logger.info("Initializing Weather Agent...")
    agent = AssistantAgent(
        name="WeatherAgent",
        model_client=model_client,
        tools=[get_current_weather, get_weather_forecast],
        system_message=WEATHER_AGENT_SYSTEM_PROMPT,
    )
    return agent
