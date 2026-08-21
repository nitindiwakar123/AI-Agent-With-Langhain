from langchain.agents import create_agent
from dotenv import load_dotenv

load_dotenv()

# tool
def get_weather(city: str) -> str:
    """my weather tool for agent"""
    return f"the weather is sunny in {city}"

agent = create_agent(
    model="google_genai:gemini-3.5-flash-lite",
    tools=[get_weather],
    system_prompt="you are a helpful assistant"
)

result = agent.invoke({"messages": [{"role": "user", "content": "What's the weather in noida?"}]})

print(result["messages"][-1].content_blocks)