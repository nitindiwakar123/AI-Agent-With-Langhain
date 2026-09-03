from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain.tools import tool
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
from langgraph.checkpoint.memory import InMemorySaver
from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model


load_dotenv()

@tool
def fetch_text_from_url(url: str) -> str:
    """Fetch the document from a URL.
    """
    req = Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"},
        )
    
    try:
        with urlopen(req, timeout=120) as resp:
            raw = resp.read()
    except HTTPError as error:
        return error.reason
    except URLError as error:
        return error.reason
    
    text = raw.decode("utf-8", errors="replace")
    return text


# fetch_text_from_url("https://api.dottxt.ai/v1")

SYSTEM_PROMPT = """You are a literary data assistant.

## Capabilities

- `fetch_text_from_url`: loads document text from a URL into the conversation.
Do not guess line counts or positions—ground them in tool results from the saved file."""


model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google-genai",
    timeout=600,
    max_tokens=25000,
    streaming=True,
)

checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

deep_agent = create_deep_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

content = f"""Project Gutenberg hosts a full plain-text copy of F. Scott Fitzgerald's The Great Gatsby.
URL: https://www.gutenberg.org/files/64317/64317-0.txt

Answer as much as you can:

1) How many lines in the complete Gutenberg file contain the substring `Gatsby` (count lines, not occurrences within a line, each line ends with a line break).
2) The 1-based line number of the first line in the file that contains `Daisy`.
3) A two-sentence neutral synopsis.

Do your best on (1) and (2). If at any point you realize you cannot **verify** an exact answer with
your available tools and reasoning, do not fabricate numbers: use `null` for that field and spell out
the limitation in `how_you_computed_counts`. If you encounter any errors please report what the error was and what the error message was."""

# print("Invoking agent...")
# agent_result = agent.invoke(
#     {"messages": [{"role": "user", "content": content}]},
#     config={"configurable": {"thread_id": "great-gatsby-lc"}},
# )

# print(agent_result)
# print(agent_result["messages"][-1].content_blocks)

print("Running create_deep_agent...", flush=True)
deep_agent_result = deep_agent.invoke(
    {"messages": [{"role": "user", "content": content}]},
    config={"configurable": {"thread_id": "great-gatsby-da"}},
)

print(deep_agent_result["messages"][-1].content_blocks)
# print("\n")