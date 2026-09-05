from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

PRODUCTS = {
            "wireless headphones": {"price": 79.99,  "rating": 4.6, "description": "Over-ear Bluetooth, 30-hr battery, active noise cancellation."},
            "smart watch":         {"price": 199.99, "rating": 4.3, "description": "Tracks heart rate and sleep. 5-day battery, water-resistant."},
            "mechanical keyboard": {"price": 129.00, "rating": 4.8, "description": "Tenkeyless, Cherry MX Brown switches, per-key RGB."},
            "laptop stand":        {"price": 34.99,  "rating": 4.5, "description": "Adjustable aluminium, fits 11-17 inch laptops, folds flat."},
}

# creating tools
@tool
def get_product(name: str) -> str:
    """Lookup a product by name and return its price, rating, stock, and description"""
    p = PRODUCTS.get(name.lower())
    
    if not p:
        return f"Product not found. Available: {','.join(PRODUCTS)}" 
    return str(p)

REVIEWS = {
    "wireless headphones": {"reviews": 1262, "rating": 4.6},
    "smart watch":         {"reviews": 340,  "rating": 3.9},
    "mechanical keyboard": {"reviews": 67,   "rating": 4.8},
    "laptop stand":        {"reviews": 781,  "rating": 4.5},
}

@tool
def get_reviews(name: str) -> str:
    """Lookup a product review by name of product and return its reviews and rating"""
    product_reviews = REVIEWS.get(name.lower())
    if not product_reviews:
            return f"Product reviews not found" 
    return str(product_reviews)

# Intializing the llm
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# Creating an agent
agent = create_agent(
    llm,
    tools=[get_product, get_reviews],
    system_prompt="you are a helpful product assistant for an online tech store",
    checkpointer=InMemorySaver()
)

def ask(question: str):
    config = {"configurable": {"thread_id": "user-alice-session-1"}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config
        )
    
    print(result["messages"][-1].content)
        
ask("what is the price of smart watch?")
ask("number of reviews on this product?")