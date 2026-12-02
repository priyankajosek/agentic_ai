from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver

# Load API keys (e.g. GOOGLE_API_KEY) from the .env file
load_dotenv()


# --- Shop data ----------------------------------------------------------------
# Keys are lowercase because the tools look products up with name.lower().

PRODUCTS = {
    "wireless headphones": {"price": "$99.99", "description": "High-quality wireless headphones with noise cancellation.", "stock": 25},
    "smartwatch": {"price": "$199.99", "description": "A sleek smartwatch with fitness tracking and notifications.", "stock": 15},
    "gaming laptop": {"price": "$1,299.99", "description": "A powerful gaming laptop with high-end graphics and performance.", "stock": 10},
    "4k monitor": {"price": "$399.99", "description": "A 27-inch 4K monitor with vibrant colors and sharp resolution.", "stock": 20},
    "bluetooth speaker": {"price": "$49.99", "description": "A portable Bluetooth speaker with excellent sound quality.", "stock": 30},
}

REVIEWS = {
    "wireless headphones": {"reviews": 1267, "rating": 4.6},
    "smartwatch": {"reviews": 892, "rating": 4.3},
    "gaming laptop": {"reviews": 654, "rating": 4.8},
    "4k monitor": {"reviews": 421, "rating": 4.5},
    "bluetooth speaker": {"reviews": 789, "rating": 4.2},
}


# --- Tools --------------------------------------------------------------------
# @tool turns a function into something the agent can call.
# The agent reads each docstring to decide WHEN to use the tool,
# and the type hints to know WHAT arguments to pass.

@tool
def get_product_info(product_name: str) -> str:
    """
    Get product information by product name and return information including price, description, and stock availability.
    """
    product_info = PRODUCTS.get(product_name.lower())
    if product_info:
        return (
            f"Product: {product_name}\n"
            f"Price: {product_info['price']}\n"
            f"Description: {product_info['description']}\n"
            f"Stock: {product_info['stock']}"
        )
    return f"Sorry, we don't have information about '{product_name}'."


@tool
def get_review(name: str) -> str:
    """
    Get product review by product name and return product name, number of reviews and review rating.
    """
    review = REVIEWS.get(name.lower())
    if review:
        return f"Product: {name}\nNumber of reviews: {review['reviews']}\nRating: {review['rating']} / 5"
    return f"Sorry, we don't have reviews for '{name}'."


# --- Model and agents ---------------------------------------------------------

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

SYSTEM_PROMPT = "You are a helpful product assistant for an online tech shop"

# Version 1: product info only, no memory (not used below; kept for comparison)
agent = create_agent(
    model=llm,
    tools=[get_product_info],
    system_prompt=SYSTEM_PROMPT,
)

# Version 2: product info + reviews, with memory.
# InMemorySaver stores the conversation, so follow-up questions like
# "what about its reviews?" know which product "its" refers to.
agent2 = create_agent(
    model=llm,
    tools=[get_product_info, get_review],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),
)

# All questions use the same thread_id, so they share one conversation history.
# A different thread_id would start a fresh conversation.
CONFIG = {"configurable": {"thread_id": "12345"}}


def ask(question: str) -> str:
    """Send a question to the agent and return its answer as plain text."""
    response = agent2.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config=CONFIG,
    )
    # The last message is the agent's final answer; .text gives just the text
    return response["messages"][-1].text


if __name__ == "__main__":
    # Simple chat loop: keep asking until the user types 'exit'
    while True:
        question = input("Ask a question about a product (or type 'exit' to quit): ")
        if question.lower() == "exit":
            break
        print(ask(question))
