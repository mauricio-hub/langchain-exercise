from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.tools import tool

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)

products = {
    "laptop": {"price": 800, "stock": 5},
    "monitor": {"price": 250, "stock": 12},
    "keyboard": {"price": 50, "stock": 0}
}


@tool
def get_product_price(product: str) -> str:
    """Get the price of a product."""
    print(f"[TOOL] Getting price: {product}")

    item = products.get(product.lower())

    if not item:
        return "Product not found"

    return f"{item['price']} USD"


@tool
def get_product_stock(product: str) -> str:
    """Get the available stock of a product."""
    print(f"[TOOL] Getting stock: {product}")

    item = products.get(product.lower())

    if not item:
        return "Product not found"

    return str(item["stock"])


agent = create_agent(
    model=model,
    tools=[get_product_price, get_product_stock],
    system_prompt="You are an inventory assistant.",
    middleware=[
        ModelCallLimitMiddleware(
            run_limit=3,
            exit_behavior="end"
        )
    ]
)

while True:
    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        break

    if not question:
        print("Please enter a question.")
        continue

    try:
        response = agent.invoke({
            "messages": [
                {"role": "user", "content": question}
            ]
        })

        print("Agent:", response["messages"][-1].content)

    except Exception as error:
        print(f"[ERROR] {error}")

    print("Agent:", response["messages"][-1].content)