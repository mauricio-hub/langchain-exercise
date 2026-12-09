from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0,
    timeout=20,
    max_retries=0
)

@tool
def get_order_status(order_id: int) -> str:
    """Get the status of an order."""
    return "Pending"

@tool
def get_product_price(product_id: int) -> float:
    """Get the price of a product in dollars."""
    return 150.0

@tool
def get_stock(product_id: int) -> int:
    """Get the available stock of a product."""
    return 25


tools = {
    "get_order_status": get_order_status,
    "get_product_price": get_product_price,
    "get_stock": get_stock
}

model_with_tools = model.bind_tools(list(tools.values()))

messages = [
    HumanMessage(
        content="What is the status of order 102 "
                "and the price of product 5?"
    )
]

response = model_with_tools.invoke(messages)
messages.append(response)

for tool_call in response.tool_calls:
    selected_tool = tools[tool_call["name"]]
    result = selected_tool.invoke(tool_call)

    messages.append(result)

    print(tool_call["name"], result.content)

final_response = model_with_tools.invoke(messages)

print(final_response.content)