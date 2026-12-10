from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)

orders = {
    101: "pending",
    102: "shipped",
    103: "delivered"
}


@tool
def get_order_status(order_id: int) -> str:
    """Get the current status of an order."""
    return orders.get(order_id, "Order not found")


@tool
def cancel_order(order_id: int) -> str:
    """Cancel an order if its status is pending."""

    if order_id not in orders:
        return "Order not found"

    if orders[order_id] != "pending":
        return "This order cannot be cancelled"

    orders[order_id] = "cancelled"

    return f"Order {order_id} successfully cancelled"


agent = create_agent(
    model=model,
    tools=[get_order_status, cancel_order],
    system_prompt=(
        "You are a customer support agent. "
        "Always check the order status before cancelling. "
        "Only pending orders can be cancelled. "
        "Never invent information."
    )
)

response = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Please cancel order 102"
            }
        ]
    },
    config={"recursion_limit": 15}
)

for message in response["messages"]:
    message.pretty_print()

print("\nFinal database state:")
print(orders)