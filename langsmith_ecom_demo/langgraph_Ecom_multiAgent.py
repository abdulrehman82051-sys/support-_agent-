import os

from typing import TypedDict

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, END

from langgraph.checkpoint.memory import MemorySaver


# =========================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =========================================================

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY is missing in .env file")


# =========================================================
# 2. GEMINI MODEL
# =========================================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.2,
    google_api_key =os.getenv("GOOGLE_API_KEY")
)


# =========================================================
# 3. STATE
# =========================================================

class EcommerceState(TypedDict):   #inheritance

    user_message: str

    intent: str

    response: str

    history: list[str]


# =========================================================
# 4. NODE 1
#    UNDERSTAND USER
# =========================================================

def understand_user(state: EcommerceState):

    user_message = state["user_message"]

    prompt = f"""
You are an e-commerce intent classifier.

Classify the user's message into ONLY one category:

shopping
order
support

Rules:

shopping = product search, product recommendation, buying something

order = order status, tracking, delivery

support = return, refund, complaint, general help

User message:
{user_message}

Return ONLY the category name.
"""

    result = llm.invoke(prompt)

    intent = result.text.strip().lower()

    # Safety fallback
    if intent not in ["shopping", "order", "support"]:
        intent = "support"

    print("\n[UNDERSTAND NODE]")
    print("Intent:", intent)

    return {
        "intent": intent
    }


# =========================================================
# 5. NODE 2
#    SHOPPING AGENT
# =========================================================

def shopping_agent(state: EcommerceState):

    user_message = state["user_message"]

    prompt = f"""
You are an AI Shopping Agent.

Help the customer find products.

Our demo store has these products:

1. Nike Running Shoes - $89
2. Adidas Running Shoes - $99
3. Apple AirPods - $129
4. Samsung Galaxy Watch - $199

Customer:
{user_message}

Give a short helpful shopping response.
"""

    result = llm.invoke(prompt)

    response = result.text

    print("\n[SHOPPING AGENT]")

    return {
        "response": response
    }


# =========================================================
# 6. NODE 3
#    ORDER AGENT
# =========================================================

def order_agent(state: EcommerceState):

    user_message = state["user_message"]

    prompt = f"""
You are an AI Order Agent.

Demo order information:

Order #1001
Status: Shipped
Expected Delivery: Tuesday
Tracking: UPS123456

Customer message:
{user_message}

Give a short helpful response.
"""

    result = llm.invoke(prompt)

    response = result.text

    print("\n[ORDER AGENT]")

    return {
        "response": response
    }


# =========================================================
# 7. NODE 4
#    SUPPORT AGENT
# =========================================================

def support_agent(state: EcommerceState):

    user_message = state["user_message"]

    prompt = f"""
You are an AI Customer Support Agent.

Store policies:

Return period: 30 days
Refund available after approved return
Customer support available 24/7

Customer message:
{user_message}

Give a short helpful response.
"""

    result = llm.invoke(prompt)

    response = result.text

    print("\n[SUPPORT AGENT]")

    return {
        "response": response
    }


# =========================================================
# 8. ROUTER
# =========================================================

def route_request(state: EcommerceState):

    intent = state["intent"]

    print("\n[ROUTER]")
    print("Routing to:", intent)

    if intent == "shopping":
        return "shopping"

    elif intent == "order":
        return "order"

    else:
        return "support"


# =========================================================
# 9. UPDATE MEMORY
# =========================================================

def save_conversation(state: EcommerceState):

    history = state.get("history", [])

    new_history = history + [
        f"User: {state['user_message']}",
        f"Assistant: {state['response']}"
    ]

    return {
        "history": new_history
    }


# =========================================================
# 10. CREATE GRAPH
# =========================================================

builder = StateGraph(EcommerceState)


# =========================================================
# 11. ADD NODES
# =========================================================

builder.add_node(
    "understand",
    understand_user
)

builder.add_node(
    "shopping",
    shopping_agent
)

builder.add_node(
    "order",
    order_agent
)

builder.add_node(
    "support",
    support_agent
)

builder.add_node(
    "save_memory",
    save_conversation
)


# =========================================================
# 12. START → UNDERSTAND
# =========================================================

builder.add_edge(
    START,
    "understand"
)


# =========================================================
# 13. CONDITIONAL ROUTING
# =========================================================

builder.add_conditional_edges(
    "understand",

    route_request,

    {
        "shopping": "shopping",
        "order": "order",
        "support": "support"
    }
)


# =========================================================
# 14. AGENTS → SAVE MEMORY
# =========================================================

builder.add_edge(
    "shopping",
    "save_memory"
)

builder.add_edge(
    "order",
    "save_memory"
)

builder.add_edge(
    "support",
    "save_memory"
)


# =========================================================
# 15. SAVE MEMORY → END
# =========================================================

builder.add_edge(
    "save_memory",
    END
)


# =========================================================
# 16. MEMORY / CHECKPOINTER
# =========================================================

memory = MemorySaver()


# =========================================================
# 17. COMPILE GRAPH
# =========================================================

graph = builder.compile(
    checkpointer=memory
)


# =========================================================
# 18. THREAD ID
# =========================================================

config = {
    "configurable": {
        "thread_id": "customer_101"
    }
}


# # =========================================================
# # 19. RUN GRAPH
# # =========================================================

# user_message = input("\nCustomer: ")

# result = graph.invoke(
#     {
#         "user_message": user_message,
#         "history": []
#     },
#     config
# )


# # =========================================================
# # 20. FINAL RESPONSE
# # =========================================================

# print("\n====================================")
# print("AI STORE AGENT")
# print("====================================")

# print("\nAssistant:")
# print(result["response"])

# print("\nIntent:")
# print(result["intent"])

# print("\nConversation History:")

# for message in result["history"]:
#     print(message)

# =========================================================
# 19. CONTINUOUS CHAT LOOP
# =========================================================

print("\n========================================")
print("      AI E-COMMERCE AGENT")
print("      LangGraph + Gemini")
print("========================================")

print("\nType 'exit' or 'quit' to close the chat.\n")


while True:

    # -------------------------------------
    # Get customer message
    # -------------------------------------

    user_message = input("Customer: ")

    # -------------------------------------
    # Exit condition
    # -------------------------------------

    if user_message.lower() in ["exit", "quit", "bye"]:

        print("\nAI Agent: Thank you! Goodbye.")
        break


    # -------------------------------------
    # Run LangGraph
    # -------------------------------------

    result = graph.invoke(
        {
            "user_message": user_message
        },
        config
    )


    # -------------------------------------
    # Display response
    # -------------------------------------

    print("\nAssistant:")
    print(result["response"])

    print("\n----------------------------------------")