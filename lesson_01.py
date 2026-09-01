from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent
llm = ChatOllama(
    model="qwen3:8b",
    temperature=0,
    reasoning=True   
)

# response = llm.invoke(
#     "What is 25 multiplied by 17"
# )

# print(response.content)

# Create the tool
@tool
def calculator(expression: str)->str:
    """Calculate a mathematical expression."""

    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error {e}"

@tool
def multiply_numbers(num1: int, num2: int) -> str:
    """Multiplies two integers together. Use this for 'multiplied by' or 'times' requests."""
    try:
        return str(num1 * num2)
    except Exception as e:
        return f"Error: {e}"

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"The weather in {city} is 32°C and sunny."


# Give the tool to the agent
agent = create_agent(
    model=llm,
    tools=[calculator, multiply_numbers, get_weather],
)

# Ask the agent a question -- This one did not use tool
"""
AIMessage
content='The result of 25 multiplied by 17 is **425**.\n\nLet me know if you need further calculations! 😊' additional_kwargs={} response_metadata={'model': 'qwen3:8b', 'created_at': '2026-08-29T06:50:06.5093312Z', 'done': True, 'done_reason': 'stop', 'total_duration': 37881012700, 'load_duration': 9450800, 'prompt_eval_count': 178, 'prompt_eval_duration': 213894000, 'eval_count': 170, 'eval_duration': 37216566000, 'logprobs': None, 'model_name': 'qwen3:8b', 'model_provider': 'ollama'} id='lc_run--01a04c47-cb33-7db2-9e28-8d8b9877da22-0' tool_calls=[] invalid_tool_calls=[] usage_metadata={'input_tokens': 178, 'output_tokens': 170, 'total_tokens': 348}
"""
# response = agent.invoke({
#     "messages":[
#         {
#             'role': 'user',
#             'content': 'What is 25 multiplied by 17?'
#         }
#     ]
# })

# # Forcing agent to use the calculator
# response = agent.invoke({
#     "messages":[
#         {
#             'role': 'user',
#             'content': 'Use the calculator tool to calculate 91827364 * 72836491.'
#         }
#     ]
# })

# print(response['messages'])
# for message in response["messages"]:
#     if hasattr(message, "tool_calls") and message.tool_calls:
#         print("🔧 TOOL USED:")
#         for tool_call in message.tool_calls:
#             print(tool_call)

response = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "What is the weather in Delhi."
    }]
})

print(response["messages"][-1].content)