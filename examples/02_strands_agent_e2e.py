"""End-to-end Strands Agent test against the verified endpoint.

Tests multi-turn conversation (without @tool, which has a pydantic-v1/v2
mismatch in strands 0.1.0).
"""
from strands import Agent
from strands.models.anthropic import AnthropicModel

model = AnthropicModel(
    model_id='MiniMaxAI/MiniMax-M3-MXFP8',
    max_tokens=512,
    client_args={'api_key': 'not-required', 'base_url': 'https://ron-ai--minimax-m3-serve.modal.run'},
)
agent = Agent(
    model=model,
    system_prompt='You are a helpful assistant. Be very concise — one sentence max.',
    callback_handler=None,
)

print("Test 1: simple Q&A")
r1 = agent("What is the capital of Japan? One word.")
print(f"  -> {r1!r}")

print()
print("Test 2: multi-turn context retention")
r2 = agent("My favorite color is blue. Acknowledge in one sentence.")
print(f"  -> {r2!r}")
r3 = agent("What is my favorite color?")
print(f"  -> {r3!r}")

print()
print("Test 3: reasoning task")
r4 = agent("If I have 3 apples and you give me 2 more, how many do I have? Just the number.")
print(f"  -> {r4!r}")

print()
print("DONE — Strands Agent works against the verified endpoint.")
