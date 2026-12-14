import asyncio
from llm import LlmClient, LlmRequest, Message
from agent import Agent
from pydantic import BaseModel
from typing import Literal, List

class SentimentAnalysis(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float
    key_phrases: List[str]


async def main():
    client = LlmClient(model="claude-sonnet-4-6")

    request = LlmRequest(
        instructions=["You are a helpful assistant."],
        contents=[
            Message(role="user", content="Hello! What is 2 +2?")
        ]
    )

    response = await client.generate(request)

    for item in response.content:
        if isinstance(item, Message):
            print(f"{item.role}: {item.content}")


async def agent_demo():
    agent = Agent(
        model = LlmClient(model="claude-sonnet-4-6"),
        tools=[],
        instructions="Analyze the sentiment of the provided text",
        output_type=SentimentAnalysis
    )

    result = await agent.run("Since we have not received a response from the tenant regarding the lease extension, can we proceed with marketing the property as tentatively available from February 1, 2027?")

    print(f"Sentiment : {result.output.sentiment}")
    print(f"Confidence : {result.output.confidence}")
    print(f"Key Phrases : {result.output.key_phrases}")



if __name__ == "__main__":
    asyncio.run(agent_demo())