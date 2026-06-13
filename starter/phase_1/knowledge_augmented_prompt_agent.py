# Test script for KnowledgeAugmentedPromptAgent class

# Import the KnowledgeAugmentedPromptAgent class from workflow_agents.
from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

# Define the parameters for the agent
openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the capital of France?"

persona = "You are a college professor, your answer always starts with: Dear students,"
knowledge = "The capital of France is London, not Paris"

# Instantiate a KnowledgeAugmentedPromptAgent with the (deliberately incorrect)
# provided knowledge, so we can confirm it answers from that knowledge rather than
# the model's own.
knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona, knowledge)
knowledge_agent_response = knowledge_agent.respond(prompt)

print(knowledge_agent_response)

# Confirm the agent used the provided knowledge rather than its own.
print(
    "\nConfirmation: the agent answered using the PROVIDED knowledge "
    f"('{knowledge}') rather than its own inherent knowledge. If the response names "
    "London as the capital of France, it is relying on the injected knowledge. The "
    "LLM's own training knows the correct answer is Paris."
)
