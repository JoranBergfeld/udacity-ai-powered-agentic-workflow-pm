# Test script for AugmentedPromptAgent class

# Import the AugmentedPromptAgent class from the workflow_agents.base_agents module.
from workflow_agents.base_agents import AugmentedPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Retrieve OpenAI API key from environment variables
openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the capital of France?"
persona = "You are a college professor; your answers always start with: 'Dear students,'"

# Instantiate an AugmentedPromptAgent with the API key and persona.
augmented_agent = AugmentedPromptAgent(openai_api_key, persona)

# Send the prompt to the agent and store the response.
augmented_agent_response = augmented_agent.respond(prompt)

# Print the agent's response
print(augmented_agent_response)

# Explanation:
# Knowledge used: the factual answer "Paris" still comes from the LLM's own general pre-trained knowledge. 
# No external knowledge was supplied to this agent.

# Effect of the persona system prompt: it does not change the facts, but it shapes the *style/voice* of the response. 
# Because the persona instructs the model to act as a college professor whose answers start with "Dear students,", the reply opens that way and adopts an instructive tone. 
# The "forget all previous context" instruction ensures the persona is applied to a clean slate.
