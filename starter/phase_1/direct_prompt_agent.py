# Test script for DirectPromptAgent class

# Import the DirectPromptAgent class from the workflow_agents.base_agents module.
from workflow_agents.base_agents import DirectPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Load the OpenAI API key from the environment variables
openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the Capital of France?"

# Instantiate the DirectPromptAgent and send it the prompt above.
direct_agent = DirectPromptAgent(openai_api_key)
direct_agent_response = direct_agent.respond(prompt)

# Print the response from the agent
print(direct_agent_response)

# Explain the knowledge source used by the agent.
print(
    "\nKnowledge source: the DirectPromptAgent sends the prompt straight to the LLM "
    "with no system prompt, persona, or injected knowledge. The answer therefore comes "
    "entirely from the gpt-3.5-turbo model's own general (pre-trained) knowledge."
)
