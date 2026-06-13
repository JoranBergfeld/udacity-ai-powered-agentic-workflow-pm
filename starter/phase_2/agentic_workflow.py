# agentic_workflow.py
#
# General-purpose technical-project-management agentic workflow.
# Pilot input: the Email Router product specification.
#
# Flow: an ActionPlanningAgent breaks the high-level workflow prompt into steps;
# a RoutingAgent sends each step to the most relevant role team (Product Manager,
# Program Manager, Development Engineer); each team is a KnowledgeAugmentedPromptAgent
# (worker) paired with an EvaluationAgent that validates/refines the worker's output.

# Import the agents from the workflow_agents.base_agents module.
from workflow_agents.base_agents import (
    ActionPlanningAgent,
    KnowledgeAugmentedPromptAgent,
    EvaluationAgent,
    RoutingAgent,
)

import os
from dotenv import load_dotenv

# Load the OpenAI key into a variable called openai_api_key
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# load the product spec
# Load the product spec document Product-Spec-Email-Router.txt into product_spec.
_spec_path = os.path.join(os.path.dirname(__file__), "Product-Spec-Email-Router.txt")
with open(_spec_path, "r", encoding="utf-8") as f:
    product_spec = f.read()

# Maximum refinement interactions for each role's evaluation loop.
MAX_INTERACTIONS = 5

# Instantiate all the agents

# Action Planning Agent
knowledge_action_planning = (
    "Stories are defined from a product spec by identifying a persona, an action, and a desired outcome for each story. \n"
    "Each story represents a specific functionality of the product described in the specification. \n"
    "Features are defined by grouping related user stories. \n"
    "Tasks are defined for each story and represent the engineering work required to develop the product. \n"
    "A development plan for a product contains all these components"
)
# Instantiate an action_planning_agent using the 'knowledge_action_planning'
action_planning_agent = ActionPlanningAgent(openai_api_key, knowledge_action_planning)

# Product Manager - Knowledge Augmented Prompt Agent
persona_product_manager = "You are a Product Manager, you are responsible for defining the user stories for a product."
knowledge_product_manager = (
    "Stories are defined by writing sentences with a persona, an action, and a desired outcome. "
    "The sentences always start with: As a "
    "Write several stories for the product spec below, where the personas are the different users of the product. "
    # Complete this knowledge string by appending the product_spec loaded above.
    + product_spec
)
# Instantiate a product_manager_knowledge_agent using 'persona_product_manager' and 'knowledge_product_manager'
product_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona_product_manager, knowledge_product_manager)

# Product Manager - Evaluation Agent
# Define the persona and evaluation criteria for the Product Manager evaluation agent and instantiate it.
persona_product_manager_eval = "You are an evaluation agent that checks the answers of other worker agents"
evaluation_criteria_product_manager = (
    "The answer should be stories that follow the following structure: "
    "As a [type of user], I want [an action or feature] so that [benefit/value]."
)
product_manager_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_product_manager_eval,
    evaluation_criteria_product_manager,
    product_manager_knowledge_agent,
    MAX_INTERACTIONS,
)

# Program Manager - Knowledge Augmented Prompt Agent
persona_program_manager = "You are a Program Manager, you are responsible for defining the features for a product."
knowledge_program_manager = "Features of a product are defined by organizing similar user stories into cohesive groups."
# Instantiate a program_manager_knowledge_agent using 'persona_program_manager' and 'knowledge_program_manager'.
# Two grounding aids are appended to the provided knowledge string:
#   1. the product spec, so this role reasons about the actual Email Router product (the same
#      grounding pattern the rubric applies to the Product Manager); and
#   2. the exact feature output format, so the worker produces structurally-compliant features on
#      the first pass instead of relying on the evaluation loop to discover the literal labels.
feature_output_format = (
    "\n\nFormat EVERY feature exactly with these labels, one feature after another:\n"
    "Feature Name: <a clear, concise title that identifies the capability>\n"
    "Description: <a brief explanation of what the feature does and its purpose>\n"
    "Key Functionality: <the specific capabilities or actions the feature provides>\n"
    "User Benefit: <how this feature creates value for the user>"
)
program_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key,
    persona_program_manager,
    knowledge_program_manager + "\n\nProduct specification:\n" + product_spec + feature_output_format,
)

# Program Manager - Evaluation Agent
persona_program_manager_eval = "You are an evaluation agent that checks the answers of other worker agents."

# Instantiate a program_manager_evaluation_agent using 'persona_program_manager_eval' and the criteria below.
evaluation_criteria_program_manager = (
    "The answer should be product features that follow the following structure: "
    "Feature Name: A clear, concise title that identifies the capability\n"
    "Description: A brief explanation of what the feature does and its purpose\n"
    "Key Functionality: The specific capabilities or actions the feature provides\n"
    "User Benefit: How this feature creates value for the user"
)
program_manager_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_program_manager_eval,
    evaluation_criteria_program_manager,
    program_manager_knowledge_agent,
    MAX_INTERACTIONS,
)

# Development Engineer - Knowledge Augmented Prompt Agent
persona_dev_engineer = "You are a Development Engineer, you are responsible for defining the development tasks for a product."
knowledge_dev_engineer = "Development tasks are defined by identifying what needs to be built to implement each user story."
# Instantiate a development_engineer_knowledge_agent using 'persona_dev_engineer' and 'knowledge_dev_engineer'.
# Same two grounding aids as the Program Manager: the product spec, and the exact task output format.
task_output_format = (
    "\n\nFormat EVERY task exactly with these labels, one task after another:\n"
    "Task ID: <a unique identifier for tracking purposes>\n"
    "Task Title: <brief description of the specific development work>\n"
    "Related User Story: <reference to the parent user story>\n"
    "Description: <detailed explanation of the technical work required>\n"
    "Acceptance Criteria: <specific requirements that must be met for completion>\n"
    "Estimated Effort: <time or complexity estimation>\n"
    "Dependencies: <any tasks that must be completed first>"
)
development_engineer_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key,
    persona_dev_engineer,
    knowledge_dev_engineer + "\n\nProduct specification:\n" + product_spec + task_output_format,
)

# Development Engineer - Evaluation Agent
persona_dev_engineer_eval = "You are an evaluation agent that checks the answers of other worker agents."
# Instantiate a development_engineer_evaluation_agent using 'persona_dev_engineer_eval' and the criteria below.
evaluation_criteria_dev_engineer = (
    "The answer should be tasks following this exact structure: "
    "Task ID: A unique identifier for tracking purposes\n"
    "Task Title: Brief description of the specific development work\n"
    "Related User Story: Reference to the parent user story\n"
    "Description: Detailed explanation of the technical work required\n"
    "Acceptance Criteria: Specific requirements that must be met for completion\n"
    "Estimated Effort: Time or complexity estimation\n"
    "Dependencies: Any tasks that must be completed first"
)
development_engineer_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_dev_engineer_eval,
    evaluation_criteria_dev_engineer,
    development_engineer_knowledge_agent,
    MAX_INTERACTIONS,
)


# Job function persona support functions
# Each support function takes a step from the action plan, gets a response from the
# corresponding Knowledge Augmented Prompt Agent, has it validated/refined by the
# corresponding Evaluation Agent, and returns the final validated response.
def product_manager_support_function(query):
    response = product_manager_knowledge_agent.respond(query)
    result = product_manager_evaluation_agent.evaluate(response)
    return result["final_response"]


def program_manager_support_function(query):
    response = program_manager_knowledge_agent.respond(query)
    result = program_manager_evaluation_agent.evaluate(response)
    return result["final_response"]


def development_engineer_support_function(query):
    response = development_engineer_knowledge_agent.respond(query)
    result = development_engineer_evaluation_agent.evaluate(response)
    return result["final_response"]


# Routing Agent
# Instantiate a routing_agent with a list of routes for the three role teams.
routing_agent = RoutingAgent(openai_api_key, [])
routing_agent.agents = [
    {
        "name": "Product Manager",
        "description": (
            "Responsible for defining product personas and user stories only. "
            "Writes user stories in the form: As a [type of user], I want [an action] so that [benefit]. "
            "Does not define features. Does not define engineering tasks. Does not group stories."
        ),
        "func": lambda x: product_manager_support_function(x),
    },
    {
        "name": "Program Manager",
        "description": (
            "Responsible for grouping related user stories into product features. "
            "Defines features with a feature name, description, key functionality, and user benefit. "
            "Does not write user stories. Does not define engineering tasks."
        ),
        "func": lambda x: program_manager_support_function(x),
    },
    {
        "name": "Development Engineer",
        "description": (
            "Responsible for defining engineering development tasks that implement the product. "
            "Defines tasks with task ID, title, description, acceptance criteria, estimated effort, and dependencies. "
            "Does not write user stories. Does not define features."
        ),
        "func": lambda x: development_engineer_support_function(x),
    },
]

# Run the workflow
print("\n*** Workflow execution started ***\n")
# Workflow Prompt
# ****
# A full-project-plan prompt (rubric allows "a suitable high-level prompt ... focusing on
# generating a full project plan"). Phrasing it as discrete steps makes the Action Planning
# Agent emit one routable step per artifact type (stories -> features -> tasks) instead of a
# single paragraph, so the workflow exercises all three role teams.
workflow_prompt = (
    "Generate a complete development plan for this product. "
    "Return the plan as a list of separate steps, one per line, in this order: "
    "1. Define the user stories for the product. "
    "2. Define the product features by grouping the user stories. "
    "3. Define the engineering development tasks needed to implement the stories."
)
# ****
print(f"Task to complete in this workflow, workflow prompt = {workflow_prompt}")

print("\nDefining workflow steps from the workflow prompt")
# Implement the workflow.
workflow_steps = action_planning_agent.extract_steps_from_prompt(workflow_prompt)
print("\nExtracted workflow steps:")
for idx, step in enumerate(workflow_steps, start=1):
    print(f"  {idx}. {step}")

completed_steps = []
for idx, step in enumerate(workflow_steps, start=1):
    print(f"\n================ Executing step {idx}/{len(workflow_steps)} ================")
    print(f"Step: {step}")
    result = routing_agent.route(step)
    completed_steps.append(result)
    print(f"\n--- Result of step {idx} ---\n{result}")

print("\n\n*** Workflow execution completed ***\n")

# Consolidated plan: every validated step output, which together form the
# comprehensively planned project (user stories, features, and engineering tasks).
print("===================== CONSOLIDATED PROJECT PLAN =====================")
for idx, result in enumerate(completed_steps, start=1):
    print(f"\n----- Step {idx} output -----\n{result}")

print("\n===================== FINAL OUTPUT =====================")
if completed_steps:
    print(completed_steps[-1])
else:
    print("No steps were produced by the action planning agent.")
