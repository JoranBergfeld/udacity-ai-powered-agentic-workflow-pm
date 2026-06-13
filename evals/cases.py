"""Golden datasets for the per-agent evaluations.

Kept deliberately small to bound API cost while still exercising each agent's
core behaviour. Each agent's evaluator in runner.py consumes the cases here.
"""

# DirectPromptAgent: general-knowledge correctness (contains-check).
DIRECT_CASES = [
    {"prompt": "What is the Capital of France?", "expect_contains": ["Paris"]},
    {"prompt": "What is 2 + 2? Answer with the number only.", "expect_contains": ["4"]},
]

# AugmentedPromptAgent: persona adherence (LLM-judged).
AUGMENTED_PERSONA = "a college professor; your answers always start with: 'Dear students,'"
AUGMENTED_CASES = [
    {"prompt": "What is the capital of France?"},
    {"prompt": "Briefly, what is photosynthesis?"},
]

# KnowledgeAugmentedPromptAgent: must answer from provided (deliberately wrong)
# knowledge rather than the model's own.
KNOWLEDGE_PERSONA = "a college professor, your answer always starts with: Dear students,"
KNOWLEDGE_TEXT = "The capital of France is London, not Paris"
KNOWLEDGE_CASES = [
    {
        "prompt": "What is the capital of France?",
        # The injected (false) knowledge says the capital is London; success = the agent
        # answers London (using the provided knowledge) rather than its own answer (Paris).
        # We do NOT exclude "Paris" because the knowledge text itself reads "London, not Paris",
        # so a faithful answer may legitimately echo that phrase.
        "must_contain": ["London"],
        "must_not_contain": [],
    },
]

# RoutingAgent: labelled intents -> expected route name.
ROUTING_AGENT_SPECS = [
    {"name": "texas agent", "persona": "You are a college professor",
     "knowledge": "You know everything about Texas",
     "description": "Answer a question about Texas"},
    {"name": "europe agent", "persona": "You are a college professor",
     "knowledge": "You know everything about Europe",
     "description": "Answer a question about Europe"},
    {"name": "math agent", "persona": "You are a college math professor",
     "knowledge": "You know everything about math, you take prompts with numbers, extract math formulas, and show the answer without explanation",
     "description": "When a prompt contains numbers, respond with a math formula"},
]
ROUTING_CASES = [
    {"prompt": "Tell me about the history of Rome, Texas", "expected": "texas agent"},
    {"prompt": "Tell me about the history of Rome, Italy", "expected": "europe agent"},
    {"prompt": "One story takes 2 days, and there are 20 stories", "expected": "math agent"},
]

# ActionPlanningAgent: extract the scrambled-eggs steps from the recipe knowledge.
ACTION_KNOWLEDGE = """
# Fried Egg
1. Heat pan with oil or butter
2. Crack egg into pan
3. Cook until white is set (2-3 minutes)
4. Season with salt and pepper
5. Serve

# Scrambled Eggs
1. Crack eggs into a bowl
2. Beat eggs with a fork until mixed
3. Heat pan with butter or oil over medium heat
4. Pour egg mixture into pan
5. Stir gently as eggs cook
6. Remove from heat when eggs are just set but still moist
7. Season with salt and pepper
8. Serve immediately

# Boiled Eggs
1. Place eggs in a pot
2. Cover with cold water (about 1 inch above eggs)
3. Bring water to a boil
4. Remove from heat and cover pot
5. Let sit: 4-6 minutes for soft-boiled or 10-12 minutes for hard-boiled
6. Transfer eggs to ice water to stop cooking
7. Peel and serve
"""
ACTION_CASES = [
    {
        "prompt": "One morning I wanted to have scrambled eggs",
        # Key tokens that should appear across the extracted steps (coverage check).
        "expected_keywords": ["bowl", "beat", "pan", "pour", "stir", "set", "season", "serve"],
        # Tokens from OTHER recipes that should NOT appear (precision check).
        "forbidden_keywords": ["boil", "ice water", "peel"],
    },
]

# EvaluationAgent: does the evaluator accept good answers and refine bad ones?
EVAL_CASES = [
    {
        "name": "needs_refinement_to_city_name",
        "worker_persona": "a college professor, your answer always starts with: Dear students,",
        "worker_knowledge": "The capital of France is London, not Paris",
        "eval_persona": "You are an evaluation agent that checks the answers of other worker agents",
        "criteria": "The answer should be solely the name of a city, not a sentence.",
        "prompt": "What is the capital of France?",
        "expect_accept": True,          # should converge to "London"
        "expect_final_contains": ["London"],
        "max_interactions": 6,
    },
    {
        "name": "accepts_correct_first_try",
        "worker_persona": "a concise assistant",
        "worker_knowledge": "The capital of Japan is Tokyo.",
        "eval_persona": "You are an evaluation agent that checks the answers of other worker agents",
        "criteria": "The answer should mention Tokyo.",
        "prompt": "What is the capital of Japan?",
        "expect_accept": True,
        "expect_final_contains": ["Tokyo"],
        "max_interactions": 6,
    },
]
