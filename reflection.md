# Reflection: AI-Powered Agentic Workflow for Project Management

## What was built

- **Phase 1** is the seven-agent reusable library (`workflow_agents/base_agents.py`) and a standalone test script for each agent. All seven scripts run against the Vocareum `gpt-3.5-turbo` endpoint, and the captured outputs are in `submission/phase_1/`.
- **Phase 2** is `agentic_workflow.py`, which plans the Email Router product from end to end. An Action Planning Agent breaks the prompt into steps, a Routing Agent sends each step to the right role team, and each team pairs a Knowledge agent with an Evaluation agent. Output is in `submission/phase_2/`.
- **Beyond the rubric**, there is a DeepEval per-agent evaluation harness (`evals/`) and an enhanced workflow variant (`agentic_workflow_optimized.py`).

## Strengths of the implemented workflow

- The agents are composable. The same Knowledge-plus-Evaluation pairing is reused across all three roles, and the router does not care what each role does. Adding a fourth role means one dictionary entry and one support function.
- The workflow corrects itself. The Evaluation Agent runs a Reflexion-style loop: it judges a worker's answer against explicit criteria and feeds correction instructions back until the answer complies. In the captured run, each role converged on the first interaction once the target output format was made explicit.
- Routing is semantic. Embedding the step and each role description (text-embedding-3-large plus cosine similarity) sent the stories step to the Product Manager, the features step to the Program Manager, and the tasks step to the Development Engineer, with a clear gap between the top two scores.
- The agents are measurable. Each one now has functional metrics (see `evals/reports/summary.md`), so a regression shows up as a number rather than a hunch.

## Limitations

1. **No data flow between steps in the graded workflow.** The rubric routes each action-plan step independently, so the graded `agentic_workflow.py` does not pass the Product Manager's generated stories into the Program Manager or Development Engineer. The Development Engineer's "Related User Story" field therefore points at feature groupings rather than the specific generated stories. The enhanced variant `agentic_workflow_optimized.py` fixes this with cross-step context threading.
2. **Worker knowledge is narrow.** The rubric gives only the Product Manager the product spec. We append the spec, and the exact output format, to the Program Manager and Development Engineer knowledge as well. Without this, those roles produce generic output: early runs invented a "Social Sharing Integration" feature that has nothing to do with an email router. We could argue that appending knowledge could introduce context rot. Evals for this were not introduced, but could be a meaningful next step.
3. **Model follows personas and formats inconsistently.** The Augmented Prompt Agent sometimes ignored its "Dear students," persona and answered in one word. This is why we implemented the eval harness to measure it directly with `persona_adherence_mean`.
4. **Cost and latency.** Each evaluation loop can issue several LLM calls per step, so a full workflow run takes a few minutes. The datasets in `evals/` are small for this reason.

## Intentional deviations from the rubric

The rubric was followed strictly except for the following. Each change was made to produce correct, demonstrable output.

- **Vocareum `base_url` on every agent.** The provided `RAGKnowledgePromptAgent` already targets `https://openai.vocareum.com/v1`, so all agents use the same endpoint and actually run in the workspace. The models the rubric mandates (`gpt-3.5-turbo`, `text-embedding-3-large`) are unchanged.
- **The `worker_agent` parameter name.** The `base_agents.py` stub names the Evaluation Agent's worker parameter `worker_agent`, but the Phase 2 README prose calls it `agent_to_evaluate`. We kept the name from the code stub and pass the worker positionally in Phase 2, which satisfies both readings.
- **Spec and output format appended to the Program Manager and Development Engineer knowledge.** The rubric only requires appending the spec to the Product Manager. We append it to all three role agents so features and tasks concern the actual Email Router, and we append the exact target format (the same structure each Evaluation Agent checks for) so workers produce compliant output on the first pass instead of relying on the eval loop to rediscover the field labels. The provided knowledge strings are kept verbatim and only extended.
- **A full-plan workflow prompt.** The rubric allows "a suitable high-level prompt ... focusing on generating a full project plan." The starter's "What would the development tasks for this product be?" made the Action Planning Agent return a single paragraph that routed only to the Development Engineer, so the output had no stories or features. The shipped prompt asks for three discrete steps, which exercises all three role teams.
- **Test-script filenames.** We kept the provided filenames (for example `direct_prompt_agent.py`). The README sometimes refers to `*_test.py` variants that the starter does not include.

## A proposed improvement: eval-driven prompt optimization

The eval harness measures each agent, but the prompts are still tuned by hand. The natural next step is to close that loop: treat each agent's prompt or knowledge string as text to optimize against its eval score, propose small edits, and keep an edit only when a held-out score improves. That turns prompt tuning into something the metrics drive rather than something a person guesses at, and it would build directly on the metrics already in `evals/reports/`.

## Patterns used

- Eval-driven development with a pytest regression gate, so the agents' behavior is checked on every run.
- LLM-as-judge with explicit rubrics, via DeepEval's GEval, for the qualities that string checks cannot catch.
- Reflexion-style self-correction, which is what the Evaluation Agent already does.
- Embedding-based routing that also reports the gap between the top two candidates, so a low-confidence route is visible.
- In the enhanced variant: retry with backoff, structured logging, and a machine-readable JSON plan.
