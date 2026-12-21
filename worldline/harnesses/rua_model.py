"""Drive canonical RUA state/action contracts through a selected model adapter."""

from worldline.adapters.rua.model import RUAObservation, get_rua_agent_adapter
from worldline.agents.tool_agent import OpenAICompatibleAgent
from worldline.errors import BudgetExceeded, InvalidAction


class RUAAgent(OpenAICompatibleAgent):
    trajectory_tools = ()

    def __init__(
        self,
        *,
        resolved,
        model_adapter="base-pose-json",
        context_tokens=98304,
        episode_tokens=65536,
        exact_sampling=False,
        **kwargs,
    ):
        self.adapter = get_rua_agent_adapter(model_adapter)
        spec = kwargs["spec"]
        if not resolved.vision or spec.get("domain") != "rua" or spec.get("action_schema") is None:
            raise ValueError("RUA pose Harness requires a visual model and a native RUA action schema")
        if spec["action_schema"] != self.adapter.canonical_action_schema:
            raise ValueError("model adapter canonical action does not match the environment action schema")
        if not all(type(value) is int and value > 0 for value in (context_tokens, episode_tokens)):
            raise ValueError("RUA token budgets must be positive integers")
        if type(exact_sampling) is not bool:
            raise ValueError("exact_sampling must be a boolean")
        if exact_sampling and not self.adapter.supports_logprobs:
            raise ValueError(f"model adapter {model_adapter} does not provide training log probabilities")
        self.context_tokens = context_tokens
        self.episode_tokens = episode_tokens
        self.exact = exact_sampling
        self.resolved = resolved
        self.previous = 0
        self.generated = 0
        self.outcome_metrics = {"invalid_actions": 0, "truncated_actions": 0}
        kwargs.update(max_context_bytes=None, max_context_images=None, max_total_tokens=None)
        kwargs.setdefault("max_output_tokens", 16384)
        kwargs.setdefault("request_timeout_sec", 1800)
        super().__init__(
            model=resolved.name,
            base_url=resolved.base_url,
            api_key_env=resolved.api_key_env,
            model_revision=resolved.revision,
            **kwargs,
        )

    @property
    def worldline_config(self):
        return {
            **super().worldline_config,
            "base_url": self.resolved.identity_url,
            "model_source": self.resolved.settings,
            "model_adapter": self.adapter.name,
            "model_adapter_version": self.adapter.version,
            "context_tokens": self.context_tokens,
            "episode_tokens": self.episode_tokens,
            "exact_sampling": self.exact,
            "sampling_seed": self.sampling_seed,
            "turns": self.max_turns,
        }

    def _tool_request(self):
        return {}

    def _request_body(self, context, tool_request, used):
        del tool_request, used
        budget = self.context_tokens - self.previous - self.adapter.context_reserve
        budget = min(self.max_output_tokens, self.episode_tokens - self.generated, budget)
        if budget < 1:
            raise BudgetExceeded("RUA model token budget exhausted")
        sampling = self.adapter.request_options(
            seed=self.sampling_seed,
            budget=budget,
            training=self.exact,
        )
        self.emit(
            "model.sampling",
            {"model_adapter": self.adapter.name, "model_adapter_version": self.adapter.version, **sampling},
        )
        return {"model": self.model, "messages": context, **sampling}

    def _response_message(self, result):
        choice, usage = result["choices"][0], result["usage"]
        assistant = self.adapter.assistant_message(choice["message"])
        if any(type(usage[key]) is not int or usage[key] < 0 for key in ("prompt_tokens", "completion_tokens")):
            raise ValueError("RUA token budget requires integer prompt and completion usage")
        self.generated += usage["completion_tokens"]
        self.previous = usage["prompt_tokens"] + usage["completion_tokens"]
        self.finish_reason = choice["finish_reason"]
        payload = {"assistant": assistant, "finish_reason": self.finish_reason}
        if self.exact:
            prompt, response, logprobs = self.adapter.sampled_tokens(result)
            payload.update(
                prompt_ids=prompt,
                response_ids=response,
                old_logprobs=logprobs,
                response_mask=[1] * len(response),
            )
        self.emit("agent.rua_sample", {"model_adapter": self.adapter.name, **payload})
        return assistant

    def run(self, task, sandbox):
        if self.exact and task.split != "train":
            raise ValueError("exact RUA training sampling requires a declared train task")
        if self.sampling_seed is None:
            self.sampling_seed = task.seed
        environment = self.spec.get("model_environment", {})
        self.messages[:] = [self.adapter.system_message(task.instruction, self.adapter.action_schema, environment)]
        observation = RUAObservation.from_mapping(self.initial)
        for _ in range(self.max_turns):
            if observation.done:
                return
            self.messages.append(self.adapter.observation_message(observation))
            message = self._completion()
            self.messages.append(message)
            if self.finish_reason == "length":
                self.outcome_metrics["invalid_actions"] += 1
                self.outcome_metrics["truncated_actions"] += 1
                raise InvalidAction("RUA model response was truncated")
            try:
                action = self.adapter.parse_action(
                    message["content"],
                    finish_reason=self.finish_reason,
                    observation=observation,
                    action_schema=self.spec["action_schema"],
                )
                observation = RUAObservation.from_mapping(sandbox.act(action))
            except InvalidAction:
                self.outcome_metrics["invalid_actions"] += 1
                if self.finish_reason == "length":
                    self.outcome_metrics["truncated_actions"] += 1
                raise
            if observation.done:
                return
        raise BudgetExceeded("RUA model turn budget exhausted")


def create_agent(*, model, options, **runtime):
    return RUAAgent(resolved=model, **options, **runtime)
