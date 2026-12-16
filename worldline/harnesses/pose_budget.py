"""Budget accounting for tokenized, multi-turn pose evaluation."""

from worldline.errors import BudgetExceeded


def completion_limit(output, prompt, context, episode):
    limits = [(output, None)]
    if context is not None:
        limits.append((context - prompt, "context_tokens"))
    if episode is not None:
        limits.append((episode - prompt, "episode_tokens"))
    limit, reason = min(limits, key=lambda item: item[0])
    if limit <= 0:
        raise BudgetExceeded(reason)
    return limit


def reported_tokens(usage):
    if not isinstance(usage, dict):
        return None
    total = usage.get("total_tokens")
    if type(total) is int and total >= 0:
        return total
    parts = [usage.get(key) for key in ("prompt_tokens", "completion_tokens")]
    if all(type(value) is int and value >= 0 for value in parts):
        return sum(parts)
    return None


def fit_pose_context(messages, tokenize, output, context, episode, *, trim=False):
    """Fit a chat request while keeping its system prompt and latest exchange."""
    candidate = messages
    while True:
        count, server_limit = tokenize(candidate)
        if type(count) is not int or count < 0 or type(server_limit) is not int or server_limit < 1:
            raise ValueError("invalid /tokenize counts")
        context_limit = min(context, server_limit) if context is not None else server_limit
        if trim and len(candidate) > 4 and count + output > context_limit:
            # Preserve the latest observation-action-observation sequence.
            candidate = candidate[:1] + candidate[3:]
            continue
        return candidate, count, completion_limit(output, count, context_limit, episode)


def check_pose_split(splits, split, cases):
    """Require disjoint, explicit case membership for training collection."""
    if not isinstance(splits, dict) or set(splits) != {"train", "evaluation"}:
        raise ValueError("split manifest must contain train and evaluation")
    groups = {}
    for name, rows in splits.items():
        if not isinstance(rows, list) or any(
            not isinstance(row, list)
            or len(row) != 3
            or not isinstance(row[0], str)
            or any(type(index) is not int or index < 0 for index in row[1:])
            for row in rows
        ):
            raise ValueError("each split case must be [suite, task index, initial-state index]")
        groups[name] = {tuple(row) for row in rows}
        if len(groups[name]) != len(rows):
            raise ValueError("duplicate case in split manifest")
    if groups["train"] & groups["evaluation"]:
        raise ValueError("train and evaluation cases overlap")
    if split not in groups or not set(cases) <= groups[split]:
        raise ValueError(f"selected cases must be declared in the {split} split")
