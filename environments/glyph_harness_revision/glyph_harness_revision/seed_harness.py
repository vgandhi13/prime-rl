import re

from harness_runtime import ContextLimitExceeded, model_call

# ============================== TOOLS ==============================
# `harness_runtime` is a fixed module provided by the runner:
#   model_call(messages, max_tokens=None, thinking=True) -> str
#       one language-model call on a chat list of {"role", "content"} messages; the reply is the
#       model's <think>...</think> reasoning block followed by its answer
#   ContextLimitExceeded     raised when the conversation no longer fits the model's context
# (Calls are traced and budget-capped by the runner. Do not redefine or reimplement them.)
#
# The tools below are part of the harness: they MAY be modified, and new
# tools MAY be added on top of the runtime functions.


def llm(messages, max_tokens=None):
    """Call the language model with a chat message list; returns the model's reply."""
    return model_call(messages, max_tokens=max_tokens)


def section(observation, name):
    """Return the body of the [name] block of an observation ('' if the block is absent)."""
    m = re.search(r"\[" + name + r"\]\n(.*?)(?=\n\n\[|\Z)", observation, re.DOTALL)
    return m.group(1) if m else ""


def parse_action(reply, game):
    """Return the name in the last complete <action>NAME</action> tag after the reasoning, or None."""
    answer = re.split(r"<\s*/\s*think\s*>", reply, flags=re.IGNORECASE)[-1]
    tags = re.findall(r"<\s*action\s*>(.*?)<\s*/\s*action\s*>", answer, re.DOTALL | re.IGNORECASE)
    name = tags[-1].strip() if tags else ""
    return name if name and game.is_valid(name) else None


# ============================= PROMPTS =============================

OBSERVATION_CONVENTIONS = (
    "OBSERVATION CONVENTIONS\n"
    "Each turn you receive a [Grid] (Unicode text) and a [Legend] mapping each glyph to its meaning for this turn. "
    "You may also receive a [HUD] block with complementary state that cannot be read from the grid (for example "
    "turn budget, HP, inventory, score, velocity, cooldowns, or facing only when the glyph itself is not "
    "directional), plus optionally a [Message] block with one-shot env feedback (last action result, etc.). Treat "
    "the [Grid] as authoritative for spatial state and the [Legend] as authoritative for glyph meaning; do not "
    "expect the HUD to repeat positions, visible enemy locations, or facing already encoded by a directional "
    "glyph. The full action list is in this system prompt and does not repeat per turn."
)

FORFEIT = "the env applies its NOOP/fallback action, dynamics advance normally, and reward comes from that fallback step"

RESPONSE_FORMAT = (
    "RESPONSE FORMAT\n"
    "Reason before acting. You may use up to {budget} output tokens total for reasoning plus the final action. "
    "Inspect the observation, track relevant state, compare plausible moves, and choose a plan before committing "
    "to an action. Always preserve room for the closing action tag. For models without a native thinking mode, "
    "write the reasoning in plain assistant text before the action. For models with a native thinking mode, use "
    "that mode normally. Your reasoning will be stored and replayed as part of the conversation on later turns.\n"
    "\n"
    "After reasoning, end your response with exactly one final action tag on its own line. Put the exact chosen "
    "action name between the tags; for example, if MOVE_FORWARD is listed and you choose it, write:\n"
    "  <action>MOVE_FORWARD</action>\n"
    "\n"
    "The action name must be one of the names in the [Actions] list. Do not emit an <action> tag until the final "
    "line; if you discuss candidate actions during reasoning, write their names as plain text or in backticks "
    "instead of XML tags. Read the grid directly — when the player glyph is directional, it shows your "
    "orientation. The evaluator parses the final complete <action> tag as your committed move and stores the "
    "preceding reasoning in the conversation transcript.\n"
    "\n"
    "Failure modes: If your full response exceeds {budget} tokens before the closing </action> tag, the action is "
    "discarded and the turn is forfeited ({forfeit}). If the final <action> tag is missing or contains an unknown "
    "name, the turn is also forfeited the same way."
)


def system_prompt(game):
    """Game rules, observation conventions, the action menu and the response format."""
    blocks = [game.rules, OBSERVATION_CONVENTIONS]
    if game.actions_text not in game.rules:
        blocks.append(game.actions_text)
    blocks.append(RESPONSE_FORMAT.format(budget=game.max_output_tokens, forfeit=FORFEIT))
    return "\n\n---\n".join(blocks)


def user_turn(game):
    """The current observation: legend, then grid, HUD and message, then the per-turn instruction."""
    obs = game.observation
    parts = []
    legend = [line for line in section(obs, "Legend").splitlines() if line.strip()]
    if legend:
        parts.append("[Legend]\n" + "\n".join(legend))
    current = [f"[Current Observation — turn {game.turn}]"]
    for name, body in (("Grid", section(obs, "Grid").rstrip()), ("HUD", section(obs, "HUD").strip()),
                       ("Message", section(obs, "Message").strip())):  # fmt: skip
        if body:
            current.append(f"[{name}]\n{body}")
    parts.append("\n".join(current))
    parts.append(
        "Now reason as much as useful, then end with a final <action> tag containing exactly one action name "
        "from the system prompt's action list."
    )
    return "\n\n".join(parts)


# ============================ PIPELINE =============================


def run(game):
    """Play one episode: one model call per turn, over the whole conversation so far."""
    messages = [{"role": "system", "content": system_prompt(game)}]
    while not game.done:
        messages.append({"role": "user", "content": user_turn(game)})
        try:
            reply = llm(messages)
        except ContextLimitExceeded:
            return  # the conversation no longer fits the model's context: stop playing
        messages.append({"role": "assistant", "content": reply})
        action = parse_action(reply, game)
        game.step(action if action is not None else game.noop_action)
