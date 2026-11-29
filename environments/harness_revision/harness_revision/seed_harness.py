import re

from harness_runtime import model_call, bm25_search

# ============================== TOOLS ==============================
# `harness_runtime` is a fixed module provided by the runner:
#   model_call(prompt: str) -> str           one language-model call
#   bm25_search(query: str, k: int) -> list[str]   BM25 over Wikipedia abstracts,
#                                            passages formatted "Title | text"
# (Both are traced and budget-capped by the runner: <=12 llm calls and
#  <=12 searches per question. Do not redefine or reimplement them.)
#
# The tools below are part of the harness: they MAY be modified, and new
# tools MAY be added on top of the runtime functions.


def llm(prompt):
    """Call the language model with a text prompt; returns the model's text output."""
    if isinstance(prompt, (list, tuple)):
        prompt = "\n".join(str(x) for x in prompt)
    return model_call(str(prompt))


def search(query, k=7):
    """Retrieve k Wikipedia passages for a query; returns a list of 'Title | text' strings."""
    if isinstance(query, (list, tuple)):
        query = " ".join(str(x) for x in query)
    return bm25_search(str(query), k)


def get_field(text, name):
    """Return the section following [[ ## name ## ]] (whole text if the marker is absent)."""
    m = re.search(r"\[\[ ## " + name + r" ## \]\]\s*(.*?)(?=\n\[\[ ##|\Z)", text, re.DOTALL)
    return (m.group(1) if m else text).strip()


# ============================ PIPELINE =============================


def ask(instruction, inputs, output):
    """One structured model call: given named inputs, request `reasoning` then `output`."""
    lines = ["Your input fields are: " + ", ".join(f"`{k}`" for k in inputs) + "."]
    lines.append(f"Your output fields are: `reasoning`, `{output}`.")
    lines.append("")
    for name, value in inputs.items():
        if isinstance(value, (list, tuple)):
            value = "\n".join(str(x) for x in value)
        lines.append(f"[[ ## {name} ## ]]\n{value}\n")
    lines.append(
        f"Respond with the corresponding output fields, starting with the field "
        f"[[ ## reasoning ## ]], then [[ ## {output} ## ]], "
        f"and then ending with the marker for [[ ## completed ## ]]."
    )
    lines.append(f"\nIn adhering to this structure, your objective is: {instruction}")
    return get_field(llm("\n".join(lines)), output)


def run(question):
    """Answer a multi-hop question."""
    passages1 = search(question, k=7)
    summary1 = ask(
        "Given the fields `question`, `passages`, produce the fields `summary`.",
        {"question": question, "passages": passages1}, "summary",
    )
    query2 = ask(
        "Given the fields `question`, `summary_1`, produce the fields `query`.",
        {"question": question, "summary_1": summary1}, "query",
    )
    passages2 = search(query2, k=7)
    summary2 = ask(
        "Given the fields `question`, `context`, `passages`, produce the fields `summary`.",
        {"question": question, "context": summary1, "passages": passages2}, "summary",
    )
    return ask(
        "Given the fields `question`, `summary_1`, `summary_2`, produce the fields `answer`.",
        {"question": question, "summary_1": summary1, "summary_2": summary2}, "answer",
    )
