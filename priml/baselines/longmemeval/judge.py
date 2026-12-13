"""The QA judge's prompt and request, and the slot a judge model fills.

Ports ``get_anscheck_prompt`` and the request of ``evaluate_qa.py`` (lines
24-43 and 102-110 of ``src/evaluation/evaluate_qa.py``, xiaowu0162/LongMemEval
at 9e0b455f4ef0e2ab8f2e582289761153549043fc, MIT). The authors judge with
``gpt-4o-2024-08-06`` through the OpenAI API; their code also names
``meta-llama/Meta-Llama-3.1-70B-Instruct`` served at a local OpenAI-compatible
endpoint, but ``print_qa_metrics.py`` accepts only GPT-4o's labels. A ``Judge``
is whatever answers a ``ChatRequest``; ``chat.SagentChat`` asks a sagent provider.
"""

from __future__ import annotations

from typing import Final, Protocol, TypedDict


JUDGE_MODEL: Final = "gpt-4o-2024-08-06"
"""The model ``evaluate_qa.py`` names ``gpt-4o``, whose labels the paper reports."""

_INTRO: Final = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, "
    "answer no."
)
_STEPS: Final = (
    " If the response is equivalent to the correct answer or contains all the "
    "intermediate steps to get the correct answer, you should also answer yes. "
    "If the response only contains a subset of the information required by the "
    "answer, answer no. "
)
_TAIL: Final = (
    "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)
TEMPLATES: Final = {
    "single-session-user": _INTRO + _STEPS + _TAIL,
    "single-session-assistant": _INTRO + _STEPS + _TAIL,
    "multi-session": _INTRO + _STEPS + _TAIL,
    "temporal-reasoning": _INTRO
    + _STEPS
    + (
        "In addition, do not penalize off-by-one errors for the number of days. "
        "If the question asks for the number of days/weeks/months, etc., and the "
        "model makes off-by-one errors (e.g., predicting 19 days when the answer "
        "is 18), the model's response is still correct. "
    )
    + _TAIL,
    "knowledge-update": _INTRO
    + (
        " If the response contains some previous information along with an "
        "updated answer, the response should be considered as correct as long as "
        "the updated answer is the required answer."
    )
    + _TAIL,
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, "
        "and a response from a model. Please answer yes if the response satisfies "
        "the desired response. Otherwise, answer no. The model does not need to "
        "reflect all the points in the rubric. The response is correct as long as "
        "it recalls and utilizes the user's personal information correctly."
        "\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
        "Is the model response correct? Answer yes or no only."
    ),
}
"""The template per question type, filled with question, answer, response."""

ABSTENTION: Final = (
    "I will give you an unanswerable question, an explanation, and a response "
    "from a model. Please answer yes if the model correctly identifies the "
    "question as unanswerable. The model could say that the information is "
    "incomplete, or some other information is given but the asked information is "
    "not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
    "Does the model correctly identify the question as unanswerable? Answer yes "
    "or no only."
)
"""The template for every ``_abs`` question, whatever its type."""


class Message(TypedDict):
    """One chat message."""

    role: str
    """Who speaks: always ``user`` here."""

    content: str
    """The text."""


class ChatRequest(TypedDict):
    """The keyword arguments of an OpenAI ``chat.completions.create`` call."""

    model: str
    """The model asked."""

    messages: list[Message]
    """The conversation: one user message."""

    n: int
    """Completions wanted."""

    temperature: float
    """Sampling temperature; 0 is greedy."""

    max_tokens: int
    """Longest completion."""


class Judge(Protocol):
    """Answers a judge request with the model's text."""

    def __call__(self, request: ChatRequest) -> str:
        """Return the completion's message content."""
        ...


def judge_prompt(
    question_type: str,
    question: str,
    answer: str | int,
    response: str,
    *,
    abstention: bool,
) -> str:
    """Return the judge prompt for one hypothesis.

    Args:
      question_type: The question's type.
      question: The question.
      answer: The gold answer, or the abstention explanation.
      response: The system's hypothesis.
      abstention: Whether the question is an ``_abs`` one.

    Returns:
      prompt: The filled template.

    Raises:
      NotImplementedError: An unknown type, as the reference raises.

    """
    if abstention:
        return ABSTENTION.format(question, answer, response)
    if question_type not in TEMPLATES:
        raise NotImplementedError(question_type)
    return TEMPLATES[question_type].format(question, answer, response)


def judge_request(prompt: str, *, model: str = JUDGE_MODEL) -> ChatRequest:
    """Return the request ``evaluate_qa.py`` sends for ``prompt``: greedy, 10 tokens.

    Args:
      prompt: The judge prompt.
      model: The model asked.

    Returns:
      request: The call's keyword arguments.

    """
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "n": 1,
        "temperature": 0,
        "max_tokens": 10,
    }
