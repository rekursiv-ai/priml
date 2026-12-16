"""Tiny synthetic LongMemEval instances for tests and goldens.

Three questions over two to four sessions each, built to reach every branch
the pipeline takes on the real files: evidence sessions with and without user
evidence (the ``noans`` rename), an abstention question, a question whose only
evidence is an assistant turn, an integer answer, unsorted dates, and BM25
ties (sessions sharing no word with the question score 0).
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from priml.baselines.longmemeval.data import Instance, Turn


def tiny_instances() -> list[Instance]:
    """Return three small instances in file order.

    Returns:
      instances: ``q1`` (one evidence session among fillers), ``q2_abs`` (an
        abstention question whose evidence session has no user evidence), and
        ``q3`` (two evidence sessions, out of date order).

    """
    return [
        {
            "question_id": "q1",
            "question_type": "single-session-user",
            "question": "What is my cat named?",
            "answer": "Miso",
            "question_date": "2023/05/30 (Tue) 10:00",
            "haystack_dates": [
                "2023/05/20 (Sat) 09:00",
                "2023/05/21 (Sun) 11:30",
                "2023/05/22 (Mon) 08:15",
            ],
            "haystack_session_ids": ["f_1", "answer_a1", "f_2"],
            "haystack_sessions": [
                [
                    _turn("user", "What is the weather today?"),
                    _turn("assistant", "Sunny and warm."),
                ],
                [
                    _turn("user", "I adopted a cat, her name is Miso.", answer=True),
                    _turn("assistant", "Congratulations on Miso!", answer=False),
                    _turn("user", "My cat likes tuna.", answer=False),
                    _turn("assistant", "Tuna is a fine treat.", answer=False),
                ],
                [
                    _turn("user", "Suggest dog food brands."),
                    _turn("assistant", "Try these."),
                ],
            ],
            "answer_session_ids": ["answer_a1"],
        },
        {
            "question_id": "q2_abs",
            "question_type": "multi-session",
            "question": "How many dogs did I walk?",
            "answer": 3,
            "question_date": "2023/06/02 (Fri) 18:00",
            "haystack_dates": ["2023/06/01 (Thu) 07:00", "2023/05/31 (Wed) 07:00"],
            "haystack_session_ids": ["answer_b2", "f_3"],
            "haystack_sessions": [
                [
                    _turn("user", "Plan my morning.", answer=False),
                    _turn("assistant", "You walked three dogs.", answer=True),
                ],
                [
                    _turn("user", "I walked my neighbor's dogs."),
                    _turn("assistant", "Kind of you."),
                ],
            ],
            "answer_session_ids": ["answer_b2"],
        },
        {
            "question_id": "q3",
            "question_type": "temporal-reasoning",
            "question": "Which city did I visit first, Rome or Oslo?",
            "answer": "Oslo",
            "question_date": "2023/07/01 (Sat) 12:00",
            "haystack_dates": [
                "2023/06/20 (Tue) 10:00",
                "2023/06/10 (Sat) 10:00",
                "2023/06/15 (Thu) 10:00",
                "2023/06/25 (Sun) 10:00",
            ],
            "haystack_session_ids": ["answer_c1_2", "answer_c1_1", "f_4", "f_5"],
            "haystack_sessions": [
                [
                    _turn("user", "Back from Rome, the food was great.", answer=True),
                    _turn("assistant", "Welcome back!", answer=False),
                ],
                [
                    _turn("user", "Packing for Oslo  tomorrow.", answer=True),
                    _turn("assistant", "Bring a coat.", answer=False),
                    _turn("user", "Thanks!", answer=False),
                ],
                [
                    _turn("user", "Recipe for bread?"),
                    _turn("assistant", "Flour, water, salt."),
                ],
                [
                    _turn("user", "Tell me a joke."),
                    _turn("assistant", "Why did the chicken..."),
                ],
            ],
            "answer_session_ids": ["answer_c1_1", "answer_c1_2"],
        },
    ]


def _turn(role: str, content: str, *, answer: bool | None = None) -> Turn:
    """Return a turn with an evidence label only when ``answer`` is given."""
    if answer is None:
        return {"role": role, "content": content}
    return {"role": role, "content": content, "has_answer": answer}
