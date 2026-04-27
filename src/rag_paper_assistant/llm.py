from __future__ import annotations

from dataclasses import dataclass
import os

from rag_paper_assistant.answerer import Evidence

DEFAULT_MODEL = "gpt-5.4-mini"


@dataclass(frozen=True)
class LLMAnswer:
    answer: str
    model: str


class LLMUnavailable(RuntimeError):
    pass


def build_llm_prompt(question: str, evidence: list[Evidence]) -> str:
    evidence_blocks = []
    for index, item in enumerate(evidence, start=1):
        citation = item.citation
        evidence_blocks.append(
            f"[{index}] chunk_id={citation.chunk_id}, page={citation.page_number}\n"
            f"{item.text}"
        )
    evidence_text = "\n\n".join(evidence_blocks) or "No evidence was retrieved."
    return (
        "请只根据给定证据回答论文问题。\n"
        "要求：\n"
        "1. 用简体中文回答，保持简洁。\n"
        "2. 不要编造证据中没有的信息。\n"
        "3. 如果证据不足，明确说证据不足。\n"
        "4. 回答中用 [page X] 标注关键依据页码。\n\n"
        f"问题：{question}\n\n"
        f"证据：\n{evidence_text}"
    )


def generate_llm_answer(
    question: str,
    evidence: list[Evidence],
    model: str | None = None,
) -> LLMAnswer:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise LLMUnavailable("OPENAI_API_KEY is not set")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise LLMUnavailable("openai package is not installed") from exc

    selected_model = model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
    client = OpenAI(api_key=api_key, timeout=30)
    response = client.responses.create(
        model=selected_model,
        instructions=(
            "你是一个谨慎的科研论文阅读助手。你的回答必须基于用户提供的证据片段，"
            "不要使用外部知识补全论文结论。"
        ),
        input=build_llm_prompt(question, evidence),
    )
    answer = getattr(response, "output_text", "").strip()
    if not answer:
        raise LLMUnavailable("OpenAI response did not contain output_text")
    return LLMAnswer(answer=answer, model=selected_model)
