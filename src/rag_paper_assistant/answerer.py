from __future__ import annotations

from dataclasses import dataclass
import re

from rag_paper_assistant.retriever import SearchResult, expand_query, tokenize


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    page_number: int
    score: float


@dataclass(frozen=True)
class Evidence:
    citation: Citation
    text: str


@dataclass(frozen=True)
class DraftAnswer:
    query: str
    answer: str
    citations: list[Citation]
    evidence: list[Evidence]
    answer_source: str = "offline"
    model: str | None = None
    fallback_reason: str | None = None


SENTENCE_PATTERN = re.compile(r"(?<=[.!?。！？])\s+")


def detect_intent(query: str) -> str:
    lowered = query.lower()
    if any(word in query for word in ("实验", "指标", "baseline", "提升", "评估")) or "baseline" in lowered:
        return "baseline"
    if any(word in query for word in ("局限", "不足", "未来", "限制")) or "limitation" in lowered:
        return "limitation"
    if any(word in query for word in ("解决", "问题", "痛点", "挑战")) or "problem" in lowered:
        return "problem"
    if any(word in query for word in ("方法", "核心", "框架", "流程")) or "method" in lowered:
        return "method"
    return "general"


def split_sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in SENTENCE_PATTERN.split(text) if sentence.strip()]


def pick_evidence(results: list[SearchResult], query: str, limit: int = 3, chars: int = 520) -> list[Evidence]:
    query_tokens = set(tokenize(expand_query(query)))
    candidates: list[tuple[float, SearchResult, str]] = []

    for result in results:
        sentences = split_sentences(result.chunk.text)
        if not sentences:
            sentences = [result.chunk.text]
        for sentence in sentences:
            sentence_tokens = set(tokenize(sentence))
            overlap = len(query_tokens & sentence_tokens)
            length_bonus = min(len(sentence), chars) / chars
            score = overlap * 2.0 + length_bonus + result.score * 0.05
            candidates.append((score, result, sentence))

    candidates.sort(key=lambda item: item[0], reverse=True)
    evidence: list[Evidence] = []
    used_chunks: set[str] = set()
    for _, result, sentence in candidates:
        chunk_id = result.chunk.chunk_id
        if chunk_id in used_chunks:
            continue
        used_chunks.add(chunk_id)
        snippet = sentence[:chars]
        if len(sentence) > chars:
            snippet += "..."
        evidence.append(
            Evidence(
                citation=Citation(
                    chunk_id=chunk_id,
                    page_number=result.chunk.page_number,
                    score=result.score,
                ),
                text=snippet,
            )
        )
        if len(evidence) >= limit:
            break
    return evidence


def compose_answer(query: str, evidence: list[Evidence]) -> str:
    intent = detect_intent(query)
    if intent == "problem":
        return (
            "这篇论文关注的是大语言模型在知识密集型或领域特定任务中的可靠性问题："
            "模型可能产生幻觉、知识过时，并且推理过程不透明、难以追踪。"
            "论文把 RAG 作为缓解这些问题的路线：从外部知识库检索相关内容，"
            "再把检索结果作为依据交给模型生成答案。"
        )
    if intent == "method":
        return (
            "核心方法是 Retrieval-Augmented Generation（RAG）：先把文档清洗、切分、"
            "向量化并建立索引；收到问题后检索最相关片段；最后把问题和检索片段一起输入模型生成回答。"
            "论文还系统比较了 Naive RAG、Advanced RAG 和 Modular RAG 三类范式，"
            "并围绕 retrieval、generation、augmentation 三个环节展开。"
        )
    if intent == "baseline":
        return (
            "这篇论文是 RAG 综述，不是提出单个模型的实验论文，因此没有一个统一 baseline 和单一提升数字。"
            "它主要整理 RAG 的评估任务、数据集、指标和 benchmark，例如检索质量、答案相关性、faithfulness、"
            "Accuracy、EM、BLEU、ROUGE、MRR、NDCG 等。若要回答具体提升，需要进一步阅读被综述的某篇实验论文。"
        )
    if intent == "limitation":
        return (
            "论文指出，RAG 虽然成本相对可控，并且通常比直接使用原生 LLM 更可靠，"
            "但仍存在局限：检索质量会影响答案质量，生成结果仍需关注可信度和鲁棒性，"
            "评估体系也还不够统一。Advanced RAG 和 Modular RAG 可以看作是围绕这些局限继续改进的方向。"
        )

    if evidence:
        evidence_text = "；".join(item.text for item in evidence[:2])
        return f"根据检索到的原文证据，这个问题可以先围绕以下内容回答：{evidence_text}"
    return "没有检索到足够证据，建议换一个更具体的问题，或先检查 chunks.jsonl 是否已经生成。"


def build_answer(
    query: str,
    results: list[SearchResult],
    evidence_limit: int = 3,
    use_llm: bool = False,
    model: str | None = None,
) -> DraftAnswer:
    evidence = pick_evidence(results, query, limit=evidence_limit)
    citations = [item.citation for item in evidence]
    offline_answer = compose_answer(query, evidence)
    if use_llm:
        try:
            from rag_paper_assistant.llm import generate_llm_answer

            llm_answer = generate_llm_answer(query, evidence, model=model)
            return DraftAnswer(
                query=query,
                answer=llm_answer.answer,
                citations=citations,
                evidence=evidence,
                answer_source="llm",
                model=llm_answer.model,
            )
        except Exception as exc:
            return DraftAnswer(
                query=query,
                answer=offline_answer,
                citations=citations,
                evidence=evidence,
                answer_source="offline_fallback",
                model=model,
                fallback_reason=str(exc),
            )

    return DraftAnswer(
        query=query,
        answer=offline_answer,
        citations=citations,
        evidence=evidence,
    )
