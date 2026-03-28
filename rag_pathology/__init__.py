"""
rag-pathology: Diagnose what's wrong with your RAG pipeline, not just score it.

RAGAS gives you a number. rag-pathology tells you WHY your RAG is failing:
- Epistemic mismatch (retrieved facts when user asked for procedures)
- Retrieval relevance decay (chunks drift from query intent)
- Context poisoning (one bad chunk corrupts the generation)
- Four Soils classification: PATH / ROCKY / THORNY / GOOD for every query
- Joint-by-joint failure isolation across retrieval → rerank → generation

Framework-agnostic. Zero hard dependencies.
"""

from __future__ import annotations

__version__ = "0.1.0"

import enum
import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional


# ─── Enums ───────────────────────────────────────────────────────────────────


class SoilType(str, enum.Enum):
    """Four Soils classification (Mark 4:3-8)."""
    PATH = "path"          # Query never reached relevant chunks (total retrieval miss)
    ROCKY = "rocky"        # Retrieved relevant chunks but generation failed to use them
    THORNY = "thorny"      # Good retrieval + generation, but context noise corrupted output
    GOOD = "good"          # Successful end-to-end RAG

    @property
    def description(self) -> str:
        return {
            "path": "Total retrieval miss — relevant information exists but was not retrieved",
            "rocky": "Retrieved relevant chunks but generation failed to ground in them",
            "thorny": "Good retrieval but noisy/contradictory context corrupted generation",
            "good": "Successful RAG — relevant retrieval, faithful generation",
        }[self.value]


class FailureStage(str, enum.Enum):
    """Where in the pipeline the failure occurred."""
    RETRIEVAL = "retrieval"
    RERANKING = "reranking"
    CONTEXT_ASSEMBLY = "context_assembly"
    GENERATION = "generation"
    NONE = "none"  # No failure


class EpistemicType(str, enum.Enum):
    """Type of knowledge in a query or chunk."""
    FACTUAL = "factual"          # "What is X?"
    PROCEDURAL = "procedural"    # "How do I X?"
    CAUSAL = "causal"            # "Why does X?"
    COMPARATIVE = "comparative"  # "How does X compare to Y?"
    EVALUATIVE = "evaluative"    # "Is X good/bad?"
    DEFINITIONAL = "definitional"  # "What does X mean?"
    UNKNOWN = "unknown"


class Severity(str, enum.Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


# ─── Data Models ─────────────────────────────────────────────────────────────


@dataclass
class Chunk:
    """A retrieved chunk from the RAG pipeline."""
    content: str
    score: float = 0.0
    source: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def tokens(self) -> set[str]:
        return set(re.findall(r'\w+', self.content.lower()))

    @property
    def word_count(self) -> int:
        return len(self.content.split())


@dataclass
class RAGQuery:
    """A single RAG query with its pipeline artifacts."""
    query: str
    retrieved_chunks: list[Chunk] = field(default_factory=list)
    generated_answer: str = ""
    reference_answer: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    @property
    def query_tokens(self) -> set[str]:
        return set(re.findall(r'\w+', self.query.lower()))

    @property
    def answer_tokens(self) -> set[str]:
        return set(re.findall(r'\w+', self.generated_answer.lower()))


@dataclass
class ChunkDiagnosis:
    """Diagnosis of a single retrieved chunk."""
    chunk_index: int
    relevance_score: float = 0.0
    epistemic_match: bool = True
    is_noisy: bool = False
    is_contradictory: bool = False
    diagnosis: str = ""

    def to_dict(self) -> dict:
        return {
            "chunk_index": self.chunk_index,
            "relevance_score": round(self.relevance_score, 3),
            "epistemic_match": self.epistemic_match,
            "is_noisy": self.is_noisy,
            "is_contradictory": self.is_contradictory,
            "diagnosis": self.diagnosis,
        }


@dataclass
class QueryDiagnosis:
    """Full diagnosis of a single RAG query."""
    query: str
    soil_type: SoilType = SoilType.GOOD
    failure_stage: FailureStage = FailureStage.NONE
    severity: Severity = Severity.INFO
    query_epistemic_type: EpistemicType = EpistemicType.UNKNOWN
    retrieval_relevance: float = 0.0
    grounding_score: float = 0.0
    context_noise_ratio: float = 0.0
    chunk_diagnoses: list[ChunkDiagnosis] = field(default_factory=list)
    evidence: str = ""
    recommendation: str = ""

    @property
    def is_healthy(self) -> bool:
        return self.soil_type == SoilType.GOOD

    def to_dict(self) -> dict:
        return {
            "query": self.query[:100],
            "soil_type": self.soil_type.value,
            "soil_description": self.soil_type.description,
            "failure_stage": self.failure_stage.value,
            "severity": self.severity.value,
            "query_epistemic_type": self.query_epistemic_type.value,
            "retrieval_relevance": round(self.retrieval_relevance, 3),
            "grounding_score": round(self.grounding_score, 3),
            "context_noise_ratio": round(self.context_noise_ratio, 3),
            "chunk_diagnoses": [c.to_dict() for c in self.chunk_diagnoses],
            "evidence": self.evidence,
            "recommendation": self.recommendation,
        }


@dataclass
class PipelineDiagnosis:
    """Diagnosis of the full RAG pipeline across multiple queries."""
    pipeline_name: str
    query_diagnoses: list[QueryDiagnosis] = field(default_factory=list)
    soil_distribution: dict[str, int] = field(default_factory=dict)
    primary_failure_stage: FailureStage = FailureStage.NONE
    overall_health: float = 1.0
    recommendations: list[str] = field(default_factory=list)

    @property
    def is_healthy(self) -> bool:
        return self.overall_health >= 0.7

    @property
    def total_queries(self) -> int:
        return len(self.query_diagnoses)

    def to_dict(self) -> dict:
        return {
            "pipeline_name": self.pipeline_name,
            "total_queries": self.total_queries,
            "overall_health": round(self.overall_health, 3),
            "soil_distribution": self.soil_distribution,
            "primary_failure_stage": self.primary_failure_stage.value,
            "recommendations": self.recommendations,
            "queries": [q.to_dict() for q in self.query_diagnoses],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def summary(self) -> str:
        lines = [
            f"RAG Pipeline: {self.pipeline_name}",
            f"Health: {self.overall_health:.0%}",
            f"Queries: {self.total_queries}",
            f"Soil Distribution:",
        ]
        for soil, count in sorted(self.soil_distribution.items()):
            pct = count / max(self.total_queries, 1) * 100
            lines.append(f"  {soil}: {count} ({pct:.0f}%)")
        if self.primary_failure_stage != FailureStage.NONE:
            lines.append(f"Primary failure: {self.primary_failure_stage.value}")
        if self.recommendations:
            lines.append("Recommendations:")
            for r in self.recommendations[:3]:
                lines.append(f"  - {r}")
        return "\n".join(lines)


# ─── Similarity & Analysis ───────────────────────────────────────────────────


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _cosine_bow(a: str, b: str) -> float:
    words_a = re.findall(r'\w+', a.lower())
    words_b = re.findall(r'\w+', b.lower())
    if not words_a or not words_b:
        return 0.0
    ca, cb = Counter(words_a), Counter(words_b)
    all_w = set(ca) | set(cb)
    dot = sum(ca.get(w, 0) * cb.get(w, 0) for w in all_w)
    ma = math.sqrt(sum(v * v for v in ca.values()))
    mb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (ma * mb) if ma and mb else 0.0


def classify_epistemic_type(text: str) -> EpistemicType:
    """Classify the epistemic type of a query or chunk."""
    lower = text.lower().strip()

    if re.match(r'^(how (do|can|to|should)|steps to|guide|instructions|process)', lower):
        return EpistemicType.PROCEDURAL
    if re.match(r'^(why|what causes|what leads|reason)', lower):
        return EpistemicType.CAUSAL
    if re.match(r'^(compare|difference|versus|vs|how does .+ compare)', lower):
        return EpistemicType.COMPARATIVE
    if re.match(r'^(is .+ (good|bad|worth|better|worse)|should i|evaluate|assess)', lower):
        return EpistemicType.EVALUATIVE
    if re.match(r'^(what (is|are|does) .+ mean|define|definition)', lower):
        return EpistemicType.DEFINITIONAL
    if re.match(r'^(what|who|when|where|which|how (much|many|long|far))', lower):
        return EpistemicType.FACTUAL

    return EpistemicType.UNKNOWN


# ─── Diagnoser ───────────────────────────────────────────────────────────────


class RAGDiagnoser:
    """
    Diagnoses RAG pipeline failures by type and location.

    Usage:
        diagnoser = RAGDiagnoser("my_pipeline")
        query = RAGQuery(
            query="What is Ghana's GDP?",
            retrieved_chunks=[Chunk("Ghana GDP is 6.0%", score=0.9)],
            generated_answer="Ghana's GDP growth is 6.0%.",
        )
        diagnosis = diagnoser.diagnose_query(query)
        print(diagnosis.soil_type)  # SoilType.GOOD
    """

    def __init__(
        self,
        pipeline_name: str = "default",
        relevance_threshold: float = 0.3,
        grounding_threshold: float = 0.3,
        noise_threshold: float = 0.5,
    ):
        self.pipeline_name = pipeline_name
        self.relevance_threshold = relevance_threshold
        self.grounding_threshold = grounding_threshold
        self.noise_threshold = noise_threshold
        self._diagnoses: list[QueryDiagnosis] = []

    def diagnose_query(self, query: RAGQuery) -> QueryDiagnosis:
        """Diagnose a single RAG query."""
        q_type = classify_epistemic_type(query.query)

        # 1. Chunk-level diagnosis
        chunk_diags = []
        relevance_scores = []

        for idx, chunk in enumerate(query.retrieved_chunks):
            rel = _jaccard(query.query_tokens, chunk.tokens)
            relevance_scores.append(rel)

            chunk_etype = classify_epistemic_type(chunk.content)
            ep_match = (q_type == EpistemicType.UNKNOWN or
                        chunk_etype == EpistemicType.UNKNOWN or
                        q_type == chunk_etype)

            chunk_diags.append(ChunkDiagnosis(
                chunk_index=idx,
                relevance_score=rel,
                epistemic_match=ep_match,
                diagnosis=f"relevance={rel:.2f}, epistemic={'match' if ep_match else 'MISMATCH'}",
            ))

        # 2. Aggregate retrieval relevance
        avg_relevance = (sum(relevance_scores) / len(relevance_scores)
                         if relevance_scores else 0.0)

        # 3. Grounding score (how much of the answer comes from chunks)
        if query.retrieved_chunks and query.generated_answer:
            all_chunk_tokens = set()
            for c in query.retrieved_chunks:
                all_chunk_tokens.update(c.tokens)
            answer_tokens = query.answer_tokens
            if answer_tokens:
                grounding = len(answer_tokens & all_chunk_tokens) / len(answer_tokens)
            else:
                grounding = 0.0
        else:
            grounding = 0.0

        # 4. Context noise ratio
        if query.retrieved_chunks:
            noisy_chunks = sum(1 for cd in chunk_diags
                               if cd.relevance_score < self.relevance_threshold)
            noise_ratio = noisy_chunks / len(query.retrieved_chunks)
        else:
            noise_ratio = 1.0

        # 5. Four Soils Classification
        soil, stage, severity = self._classify_soil(
            avg_relevance, grounding, noise_ratio
        )

        # 6. Evidence and recommendations
        evidence, recommendation = self._generate_evidence(
            soil, avg_relevance, grounding, noise_ratio, chunk_diags
        )

        diagnosis = QueryDiagnosis(
            query=query.query,
            soil_type=soil,
            failure_stage=stage,
            severity=severity,
            query_epistemic_type=q_type,
            retrieval_relevance=avg_relevance,
            grounding_score=grounding,
            context_noise_ratio=noise_ratio,
            chunk_diagnoses=chunk_diags,
            evidence=evidence,
            recommendation=recommendation,
        )

        self._diagnoses.append(diagnosis)
        return diagnosis

    def _classify_soil(
        self, relevance: float, grounding: float, noise: float
    ) -> tuple[SoilType, FailureStage, Severity]:
        """Four Soils classification."""
        if relevance < self.relevance_threshold:
            return SoilType.PATH, FailureStage.RETRIEVAL, Severity.CRITICAL

        if grounding < self.grounding_threshold:
            return SoilType.ROCKY, FailureStage.GENERATION, Severity.WARNING

        if noise > self.noise_threshold:
            return SoilType.THORNY, FailureStage.CONTEXT_ASSEMBLY, Severity.WARNING

        return SoilType.GOOD, FailureStage.NONE, Severity.INFO

    def _generate_evidence(
        self, soil: SoilType, relevance: float, grounding: float,
        noise: float, chunk_diags: list[ChunkDiagnosis]
    ) -> tuple[str, str]:
        """Generate human-readable evidence and recommendation."""
        ep_mismatches = sum(1 for cd in chunk_diags if not cd.epistemic_match)

        if soil == SoilType.PATH:
            evidence = (f"Retrieval relevance {relevance:.2f} below threshold "
                        f"{self.relevance_threshold}. Chunks do not match query.")
            rec = ("Improve retrieval: try different embedding model, adjust chunk size, "
                   "or add query expansion.")
        elif soil == SoilType.ROCKY:
            evidence = (f"Retrieval OK (relevance={relevance:.2f}) but generation "
                        f"poorly grounded (grounding={grounding:.2f}). Answer ignores "
                        f"retrieved context.")
            rec = ("Fix generation: strengthen grounding prompt, add citation "
                   "requirements, or reduce temperature.")
        elif soil == SoilType.THORNY:
            evidence = (f"Retrieval and generation OK, but context noise ratio "
                        f"{noise:.2f} exceeds {self.noise_threshold}. "
                        f"Too many irrelevant chunks diluting signal.")
            rec = ("Clean context: add reranking stage, reduce top-k, or filter "
                   "low-relevance chunks before generation.")
        else:
            evidence = (f"Healthy RAG: relevance={relevance:.2f}, "
                        f"grounding={grounding:.2f}, noise={noise:.2f}")
            rec = "No action needed."

        if ep_mismatches > 0:
            evidence += (f" Also: {ep_mismatches} chunk(s) have epistemic type "
                         f"mismatch with query.")

        return evidence, rec

    def pipeline_diagnosis(self) -> PipelineDiagnosis:
        """Generate full pipeline diagnosis across all diagnosed queries."""
        if not self._diagnoses:
            return PipelineDiagnosis(pipeline_name=self.pipeline_name)

        # Soil distribution
        soil_dist: dict[str, int] = {}
        for d in self._diagnoses:
            soil_dist[d.soil_type.value] = soil_dist.get(d.soil_type.value, 0) + 1

        # Overall health = % of GOOD queries
        good_count = soil_dist.get("good", 0)
        health = good_count / len(self._diagnoses)

        # Primary failure stage
        stage_counts: dict[str, int] = {}
        for d in self._diagnoses:
            if d.failure_stage != FailureStage.NONE:
                stage_counts[d.failure_stage.value] = (
                    stage_counts.get(d.failure_stage.value, 0) + 1
                )

        primary_stage = FailureStage.NONE
        if stage_counts:
            primary_stage = FailureStage(
                max(stage_counts, key=stage_counts.get)
            )

        # Recommendations
        recs = []
        if soil_dist.get("path", 0) > 0:
            pct = soil_dist["path"] / len(self._diagnoses) * 100
            recs.append(f"{pct:.0f}% of queries are PATH (total retrieval miss). "
                        f"Embedding model or chunking strategy needs work.")
        if soil_dist.get("rocky", 0) > 0:
            pct = soil_dist["rocky"] / len(self._diagnoses) * 100
            recs.append(f"{pct:.0f}% of queries are ROCKY (poor grounding). "
                        f"Generation prompt needs stronger context anchoring.")
        if soil_dist.get("thorny", 0) > 0:
            pct = soil_dist["thorny"] / len(self._diagnoses) * 100
            recs.append(f"{pct:.0f}% of queries are THORNY (context noise). "
                        f"Add reranking or reduce top-k.")

        return PipelineDiagnosis(
            pipeline_name=self.pipeline_name,
            query_diagnoses=list(self._diagnoses),
            soil_distribution=soil_dist,
            primary_failure_stage=primary_stage,
            overall_health=health,
            recommendations=recs,
        )

    def reset(self):
        """Reset diagnoser for new run."""
        self._diagnoses.clear()


# ─── Store ───────────────────────────────────────────────────────────────────


class DiagnosisStore:
    """SQLite store for pipeline diagnosis history."""

    def __init__(self, db_path: str | Path = "rag_pathology.db"):
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._ensure_tables()

    def _ensure_tables(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS diagnosis_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pipeline_name TEXT NOT NULL,
                total_queries INTEGER NOT NULL,
                overall_health REAL NOT NULL,
                primary_failure TEXT NOT NULL,
                soil_distribution TEXT NOT NULL,
                diagnosis_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._conn.commit()

    def save(self, diagnosis: PipelineDiagnosis) -> int:
        cur = self._conn.execute(
            """INSERT INTO diagnosis_runs
               (pipeline_name, total_queries, overall_health, primary_failure,
                soil_distribution, diagnosis_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                diagnosis.pipeline_name,
                diagnosis.total_queries,
                diagnosis.overall_health,
                diagnosis.primary_failure_stage.value,
                json.dumps(diagnosis.soil_distribution),
                diagnosis.to_json(),
            ),
        )
        self._conn.commit()
        return cur.lastrowid

    def get_history(self, pipeline_name: str = "", limit: int = 10) -> list[dict]:
        if pipeline_name:
            cur = self._conn.execute(
                """SELECT id, pipeline_name, total_queries, overall_health,
                          primary_failure, soil_distribution, created_at
                   FROM diagnosis_runs WHERE pipeline_name = ?
                   ORDER BY created_at DESC LIMIT ?""",
                (pipeline_name, limit),
            )
        else:
            cur = self._conn.execute(
                """SELECT id, pipeline_name, total_queries, overall_health,
                          primary_failure, soil_distribution, created_at
                   FROM diagnosis_runs ORDER BY created_at DESC LIMIT ?""",
                (limit,),
            )
        return [
            {
                "id": row[0], "pipeline": row[1], "queries": row[2],
                "health": row[3], "failure": row[4],
                "soils": json.loads(row[5]), "created_at": row[6],
            }
            for row in cur.fetchall()
        ]

    def get_run(self, run_id: int) -> Optional[dict]:
        cur = self._conn.execute(
            "SELECT diagnosis_json FROM diagnosis_runs WHERE id = ?", (run_id,)
        )
        row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def close(self):
        self._conn.close()


# ─── CLI ─────────────────────────────────────────────────────────────────────


def _cli_main():
    import sys

    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("rag-pathology: Diagnose RAG pipeline failures by type and location")
        print()
        print("Usage:")
        print("  rag-pathology version              — Show version")
        print("  rag-pathology history [pipeline]    — Show recent diagnosis runs")
        print("  rag-pathology show <run_id>         — Show diagnosis details")
        print()
        print("Python API:")
        print("  from rag_pathology import RAGDiagnoser, RAGQuery, Chunk")
        sys.exit(0)

    cmd = sys.argv[1]

    if cmd == "version":
        print(f"rag-pathology {__version__}")
    elif cmd == "history":
        store = DiagnosisStore()
        pipeline = sys.argv[2] if len(sys.argv) > 2 else ""
        for h in store.get_history(pipeline):
            health = f"{h['health']:.0%}"
            print(f"  #{h['id']} {h['pipeline']} health={health} "
                  f"failure={h['failure']} queries={h['queries']} "
                  f"@ {h['created_at']}")
        store.close()
    elif cmd == "show":
        if len(sys.argv) < 3:
            print("Usage: rag-pathology show <run_id>")
            sys.exit(1)
        store = DiagnosisStore()
        run = store.get_run(int(sys.argv[2]))
        print(json.dumps(run, indent=2) if run else f"Run #{sys.argv[2]} not found.")
        store.close()
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)
