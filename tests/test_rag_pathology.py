"""Tests for rag-pathology: RAG pipeline failure diagnosis."""

import json
import pytest

from rag_pathology import (
    Chunk, ChunkDiagnosis, DiagnosisStore, EpistemicType, FailureStage,
    PipelineDiagnosis, QueryDiagnosis, RAGDiagnoser, RAGQuery, Severity,
    SoilType, __version__, _cosine_bow, _jaccard, classify_epistemic_type,
)


# ─── Model Tests ─────────────────────────────────────────────────────────────


class TestChunk:
    def test_tokens(self):
        c = Chunk(content="Ghana GDP is 6.0 percent growth")
        assert "ghana" in c.tokens
        assert "gdp" in c.tokens

    def test_word_count(self):
        c = Chunk(content="one two three four")
        assert c.word_count == 4

    def test_score(self):
        c = Chunk(content="test", score=0.95)
        assert c.score == 0.95


class TestRAGQuery:
    def test_query_tokens(self):
        q = RAGQuery(query="What is Ghana's GDP?")
        assert "ghana" in q.query_tokens
        assert "gdp" in q.query_tokens

    def test_answer_tokens(self):
        q = RAGQuery(query="test", generated_answer="The answer is 42")
        assert "answer" in q.answer_tokens
        assert "42" in q.answer_tokens


class TestSoilType:
    def test_descriptions(self):
        assert "retrieval miss" in SoilType.PATH.description
        assert "grounded" in SoilType.ROCKY.description.lower() or "ground" in SoilType.ROCKY.description.lower()
        assert "noisy" in SoilType.THORNY.description.lower()
        assert "successful" in SoilType.GOOD.description.lower()


class TestQueryDiagnosis:
    def test_healthy(self):
        d = QueryDiagnosis(query="test", soil_type=SoilType.GOOD)
        assert d.is_healthy

    def test_unhealthy(self):
        d = QueryDiagnosis(query="test", soil_type=SoilType.PATH)
        assert not d.is_healthy

    def test_to_dict(self):
        d = QueryDiagnosis(
            query="What is GDP?",
            soil_type=SoilType.ROCKY,
            failure_stage=FailureStage.GENERATION,
            retrieval_relevance=0.7,
            grounding_score=0.2,
        )
        result = d.to_dict()
        assert result["soil_type"] == "rocky"
        assert result["failure_stage"] == "generation"


class TestPipelineDiagnosis:
    def test_healthy(self):
        d = PipelineDiagnosis(pipeline_name="test", overall_health=0.8)
        assert d.is_healthy

    def test_unhealthy(self):
        d = PipelineDiagnosis(pipeline_name="test", overall_health=0.3)
        assert not d.is_healthy

    def test_to_json(self):
        d = PipelineDiagnosis(pipeline_name="test")
        j = json.loads(d.to_json())
        assert j["pipeline_name"] == "test"

    def test_summary(self):
        d = PipelineDiagnosis(
            pipeline_name="my_rag",
            soil_distribution={"good": 3, "path": 1},
            overall_health=0.75,
        )
        s = d.summary()
        assert "my_rag" in s
        assert "75%" in s


# ─── Similarity Tests ────────────────────────────────────────────────────────


class TestSimilarity:
    def test_jaccard_identical(self):
        assert _jaccard({"a", "b"}, {"a", "b"}) == 1.0

    def test_jaccard_disjoint(self):
        assert _jaccard({"a"}, {"b"}) == 0.0

    def test_jaccard_empty(self):
        assert _jaccard(set(), set()) == 1.0

    def test_cosine_identical(self):
        assert _cosine_bow("hello world", "hello world") > 0.99

    def test_cosine_different(self):
        assert _cosine_bow("cat dog", "airplane rocket") < 0.1


# ─── Epistemic Classification Tests ─────────────────────────────────────────


class TestEpistemicClassification:
    def test_factual(self):
        assert classify_epistemic_type("What is Ghana's GDP?") == EpistemicType.FACTUAL

    def test_procedural(self):
        assert classify_epistemic_type("How do I register a company in Ghana?") == EpistemicType.PROCEDURAL

    def test_causal(self):
        assert classify_epistemic_type("Why does the cedi depreciate?") == EpistemicType.CAUSAL

    def test_comparative(self):
        assert classify_epistemic_type("Compare Ghana and Nigeria GDP growth") == EpistemicType.COMPARATIVE

    def test_evaluative(self):
        assert classify_epistemic_type("Is investing in Ghana worth it?") == EpistemicType.EVALUATIVE

    def test_definitional(self):
        assert classify_epistemic_type("What does GIPC mean?") == EpistemicType.DEFINITIONAL

    def test_unknown(self):
        assert classify_epistemic_type("something ambiguous here") == EpistemicType.UNKNOWN


# ─── Diagnoser Tests ─────────────────────────────────────────────────────────


class TestRAGDiagnoser:
    def test_good_soil(self):
        diagnoser = RAGDiagnoser("test")
        query = RAGQuery(
            query="What is Ghana GDP growth rate",
            retrieved_chunks=[
                Chunk("Ghana GDP growth rate is 6.0 percent in 2025", score=0.95),
                Chunk("Ghana economic growth rate was strong at 6 percent", score=0.9),
            ],
            generated_answer="Ghana GDP growth rate is 6.0 percent",
        )
        d = diagnoser.diagnose_query(query)
        assert d.soil_type == SoilType.GOOD
        assert d.is_healthy

    def test_path_soil_no_relevant_chunks(self):
        diagnoser = RAGDiagnoser("test")
        query = RAGQuery(
            query="What is Ghana GDP growth rate",
            retrieved_chunks=[
                Chunk("The weather in Tokyo is sunny today", score=0.1),
                Chunk("Recipe for chocolate cake with frosting", score=0.05),
            ],
            generated_answer="I don't know",
        )
        d = diagnoser.diagnose_query(query)
        assert d.soil_type == SoilType.PATH
        assert d.failure_stage == FailureStage.RETRIEVAL

    def test_rocky_soil_poor_grounding(self):
        diagnoser = RAGDiagnoser("test")
        query = RAGQuery(
            query="What is Ghana GDP growth rate percent",
            retrieved_chunks=[
                Chunk("Ghana GDP growth rate is 6.0 percent", score=0.95),
            ],
            generated_answer="The economy of various countries shows diverse patterns "
                             "of development across multiple sectors and industries",
        )
        d = diagnoser.diagnose_query(query)
        assert d.soil_type == SoilType.ROCKY
        assert d.failure_stage == FailureStage.GENERATION

    def test_thorny_soil_noisy_context(self):
        diagnoser = RAGDiagnoser("test", relevance_threshold=0.2, noise_threshold=0.4)
        query = RAGQuery(
            query="What is Ghana GDP growth rate percent economy",
            retrieved_chunks=[
                Chunk("Ghana GDP growth rate is 6.0 percent strong economy", score=0.9),
                Chunk("Totally random unrelated content about cooking recipes", score=0.1),
                Chunk("More irrelevant noise about sports events matches", score=0.05),
            ],
            generated_answer="Ghana GDP growth rate is 6.0 percent economy",
        )
        d = diagnoser.diagnose_query(query)
        assert d.soil_type == SoilType.THORNY
        assert d.failure_stage == FailureStage.CONTEXT_ASSEMBLY

    def test_no_chunks(self):
        diagnoser = RAGDiagnoser("test")
        query = RAGQuery(
            query="What is GDP?",
            retrieved_chunks=[],
            generated_answer="",
        )
        d = diagnoser.diagnose_query(query)
        assert d.soil_type == SoilType.PATH

    def test_pipeline_diagnosis(self):
        diagnoser = RAGDiagnoser("test_pipeline")

        # 2 good, 1 path
        diagnoser.diagnose_query(RAGQuery(
            query="What is Ghana GDP growth rate",
            retrieved_chunks=[Chunk("Ghana GDP growth rate 6 percent", score=0.9)],
            generated_answer="Ghana GDP growth rate is 6 percent",
        ))
        diagnoser.diagnose_query(RAGQuery(
            query="What is inflation rate in Ghana",
            retrieved_chunks=[Chunk("Ghana inflation rate is 3.3 percent", score=0.85)],
            generated_answer="Ghana inflation rate is 3.3 percent",
        ))
        diagnoser.diagnose_query(RAGQuery(
            query="What is the exchange rate",
            retrieved_chunks=[Chunk("Recipe for bread making", score=0.1)],
            generated_answer="I cannot determine the exchange rate",
        ))

        pipeline_d = diagnoser.pipeline_diagnosis()
        assert pipeline_d.total_queries == 3
        assert pipeline_d.soil_distribution.get("good", 0) == 2
        assert pipeline_d.soil_distribution.get("path", 0) == 1
        assert 0.5 < pipeline_d.overall_health < 0.8

    def test_reset(self):
        diagnoser = RAGDiagnoser("test")
        diagnoser.diagnose_query(RAGQuery(
            query="test",
            retrieved_chunks=[Chunk("test", score=0.9)],
            generated_answer="test",
        ))
        diagnoser.reset()
        d = diagnoser.pipeline_diagnosis()
        assert d.total_queries == 0

    def test_chunk_diagnoses_populated(self):
        diagnoser = RAGDiagnoser("test")
        query = RAGQuery(
            query="What is GDP growth",
            retrieved_chunks=[
                Chunk("GDP growth is 6 percent", score=0.9),
                Chunk("Unrelated cooking recipe", score=0.1),
            ],
            generated_answer="GDP growth is 6 percent",
        )
        d = diagnoser.diagnose_query(query)
        assert len(d.chunk_diagnoses) == 2
        assert d.chunk_diagnoses[0].relevance_score > d.chunk_diagnoses[1].relevance_score

    def test_evidence_and_recommendation_populated(self):
        diagnoser = RAGDiagnoser("test")
        query = RAGQuery(
            query="test query here",
            retrieved_chunks=[Chunk("totally unrelated stuff about cars", score=0.1)],
            generated_answer="I don't know",
        )
        d = diagnoser.diagnose_query(query)
        assert len(d.evidence) > 0
        assert len(d.recommendation) > 0

    def test_pipeline_recommendations(self):
        diagnoser = RAGDiagnoser("test")
        # All PATH failures
        for _ in range(3):
            diagnoser.diagnose_query(RAGQuery(
                query="specific question here",
                retrieved_chunks=[Chunk("random irrelevant content", score=0.1)],
                generated_answer="unknown",
            ))
        pd = diagnoser.pipeline_diagnosis()
        assert len(pd.recommendations) > 0
        assert "PATH" in pd.recommendations[0]


# ─── Store Tests ─────────────────────────────────────────────────────────────


class TestDiagnosisStore:
    def test_save_and_retrieve(self, tmp_path):
        db = tmp_path / "test.db"
        store = DiagnosisStore(db)
        d = PipelineDiagnosis(
            pipeline_name="test_pipe",
            overall_health=0.8,
            primary_failure_stage=FailureStage.RETRIEVAL,
            soil_distribution={"good": 4, "path": 1},
        )
        run_id = store.save(d)
        assert run_id >= 1
        history = store.get_history("test_pipe")
        assert len(history) == 1
        assert history[0]["health"] == 0.8
        store.close()

    def test_get_run(self, tmp_path):
        db = tmp_path / "test.db"
        store = DiagnosisStore(db)
        d = PipelineDiagnosis(pipeline_name="detail", overall_health=0.5)
        run_id = store.save(d)
        details = store.get_run(run_id)
        assert details["pipeline_name"] == "detail"
        store.close()

    def test_get_nonexistent(self, tmp_path):
        db = tmp_path / "test.db"
        store = DiagnosisStore(db)
        assert store.get_run(999) is None
        store.close()

    def test_history_all_pipelines(self, tmp_path):
        db = tmp_path / "test.db"
        store = DiagnosisStore(db)
        store.save(PipelineDiagnosis(pipeline_name="a", overall_health=0.9))
        store.save(PipelineDiagnosis(pipeline_name="b", overall_health=0.5))
        history = store.get_history()
        assert len(history) == 2
        store.close()


# ─── Version ─────────────────────────────────────────────────────────────────


def test_version():
    assert __version__ == "0.1.0"


# ─── Integration ─────────────────────────────────────────────────────────────


class TestIntegration:
    def test_full_diagnosis_with_store(self, tmp_path):
        diagnoser = RAGDiagnoser("production_rag")

        queries = [
            RAGQuery(
                query="What is Ghana GDP growth rate",
                retrieved_chunks=[
                    Chunk("Ghana GDP growth rate is 6.0 percent in 2025", score=0.95),
                ],
                generated_answer="Ghana GDP growth rate is 6.0 percent",
            ),
            RAGQuery(
                query="How do I register a company in Ghana",
                retrieved_chunks=[
                    Chunk("To register a company in Ghana you need to go to RGD", score=0.85),
                ],
                generated_answer="To register a company in Ghana go to RGD",
            ),
            RAGQuery(
                query="What is the exchange rate",
                retrieved_chunks=[
                    Chunk("Random news about football matches today", score=0.1),
                ],
                generated_answer="I cannot determine the current exchange rate",
            ),
        ]

        for q in queries:
            diagnoser.diagnose_query(q)

        pd = diagnoser.pipeline_diagnosis()
        assert pd.total_queries == 3
        assert pd.overall_health > 0.5

        db = tmp_path / "integration.db"
        store = DiagnosisStore(db)
        run_id = store.save(pd)
        retrieved = store.get_run(run_id)
        assert retrieved["pipeline_name"] == "production_rag"
        store.close()
