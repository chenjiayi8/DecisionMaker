from decision_memory.models import QueryOption
from decision_memory.rewrite import rewrite_query


def test_explicit_option_terms_and_inferred_terms_remain_separate():
    rewrite = rewrite_query(
        "Which storage should we use for local evidence-backed decisions?",
        [
            QueryOption(option_id="sqlite", label="SQLite", features=["sqlite", "local"]),
            QueryOption(option_id="postgres", label="Postgres", features=["postgres", "server"]),
        ],
    )
    assert rewrite.explicit_terms == ["sqlite", "local", "postgres", "server"]
    assert "storage" in rewrite.inferred_terms
    assert "sqlite" not in rewrite.inferred_terms
