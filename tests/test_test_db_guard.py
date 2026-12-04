"""Unit tests for the TEST_DATABASE_URL isolation guard (no DB connections)."""

import pytest
from conftest import normalize_neon_host, validate_test_database_url


def test_normalize_neon_host_strips_pooler_from_first_label() -> None:
    assert (
        normalize_neon_host("ep-abc-123-pooler.us-east-2.aws.neon.tech")
        == "ep-abc-123.us-east-2.aws.neon.tech"
    )
    assert (
        normalize_neon_host("ep-abc-123.us-east-2.aws.neon.tech")
        == "ep-abc-123.us-east-2.aws.neon.tech"
    )


def test_guard_rejects_pooled_and_direct_hosts_of_same_neon_branch() -> None:
    prod_pooled = "postgresql+psycopg://u:p@ep-prod-123-pooler.us-east-2.aws.neon.tech/neondb"
    prod_direct_as_test = "postgresql+psycopg://u:p@ep-prod-123.us-east-2.aws.neon.tech/neondb"

    with pytest.raises(RuntimeError, match="same_endpoint_as_database_url") as exc_info:
        validate_test_database_url(
            test_url=prod_direct_as_test,
            database_url=prod_pooled,
        )
    assert "ep-prod-123" not in str(exc_info.value)
    assert "u:p" not in str(exc_info.value)


def test_guard_accepts_different_branch_host_with_same_neondb_name() -> None:
    prod_pooled = "postgresql+psycopg://u:p@ep-prod-123-pooler.us-east-2.aws.neon.tech/neondb"
    test_branch = "postgresql+psycopg://u:p@ep-test-999-pooler.us-east-2.aws.neon.tech/neondb"

    result = validate_test_database_url(
        test_url=test_branch,
        database_url=prod_pooled,
    )
    assert result == test_branch


def test_guard_accepts_same_host_when_database_name_contains_test() -> None:
    prod_url = "postgresql+psycopg://u:p@localhost:5432/fitflow"
    test_url = "postgresql+psycopg://u:p@localhost:5432/fitflow_test"

    assert validate_test_database_url(test_url=test_url, database_url=prod_url) == test_url


def test_guard_rejects_missing_test_database_url() -> None:
    with pytest.raises(RuntimeError, match="missing_test_database_url"):
        validate_test_database_url(
            test_url=None,
            database_url="postgresql+psycopg://u:p@localhost:5432/fitflow",
        )


def test_guard_rejects_invalid_scheme() -> None:
    with pytest.raises(RuntimeError, match="invalid_scheme"):
        validate_test_database_url(
            test_url="postgresql://u:p@localhost:5432/fitflow_test",
            database_url="postgresql+psycopg://u:p@localhost:5432/fitflow",
        )


def test_guard_rejects_same_endpoint_as_direct_database_url() -> None:
    prod_pooled = "postgresql+psycopg://u:p@ep-prod-123-pooler.us-east-2.aws.neon.tech/neondb"
    prod_direct = "postgresql+psycopg://u:p@ep-prod-123.us-east-2.aws.neon.tech/neondb"
    test_same_branch = (
        "postgresql+psycopg://u:p@ep-prod-123-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require"
    )

    with pytest.raises(RuntimeError, match="same_endpoint_as_"):
        validate_test_database_url(
            test_url=test_same_branch,
            database_url=prod_pooled,
            direct_database_url=prod_direct,
        )
