from fastapi.testclient import TestClient

from fraudshield.api import create_app


def test_openapi_contract_contains_versioned_routes_and_problem_details(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib", tmp_path / "audit.db")) as client:
        document = client.get("/openapi.json").json()

    expected_paths = {
        "/health",
        "/live",
        "/v1/model",
        "/v1/score",
        "/v1/score/batch",
        "/v1/outcomes",
        "/v1/monitoring/drift",
        "/v1/monitoring/performance",
    }
    assert expected_paths <= set(document["paths"])
    assert "ProblemDetail" in document["components"]["schemas"]
    assert "409" in document["paths"]["/v1/score"]["post"]["responses"]
    assert document["info"]["version"] == "0.3.0"

    operation_ids = [
        operation["operationId"]
        for methods in document["paths"].values()
        for operation in methods.values()
        if isinstance(operation, dict) and "operationId" in operation
    ]
    assert len(operation_ids) == len(set(operation_ids))
