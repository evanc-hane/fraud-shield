# Contributing

## Development workflow

Use Python 3.11 or 3.12 and create an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
make check
```

Keep pull requests focused. Add tests for behavior changes, update the OpenAPI contract
test for intentional API changes, and regenerate `reports/evaluation.json` only when the
training pipeline or benchmark data changes.

## Definition of done

- Ruff lint and formatting pass.
- Mypy passes for the serving and persistence boundary.
- Tests maintain at least 85% package coverage on Python 3.11 and 3.12.
- The wheel builds and installs in a clean environment.
- Database changes include a forward migration and migration test.
- Public contract or operational changes are documented.

Never commit raw payment data, model artifacts from untrusted sources, credentials, or
the local SQLite audit database.
