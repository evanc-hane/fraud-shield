# Security Policy

## Reporting

Please report suspected vulnerabilities privately to
[evan.cui1022@gmail.com](mailto:evan.cui1022@gmail.com). Do not open a public issue with
exploit details or sensitive data.

## Supported version

This portfolio project supports the latest commit on `main`. It is not approved for real
payment traffic or financial decisions.

## Security assumptions

- Joblib/pickle artifacts can execute code and must come from a trusted, signed registry.
- The API must sit behind TLS, authentication, authorization, payload limits, and rate
  limiting before deployment.
- Transaction IDs, predictions, and delayed outcomes are sensitive even though raw
  features and user IDs are excluded from the audit database.
- Production storage requires encryption, backup, retention, deletion, and access-audit
  controls.
- Automated block decisions require fairness, legal, human-review, and appeal processes.
