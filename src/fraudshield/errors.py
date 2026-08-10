class DomainError(Exception):
    status_code = 500
    error_code = "internal_error"
    title = "Internal server error"

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class ModelUnavailableError(DomainError):
    status_code = 503
    error_code = "model_unavailable"
    title = "Model unavailable"


class AuditUnavailableError(DomainError):
    status_code = 503
    error_code = "audit_store_unavailable"
    title = "Audit store unavailable"


class TransactionNotFoundError(DomainError):
    status_code = 404
    error_code = "transaction_not_found"
    title = "Transaction not found"


class IdempotencyConflictError(DomainError):
    status_code = 409
    error_code = "idempotency_conflict"
    title = "Idempotency conflict"

    def __init__(self, transaction_id: str) -> None:
        super().__init__(
            f"Transaction {transaction_id!r} was already scored with a different "
            "payload or model version"
        )
        self.transaction_id = transaction_id
