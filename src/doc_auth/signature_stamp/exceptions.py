class SignatureStampError(Exception):
    """İmza və mühür modulu üçün təməl xəta sinfi."""


class SignatureNotFoundError(SignatureStampError):
    """Sənəddə imza tapılmadıqda yaranan xəta."""


class StampAnalysisError(SignatureStampError):
    """Mühür analizi zamanı xəta baş verdikdə."""
