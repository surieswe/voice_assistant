class VoiceAgenticRAGError(Exception):
    """Base exception for the application."""


class ConfigurationError(VoiceAgenticRAGError):
    """Raised when application configuration is invalid."""


class DocumentProcessingError(VoiceAgenticRAGError):
    """Raised when document processing fails."""


class RetrievalError(VoiceAgenticRAGError):
    """Raised when retrieval fails."""


class LLMError(VoiceAgenticRAGError):
    """Raised when LLM inference fails."""


class AgentError(VoiceAgenticRAGError):
    """Raised when agent execution fails."""


class EvaluationError(VoiceAgenticRAGError):
    """Raised when evaluation fails."""


class VoiceProcessingError(VoiceAgenticRAGError):
    """Raised when speech processing fails."""
