class KGValidationError(ValueError):
    """A crawler value or serialized artifact violates the public contract."""


class ProbeTransportError(RuntimeError):
    """The model backend could not complete a request."""


class ProbeParseError(ValueError):
    """A model response violates the strict JSON contract."""


class ManifestMismatchError(RuntimeError):
    """An output directory belongs to a different crawl configuration."""
