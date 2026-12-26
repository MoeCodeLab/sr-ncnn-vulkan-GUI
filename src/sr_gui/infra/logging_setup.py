"""Rotating log configuration with proxy credential redaction."""

from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

DEFAULT_LOG_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_LOG_BACKUP_COUNT = 5

_PROXY_CRED_PATTERN = re.compile(
    r"((?:https?|socks5h?|socks4)://)([^:/\s@]+):([^@\s/]+)@",
    re.IGNORECASE,
)


def redact_proxy_credentials(text: str) -> str:
    """Mask ``user:password`` credentials inside proxy URLs."""
    return _PROXY_CRED_PATTERN.sub(r"\1***:***@", text)


class ProxyCredentialRedactionFilter(logging.Filter):
    """Logging filter that strips credentials from formatted log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact credentials in ``record.msg`` and formatted arguments."""
        try:
            formatted = record.getMessage()
        except Exception:
            formatted = str(record.msg)
        redacted = redact_proxy_credentials(formatted)
        if redacted != formatted:
            record.msg = redacted
            record.args = ()
        return True


def setup_logging(
    logs_dir: Path,
    *,
    level: int = logging.INFO,
    max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
    logger_name: str = "sr_gui",
) -> logging.Logger:
    """Configure a UTF-8 rotating file logger with credential redaction."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "sr_gui.log"

    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    resolved_target = log_path.resolve()
    for existing in list(logger.handlers):
        if isinstance(existing, RotatingFileHandler):
            if Path(existing.baseFilename).resolve() == resolved_target:
                return logger
        existing.close()
        logger.removeHandler(existing)

    handler = RotatingFileHandler(
        log_path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    handler.addFilter(ProxyCredentialRedactionFilter())
    logger.addHandler(handler)
    return logger
