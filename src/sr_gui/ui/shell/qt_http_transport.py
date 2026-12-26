"""``HttpTransport`` implementation built on ``PySide6.QtNetwork``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from urllib.parse import unquote, urlparse

from PySide6.QtCore import QEventLoop, QTimer, QUrl
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkReply, QNetworkRequest

from sr_gui.core.config_store import ConfigStore, ProxyMode
from sr_gui.domain.models import HttpDownloadResponse, HttpResponse


def build_qt_proxy(proxy_mode: ProxyMode, proxy_url: str) -> QNetworkProxy:
    """Construct a ``QNetworkProxy`` from application proxy settings."""
    if proxy_mode == "none":
        return QNetworkProxy(QNetworkProxy.ProxyType.NoProxy)
    if proxy_mode == "system":
        return QNetworkProxy(QNetworkProxy.ProxyType.DefaultProxy)

    raw_url = proxy_url.strip()
    if not raw_url:
        return QNetworkProxy(QNetworkProxy.ProxyType.DefaultProxy)

    if "://" not in raw_url:
        default_scheme = "socks5" if proxy_mode == "socks5" else "http"
        raw_url = f"{default_scheme}://{raw_url}"

    parsed = urlparse(raw_url)
    host = parsed.hostname or ""
    if not host:
        return QNetworkProxy(QNetworkProxy.ProxyType.DefaultProxy)

    default_port = 1080 if proxy_mode == "socks5" else 8080
    port = parsed.port if parsed.port is not None else default_port
    proxy_type = (
        QNetworkProxy.ProxyType.Socks5Proxy
        if proxy_mode == "socks5"
        else QNetworkProxy.ProxyType.HttpProxy
    )
    proxy = QNetworkProxy(proxy_type, host, port)
    if parsed.username:
        proxy.setUser(unquote(parsed.username))
    if parsed.password:
        proxy.setPassword(unquote(parsed.password))
    return proxy


class QtHttpTransport:
    """``HttpTransport`` adapter using ``QNetworkAccessManager`` with proxy support."""

    def __init__(self, config_store: ConfigStore) -> None:
        self._config_store = config_store

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_s: float = 10.0,
    ) -> HttpResponse:
        """Perform an HTTP GET request respecting configured proxy and timeout."""
        settings = self._config_store.get_settings()
        manager = QNetworkAccessManager()
        manager.setProxy(build_qt_proxy(settings.proxy_mode, settings.proxy_url))

        request = QNetworkRequest(QUrl(url))
        request.setAttribute(
            QNetworkRequest.Attribute.RedirectPolicyAttribute,
            QNetworkRequest.RedirectPolicy.NoLessSafeRedirectPolicy,
        )
        if headers:
            for key, val in headers.items():
                request.setRawHeader(key.encode("utf-8"), val.encode("utf-8"))

        reply = manager.get(request)
        loop = QEventLoop()
        timed_out = False

        timer = QTimer()
        timer.setSingleShot(True)

        def _on_timeout() -> None:
            nonlocal timed_out
            timed_out = True
            reply.abort()
            loop.quit()

        timer.timeout.connect(_on_timeout)
        reply.finished.connect(loop.quit)
        timer.start(max(100, int(timeout_s * 1000.0)))
        loop.exec()
        timer.stop()

        try:
            if timed_out:
                return HttpResponse(
                    status_code=0, error=f"Request timed out after {timeout_s:.1f}s"
                )

            status_attr = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
            status_code = int(status_attr) if status_attr is not None else 0
            body = bytes(reply.readAll().data())
            resp_headers: dict[str, str] = {}
            for raw_name in reply.rawHeaderList():
                name_str = bytes(raw_name.data()).decode("latin-1")
                val_str = bytes(reply.rawHeader(name_str).data()).decode("latin-1")
                resp_headers[name_str] = val_str

            err_msg = ""
            if reply.error() != QNetworkReply.NetworkError.NoError and status_code < 400:
                err_msg = reply.errorString()

            return HttpResponse(
                status_code=status_code,
                body=body,
                headers=resp_headers,
                error=err_msg,
            )
        finally:
            reply.deleteLater()

    def download_file(
        self,
        url: str,
        dest_path: Path,
        *,
        headers: dict[str, str] | None = None,
        timeout_s: float = 30.0,
        on_progress: Callable[[int, int], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> HttpDownloadResponse:
        """Stream an HTTP GET response to ``dest_path`` with stall timeout and cancel."""
        if is_cancelled is not None and is_cancelled():
            return HttpDownloadResponse(status_code=0, cancelled=True)

        settings = self._config_store.get_settings()
        manager = QNetworkAccessManager()
        manager.setProxy(build_qt_proxy(settings.proxy_mode, settings.proxy_url))

        request = QNetworkRequest(QUrl(url))
        request.setAttribute(
            QNetworkRequest.Attribute.RedirectPolicyAttribute,
            QNetworkRequest.RedirectPolicy.NoLessSafeRedirectPolicy,
        )
        if headers:
            for key, val in headers.items():
                request.setRawHeader(key.encode("utf-8"), val.encode("utf-8"))

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        reply = manager.get(request)
        loop = QEventLoop()

        timed_out = False
        cancelled = False
        io_error = ""
        bytes_written = 0
        expected_total = 0
        stall_ms = max(500, int(timeout_s * 1000.0))

        stall_timer = QTimer()
        stall_timer.setSingleShot(True)

        cancel_timer = QTimer()
        cancel_timer.setInterval(100)

        fh = dest_path.open("wb")

        def _abort_with_cancel() -> None:
            nonlocal cancelled
            if not cancelled:
                cancelled = True
                reply.abort()
                loop.quit()

        def _on_timeout() -> None:
            nonlocal timed_out
            timed_out = True
            reply.abort()
            loop.quit()

        def _on_cancel_poll() -> None:
            if is_cancelled is not None and is_cancelled():
                _abort_with_cancel()

        def _on_ready_read() -> None:
            nonlocal bytes_written, io_error
            if is_cancelled is not None and is_cancelled():
                _abort_with_cancel()
                return
            stall_timer.start(stall_ms)
            chunk = bytes(reply.readAll().data())
            if not chunk:
                return
            try:
                fh.write(chunk)
            except OSError as exc:
                io_error = f"Disk write failed: {exc}"
                reply.abort()
                loop.quit()
                return
            bytes_written += len(chunk)
            if on_progress is not None:
                on_progress(bytes_written, expected_total)

        def _on_download_progress(received: int, total: int) -> None:
            nonlocal expected_total
            if total > 0:
                expected_total = int(total)
            if received > 0:
                stall_timer.start(stall_ms)
            if on_progress is not None:
                on_progress(max(bytes_written, int(received)), expected_total)

        stall_timer.timeout.connect(_on_timeout)
        cancel_timer.timeout.connect(_on_cancel_poll)
        reply.readyRead.connect(_on_ready_read)
        reply.downloadProgress.connect(_on_download_progress)
        reply.finished.connect(loop.quit)

        stall_timer.start(stall_ms)
        if is_cancelled is not None:
            cancel_timer.start()
        loop.exec()
        stall_timer.stop()
        cancel_timer.stop()

        # Drain any trailing buffered bytes when finished cleanly.
        if not timed_out and not cancelled and not io_error:
            remaining = bytes(reply.readAll().data())
            if remaining:
                try:
                    fh.write(remaining)
                    bytes_written += len(remaining)
                except OSError as exc:
                    io_error = f"Disk write failed: {exc}"

        try:
            fh.close()
        except OSError:
            pass

        try:
            if cancelled:
                dest_path.unlink(missing_ok=True)
                return HttpDownloadResponse(status_code=0, bytes_written=0, cancelled=True)
            if timed_out:
                dest_path.unlink(missing_ok=True)
                return HttpDownloadResponse(
                    status_code=0,
                    bytes_written=0,
                    error=f"Download timed out after {timeout_s:.1f}s without data",
                )
            if io_error:
                dest_path.unlink(missing_ok=True)
                return HttpDownloadResponse(status_code=0, bytes_written=0, error=io_error)

            status_attr = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
            status_code = int(status_attr) if status_attr is not None else 0
            resp_headers: dict[str, str] = {}
            for raw_name in reply.rawHeaderList():
                name_str = bytes(raw_name.data()).decode("latin-1")
                val_str = bytes(reply.rawHeader(name_str).data()).decode("latin-1")
                resp_headers[name_str] = val_str

            err_msg = ""
            if reply.error() != QNetworkReply.NetworkError.NoError and status_code < 400:
                err_msg = reply.errorString()

            if status_code >= 400 or status_code == 0 or err_msg:
                dest_path.unlink(missing_ok=True)
                return HttpDownloadResponse(
                    status_code=status_code,
                    bytes_written=0,
                    headers=resp_headers,
                    error=err_msg,
                )

            return HttpDownloadResponse(
                status_code=status_code,
                bytes_written=bytes_written,
                headers=resp_headers,
            )
        finally:
            reply.deleteLater()
