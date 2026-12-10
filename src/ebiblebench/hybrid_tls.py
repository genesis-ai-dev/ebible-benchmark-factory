"""HTTPS through the OpenSSL bundled with the cryptography wheels.

The stdlib ``ssl`` module uses the system OpenSSL. OpenSSL 3.0 cannot offer
ML-KEM, so ``requests`` and ``urllib`` keep sending an X25519 key share.
cryptography's wheels bundle their own OpenSSL. From OpenSSL 3.5 onward the
default TLS 1.3 groups put the hybrid ``X25519MLKEM768`` first and still
include the classical groups. This module does not set a group list.
"""

from __future__ import annotations

import ipaddress
import os
import select
import socket
import ssl
import threading
from typing import Any

_INSTALLED = False
_ORIGINAL_WRAP = ssl.SSLContext.wrap_socket
_CACHE_LOCK = threading.Lock()
_CONTEXT_CACHE: dict[tuple[Any, ...], Any] = {}
_STORE_CACHE: dict[tuple[Any, ...], Any] = {}
_CA_CACHE: dict[tuple[str, str], tuple[tuple[str, ...], tuple[str, ...], bytes]] = {}

def bundled_openssl_version() -> str:
    from cryptography.hazmat.backends.openssl.backend import backend

    return backend.openssl_version_text()


def _openssl_version_tuple(text: str) -> tuple[int, ...]:
    token = text.split()[1]
    numbers: list[int] = []
    for part in token.split("."):
        digits = ""
        for char in part:
            if char.isdigit():
                digits += char
            else:
                break
        if not digits:
            break
        numbers.append(int(digits))
    if len(numbers) < 2:
        raise RuntimeError(f"Could not parse an OpenSSL version from {text!r}")
    return tuple(numbers)


def _require_hybrid_openssl() -> str:
    text = bundled_openssl_version()
    version = _openssl_version_tuple(text)
    if version < (3, 5):
        raise RuntimeError(
            f"cryptography is linked to {text}, which cannot offer "
            "X25519MLKEM768. Install a cryptography wheel that bundles "
            "OpenSSL 3.5 or newer."
        )
    return text


def install() -> str:
    """Send client TLS handshakes through cryptography's bundled OpenSSL.

    Returns the bundled OpenSSL version string. Safe to call more than once.
    Server-side ``wrap_socket`` is left on the system library.
    """

    global _INSTALLED
    version = _require_hybrid_openssl()
    if not _INSTALLED:
        ssl.SSLContext.wrap_socket = _wrap_socket  # type: ignore[method-assign]
        _INSTALLED = True
    return version


def _ca_material() -> tuple[tuple[str, ...], tuple[str, ...], bytes]:
    """Return ``(cafiles, capaths, pem_bytes)`` for the active trust settings.

    ``SSL_CERT_FILE`` and ``SSL_CERT_DIR`` are the settings the stdlib and
    httpx already honor. When neither is set, use the certifi bundle.
    """

    files: list[str] = []
    capaths: list[str] = []
    env_file = os.environ.get("SSL_CERT_FILE")
    env_dir = os.environ.get("SSL_CERT_DIR")
    cached = _CA_CACHE.get((env_file or "", env_dir or ""))
    if cached is not None:
        return cached
    if env_file:
        if not os.path.isfile(env_file):
            raise ssl.SSLError(f"SSL_CERT_FILE does not exist: {env_file}")
        files.append(env_file)
    elif env_dir:
        if not os.path.isdir(env_dir):
            raise ssl.SSLError(f"SSL_CERT_DIR does not exist: {env_dir}")
        capaths.append(env_dir)
    else:
        import certifi

        files.append(certifi.where())
    chunks: list[bytes] = []
    for path in files:
        with open(path, "rb") as handle:
            chunks.append(handle.read())
    for directory in capaths:
        for name in sorted(os.listdir(directory)):
            full = os.path.join(directory, name)
            if not os.path.isfile(full):
                continue
            with open(full, "rb") as handle:
                data = handle.read()
            if b"BEGIN CERTIFICATE" in data:
                chunks.append(data)
    pem = b"\n".join(chunks)
    if not pem:
        raise ssl.SSLError("No CA certificates available for TLS verification")
    material = (tuple(files), tuple(capaths), pem)
    _CA_CACHE[(env_file or "", env_dir or "")] = material
    return material


def _min_tls_options(minimum: ssl.TLSVersion) -> int:
    from OpenSSL import SSL

    flags = 0
    for name in ("OP_NO_SSLv2", "OP_NO_SSLv3"):
        flags |= getattr(SSL, name, 0)
    if minimum >= ssl.TLSVersion.TLSv1_1:
        flags |= getattr(SSL, "OP_NO_TLSv1", 0)
    if minimum >= ssl.TLSVersion.TLSv1_2:
        flags |= getattr(SSL, "OP_NO_TLSv1_1", 0)
    if minimum >= ssl.TLSVersion.TLSv1_3:
        flags |= getattr(SSL, "OP_NO_TLSv1_2", 0)
    return flags


def _max_tls_options(maximum: ssl.TLSVersion) -> int:
    from OpenSSL import SSL

    if maximum >= ssl.TLSVersion.TLSv1_3 or maximum == ssl.TLSVersion.MAXIMUM_SUPPORTED:
        return 0
    flags = getattr(SSL, "OP_NO_TLSv1_3", 0)
    if maximum < ssl.TLSVersion.TLSv1_2:
        flags |= getattr(SSL, "OP_NO_TLSv1_2", 0)
    if maximum < ssl.TLSVersion.TLSv1_1:
        flags |= getattr(SSL, "OP_NO_TLSv1_1", 0)
    if maximum < ssl.TLSVersion.TLSv1:
        flags |= getattr(SSL, "OP_NO_TLSv1", 0)
    return flags


def _trust_certificates(pem: bytes) -> list[Any]:
    """Load CA certificates, skipping blocks this cryptography build rejects."""

    import warnings

    from cryptography import x509

    marker = b"-----END CERTIFICATE-----"
    certificates: list[Any] = []
    for piece in pem.split(marker):
        begin = piece.find(b"-----BEGIN CERTIFICATE-----")
        if begin < 0:
            continue
        blob = piece[begin:] + marker + b"\n"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                certificate = x509.load_pem_x509_certificate(blob)
                if certificate.serial_number <= 0:
                    continue
        except ValueError:
            continue
        certificates.append(certificate)
    if not certificates:
        raise ssl.SSLError("No usable CA certificates for TLS verification")
    return certificates


def _context_for(stdlib_context: ssl.SSLContext) -> tuple[Any, Any | None]:
    verify = stdlib_context.verify_mode != ssl.CERT_NONE
    minimum = stdlib_context.minimum_version
    maximum = stdlib_context.maximum_version
    files: tuple[str, ...] = ()
    capaths: tuple[str, ...] = ()
    pem = b""
    if verify:
        files, capaths, pem = _ca_material()
    key = (verify, int(minimum), int(maximum), files, capaths)
    with _CACHE_LOCK:
        ctx = _CONTEXT_CACHE.get(key)
        store = _STORE_CACHE.get(key)
        if ctx is not None:
            return ctx, store
        from OpenSSL import SSL
        from cryptography.x509.verification import Store

        ctx = SSL.Context(SSL.TLS_CLIENT_METHOD)
        # No group list is applied here. OpenSSL's default list prefers
        # X25519MLKEM768 and still offers the classical groups.
        ctx.set_options(_min_tls_options(minimum) | _max_tls_options(maximum))
        if verify:
            ctx.set_verify(SSL.VERIFY_PEER, lambda *_args: _args[-1] == 1)
            for path in files:
                ctx.load_verify_locations(path)
            for directory in capaths:
                ctx.load_verify_locations(None, directory)
            store = Store(_trust_certificates(pem))
        else:
            ctx.set_verify(SSL.VERIFY_NONE, lambda *_args: True)
            store = None
        _CONTEXT_CACHE[key] = ctx
        _STORE_CACHE[key] = store
        return ctx, store


def _is_ip(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        return False
    return True


def _verify_hostname(connection: Any, hostname: str, store: Any) -> None:
    from cryptography.x509.verification import DNSName, IPAddress, PolicyBuilder

    chain = connection.get_peer_cert_chain()
    if not chain:
        raise ssl.SSLCertVerificationError("peer did not present a certificate")
    leaf = chain[0].to_cryptography()
    intermediates = [cert.to_cryptography() for cert in chain[1:]]
    if _is_ip(hostname):
        subject = IPAddress(ipaddress.ip_address(hostname))
    else:
        subject = DNSName(hostname.rstrip("."))
    try:
        PolicyBuilder().store(store).build_server_verifier(subject).verify(
            leaf, intermediates
        )
    except Exception as exc:
        from cryptography.x509.verification import VerificationError

        if isinstance(exc, VerificationError):
            raise ssl.SSLCertVerificationError(str(exc)) from exc
        raise


def _handshake(connection: Any, sock: socket.socket) -> None:
    from OpenSSL import SSL

    while True:
        try:
            connection.do_handshake()
            return
        except SSL.WantReadError:
            if not _wait(sock, read=True):
                raise TimeoutError("TLS handshake timed out") from None
        except SSL.WantWriteError:
            if not _wait(sock, read=False):
                raise TimeoutError("TLS handshake timed out") from None
        except SSL.Error as exc:
            raise ssl.SSLError(f"TLS handshake failed: {exc}") from exc


def _wait(sock: socket.socket, *, read: bool) -> bool:
    timeout = sock.gettimeout()
    if timeout == 0:
        return False
    readers = [sock] if read else []
    writers = [] if read else [sock]
    ready, _, _ = select.select(readers, writers, [], timeout)
    return bool(ready)


class _ClientSocket:
    """Socket-shaped view of a pyOpenSSL connection for http.client and httpx."""

    def __init__(
        self,
        connection: Any,
        sock: socket.socket,
        *,
        suppress_ragged_eofs: bool,
    ) -> None:
        self.connection = connection
        self.socket = sock
        self.suppress_ragged_eofs = suppress_ragged_eofs
        self._io_refs = 0
        self._closed = False

    def fileno(self) -> int:
        return self.socket.fileno()

    def settimeout(self, timeout: float | None) -> None:
        self.socket.settimeout(timeout)

    def gettimeout(self) -> float | None:
        return self.socket.gettimeout()

    def getsockname(self) -> Any:
        return self.socket.getsockname()

    def getpeername(self) -> Any:
        return self.socket.getpeername()

    def setsockopt(self, level: int, optname: int, value: Any) -> None:
        self.socket.setsockopt(level, optname, value)

    def _decref_socketios(self) -> None:
        if self._io_refs > 0:
            self._io_refs -= 1
        if self._closed:
            self.close()

    def setblocking(self, flag: bool) -> None:
        self.socket.setblocking(flag)

    def _bytes(self, data: Any) -> bytes:
        if isinstance(data, bytes):
            return data
        return bytes(data)

    def send(self, data: Any, flags: int = 0) -> int:
        from OpenSSL import SSL

        payload = self._bytes(data)
        while True:
            try:
                return self.connection.send(payload)
            except SSL.WantWriteError:
                if not _wait(self.socket, read=False):
                    raise TimeoutError("TLS write timed out") from None
            except SSL.SysCallError as exc:
                raise OSError(exc.args[0], str(exc)) from exc
            except SSL.Error as exc:
                raise ssl.SSLError(f"TLS write failed: {exc}") from exc

    def sendall(self, data: Any, flags: int = 0) -> None:
        payload = self._bytes(data)
        view = memoryview(payload)
        while view:
            sent = self.send(view[:16384])
            view = view[sent:]

    def recv(self, buflen: int, flags: int = 0) -> bytes:
        from OpenSSL import SSL

        while True:
            try:
                return self.connection.recv(buflen)
            except SSL.WantReadError:
                if not _wait(self.socket, read=True):
                    raise TimeoutError("TLS read timed out") from None
            except SSL.ZeroReturnError:
                return b""
            except SSL.SysCallError as exc:
                if self.suppress_ragged_eofs and exc.args == (-1, "Unexpected EOF"):
                    return b""
                raise OSError(exc.args[0], str(exc)) from exc
            except SSL.Error as exc:
                raise ssl.SSLError(f"TLS read failed: {exc}") from exc

    def recv_into(self, buffer: Any, nbytes: int | None = None, flags: int = 0) -> int:
        from OpenSSL import SSL

        while True:
            try:
                if nbytes is None:
                    return self.connection.recv_into(buffer)
                return self.connection.recv_into(buffer, nbytes)
            except SSL.WantReadError:
                if not _wait(self.socket, read=True):
                    raise TimeoutError("TLS read timed out") from None
            except SSL.ZeroReturnError:
                return 0
            except SSL.SysCallError as exc:
                if self.suppress_ragged_eofs and exc.args == (-1, "Unexpected EOF"):
                    return 0
                raise OSError(exc.args[0], str(exc)) from exc
            except SSL.Error as exc:
                raise ssl.SSLError(f"TLS read failed: {exc}") from exc

    def shutdown(self, how: int = socket.SHUT_RDWR) -> None:
        from OpenSSL import SSL

        try:
            self.connection.shutdown()
        except SSL.Error:
            pass

    def close(self) -> None:
        self._closed = True
        if self._io_refs <= 0:
            self._real_close()

    def _real_close(self) -> None:
        from OpenSSL import SSL

        try:
            self.connection.close()
        except SSL.Error:
            pass
        try:
            self.socket.close()
        except OSError:
            pass

    def getpeercert(self, binary_form: bool = False) -> Any:
        from OpenSSL import crypto
        from cryptography import x509
        from cryptography.x509.oid import NameOID

        peer = self.connection.get_peer_certificate()
        if peer is None:
            return None
        if binary_form:
            return crypto.dump_certificate(crypto.FILETYPE_ASN1, peer)
        cert = peer.to_cryptography()
        alt_names: list[tuple[str, str]] = []
        try:
            extension = cert.extensions.get_extension_for_class(
                x509.SubjectAlternativeName
            )
        except x509.ExtensionNotFound:
            extension = None
        if extension is not None:
            for name in extension.value.get_values_for_type(x509.DNSName):
                try:
                    import idna

                    alt_names.append(("DNS", idna.encode(name).decode("ascii")))
                except Exception:
                    continue
            for address in extension.value.get_values_for_type(x509.IPAddress):
                alt_names.append(("IP Address", str(address)))
        common_names = cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
        subject: tuple[Any, ...] = ()
        if common_names:
            subject = ((("commonName", str(common_names[0].value)),),)
        return {"subject": subject, "subjectAltName": tuple(alt_names)}

    def version(self) -> str:
        return self.connection.get_protocol_version_name()

    def selected_alpn_protocol(self) -> str | None:
        negotiated = self.connection.get_alpn_proto_negotiated()
        if not negotiated:
            return None
        return negotiated.decode("ascii", "replace")


_ClientSocket.makefile = socket.socket.makefile  # type: ignore[attr-defined]


def _wrap_socket(
    stdlib_context: ssl.SSLContext,
    sock: socket.socket,
    server_side: bool = False,
    do_handshake_on_connect: bool = True,
    suppress_ragged_eofs: bool = True,
    server_hostname: str | bytes | None = None,
    session: Any = None,
) -> Any:
    if server_side:
        return _ORIGINAL_WRAP(
            stdlib_context,
            sock,
            server_side=True,
            do_handshake_on_connect=do_handshake_on_connect,
            suppress_ragged_eofs=suppress_ragged_eofs,
            server_hostname=server_hostname,
            session=session,
        )
    from OpenSSL import SSL

    if isinstance(server_hostname, bytes):
        server_hostname = server_hostname.decode("ascii")
    ctx, store = _context_for(stdlib_context)
    connection = SSL.Connection(ctx, sock)
    if server_hostname and not _is_ip(server_hostname):
        connection.set_tlsext_host_name(server_hostname.encode("idna"))
    connection.set_connect_state()
    if do_handshake_on_connect:
        _handshake(connection, sock)
        if (
            stdlib_context.check_hostname
            and stdlib_context.verify_mode != ssl.CERT_NONE
            and server_hostname
        ):
            try:
                _verify_hostname(connection, server_hostname, store)
            except Exception:
                connection.close()
                raise
    return _ClientSocket(
        connection,
        sock,
        suppress_ragged_eofs=suppress_ragged_eofs,
    )
