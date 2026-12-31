"""``https://`` and ``wss://`` on V3's own port, for a brain that reaches it over the internet.

Off unless ``VISION_V3_TLS_DIR`` names a folder with ``cert.pem`` and ``key.pem``. A machine that has an
address but no domain gets such a pair from ``make-cert``. Nobody vouches for that certificate, so the
brain is given the certificate itself and trusts nothing else.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import ipaddress
import os
import ssl
from collections.abc import Mapping
from pathlib import Path

TLS_DIR_ENV = "VISION_V3_TLS_DIR"
CERT, KEY = "cert.pem", "key.pem"


def tls_files(environ: Mapping[str, str] = os.environ) -> tuple[Path, Path] | None:
    """Certificate and key to serve with, or None for plain http and ws."""
    folder = environ.get(TLS_DIR_ENV, "").strip()
    if not folder:
        return None
    files = Path(folder) / CERT, Path(folder) / KEY
    missing = [str(path) for path in files if not path.is_file()]
    if missing:  # falling back to plain text would go unnoticed
        raise RuntimeError(f"{TLS_DIR_ENV} is set, but there is no {' and no '.join(missing)}")
    return files


def make_certificate(host: str, folder: Path, *, days: int = 3650) -> None:
    """Write a certificate for ``host``, an IP address or a name, and its key."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    try:
        address: x509.GeneralName = x509.IPAddress(ipaddress.ip_address(host))
    except ValueError:
        address = x509.DNSName(host)
    # Tools on this machine use the loopback address
    here = [x509.IPAddress(ipaddress.ip_address("127.0.0.1")), x509.DNSName("localhost")]
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "robot-vision-v3")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))  # the brain's clock may be behind
        .not_valid_after(now + datetime.timedelta(days=days))
        .add_extension(x509.SubjectAlternativeName([address, *here]), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    folder.mkdir(parents=True, exist_ok=True)
    with open(os.open(folder / KEY, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as file:
        file.write(
            key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            )
        )
    (folder / CERT).write_bytes(certificate.public_bytes(serialization.Encoding.PEM))


def certificate_line(folder: Path) -> str:
    """The certificate as one line, to be pasted into the brain's settings. It is not a secret."""
    return base64.b64encode(ssl.PEM_cert_to_DER_cert((folder / CERT).read_text(encoding="ascii"))).decode()


def token_for(folder: Path) -> str:
    """A token to go with this certificate: the same one however often the settings are printed, so that
    the two halves pasted from two runs still fit."""
    return hashlib.sha256(b"VISION_V3_API_TOKEN" + (folder / KEY).read_bytes()).hexdigest()
