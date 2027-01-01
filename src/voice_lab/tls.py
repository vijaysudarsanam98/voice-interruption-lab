"""Local HTTPS identity. Only the leaf key is retained."""

import ipaddress
import ssl
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


def identity(host):
    folder = Path(".voice-tls") / str(ipaddress.ip_address(host))
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    root, leaf = folder / "Voice-Lab.cer", folder / "server.pem"
    now = datetime.now(UTC)
    if (
        root.exists()
        and leaf.exists()
        and x509.load_der_x509_certificate(root.read_bytes()).not_valid_after_utc > now
    ):
        return root, leaf

    def name(text):
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, text)])

    authority = ec.generate_private_key(ec.SECP256R1())
    key = ec.generate_private_key(ec.SECP256R1())
    issuer = name(f"Voice Lab {host}")
    base = (
        x509.CertificateBuilder()
        .issuer_name(issuer)
        .not_valid_before(now - timedelta(minutes=10))
        .not_valid_after(now + timedelta(days=90))
    )
    ca = (
        base.subject_name(issuer)
        .serial_number(x509.random_serial_number())
        .public_key(authority.public_key())
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(False, False, False, False, False, True, True, False, False),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(authority.public_key()),
            critical=False,
        )
        .sign(authority, hashes.SHA256())
    )
    server = (
        base.subject_name(name(host))
        .serial_number(x509.random_serial_number())
        .public_key(key.public_key())
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(authority.public_key()),
            critical=False,
        )
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(host))]),
            critical=False,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .sign(authority, hashes.SHA256())
    )
    leaf.touch(mode=0o600)
    leaf.write_bytes(
        server.public_bytes(serialization.Encoding.PEM)
        + key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    root.write_bytes(ca.public_bytes(serialization.Encoding.DER))
    return root, leaf


def context(host):
    root, leaf = identity(host)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(leaf)
    print(f"AirDrop only this public certificate to your iPhone: {root.resolve()}")
    return ctx
