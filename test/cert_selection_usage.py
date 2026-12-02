#!/usr/bin/env python
"""
Usage example: automatic signing-certificate selection with an unordered
X509Certificate pool.

The shipped ``test/example.xml`` document and ``test/example.key`` private key
are used to produce a real XML signature. A fresh CA chain is generated in a
temporary directory and a leaf certificate is issued carrying the public key
that matches ``test/example.key`` (the original example leaf is long expired and
uses the server-auth EKU, so a fresh chain is generated for this demo).

The signature embeds the chain with the leaf certificate *in the middle* of the
``X509Certificate`` list (intermediate, leaf, root). SignXML's automatic
selection tries every distinct DER certificate in the pool as a potential leaf:
it must chain to the trust roots given via ``ca_pem_file`` (pinned for the call
at the current time) and its public key must verify the SignedInfo signature.

Run:

    python3 test/cert_selection_usage.py
"""

import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from hashlib import sha256

from lxml import etree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from signxml import SignatureMethod, XMLSigner, XMLVerifier, namespaces

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_XML = os.path.join(TEST_DIR, "example.xml")
EXAMPLE_KEY = os.path.join(TEST_DIR, "example.key")


def make_ca_and_leaf(example_public_key, workdir):
    """Create root + intermediate + a client-auth leaf wrapping example_public_key."""
    now = datetime.now(timezone.utc)

    def name(common_name):
        return x509.Name(
            [
                x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Example"),
                x509.NameAttribute(NameOID.COMMON_NAME, common_name),
            ]
        )

    def build(subject, issuer, issuer_key, public_key, serial, *, ca=False, client_auth=False):
        builder = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(public_key)
            .serial_number(serial)
            .not_valid_before(now - timedelta(days=1))
            .not_valid_after(now + timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=ca)
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(public_key), critical=False
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()),
                critical=False,
            )
        )
        if ca:
            builder = builder.add_extension(
                x509.KeyUsage(
                    key_cert_sign=True,
                    crl_sign=True,
                    digital_signature=False,
                    key_encipherment=False,
                    content_commitment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
        else:
            builder = builder.add_extension(
                x509.SubjectAlternativeName([x509.DNSName("*.example.com")]), critical=False
            )
            builder = builder.add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    key_cert_sign=False,
                    crl_sign=False,
                    key_encipherment=False,
                    content_commitment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=False,
            )
            if client_auth:
                builder = builder.add_extension(
                    x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False
                )
        return builder.sign(private_key=issuer_key, algorithm=hashes.SHA256())

    root_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    root_subject = name("Demo Root CA")
    root_cert = build(root_subject, root_subject, root_key, root_key.public_key(), 1, ca=True)

    intermediate_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    intermediate_subject = name("Demo Intermediate CA")
    intermediate_cert = build(
        intermediate_subject,
        root_cert.subject,
        root_key,
        intermediate_key.public_key(),
        2,
        ca=True,
    )

    leaf_cert = build(
        name("*.example.com"),
        intermediate_cert.subject,
        intermediate_key,
        example_public_key,
        3,
        client_auth=True,
    )

    roots_path = os.path.join(workdir, "roots.pem")
    with open(roots_path, "wb") as fh:
        fh.write(root_cert.public_bytes(serialization.Encoding.PEM))
    return roots_path, leaf_cert, intermediate_cert, root_cert


def move_leaf_to_middle(signed_xml):
    """Reorder the embedded certificates so the leaf is in the middle."""
    document_root = etree.fromstring(signed_xml)
    x509_data = document_root.find(
        ".//ds:Signature/ds:KeyInfo/ds:X509Data", namespaces=namespaces
    )
    cert_nodes = x509_data.findall("ds:X509Certificate", namespaces=namespaces)
    # Signing order is [leaf, intermediate, root]; rearrange to [intermediate, leaf, root].
    leaf_node, intermediate_node, root_cert_node = cert_nodes
    for node in cert_nodes:
        x509_data.remove(node)
    x509_data.append(intermediate_node)
    x509_data.append(leaf_node)
    x509_data.append(root_cert_node)
    return etree.tostring(document_root)


def main():
    with open(EXAMPLE_KEY, "rb") as fh:
        example_key_pem = fh.read()
    example_private_key = serialization.load_pem_private_key(example_key_pem, password=None)
    with open(EXAMPLE_XML, "rb") as fh:
        example_xml = fh.read()

    workdir = tempfile.mkdtemp(prefix="signxml-usage-")
    roots_path, leaf_cert, intermediate_cert, root_cert = make_ca_and_leaf(
        example_private_key.public_key(), workdir
    )
    leaf_der = leaf_cert.public_bytes(serialization.Encoding.DER)
    print(f"Trust roots file: {roots_path}")
    print(f"Selected leaf DER SHA-256: {sha256(leaf_der).hexdigest()} ({len(leaf_der)} bytes)")

    # Sign test/example.xml with test/example.key; embed the chain in an arbitrary order
    # where the leaf is not first or last.
    signer = XMLSigner(signature_algorithm=SignatureMethod.RSA_SHA256)
    signed = signer.sign(
        etree.fromstring(example_xml),
        key=example_key_pem,
        cert=[leaf_cert, intermediate_cert, root_cert],
    )
    signed_xml = move_leaf_to_middle(etree.tostring(signed))

    # The supported entry point: pass the call's trust roots as ca_pem_file.
    verifier = XMLVerifier()
    result = verifier.verify(signed_xml, ca_pem_file=roots_path)

    selected_der = result.signature_cert
    print("\nVerification succeeded with the leaf in the middle of the certificate list.")
    print("result.signature_cert == embedded leaf DER:", selected_der == leaf_der)
    print(
        "result.signature_key (PEM SPKI) SHA-256:",
        sha256(result.signature_key).hexdigest(),
    )
    print("Signed document root tag:", result.signed_xml.tag)
    print("\nUsage summary:")
    print(
        "  result = XMLVerifier().verify(signed_xml, ca_pem_file=<roots PEM file path>)\n"
        "  result.signature_cert  -> DER bytes of the uniquely selected signer certificate\n"
        "  result.signature_key   -> PEM public key used for the SignedInfo check\n"
        "  Explicit x509_cert=... or HMAC/KeyValue signatures leave signature_cert=None."
    )


if __name__ == "__main__":
    main()
