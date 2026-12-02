#!/usr/bin/env python
"""
Regression tests for automatic signing-certificate selection in
:class:`signxml.XMLVerifier`.

The certificate pool carried by an X.509 XML signature is unordered (XMLDSig does
not imply ordering). The selection must therefore consider every embedded
``X509Certificate`` (and every certificate returned by ``cert_resolver``) as a
potential leaf, deduplicate byte-identical DER certificates, require a path to
the trust roots pinned for the call, and confirm the candidate's public key
verifies the SignedInfo signature.

These tests use ``test/example.xml`` as the signed document and
``test/example.key`` as the signing key; the CA chain and the reissued leaves
are generated at runtime in a temporary directory.
"""

import base64
import itertools
import os
import re
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from lxml import etree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from signxml import (
    DigestAlgorithm,
    InvalidCertificate,
    InvalidSignature,
    SignatureConfiguration,
    SignatureMethod,
    SignatureReference,
    XMLSigner,
    XMLVerifier,
    methods,
    namespaces,
)
from signxml.util import ds_tag

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_XML = os.path.join(TEST_DIR, "example.xml")
EXAMPLE_KEY = os.path.join(TEST_DIR, "example.key")


def generate_rsa_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def distinguished_name(common_name):
    return x509.Name(
        [
            x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "signxml-test"),
            x509.NameAttribute(NameOID.COMMON_NAME, common_name),
        ]
    )


def issue_certificate(
    subject_name,
    issuer_name,
    issuer_key,
    subject_public_key,
    serial_number,
    now,
    *,
    is_ca=False,
    client_auth=False,
    not_before=None,
    not_after=None,
):
    """Issue a certificate that satisfies cryptography's default client verifier policy."""
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject_name)
        .issuer_name(issuer_name)
        .public_key(subject_public_key)
        .serial_number(serial_number)
        .not_valid_before(not_before or now - timedelta(days=1))
        .not_valid_after(not_after or now + timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=is_ca, path_length=None), critical=is_ca)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(subject_public_key), critical=False
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()),
            critical=False,
        )
    )
    if is_ca:
        builder = builder.add_extension(
            x509.KeyUsage(
                digital_signature=False,
                key_encipherment=False,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
    else:
        common_name = subject_name.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value
        builder = builder.add_extension(
            x509.SubjectAlternativeName([x509.DNSName(common_name)]), critical=False
        )
        builder = builder.add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=False,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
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


def pem_bytes(certificate):
    return certificate.public_bytes(serialization.Encoding.PEM)


def reorder_x509_certificates(signed_bytes, order):
    """Return a copy of signed_bytes with the X509Certificate nodes reordered per ``order``."""
    root = etree.fromstring(signed_bytes)
    x509_data = root.find(".//ds:Signature/ds:KeyInfo/ds:X509Data", namespaces=namespaces)
    nodes = x509_data.findall("ds:X509Certificate", namespaces=namespaces)
    assert len(nodes) == len(order)
    for node in nodes:
        x509_data.remove(node)
    for index in order:
        x509_data.append(nodes[index])
    return etree.tostring(root)


def replace_certs_with_issuer_serial(signed_bytes, issuer_dn, serial_number):
    """Remove embedded X509Certificate nodes and add an X509IssuerSerial reference."""
    root = etree.fromstring(signed_bytes)
    x509_data = root.find(".//ds:Signature/ds:KeyInfo/ds:X509Data", namespaces=namespaces)
    for node in x509_data.findall("ds:X509Certificate", namespaces=namespaces):
        x509_data.remove(node)
    issuer_serial = etree.SubElement(x509_data, ds_tag("X509IssuerSerial"))
    issuer_name = etree.SubElement(issuer_serial, ds_tag("X509IssuerName"))
    issuer_name.text = issuer_dn
    serial = etree.SubElement(issuer_serial, ds_tag("X509SerialNumber"))
    serial.text = str(serial_number)
    return etree.tostring(root)


class TestAutomaticCertificateSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp(prefix="signxml-cert-selection-")
        cls.now = datetime.now(timezone.utc)
        with open(EXAMPLE_KEY, "rb") as fh:
            cls.example_key_bytes = fh.read()
        cls.example_private_key = serialization.load_pem_private_key(
            cls.example_key_bytes, password=None
        )
        cls.example_public_key = cls.example_private_key.public_key()
        cls.example_spki_pem = cls.example_public_key.public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        with open(EXAMPLE_XML, "rb") as fh:
            cls.example_xml_bytes = fh.read()

        # Trusted chain: root -> intermediate -> leaf (leaf wraps the example key).
        root_key = generate_rsa_key()
        root_subject = distinguished_name("SignXML Test Root CA")
        cls.root_cert = issue_certificate(
            root_subject, root_subject, root_key, root_key.public_key(), 1001, cls.now, is_ca=True
        )
        intermediate_key = generate_rsa_key()
        intermediate_subject = distinguished_name("SignXML Test Intermediate CA")
        cls.intermediate_cert = issue_certificate(
            intermediate_subject,
            cls.root_cert.subject,
            root_key,
            intermediate_key.public_key(),
            1002,
            cls.now,
            is_ca=True,
        )
        cls.leaf_cert = issue_certificate(
            distinguished_name("*.example.com"),
            cls.intermediate_cert.subject,
            intermediate_key,
            cls.example_public_key,
            1003,
            cls.now,
            client_auth=True,
        )
        cls.leaf_der = cls.leaf_cert.public_bytes(serialization.Encoding.DER)
        cls.roots_path = os.path.join(cls.tmpdir, "roots.pem")
        with open(cls.roots_path, "wb") as fh:
            fh.write(pem_bytes(cls.root_cert))
        cls.snapshot_roots_path = os.path.join(cls.tmpdir, "snapshot-roots.pem")
        with open(cls.snapshot_roots_path, "wb") as fh:
            fh.write(pem_bytes(cls.root_cert))

        # Unrelated chain rooted outside the trust store.
        evil_root_key = generate_rsa_key()
        evil_root_subject = distinguished_name("Evil Root CA")
        cls.evil_root_cert = issue_certificate(
            evil_root_subject,
            evil_root_subject,
            evil_root_key,
            evil_root_key.public_key(),
            2001,
            cls.now,
            is_ca=True,
        )
        evil_intermediate_key = generate_rsa_key()
        evil_intermediate_subject = distinguished_name("Evil Intermediate CA")
        cls.evil_intermediate_cert = issue_certificate(
            evil_intermediate_subject,
            cls.evil_root_cert.subject,
            evil_root_key,
            evil_intermediate_key.public_key(),
            2002,
            cls.now,
            is_ca=True,
        )
        cls.evil_leaf_cert = issue_certificate(
            distinguished_name("evil.example.com"),
            cls.evil_intermediate_cert.subject,
            evil_intermediate_key,
            cls.example_public_key,
            2003,
            cls.now,
            client_auth=True,
        )
        cls.evil_leaf_der = cls.evil_leaf_cert.public_bytes(serialization.Encoding.DER)
        cls.evil_roots_path = os.path.join(cls.tmpdir, "evil-roots.pem")
        with open(cls.evil_roots_path, "wb") as fh:
            fh.write(pem_bytes(cls.evil_root_cert))

        # A trusted leaf carrying a different public key.
        other_key = generate_rsa_key()
        cls.other_leaf_cert = issue_certificate(
            distinguished_name("other.example.com"),
            cls.intermediate_cert.subject,
            intermediate_key,
            other_key.public_key(),
            1004,
            cls.now,
            client_auth=True,
        )

        # Two distinct DER leaves that reissue the same example public key.
        cls.reissue_a_cert = issue_certificate(
            distinguished_name("reissue-a.example.com"),
            cls.intermediate_cert.subject,
            intermediate_key,
            cls.example_public_key,
            1005,
            cls.now,
            client_auth=True,
            not_after=cls.now + timedelta(days=4000),
        )
        cls.reissue_b_cert = issue_certificate(
            distinguished_name("reissue-b.example.com"),
            cls.intermediate_cert.subject,
            intermediate_key,
            cls.example_public_key,
            1006,
            cls.now,
            client_auth=True,
            not_before=cls.now - timedelta(days=100),
            not_after=cls.now + timedelta(days=5000),
        )

        # Unrelated decoy leaves used to enlarge candidate pools.
        cls.decoy_certs = []
        for index in range(3):
            decoy_key = generate_rsa_key()
            cls.decoy_certs.append(
                issue_certificate(
                    distinguished_name(f"decoy{index}.example.net"),
                    cls.evil_intermediate_cert.subject,
                    evil_intermediate_key,
                    decoy_key.public_key(),
                    3000 + index,
                    cls.now,
                    client_auth=True,
                )
            )

        signer = XMLSigner(
            method=methods.enveloped, signature_algorithm=SignatureMethod.RSA_SHA256
        )
        cls.signed_bytes = etree.tostring(
            signer.sign(
                etree.fromstring(cls.example_xml_bytes),
                key=cls.example_key_bytes,
                cert=[cls.leaf_cert, cls.intermediate_cert, cls.root_cert],
            )
        )
        cls.multi_signer_bytes = etree.tostring(
            signer.sign(
                etree.fromstring(cls.example_xml_bytes),
                key=cls.example_key_bytes,
                cert=[
                    cls.reissue_a_cert,
                    cls.intermediate_cert,
                    cls.reissue_b_cert,
                    cls.root_cert,
                ],
            )
        )
        cls.evil_signed_bytes = etree.tostring(
            signer.sign(
                etree.fromstring(cls.example_xml_bytes),
                key=cls.example_key_bytes,
                cert=[cls.evil_leaf_cert, cls.evil_intermediate_cert, cls.evil_root_cert],
            )
        )
        cls.wrong_key_signed_bytes = etree.tostring(
            signer.sign(
                etree.fromstring(cls.example_xml_bytes),
                key=cls.example_key_bytes,
                cert=[cls.other_leaf_cert, cls.intermediate_cert, cls.root_cert],
            )
        )
        cls.issuer_serial_doc = replace_certs_with_issuer_serial(
            cls.signed_bytes,
            cls.intermediate_cert.subject.rfc4514_string(),
            cls.intermediate_cert.serial_number,
        )

    def test_leaf_in_any_position_is_selected(self):
        for order in itertools.permutations(range(3)):
            with self.subTest(order=order):
                data = reorder_x509_certificates(self.signed_bytes, order)
                result = XMLVerifier().verify(data, ca_pem_file=self.roots_path)
                self.assertEqual(result.signature_cert, self.leaf_der)
                self.assertEqual(result.signature_key, self.example_spki_pem)

        # ca_pem_file accepts a bytes filesystem path as well.
        result = XMLVerifier().verify(
            self.signed_bytes, ca_pem_file=self.roots_path.encode("utf-8")
        )
        self.assertEqual(result.signature_cert, self.leaf_der)

        # PEM content passed directly is accepted too.
        result = XMLVerifier().verify(self.signed_bytes, ca_pem_file=pem_bytes(self.root_cert))
        self.assertEqual(result.signature_cert, self.leaf_der)

    def test_duplicate_der_certificates_count_once(self):
        root = etree.fromstring(self.signed_bytes)
        x509_data = root.find(".//ds:Signature/ds:KeyInfo/ds:X509Data", namespaces=namespaces)
        leaf_node = x509_data.findall("ds:X509Certificate", namespaces=namespaces)[0]
        for _ in range(2):
            duplicate = etree.Element(ds_tag("X509Certificate"))
            duplicate.text = leaf_node.text
            leaf_node.addnext(duplicate)
            leaf_node = duplicate
        result = XMLVerifier().verify(etree.tostring(root), ca_pem_file=self.roots_path)
        self.assertEqual(result.signature_cert, self.leaf_der)

    def test_two_reissued_certs_with_same_key_are_multiple_signers(self):
        for order in itertools.permutations(range(4)):
            with self.subTest(order=order):
                data = reorder_x509_certificates(self.multi_signer_bytes, order)
                with self.assertRaises(InvalidCertificate) as cm:
                    XMLVerifier().verify(data, ca_pem_file=self.roots_path)
                self.assertIn("Multiple distinct signing certificates", str(cm.exception))

    def test_no_trusted_leaf_raises_invalid_certificate(self):
        with self.assertRaises(InvalidCertificate) as cm:
            XMLVerifier().verify(self.evil_signed_bytes, ca_pem_file=self.roots_path)
        self.assertIn("No trusted signing certificate", str(cm.exception))

        # Fixture sanity: the evil chain is trusted when its own root is supplied.
        result = XMLVerifier().verify(self.evil_signed_bytes, ca_pem_file=self.evil_roots_path)
        self.assertEqual(result.signature_cert, self.evil_leaf_der)

    def test_trusted_leaf_without_matching_key_raises_invalid_signature(self):
        with self.assertRaises(InvalidSignature) as cm:
            XMLVerifier().verify(self.wrong_key_signed_bytes, ca_pem_file=self.roots_path)
        self.assertIs(type(cm.exception), InvalidSignature)
        self.assertIn("none of the candidate certificates", str(cm.exception))

        tampered = re.sub(
            rb"<ds:SignatureValue>(.+?)</ds:SignatureValue>",
            lambda match: b"<ds:SignatureValue>"
            + base64.b64encode(base64.b64decode(match.group(1))[::-1])
            + b"</ds:SignatureValue>",
            self.signed_bytes,
            flags=re.S,
        )
        with self.assertRaises(InvalidSignature) as cm:
            XMLVerifier().verify(tampered, ca_pem_file=self.roots_path)
        self.assertIs(type(cm.exception), InvalidSignature)

    def test_cert_resolver_uses_same_selection_rules(self):
        calls = []

        def resolver_objects(**kwargs):
            calls.append(kwargs)
            # Scrambled order plus a byte-identical duplicate.
            return [self.root_cert, self.leaf_cert, self.intermediate_cert, self.leaf_cert]

        result = XMLVerifier().verify(
            self.issuer_serial_doc,
            ca_pem_file=self.roots_path,
            cert_resolver=resolver_objects,
        )
        self.assertEqual(result.signature_cert, self.leaf_der)
        self.assertEqual(calls[0]["x509_issuer_name"], self.intermediate_cert.subject.rfc4514_string())
        self.assertEqual(
            calls[0]["x509_serial_number"], str(self.intermediate_cert.serial_number)
        )

        def resolver_pem(**kwargs):
            return [
                pem_bytes(self.root_cert).decode(),
                pem_bytes(self.intermediate_cert).decode(),
                pem_bytes(self.leaf_cert).decode(),  # leaf last
            ]

        result = XMLVerifier().verify(
            self.issuer_serial_doc, ca_pem_file=self.roots_path, cert_resolver=resolver_pem
        )
        self.assertEqual(result.signature_cert, self.leaf_der)

        with self.assertRaises(InvalidCertificate):
            XMLVerifier().verify(
                self.issuer_serial_doc, ca_pem_file=self.roots_path, cert_resolver=lambda **kw: []
            )

        multi_doc = replace_certs_with_issuer_serial(
            self.multi_signer_bytes,
            self.intermediate_cert.subject.rfc4514_string(),
            self.intermediate_cert.serial_number,
        )
        with self.assertRaises(InvalidCertificate) as cm:
            XMLVerifier().verify(
                multi_doc,
                ca_pem_file=self.roots_path,
                cert_resolver=lambda **kw: [
                    self.reissue_b_cert,
                    self.intermediate_cert,
                    self.reissue_a_cert,
                    self.root_cert,
                ],
            )
        self.assertIn("Multiple distinct signing certificates", str(cm.exception))

    def test_uri_resolver_runs_once_regardless_of_candidate_count(self):
        signer = XMLSigner(
            method=methods.detached, signature_algorithm=SignatureMethod.RSA_SHA256
        )
        pool = [self.leaf_cert, *self.decoy_certs, self.intermediate_cert, self.root_cert]
        detached = etree.tostring(
            signer.sign(
                etree.fromstring(self.example_xml_bytes),
                key=self.example_key_bytes,
                cert=pool,
                reference_uri="https://example.test/payload.xml",
            )
        )
        call_count = {"n": 0}

        def uri_resolver(uri):
            call_count["n"] += 1
            self.assertEqual(uri, "https://example.test/payload.xml")
            return etree.fromstring(self.example_xml_bytes)

        result = XMLVerifier().verify(
            detached, ca_pem_file=self.roots_path, uri_resolver=uri_resolver
        )
        self.assertEqual(result.signature_cert, self.leaf_der)
        self.assertEqual(call_count["n"], 1)

    def test_reentrant_verification_on_same_instance_is_isolated(self):
        signer = XMLSigner(
            method=methods.detached, signature_algorithm=SignatureMethod.RSA_SHA256
        )
        outer = etree.tostring(
            signer.sign(
                etree.fromstring(self.example_xml_bytes),
                key=self.example_key_bytes,
                cert=[self.leaf_cert, self.intermediate_cert, self.root_cert],
                reference_uri="https://example.test/outer.xml",
            )
        )
        inner_signer = XMLSigner(
            method=methods.enveloped, signature_algorithm=SignatureMethod.RSA_SHA256
        )
        inner_signed = etree.tostring(
            inner_signer.sign(
                etree.fromstring(b"<root><inner>document</inner></root>"),
                key=self.example_key_bytes,
                cert=[self.leaf_cert, self.intermediate_cert, self.root_cert],
            )
        )
        # The nested call's configuration forbids SHA-256 digests, so it fails while checking
        # its references after its per-call state has been installed on the shared instance.
        poisoned_config = SignatureConfiguration(
            digest_algorithms=frozenset([DigestAlgorithm.SHA1])
        )
        outcomes = []
        resolver_calls = {"n": 0}
        verifier = XMLVerifier()

        def uri_resolver(uri):
            resolver_calls["n"] += 1
            try:
                verifier.verify(
                    inner_signed, ca_pem_file=self.roots_path, expect_config=poisoned_config
                )
                outcomes.append("success")
            except Exception as exc:  # the nested verification is expected to fail
                outcomes.append(type(exc).__name__)
            return etree.fromstring(self.example_xml_bytes)

        result = verifier.verify(outer, ca_pem_file=self.roots_path, uri_resolver=uri_resolver)
        self.assertEqual(resolver_calls["n"], 1)
        self.assertEqual(outcomes, ["InvalidInput"])
        # The outer call keeps its own default digest/certificate rules and completes.
        self.assertEqual(result.signature_cert, self.leaf_der)
        self.assertIsNotNone(result.signed_xml)

        # A successful nested call (explicit certificate) must likewise not disturb the outer call.
        inner_ok = etree.tostring(
            inner_signer.sign(
                etree.fromstring(b"<root><inner>document</inner></root>"),
                key=self.example_key_bytes,
                cert=[self.leaf_cert],
            )
        )
        ok_outcomes = []

        def ok_uri_resolver(uri):
            nested = verifier.verify(inner_ok, x509_cert=pem_bytes(self.leaf_cert))
            ok_outcomes.append(nested.signature_cert)
            return etree.fromstring(self.example_xml_bytes)

        result = verifier.verify(outer, ca_pem_file=self.roots_path, uri_resolver=ok_uri_resolver)
        self.assertEqual(ok_outcomes, [None])  # explicit x509_cert -> signature_cert is None
        self.assertEqual(result.signature_cert, self.leaf_der)

    def test_trust_roots_are_snapshotted_per_call(self):
        with open(self.snapshot_roots_path, "wb") as fh:
            fh.write(pem_bytes(self.root_cert))

        def rewrite_roots_resolver(**kwargs):
            # Rewrite the roots file while this verification call is running.
            with open(self.snapshot_roots_path, "wb") as fh:
                fh.write(pem_bytes(self.evil_root_cert))
            return [self.leaf_cert, self.intermediate_cert, self.root_cert]

        result = XMLVerifier().verify(
            self.issuer_serial_doc,
            ca_pem_file=self.snapshot_roots_path,
            cert_resolver=rewrite_roots_resolver,
        )
        self.assertEqual(result.signature_cert, self.leaf_der)

    def test_explicit_cert_and_non_x509_paths_report_no_selected_cert(self):
        result = XMLVerifier().verify(self.signed_bytes, x509_cert=pem_bytes(self.leaf_cert))
        self.assertIsNone(result.signature_cert)
        result = XMLVerifier().verify(self.signed_bytes, x509_cert=self.leaf_cert)
        self.assertIsNone(result.signature_cert)

        hmac_signer = XMLSigner(
            method=methods.enveloped, signature_algorithm=SignatureMethod.HMAC_SHA256
        )
        hmac_signed = etree.tostring(
            hmac_signer.sign(etree.fromstring(self.example_xml_bytes), key=b"shared-secret")
        )
        hmac_config = SignatureConfiguration(
            require_x509=False,
            signature_methods=frozenset(
                sm for sm in SignatureMethod if sm.name.startswith("HMAC")
            ),
        )
        result = XMLVerifier().verify(
            hmac_signed, hmac_key=b"shared-secret", expect_config=hmac_config
        )
        self.assertIsNone(result.signature_cert)
        self.assertEqual(result.signature_key, b"shared-secret")

        kv_signer = XMLSigner(
            method=methods.enveloped, signature_algorithm=SignatureMethod.RSA_SHA256
        )
        kv_signed = etree.tostring(
            kv_signer.sign(
                etree.fromstring(self.example_xml_bytes),
                key=self.example_private_key,
                always_add_key_value=True,
            )
        )
        result = XMLVerifier().verify(
            kv_signed, expect_config=SignatureConfiguration(require_x509=False)
        )
        self.assertIsNone(result.signature_cert)

    def test_every_result_in_multi_reference_signature_reports_cert(self):
        document = etree.fromstring(self.example_xml_bytes)
        countries = document.findall("country")
        countries[0].set("Id", "country-liechtenstein")
        countries[1].set("Id", "country-singapore")
        signer = XMLSigner(
            method=methods.enveloped, signature_algorithm=SignatureMethod.RSA_SHA256
        )
        signed = etree.tostring(
            signer.sign(
                document,
                key=self.example_key_bytes,
                cert=[self.leaf_cert, self.intermediate_cert, self.root_cert],
                reference_uri=[
                    SignatureReference(URI="#country-liechtenstein"),
                    SignatureReference(URI="#country-singapore"),
                ],
            )
        )
        results = XMLVerifier().verify(signed, ca_pem_file=self.roots_path, expect_references=2)
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertEqual(result.signature_cert, self.leaf_der)
            self.assertTrue(result.signature_key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
