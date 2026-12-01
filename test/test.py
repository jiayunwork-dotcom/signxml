#!/usr/bin/env python

import itertools
import os
import re
import shutil
import sys
import tempfile
import threading
import unittest
from base64 import b64decode, b64encode
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from glob import glob
from xml.etree import ElementTree as stdlibElementTree

import cryptography.exceptions
from cryptography.hazmat.primitives.asymmetric import dsa, ec, rsa
from cryptography.x509 import load_der_x509_certificate, load_pem_x509_certificate
from lxml import etree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from signxml import (  # noqa:E402
    CanonicalizationMethod,
    DigestAlgorithm,
    InvalidCertificate,
    InvalidDigest,
    InvalidInput,
    InvalidSignature,
    SignatureConfiguration,
    SignatureConstructionMethod,
    SignatureMethod,
    SignatureReference,
    VerifyResult,
    XMLSignatureProcessor,
    XMLSigner,
    XMLVerifier,
    methods,
    namespaces,
)
from signxml.util import ds_tag  # noqa:E402
from signxml.xades import (  # noqa:E402
    XAdESDataObjectFormat,
    XAdESSignatureConfiguration,
    XAdESSignaturePolicy,
    XAdESSigner,
    XAdESVerifier,
    XAdESVerifyResult,
)


class XMLSignerWithSHA1(XMLSigner):
    def check_deprecated_methods(self):
        pass


sha1_ok = SignatureConfiguration(signature_methods=list(SignatureMethod), digest_algorithms=list(DigestAlgorithm))
hmac_only = SignatureConfiguration(
    signature_methods=[sm for sm in SignatureMethod if "HMAC" in sm.name], digest_algorithms=list(DigestAlgorithm)
)
xades_sha1_ok = XAdESSignatureConfiguration(
    signature_methods=list(SignatureMethod), digest_algorithms=list(DigestAlgorithm)
)


def reset_tree(t, method):
    if not isinstance(t, str):
        for s in t.findall(".//ds:Signature", namespaces=namespaces):
            if method == methods.enveloped and s.get("Id") == "placeholder":
                continue
            s.getparent().remove(s)


def get_verifier_for_year(year: int):
    class _Verifier(XMLVerifier):
        def get_cert_chain_verifier(self, ca_pem_file):
            verifier = super().get_cert_chain_verifier(ca_pem_file)
            verifier.verification_time = datetime(year, 1, 1)
            return verifier

    return _Verifier()


class URIResolver(etree.Resolver):
    def resolve(self, url, id, context):
        print(f"Resolving URL '{url}'")
        return None


parser = etree.XMLParser(load_dtd=True)
parser.resolvers.add(URIResolver())

interop_dir = os.path.join(os.path.dirname(__file__), "interop")


class LoadExampleKeys:
    def load_example_keys(self):
        with open(os.path.join(os.path.dirname(__file__), "example.pem"), "rb") as fh:
            crt = fh.read()
        with open(os.path.join(os.path.dirname(__file__), "example.key"), "rb") as fh:
            key = fh.read()
        return crt, key


class TestVerifyXML(unittest.TestCase, LoadExampleKeys):
    def test_example_multi(self):
        cert, _ = self.load_example_keys()
        with open(os.path.join(os.path.dirname(__file__), "example.pem")) as fh:
            cert = fh.read()
        example_file = os.path.join(os.path.dirname(__file__), "example-125.xml")
        XMLVerifier().verify(
            data=etree.parse(example_file),
            x509_cert=cert,
            expect_references=2,
        )

    def test_example_multi_unspecified_reference_count(self):
        cert, _ = self.load_example_keys()
        with open(os.path.join(os.path.dirname(__file__), "example.pem")) as fh:
            cert = fh.read()
        example_file = os.path.join(os.path.dirname(__file__), "example-125.xml")
        res = XMLVerifier().verify(
            data=etree.parse(example_file),
            x509_cert=cert,
            expect_references=True,
        )

        self.assertIsInstance(res, list)
        self.assertEqual(2, len(res))


class TestSignXML(unittest.TestCase, LoadExampleKeys):
    def setUp(self):
        self.example_xml_files = (
            os.path.join(os.path.dirname(__file__), "example.xml"),
            os.path.join(os.path.dirname(__file__), "example2.xml"),
        )
        self.keys = dict(
            hmac=b"secret",
            rsa=rsa.generate_private_key(public_exponent=65537, key_size=2048),
            dsa=dsa.generate_private_key(key_size=1024),
            ecdsa=ec.generate_private_key(curve=ec.SECP384R1()),
        )

    def test_basic_signxml_statements(self):
        self.assertEqual(SignatureMethod.RSA_SHA256.value, "http://www.w3.org/2001/04/xmldsig-more#rsa-sha256")
        self.assertEqual(SignatureConstructionMethod.enveloped, methods.enveloped)
        with self.assertRaisesRegex(InvalidInput, "Unknown signature construction method"):
            XMLSignerWithSHA1(method=None)

        with self.assertRaisesRegex(InvalidInput, "must be an XML element"):
            XMLSigner(signature_algorithm="hmac-sha256").sign("x", key=b"abc")

        digest_algs = list(DigestAlgorithm)
        sig_algs = list(SignatureMethod)
        c14n_algs = {
            "http://www.w3.org/2001/10/xml-exc-c14n#",
            "http://www.w3.org/2001/10/xml-exc-c14n#WithComments",
        }

        def test_case(case):
            digest_alg, sig_alg, method, c14n_alg = case
            data = [etree.parse(f).getroot() for f in self.example_xml_files]
            # FIXME: data.extend(stdlibElementTree.parse(f).getroot() for f in (self.example_xml_files)
            data.append(stdlibElementTree.parse(self.example_xml_files[0]).getroot())
            data.append("x y \n z t\n я\n")
            for d in data:
                if isinstance(d, str) and method != methods.enveloping:
                    continue
                print(digest_alg.name, sig_alg.name, c14n_alg, method, type(d))
                reset_tree(d, method)
                signer = XMLSignerWithSHA1(
                    method=method,
                    signature_algorithm=sig_alg,
                    digest_algorithm=digest_alg,
                    c14n_algorithm=c14n_alg,
                )
                sig_alg_type = "rsa" if "RSA_MGF1" in sig_alg.name else sig_alg.name.split("_")[0].lower()
                signed = signer.sign(
                    d, key=self.keys[sig_alg_type], reference_uri="URI" if method == methods.detached else None
                )
                # print(etree.tostring(signed))
                hmac_key = self.keys["hmac"] if sig_alg_type == "hmac" else None
                expect_config = hmac_only if sig_alg_type == "hmac" else sha1_ok
                verify_kwargs = dict(
                    require_x509=False, hmac_key=hmac_key, validate_schema=True, expect_config=expect_config
                )

                if method == methods.detached:

                    def resolver(uri):
                        if isinstance(d, stdlibElementTree.Element):
                            return etree.fromstring(stdlibElementTree.tostring(d))
                        else:
                            return d

                    verify_kwargs["uri_resolver"] = resolver

                signed_data = etree.tostring(signed)
                XMLVerifier().verify(signed_data, **verify_kwargs)
                XMLVerifier().verify(signed_data, parser=parser, **verify_kwargs)
                res = XMLVerifier().verify(signed_data, id_attribute="Id", **verify_kwargs)
                self.assertIsInstance(res, VerifyResult)
                for attr in "signed_data", "signed_xml", "signature_xml":
                    self.assertTrue(hasattr(res, attr))

                if res.signed_xml is not None:
                    # Ensure the signature is not part of the signed data
                    self.assertIsNone(res.signed_xml.find(".//{http://www.w3.org/2000/09/xmldsig#}Signature"))
                    self.assertNotEqual(res.signed_xml.tag, "{http://www.w3.org/2000/09/xmldsig#}Signature")

                # Ensure the signature was returned
                self.assertEqual(res.signature_xml.tag, "{http://www.w3.org/2000/09/xmldsig#}Signature")

                if method == methods.enveloping:
                    with self.assertRaisesRegex(InvalidInput, "Unable to resolve reference URI"):
                        XMLVerifier().verify(signed_data, id_attribute="X", **verify_kwargs)

                with self.assertRaisesRegex(InvalidInput, "Expected a X.509 certificate based signature"):
                    XMLVerifier().verify(
                        signed_data,
                        hmac_key=hmac_key,
                        uri_resolver=verify_kwargs.get("uri_resolver"),
                        expect_config=expect_config,
                    )

                if method != methods.detached:
                    with self.assertRaisesRegex(InvalidSignature, "Digest mismatch"):
                        mangled_sig = signed_data.replace(b"Austria", b"Mongolia").replace(b"x y", b"a b")
                        XMLVerifier().verify(mangled_sig, **verify_kwargs)

                with self.assertRaises(cryptography.exceptions.InvalidSignature):
                    mangled_sig = signed_data.replace(b"<ds:DigestValue>", b"<ds:DigestValue>!")
                    XMLVerifier().verify(mangled_sig, **verify_kwargs)

                with self.assertRaises(cryptography.exceptions.InvalidSignature):
                    sig_value = re.search(b"<ds:SignatureValue>(.+?)</ds:SignatureValue>", signed_data).group(1)
                    mangled_sig = re.sub(
                        b"<ds:SignatureValue>(.+?)</ds:SignatureValue>",
                        b"<ds:SignatureValue>" + b64encode(b64decode(sig_value)[::-1]) + b"</ds:SignatureValue>",
                        signed_data,
                    )
                    XMLVerifier().verify(mangled_sig, **verify_kwargs)

                with self.assertRaises(etree.XMLSyntaxError):
                    XMLVerifier().verify("", hmac_key=hmac_key, require_x509=False)

                if sig_alg_type == "hmac":
                    with self.assertRaisesRegex(InvalidSignature, "Signature mismatch"):
                        verify_kwargs["hmac_key"] = b"SECRET"
                        XMLVerifier().verify(signed_data, **verify_kwargs)

        executor = ThreadPoolExecutor()
        for _ in executor.map(test_case, itertools.product(digest_algs, sig_algs, methods, c14n_algs)):
            pass

    def test_x509_certs(self):
        verifier = get_verifier_for_year(2015)
        tree = etree.parse(self.example_xml_files[0])
        ca_pem_file = os.path.join(os.path.dirname(__file__), "example-ca.pem").encode("utf-8")
        crt, key = self.load_example_keys()
        for method in methods.enveloped, methods.enveloping:
            data = tree.getroot()
            reset_tree(data, method)
            signer = XMLSigner(method=method, signature_algorithm=SignatureMethod.RSA_SHA256)
            signed = signer.sign(data, key=key, cert=crt)
            signed_data = etree.tostring(signed)
            verifier.verify(signed_data, x509_cert=crt)
            verifier.verify(signed_data, x509_cert=load_pem_x509_certificate(crt))
            verifier.verify(signed_data, x509_cert=crt, cert_subject_name="*.example.com")

            with self.assertRaises(ValueError):
                verifier.verify(signed_data, x509_cert=crt[::-1])

            with self.assertRaises(InvalidSignature):
                verifier.verify(signed_data, x509_cert=crt, cert_subject_name="test")

            # FIXME: create new test case with reconfigured CA/EKU
            with self.assertRaisesRegex(InvalidCertificate, "required EKU not found"):
                verifier.verify(signed_data, ca_pem_file=ca_pem_file)

            with self.assertRaisesRegex(InvalidCertificate, "required EKU not found"):
                verifier.verify(signed_data)

            # TODO: negative: verify with wrong cert, wrong CA

    def test_xmldsig_interop_examples(self):
        ca_pem_file = os.path.join(os.path.dirname(__file__), "interop", "cacert.pem").encode("utf-8")

        verifier = get_verifier_for_year(2015)
        for signature_file in glob(os.path.join(os.path.dirname(__file__), "interop", "*.xml")):
            print("Verifying", signature_file)
            with open(signature_file, "rb") as fh:
                msg = "basicConstraints.cA must not be asserted in an EE certificate"
                with self.assertRaisesRegex(InvalidCertificate, msg):
                    verifier.verify(fh.read(), ca_pem_file=ca_pem_file, expect_config=sha1_ok)

    def test_xmldsig_interop_TR2012(self):
        def get_x509_cert(**kwargs):
            with open(os.path.join(interop_dir, "TR2012", "rsa-cert.der"), "rb") as fh:
                return [load_der_x509_certificate(fh.read())]

        signature_files = glob(os.path.join(interop_dir, "TR2012", "signature*.xml"))
        for signature_file in signature_files:
            print("Verifying", signature_file)
            with open(signature_file, "rb") as fh:
                try:
                    sig = fh.read()
                    XMLVerifier().verify(
                        sig,
                        require_x509=False,
                        hmac_key=b"testkey" if "hmac" in signature_file else None,
                        validate_schema=True,
                        cert_resolver=get_x509_cert if "x509digest" in signature_file else None,
                        expect_config=hmac_only if "hmac" in signature_file else sha1_ok,
                    )
                    sig.decode("utf-8")
                except Exception as e:
                    if "keyinforeference" in signature_file:
                        print("Unsupported test case:", type(e), e)
                    elif "x509digest" in signature_file:
                        assert isinstance(e, InvalidCertificate)
                    else:
                        raise

    def test_xmldsig_interop(self):
        def resolver(uri):
            if uri == "document.xml":
                with open(os.path.join(interop_dir, "phaos-xmldsig-three", uri), "rb") as fh:
                    return fh.read()
            elif uri == "http://www.ietf.org/rfc/rfc3161.txt":
                with open(os.path.join(os.path.dirname(__file__), "rfc3161.txt"), "rb") as fh:
                    return fh.read()
            return None

        def get_x509_cert(signature_file):
            if "windows_store_signature" in signature_file:
                return open(os.path.join(interop_dir, "xml-crypto", "windows_store_certificate.pem")).read()
            elif "pyXMLSecurity" in signature_file:
                return open(os.path.join(interop_dir, "pyXMLSecurity", "test.pem")).read()
            else:
                return None

        def get_ca_pem_file(signature_file):
            if "signature-dsa" in signature_file:
                ca_pem_file = os.path.join(interop_dir, "phaos-xmldsig-three", "certs", "dsa-ca-cert.pem")
            elif "signature-rsa" in signature_file:
                ca_pem_file = os.path.join(interop_dir, "phaos-xmldsig-three", "certs", "rsa-ca-cert.pem")
            elif "aleksey-xmldsig-01-enveloped" in signature_file:
                ca_pem_file = os.path.join(interop_dir, "aleksey-xmldsig-01-enveloped", "cacert.pem")
            elif "aleksey" in signature_file:
                ca_pem_file = os.path.join(interop_dir, "aleksey-xmldsig-01", "cacert.pem")
            elif "wsfederation_metadata" in signature_file:
                ca_pem_file = os.path.join(interop_dir, "xml-crypto", "wsfederation_metadata.pem")
            elif "signature_with_inclusivenamespaces" in signature_file:
                ca_pem_file = os.path.join(interop_dir, "xml-crypto", "signature_with_inclusivenamespaces.pem")
            else:
                return None
            return ca_pem_file.encode("utf-8")

        def cert_resolver(x509_issuer_name, x509_serial_number, x509_digest):
            with open(os.path.join(interop_dir, "phaos-xmldsig-three", "certs", "rsa-cert.pem")) as fh:
                return [fh.read()]

        signature_files = glob(os.path.join(interop_dir, "*", "signature*.xml"))
        signature_files += glob(os.path.join(interop_dir, "aleksey*", "*.xml"))
        signature_files += glob(os.path.join(interop_dir, "xml-crypto", "*.xml"))
        signature_files += glob(os.path.join(interop_dir, "pyXMLSecurity", "*.xml"))
        for signature_file in signature_files:
            print("Verifying", signature_file)
            hmac_key = None
            expect_config = sha1_ok
            if "hmac" in signature_file:
                hmac_key = b"test" if "phaos" in signature_file else b"secret"
                expect_config = hmac_only
            with open(signature_file, "rb") as fh:
                try:
                    sig = fh.read()
                    verifier = get_verifier_for_year(2010 if "phaos" in signature_file else 2014)
                    verifier.excise_empty_xmlns_declarations = True
                    verifier.verify(
                        sig,
                        require_x509=False,
                        hmac_key=hmac_key,
                        validate_schema=True,
                        uri_resolver=resolver,
                        x509_cert=get_x509_cert(signature_file),
                        cert_resolver=cert_resolver if "issuer-serial" in signature_file else None,
                        ca_pem_file=get_ca_pem_file(signature_file),
                        expect_config=expect_config,
                    )
                    decoded_sig = sig.decode("utf-8")
                    if "HMACOutputLength" in decoded_sig or "bad" in signature_file or "expired" in signature_file:
                        raise BaseException("Expected an exception to occur")
                except Exception as e:
                    unsupported_cases = (
                        "xpath-transform",
                        "xslt-transform",
                        "xpointer",
                        "x509-data-ski",
                        "x509-data-subject-name",
                        "x509data",
                        "signature-x509-ski",
                        "signature-x509-is",
                    )
                    bad_interop_cases = (
                        "signature-big",
                        "enveloping-dsa-x509chain",
                        "enveloping-sha512-hmac-sha512",
                        "enveloping-sha512-rsa-sha512",
                        "enveloping-rsa-x509chain",
                        "enveloping-sha1-rsa-sha1",
                        "enveloping-sha224-rsa-sha224",
                        "enveloping-sha256-rsa-sha256",
                        "enveloping-sha384-rsa-sha384",
                    )
                    if signature_file.endswith("expired-cert.xml") or signature_file.endswith(
                        "wsfederation_metadata.xml"
                    ):  # noqa
                        with self.assertRaisesRegex(InvalidCertificate, "cert is not valid at validation time"):
                            raise
                    elif signature_file.endswith("invalid_enveloped_transform.xml"):
                        self.assertIsInstance(e, InvalidSignature)
                        # with self.assertRaisesRegex(ValueError, "Can't remove the root signature node"):
                        #    raise
                    elif "md5" in signature_file or "ripemd160" in signature_file:
                        self.assertIsInstance(e, InvalidInput)
                        # with self.assertRaisesRegex(InvalidInput, "Algorithm .+ is not recognized"):
                        #    raise
                    elif "HMACOutputLength" in sig.decode("utf-8"):
                        self.assertIsInstance(e, (InvalidSignature, InvalidDigest))
                    elif signature_file.endswith("signature-rsa-enveloped-bad-digest-val.xml"):
                        # self.assertIsInstance(e, InvalidDigest)
                        self.assertIsInstance(e, InvalidCertificate)
                    elif signature_file.endswith("signature-rsa-detached-xslt-transform-bad-retrieval-method.xml"):
                        self.assertIsInstance(e, InvalidInput)
                    elif signature_file.endswith("signature-rsa-enveloped-bad-sig.xml"):
                        self.assertIsInstance(e, etree.DocumentInvalid)
                    elif signature_file.endswith("signature-x509-crt.xml"):
                        self.assertIsInstance(e, InvalidCertificate)
                    elif signature_file.endswith("signature-keyname.xml"):
                        self.assertIsInstance(e, InvalidInput)
                    elif signature_file.endswith("signature-x509-sn.xml"):
                        self.assertIsInstance(e, InvalidInput)
                    elif signature_file.endswith("signature-x509-crt-crl.xml"):
                        self.assertIsInstance(e, InvalidCertificate)
                    elif signature_file.endswith("signature-retrievalmethod-rawx509crt.xml"):
                        self.assertIsInstance(e, InvalidInput)
                    elif signature_file.endswith("merlin-xmldsig-twenty-three/signature.xml"):
                        self.assertIsInstance(e, InvalidInput)
                    elif any(x in signature_file for x in unsupported_cases):
                        print("Unsupported test case:", type(e), e)
                    elif any(x in signature_file for x in bad_interop_cases) or "Unable to resolve reference" in str(e):
                        print("Bad interop test case:", type(e), e)
                    elif "Certificate is missing required extension" in str(e):
                        print("IGNORED:", type(e), e)
                    elif "certificate must be an X509v3 certificate" in str(e):
                        print("IGNORED:", type(e), e)
                    elif "basicConstraints.cA must not be asserted in an EE certificate" in str(e):
                        print("IGNORED:", type(e), e)
                    elif "TR2012" not in signature_file:
                        raise

    def test_changing_signature_namespace_prefix(self):
        data = etree.parse(self.example_xml_files[0]).getroot()
        signer = XMLSigner()
        signer.namespaces = dict(digi_sign=namespaces["ds"])
        signed = signer.sign(data, key=self.keys["rsa"])
        signed_data = etree.tostring(signed)
        expected_match = f'<digi_sign:Signature xmlns:digi_sign="{namespaces["ds"]}">'
        self.assertTrue(re.search(expected_match.encode("ascii"), signed_data))

    def test_changing_signature_namespace_prefix_to_default(self):
        data = etree.parse(self.example_xml_files[0]).getroot()
        signer = XMLSigner()
        ns = dict()
        ns[None] = namespaces["ds"]
        signer.namespaces = ns
        signed = signer.sign(data, key=self.keys["rsa"])
        signed_data = etree.tostring(signed)
        expected_match = f'<Signature xmlns="{namespaces["ds"]}">'
        self.assertTrue(re.search(expected_match.encode("ascii"), signed_data))

    def test_elementtree_compat(self):
        data = stdlibElementTree.parse(self.example_xml_files[0]).getroot()
        signer = XMLSigner()
        signer.sign(data, key=self.keys["rsa"])

    saml_test_vectors = [
        """<samlp:Response xmlns:samlp="urn:oasis:names:tc:SAML:2.0:protocol"
                            xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion" ID="responseId">
            <saml:Assertion xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
                            xmlns:xs="http://www.w3.org/2001/XMLSchema" ID="assertionId">
            <ds:Signature xmlns:ds="http://www.w3.org/2000/09/xmldsig#" Id="placeholder" />
            </saml:Assertion>
            </samlp:Response>""",
        """<samlp:Response xmlns:samlp="urn:oasis:names:tc:SAML:2.0:protocol"
                            xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion" Id="responseId">
            <saml:Assertion xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
                            xmlns:xs="http://www.w3.org/2001/XMLSchema" Id="assertionId">
            <ds:Signature xmlns:ds="http://www.w3.org/2000/09/xmldsig#" Id="placeholder" />
            </saml:Assertion>
            <saml:Assertion xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
                            xmlns:xs="http://www.w3.org/2001/XMLSchema" Id="assertion2">
            </saml:Assertion>
            </samlp:Response>""",
    ]

    def test_verify_results_with_nonspecific_reference_count(self):
        crt, key = self.load_example_keys()
        data = etree.fromstring(self.saml_test_vectors[0])
        reference_uri = "assertionId"
        signed_root = XMLSigner().sign(data, reference_uri=reference_uri, key=key, cert=crt)
        res = XMLVerifier().verify(etree.tostring(signed_root), x509_cert=crt, expect_references=True)

        self.assertIsInstance(res, list)
        self.assertEqual(1, len(res))

    def test_reference_uris_and_custom_key_info(self):
        crt, key = self.load_example_keys()

        # Both ID and Id formats. XPath 1 doesn't have case insensitive attribute search
        for d in self.saml_test_vectors:
            data = etree.fromstring(d)
            reference_uri = ["assertionId", "assertion2"] if "assertion2" in d else "assertionId"
            signed_root = XMLSigner().sign(data, reference_uri=reference_uri, key=key, cert=crt)
            res = XMLVerifier().verify(etree.tostring(signed_root), x509_cert=crt, expect_references=True)
            signed_data_root = res[0].signed_xml
            ref = signed_root.xpath(
                "/samlp:Response/saml:Assertion/ds:Signature/ds:SignedInfo/ds:Reference",
                namespaces={
                    "ds": "http://www.w3.org/2000/09/xmldsig#",
                    "saml": "urn:oasis:names:tc:SAML:2.0:assertion",
                    "samlp": "urn:oasis:names:tc:SAML:2.0:protocol",
                },
            )
            self.assertEqual("assertionId", ref[0].attrib["URI"][1:])

            self.assertEqual("{urn:oasis:names:tc:SAML:2.0:assertion}Assertion", signed_data_root.tag)

            # Also test with detached signing
            ref_xpath = "/ds:Signature/ds:SignedInfo/ds:Reference"
            signer = XMLSigner(method=methods.detached)
            s = signer.sign(data, reference_uri=reference_uri, key=key, cert=crt)
            self.assertTrue(s.xpath(ref_xpath + "/ds:Transforms", namespaces=namespaces))
            self.assertTrue(s.xpath(ref_xpath + "/ds:DigestMethod", namespaces=namespaces))
            self.assertTrue(s.xpath(ref_xpath + "/ds:DigestValue", namespaces=namespaces))

            self.assertTrue(s.xpath("/ds:Signature/ds:KeyInfo/ds:X509Data", namespaces=namespaces))
            self.assertFalse(s.xpath("/ds:Signature/ds:KeyInfo/ds:KeyValue", namespaces=namespaces))
            s2 = signer.sign(data, reference_uri=reference_uri, key=key, cert=crt, always_add_key_value=True)
            self.assertTrue(s2.xpath("/ds:Signature/ds:KeyInfo/ds:X509Data", namespaces=namespaces))
            self.assertTrue(s2.xpath("/ds:Signature/ds:KeyInfo/ds:KeyValue", namespaces=namespaces))

            # Test setting custom key info
            wsse_ns = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd"
            with open(os.path.join(os.path.dirname(__file__), "wsse_keyinfo.xml")) as fh:
                custom_key_info = etree.fromstring(fh.read())
            s3 = signer.sign(data, reference_uri=reference_uri, key=key, cert=crt, key_info=custom_key_info)
            self.assertTrue(
                s3.xpath(
                    "/ds:Signature/ds:KeyInfo/wsse:SecurityTokenReference", namespaces=dict(namespaces, wsse=wsse_ns)
                )
            )

            # Test setting both X509Data and KeyInfo
            s4 = XMLSigner().sign(data, reference_uri=reference_uri, key=key, cert=crt, always_add_key_value=True)
            try:
                XMLVerifier().verify(s4, x509_cert=crt)
            except InvalidSignature as e:
                self.assertIn("Expected to find 1 references, but found 2", str(e))
            expect_refs = etree.tostring(s4).decode().count("<ds:Reference")
            XMLVerifier().verify(s4, x509_cert=crt, ignore_ambiguous_key_info=True, expect_references=expect_refs)

    def test_inclusive_namespaces_signing(self):
        # Test exclusive canonicalization with InclusiveNamespace PrefixList
        data = etree.fromstring(self.saml_test_vectors[0])
        reference_uri = "assertionId"
        signer = XMLSigner(
            c14n_algorithm=CanonicalizationMethod.EXCLUSIVE_XML_CANONICALIZATION_1_0,
            signature_algorithm=SignatureMethod.HMAC_SHA256,
        )
        sign_args = dict(data=data, reference_uri=reference_uri, key=b"secret")
        signed_with_insp = signer.sign(inclusive_ns_prefixes=["saml", "samlp", "ds"], **sign_args)
        self.assertEqual(
            signed_with_insp.find(".//ds:SignatureValue", namespaces=namespaces).text,
            "V3HwLySk6TmkPFlqtOU3xCln1Cga7v30rFqy8ZmJITA=",
        )
        signed_without_insp = signer.sign(**sign_args)
        self.assertEqual(
            signed_without_insp.find(".//ds:SignatureValue", namespaces=namespaces).text,
            "2Sk3E2SZwQCqX2STDkplw5JJp1ATAB5wsdRdQBAe/7o=",
        )
        # Test different c14n methods for signature and payload
        ref = SignatureReference(
            URI=reference_uri, c14n_method=CanonicalizationMethod.EXCLUSIVE_XML_CANONICALIZATION_1_0
        )
        sign_args = dict(data=data, reference_uri=[ref], key=b"secret")
        signed = signer.sign(**sign_args)
        self.assertEqual(
            signed.find(".//ds:SignatureValue", namespaces=namespaces).text,
            "2Sk3E2SZwQCqX2STDkplw5JJp1ATAB5wsdRdQBAe/7o=",
        )
        sign_args["reference_uri"][0] = replace(
            sign_args["reference_uri"][0], c14n_method=CanonicalizationMethod.CANONICAL_XML_1_0
        )
        signed2 = signer.sign(**sign_args)
        self.assertEqual(
            signed2.find(".//ds:SignatureValue", namespaces=namespaces).text,
            "8GPAVJstDxHyuoJqec8C0ssji4zfdXanu1YHGlWbfx0=",
        )

        # Test correct default c14n method for payload when c14n transform metadata is omitted
        def _build_transforms_for_reference(transforms_node, reference, exclude_c14n_transform_element=False):
            etree.SubElement(
                transforms_node, ds_tag("Transform"), Algorithm=SignatureConstructionMethod.enveloped.value
            )

        signer._build_transforms_for_reference = _build_transforms_for_reference
        signed3 = signer.sign(**sign_args)
        self.assertEqual(
            signed3.find(".//ds:SignatureValue", namespaces=namespaces).text,
            "/iezjApGBVMMUspj5WyZwIOEw30qLX3Gv576vwFMAbQ=",
        )
        XMLVerifier().verify(signed3, hmac_key=b"secret", require_x509=False)

    def test_excision_of_untrusted_comments(self):
        pass  # TODO: test comments excision

    def test_ws_security(self):
        wsse_dir = os.path.join(interop_dir, "ws-security", "ws.js")
        with open(os.path.join(wsse_dir, "examples", "server_public.pem"), "rb") as fh:
            crt = fh.read()
        data = etree.parse(os.path.join(wsse_dir, "test", "unit", "client", "files", "valid wss resp.xml"))
        XMLVerifier().verify(data, x509_cert=crt, validate_schema=False, expect_references=2, expect_config=sha1_ok)

        data = etree.parse(
            os.path.join(wsse_dir, "test", "unit", "client", "files", "invalid wss resp - changed content.xml")
        )
        with self.assertRaisesRegex(InvalidDigest, "Digest mismatch for reference 0"):
            XMLVerifier().verify(data, x509_cert=crt, validate_schema=False, expect_references=2, expect_config=sha1_ok)

    def test_psha1(self):
        from signxml.util import p_sha1

        a, b, c, d = (
            "grrlUUfhuNwlvQzQ4bV6TT3wA8ieZPltIf4+H7nIvCE=",
            "YLABh3ZmZyiO5gvVLZe9J4JPd9w59KGeTFwE85XlzxE=",
            "Wv3QzY84KfgwSkn1z3QV+LXEoo3nPraZPysJYtA3u4c=",
            "g/uYZmYX7rOm/X7UV4usrvjIPCiWMWwNZJL0ejvz6Y4=",
        )
        self.assertEqual(p_sha1(a, b), c)
        self.assertEqual(p_sha1(b, a), d)

    def test_xml_attacks(self):
        for filename in glob(os.path.join(os.path.dirname(__file__), "defusedxml-test-data", "*.xml")):
            with open(filename, "rb") as fh:
                with self.assertRaises((InvalidInput, etree.XMLSyntaxError)):
                    XMLVerifier().verify(fh.read())

    def test_signature_properties_with_detached_method(self):
        doc = etree.Element("Test", attrib={"Id": "mytest"})
        sigprop = etree.Element("{http://somenamespace}MyCustomProperty")
        sigprop.text = "Some Text"
        cert, key = self.load_example_keys()
        signature = XMLSigner(method=methods.detached).sign(
            doc, cert=cert, key=key, reference_uri="#mytest", signature_properties=sigprop
        )
        fulldoc = b"<root>" + etree.tostring(signature) + etree.tostring(doc) + b"</root>"
        XMLVerifier().verify(etree.fromstring(fulldoc), x509_cert=cert, expect_references=2)

    def test_signature_properties_with_detached_method_re_enveloping(self):
        doc = etree.Element("{http://somenamespace}Test", attrib={"Id": "mytest"})
        sigprop = etree.Element("{http://somenamespace}MyCustomProperty")
        sigprop.text = "Some Text"
        cert, key = self.load_example_keys()
        signer = XMLSigner(method=methods.detached, c14n_algorithm="http://www.w3.org/TR/2001/REC-xml-c14n-20010315")
        signer.namespaces["ns0"] = "http://enveloping.namespace"
        signature = signer.sign(doc, cert=cert, key=key, reference_uri="#mytest", signature_properties=sigprop)
        fulldoc = (
            b'<ns0:root xmlns:ns0="http://enveloping.namespace">'
            + etree.tostring(signature)
            + etree.tostring(doc)
            + b"</ns0:root>"
        )
        XMLVerifier().verify(etree.fromstring(fulldoc), x509_cert=cert, expect_references=2)

    def test_payload_c14n(self):
        doc = etree.fromstring('<abc xmlns="http://example.com"><foo xmlns="">bar</foo></abc>')
        self.assertEqual(
            XMLSignatureProcessor()._c14n(doc, algorithm=CanonicalizationMethod.CANONICAL_XML_1_1),
            b'<abc xmlns="http://example.com"><foo xmlns="">bar</foo></abc>',
        )

    def test_xmlns_insulation_of_reference_c14n(self):
        cert, key = self.load_example_keys()
        doc = etree.fromstring(
            '<rDE xmlns="http://example.com/ns1">'
            '<DE Id="target"><dDVId>9</dDVId><gOpeDE><iTipEmi>1</iTipEmi></gOpeDE></DE>'
            "</rDE>"
        )
        root = XMLSigner().sign(doc, cert=cert, key=key, reference_uri="#target")
        XMLVerifier().verify(root, x509_cert=cert)

    def test_include_c14n_transform_element_by_default(self):
        cert, key = self.load_example_keys()
        doc = etree.fromstring(
            '<rDE xmlns="http://example.com/ns1">'
            '<DE Id="target"><dDVId>9</dDVId><gOpeDE><!-- comment --><iTipEmi>1</iTipEmi></gOpeDE></DE>'
            "</rDE>"
        )
        root = XMLSigner().sign(doc, cert=cert, key=key, reference_uri="#target")
        XMLVerifier().verify(root, x509_cert=cert)
        transform_elements = root.findall(
            "ds:Signature/ds:SignedInfo/ds:Reference/ds:Transforms/ds:Transform", namespaces=namespaces
        )
        transform_algorithms = [el.attrib["Algorithm"] for el in transform_elements]
        self.assertEqual(len(transform_elements), 2)
        self.assertIn("http://www.w3.org/2000/09/xmldsig#enveloped-signature", transform_algorithms)
        self.assertIn("http://www.w3.org/2006/12/xml-c14n11", transform_algorithms)

    def test_exclude_c14n_transform_element_option(self):
        cert, key = self.load_example_keys()
        doc = etree.fromstring(
            '<rDE xmlns="http://example.com/ns1">'
            '<DE Id="target"><dDVId>9</dDVId><gOpeDE><!-- comment --><iTipEmi>1</iTipEmi></gOpeDE></DE>'
            "</rDE>"
        )
        root = XMLSigner(c14n_algorithm=CanonicalizationMethod.CANONICAL_XML_1_0_WITH_COMMENTS).sign(
            doc, cert=cert, key=key, reference_uri="#target", exclude_c14n_transform_element=True
        )

        # The default to use is CANONICAL_XML_1_1 (no comments), and since it's not specified in Transforms,
        # verification without specifying the reference canonicalization algorithm should fail.
        self.assertRaises(
            InvalidDigest,
            XMLVerifier().verify,
            root,
            x509_cert=cert,
        )

        # However, if we use the right configuration, it should verify correctly
        config = SignatureConfiguration(
            default_reference_c14n_method=CanonicalizationMethod.CANONICAL_XML_1_0_WITH_COMMENTS
        )
        XMLVerifier().verify(root, x509_cert=cert, expect_config=config)
        transform_elements = root.findall(
            "ds:Signature/ds:SignedInfo/ds:Reference/ds:Transforms/ds:Transform", namespaces=namespaces
        )
        transform_algorithms = [el.attrib["Algorithm"] for el in transform_elements]
        self.assertEqual(len(transform_elements), 1)
        self.assertIn("http://www.w3.org/2000/09/xmldsig#enveloped-signature", transform_algorithms)
        self.assertNotIn("http://www.w3.org/2006/12/xml-c14n11", transform_algorithms)

    def test_verify_config(self):
        data = etree.parse(self.example_xml_files[0]).getroot()
        cert, key = self.load_example_keys()
        signer = XMLSigner()
        signed = signer.sign(data, cert=cert, key=key)
        verifier = XMLVerifier()
        verifier.verify(signed, x509_cert=cert)
        config = SignatureConfiguration(location="./foo/bar/")
        with self.assertRaisesRegex(InvalidInput, "Expected to find XML element Signature in data"):
            verifier.verify(signed, x509_cert=cert, expect_config=config)
        config = SignatureConfiguration(signature_methods=[])
        with self.assertRaisesRegex(InvalidInput, "Signature method RSA_SHA256 forbidden by configuration"):
            verifier.verify(signed, x509_cert=cert, expect_config=config)
        config = SignatureConfiguration(digest_algorithms=[DigestAlgorithm.SHA3_512])
        with self.assertRaisesRegex(InvalidInput, "Digest algorithm SHA256 forbidden by configuration"):
            verifier.verify(signed, x509_cert=cert, expect_config=config)
        config = SignatureConfiguration(digest_algorithms=[])
        with self.assertRaisesRegex(InvalidInput, "Digest algorithm SHA256 forbidden by configuration"):
            verifier.verify(signed, x509_cert=cert, expect_config=config)

    def test_sha1_policy(self):
        data = etree.parse(self.example_xml_files[0]).getroot()
        cert, key = self.load_example_keys()
        with self.assertRaisesRegex(InvalidInput, "SHA1-based algorithms are not supported"):
            XMLSigner(signature_algorithm=SignatureMethod.RSA_SHA1)
        signer = XMLSignerWithSHA1(signature_algorithm=SignatureMethod.RSA_SHA1, digest_algorithm=DigestAlgorithm.SHA1)
        signed = signer.sign(data, cert=cert, key=key)
        verifier = XMLVerifier()
        with self.assertRaisesRegex(InvalidInput, "Signature method RSA_SHA1 forbidden by configuration"):
            verifier.verify(signed, x509_cert=cert)
        verifier.verify(signed, x509_cert=cert, expect_config=sha1_ok)


class TestPartialDelivery(unittest.TestCase, LoadExampleKeys):
    """
    Tests for partial delivery of signed documents: XMLSigner(...).sign(..., omittable_ids=...) and
    XMLVerifier().verify(..., allow_omissions=True).
    """

    def setUp(self):
        self.cert, self.key = self.load_example_keys()

    def load_example_doc_with_ids(self):
        doc = etree.parse(os.path.join(os.path.dirname(__file__), "example.xml")).getroot()
        for country in doc.findall("country"):
            country.set("Id", country.get("name"))
        return doc

    @staticmethod
    def make_nested_doc():
        return etree.fromstring(
            '<root><section Id="S1"><item Id="I1">a<sub Id="U1">deep</sub></item></section>'
            '<item Id="I2">b</item></root>'
        )

    def sign_and_publish(self, doc, reference_uri, omittable_ids):
        signature = XMLSigner(method=methods.detached).sign(
            doc, key=self.key, cert=self.cert, reference_uri=reference_uri, omittable_ids=omittable_ids
        )
        # Publish: keep the original root and append the signature as a direct child of it
        doc.append(signature)
        return etree.tostring(doc)

    def verify_partial(self, data, **kwargs):
        kwargs.setdefault("expect_config", SignatureConfiguration(expect_references=True))
        return XMLVerifier().verify(data, x509_cert=self.cert, allow_omissions=True, **kwargs)

    @staticmethod
    def drop_elements(data, *ids):
        doc = etree.fromstring(data)
        for id_ in ids:
            element = doc.xpath(".//*[@Id=$id_]", id_=id_)[0]
            element.getparent().remove(element)
        return etree.tostring(doc)

    def test_partial_delivery_example(self):
        # Sign three segments of the document, authorizing omission of the Singapore segment
        doc = self.load_example_doc_with_ids()
        signature = XMLSigner(method=methods.detached).sign(
            doc,
            key=self.key,
            cert=self.cert,
            reference_uri=["#Liechtenstein", "#Singapore", "#Panama"],
            omittable_ids=["Singapore"],
        )
        # Publish: keep the original root and append the returned signature as its direct child
        doc.append(signature)
        signed_document = etree.tostring(doc)

        # The omission authorization is protected by the signature, so it survives save/reload
        with tempfile.NamedTemporaryFile(delete=False, suffix=".xml") as fh:
            fh.write(signed_document)
            path = fh.name
        try:
            with open(path, "rb") as fh:
                reloaded_document = fh.read()
        finally:
            os.unlink(path)

        config = SignatureConfiguration(expect_references=True)
        # Full delivery: all three segments verify, in signature reference order
        results = XMLVerifier().verify(
            reloaded_document, x509_cert=self.cert, expect_config=config, allow_omissions=True
        )
        self.assertEqual([r.signed_xml.get("Id") for r in results], ["Liechtenstein", "Singapore", "Panama"])

        # Partial delivery: the authorized segment may be omitted; the rest still verifies
        partial_document = self.drop_elements(reloaded_document, "Singapore")
        results = XMLVerifier().verify(
            partial_document, x509_cert=self.cert, expect_config=config, allow_omissions=True
        )
        self.assertEqual([r.signed_xml.get("Id") for r in results], ["Liechtenstein", "Panama"])

        # Omitting a segment that was not authorized for omission fails verification
        with self.assertRaises(InvalidSignature):
            XMLVerifier().verify(
                self.drop_elements(reloaded_document, "Panama"),
                x509_cert=self.cert,
                expect_config=config,
                allow_omissions=True,
            )

    def test_omittable_ids_empty_list_means_all_mandatory(self):
        doc = self.load_example_doc_with_ids()
        signed_document = self.sign_and_publish(doc, ["#Liechtenstein", "#Singapore", "#Panama"], omittable_ids=[])
        # The authorization object is emitted even when no omissions are authorized
        sig = etree.fromstring(signed_document).find("{http://www.w3.org/2000/09/xmldsig#}Signature")
        self.assertIsNotNone(sig.find("{http://www.w3.org/2000/09/xmldsig#}Object"))
        results = self.verify_partial(signed_document)
        self.assertEqual(3, len(results))
        for omitted in "Liechtenstein", "Singapore", "Panama":
            with self.assertRaises(InvalidSignature):
                self.verify_partial(self.drop_elements(signed_document, omitted))

    def test_nested_reference_targets_form_one_group(self):
        references = ["#S1", "#I1", "#U1", "#I2"]
        # S1 contains I1 contains U1, so {S1, I1, U1} must be delivered together or omitted together
        signed_document = self.sign_and_publish(self.make_nested_doc(), references, ["S1", "I1", "U1"])
        results = self.verify_partial(signed_document)
        self.assertEqual([r.signed_xml.get("Id") for r in results], ["S1", "I1", "U1", "I2"])
        # Omitting S1 omits the whole group; I2 remains and verifies
        results = self.verify_partial(self.drop_elements(signed_document, "S1"))
        self.assertEqual([r.signed_xml.get("Id") for r in results], ["I2"])
        # I2 is not omittable
        with self.assertRaises(InvalidSignature):
            self.verify_partial(self.drop_elements(signed_document, "I2"))
        # Omitting only I1 breaks the group (and the digest of S1)
        with self.assertRaises(InvalidSignature):
            self.verify_partial(self.drop_elements(signed_document, "I1"))

    def test_group_is_omittable_only_if_every_member_is_authorized(self):
        references = ["#S1", "#I1", "#U1", "#I2"]
        # S1 is not in omittable_ids, so the whole nested group {S1, I1, U1} is mandatory
        signed_document = self.sign_and_publish(self.make_nested_doc(), references, ["I1", "U1"])
        results = self.verify_partial(signed_document)
        self.assertEqual(4, len(results))
        with self.assertRaises(InvalidSignature):
            self.verify_partial(self.drop_elements(signed_document, "S1"))
        with self.assertRaises(InvalidSignature):
            self.verify_partial(self.drop_elements(signed_document, "I1"))

    def test_group_cannot_be_split_by_rearranging_the_document(self):
        references = ["#S1", "#I1", "#U1", "#I2"]
        signed_document = self.sign_and_publish(self.make_nested_doc(), references, ["S1", "I1", "U1"])
        # Omit S1 but keep I1 by moving it out of the omitted subtree: the group is only
        # partially delivered, which must be rejected
        doc = etree.fromstring(signed_document)
        section = doc.find("section")
        doc.append(section.find("item"))
        doc.remove(section)
        with self.assertRaises(InvalidSignature):
            self.verify_partial(etree.tostring(doc))

    def test_results_follow_business_reference_order(self):
        doc = self.load_example_doc_with_ids()
        signed_document = self.sign_and_publish(
            doc, ["#Panama", "#Liechtenstein", "#Singapore"], omittable_ids=["Singapore"]
        )
        results = self.verify_partial(self.drop_elements(signed_document, "Singapore"))
        self.assertEqual([r.signed_xml.get("Id") for r in results], ["Panama", "Liechtenstein"])

    def test_expect_references_counts_business_references(self):
        doc = self.load_example_doc_with_ids()
        signed_document = self.sign_and_publish(
            doc, ["#Liechtenstein", "#Singapore", "#Panama"], omittable_ids=["Singapore"]
        )
        # The signature contains 3 business references plus 1 omission authorization reference
        signature = etree.fromstring(signed_document).find("{http://www.w3.org/2000/09/xmldsig#}Signature")
        refs = signature.findall(".//{http://www.w3.org/2000/09/xmldsig#}Reference")
        self.assertEqual(4, len(refs))
        config = SignatureConfiguration(expect_references=3)
        results = self.verify_partial(signed_document, expect_config=config)
        self.assertEqual(3, len(results))
        # The count applies to the references in the signature, not the delivered subset
        results = self.verify_partial(self.drop_elements(signed_document, "Singapore"), expect_config=config)
        self.assertEqual(2, len(results))
        with self.assertRaises(InvalidSignature):
            self.verify_partial(signed_document, expect_config=SignatureConfiguration(expect_references=4))

    def test_omission_authorization_is_signature_protected(self):
        doc = self.load_example_doc_with_ids()
        signed_document = self.sign_and_publish(doc, ["#Liechtenstein", "#Singapore"], omittable_ids=["Singapore"])
        # Tampering with the authorization content invalidates its reference digest
        tampered = etree.fromstring(signed_document)
        ns = "{https://github.com/XML-Security/signxml/omissions}"
        tampered.find(f".//{ns}Reference").text = "Liechtenstein"
        with self.assertRaises(InvalidSignature):
            self.verify_partial(etree.tostring(tampered))

        # Removing the authorization object removes the authorization
        tampered = etree.fromstring(signed_document)
        obj = tampered.find(".//{http://www.w3.org/2000/09/xmldsig#}Object")
        obj.getparent().remove(obj)
        with self.assertRaises(InvalidSignature):
            self.verify_partial(etree.tostring(tampered))

        # An authorization that names an unreferenced id is invalid
        tampered = etree.fromstring(signed_document)
        tampered.find(f".//{ns}Reference").text = "Nosuchid"
        with self.assertRaises(InvalidSignature):
            self.verify_partial(etree.tostring(tampered))

    def test_missing_authorization_and_ambiguous_targets(self):
        doc = self.load_example_doc_with_ids()
        # Signatures created without omittable_ids carry no authorization
        signed_document = self.sign_and_publish(doc, ["#Liechtenstein", "#Singapore"], omittable_ids=None)
        with self.assertRaises(InvalidSignature):
            self.verify_partial(signed_document)

        # A duplicate Id in the delivered document makes the reference ambiguous
        signed_document = self.sign_and_publish(doc, ["#Liechtenstein"], omittable_ids=[])
        tampered = etree.fromstring(signed_document)
        tampered.append(etree.fromstring('<country Id="Liechtenstein"><rank>0</rank></country>'))
        with self.assertRaises(InvalidSignature):
            self.verify_partial(etree.tostring(tampered))

    def test_payload_tampering_fails(self):
        doc = self.load_example_doc_with_ids()
        signed_document = self.sign_and_publish(doc, ["#Liechtenstein", "#Singapore"], omittable_ids=["Singapore"])
        tampered = etree.fromstring(signed_document)
        tampered.find("country[@Id='Liechtenstein']/rank").text = "999"
        with self.assertRaises(InvalidSignature):
            self.verify_partial(etree.tostring(tampered))

    def test_allow_omissions_defaults_to_false_and_old_usage_is_unchanged(self):
        doc = self.load_example_doc_with_ids()
        signed_document = self.sign_and_publish(doc, ["#Liechtenstein", "#Singapore"], omittable_ids=["Singapore"])
        # Without allow_omissions, all references (including the authorization) must be present
        results = XMLVerifier().verify(
            signed_document, x509_cert=self.cert, expect_config=SignatureConfiguration(expect_references=3)
        )
        self.assertEqual(3, len(results))
        # Partial deliveries are rejected the same way as before
        with self.assertRaises(InvalidInput):
            XMLVerifier().verify(
                self.drop_elements(signed_document, "Singapore"),
                x509_cert=self.cert,
                expect_config=SignatureConfiguration(expect_references=True),
            )

    def test_invalid_omittable_ids_inputs(self):
        signer = XMLSigner(method=methods.detached)
        good_doc = self.load_example_doc_with_ids()
        references = ["#Liechtenstein", "#Singapore"]

        def sign(doc=good_doc, reference_uri=references, omittable_ids=[], method=methods.detached):
            return XMLSigner(method=method).sign(
                doc, key=self.key, cert=self.cert, reference_uri=reference_uri, omittable_ids=omittable_ids
            )

        with self.assertRaises(InvalidInput):
            sign(omittable_ids=["Nosuchid"])  # unknown id
        with self.assertRaises(InvalidInput):
            sign(omittable_ids=["Singapore", "Singapore"])  # duplicate id
        with self.assertRaises(InvalidInput):
            sign(omittable_ids="Singapore")  # not a list
        with self.assertRaises(InvalidInput):
            sign(omittable_ids=[5])  # non-string entry
        with self.assertRaises(InvalidInput):
            sign(reference_uri=["#Liechtenstein", "#Liechtenstein"])  # duplicate URI
        with self.assertRaises(InvalidInput):
            sign(reference_uri=["Liechtenstein"])  # URI without '#'
        with self.assertRaises(InvalidInput):
            sign(reference_uri=["#"])  # empty id
        with self.assertRaises(InvalidInput):
            sign(reference_uri=["#Nosuchid"])  # unresolvable target
        with self.assertRaises(InvalidInput):
            sign(reference_uri=None)  # reference_uri is required
        with self.assertRaises(InvalidInput):
            sign(method=methods.enveloped)  # only detached is supported
        with self.assertRaises(InvalidInput):
            sign(doc=etree.fromstring('<root><a Id="x"/><b Id="x"/></root>'), reference_uri=["#x"])  # ambiguous
        with self.assertRaises(InvalidInput):
            sign(doc=etree.fromstring('<root><a ID="x"/></root>'), reference_uri=["#x"])  # Id must be namespace-less
        # omittable_ids=None (the default) emits no authorization and signs as before
        signature = sign(omittable_ids=None)
        self.assertIsNone(signature.find("{http://www.w3.org/2000/09/xmldsig#}Object"))


class TestAttachments(unittest.TestCase, LoadExampleKeys):
    """
    Tests for signing documents together with separately stored attachments:
    XMLSigner(...).sign(..., attachment_openers=...) and XMLVerifier().verify(..., attachment_openers=..., output_dir=...).
    """

    def setUp(self):
        self.cert, self.key = self.load_example_keys()
        self.dest_root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dest_root, ignore_errors=True)

    def load_doc(self):
        return etree.parse(os.path.join(os.path.dirname(__file__), "example.xml")).getroot()

    def new_dest(self):
        return os.path.join(self.dest_root, "out-" + next(tempfile._get_candidate_names()))

    @staticmethod
    def make_openers(mapping, opened=None):
        def make_opener(name, data):
            def opener():
                if opened is not None:
                    opened[name] = opened.get(name, 0) + 1
                return NonSeekableStream(data)

            return opener

        return {name: make_opener(name, data) for name, data in mapping.items()}

    def sign(self, doc=None, files=None):
        if doc is None:
            doc = self.load_doc()
        return XMLSigner().sign(doc, key=self.key, cert=self.cert, attachment_openers=files)

    def verify(self, signed, files, dest, **kwargs):
        kwargs.setdefault("x509_cert", self.cert)
        return XMLVerifier().verify(signed, attachment_openers=files, output_dir=dest, **kwargs)

    def test_roundtrip(self):
        payloads = {"a.txt": b"hello", "empty.bin": b"", "nested_dir_like.name": b"<x/>"}
        sign_opened, verify_opened = {}, {}
        signed = etree.tostring(self.sign(files=self.make_openers(payloads, sign_opened)))
        dest = self.new_dest()
        result = self.verify(signed, self.make_openers(payloads, verify_opened), dest)
        self.assertEqual(sign_opened, {name: 1 for name in payloads})
        self.assertEqual(verify_opened, {name: 1 for name in payloads})
        self.assertEqual(sorted(os.listdir(dest)), sorted(payloads))
        for name, data in payloads.items():
            with open(os.path.join(dest, name), "rb") as fh:
                self.assertEqual(fh.read(), data)
        self.assertEqual(result.signed_xml.tag, "data")
        self.assertIsNone(result.signed_xml.find(".//{http://www.w3.org/2000/09/xmldsig#}Signature"))

    def test_uri_resolver_is_not_used_for_attachments(self):
        files = self.make_openers({"a.txt": b"hello"})

        def resolver(uri):
            raise AssertionError("uri_resolver must not be used")

        signed = etree.tostring(self.sign(files=files))
        self.verify(signed, files, self.new_dest(), uri_resolver=resolver)

    def test_existing_output_dir(self):
        files = self.make_openers({"a.txt": b"hello"})
        signed = etree.tostring(self.sign(files=files))
        dest = self.new_dest()
        self.verify(signed, files, dest)
        with self.assertRaises(FileExistsError):
            self.verify(signed, files, dest)
        self.assertEqual(sorted(os.listdir(dest)), ["a.txt"])

    def test_concurrent_publication(self):
        files = self.make_openers({"a.txt": b"hello"})
        signed = etree.tostring(self.sign(files=files))
        dest = self.new_dest()
        outcomes = []

        def worker():
            try:
                self.verify(signed, files, dest)
                outcomes.append("ok")
            except FileExistsError:
                outcomes.append("exists")

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(outcomes.count("ok"), 1)
        self.assertEqual(outcomes.count("exists"), 7)
        self.assertEqual(sorted(os.listdir(dest)), ["a.txt"])
        self.assertEqual([name for name in os.listdir(self.dest_root) if name.startswith(".")], [])

    def test_mismatched_attachment_inputs(self):
        files = self.make_openers({"a.txt": b"hello", "b.txt": b"world"})
        signed = etree.tostring(self.sign(files=files))
        with self.assertRaises(InvalidSignature):  # missing name
            self.verify(signed, self.make_openers({"a.txt": b"hello"}), self.new_dest())
        with self.assertRaises(InvalidSignature):  # extra name
            self.verify(
                signed, self.make_openers({**{"a.txt": b"hello", "b.txt": b"world", "c.txt": b"!"}}), self.new_dest()
            )
        with self.assertRaises(InvalidSignature):  # tampered content
            self.verify(signed, self.make_openers({"a.txt": b"hello", "b.txt": b"WRONG"}), self.new_dest())
        self.assertFalse(any(os.scandir(self.dest_root)))

    def test_tampered_catalog_fails_verification(self):
        files = self.make_openers({"a.txt": b"hello"})
        signed = etree.fromstring(etree.tostring(self.sign(files=files)))
        digest_value = signed.find(
            ".//at:Attachment/ds:DigestValue", namespaces={"at": "urn:signxml:attachments", "ds": namespaces.ds}
        )
        digest_value.text = "AAAA"
        with self.assertRaises(InvalidSignature):
            self.verify(etree.tostring(signed), files, self.new_dest())

    def test_tampered_document_fails_verification(self):
        files = self.make_openers({"a.txt": b"hello"})
        signed = etree.fromstring(etree.tostring(self.sign(files=files)))
        signed.find("country/rank").text = "999"
        with self.assertRaises(InvalidSignature):
            self.verify(etree.tostring(signed), files, self.new_dest())

    def test_io_errors_are_os_errors_and_clean_up(self):
        files = self.make_openers({"a.txt": b"hello"})
        signed = etree.tostring(self.sign(files=files))

        class FailingStream:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read(self, n=-1):
                raise OSError("I/O failure")

        dest = self.new_dest()
        with self.assertRaises(OSError):
            self.verify(signed, {"a.txt": FailingStream}, dest)
        self.assertFalse(os.path.exists(dest))
        self.assertEqual([name for name in os.listdir(self.dest_root) if name.startswith(".")], [])

    def test_invalid_inputs(self):
        good = self.make_openers({"a.txt": b"hello"})
        doc = self.load_doc()
        for name in ("", "a" * 65, "a/b", "a b", ".a", "-a", "_a", "attachmentä"):
            with self.assertRaises(InvalidInput):
                self.sign(doc=doc, files={name: good["a.txt"]})
        with self.assertRaises(InvalidInput):
            self.sign(doc=doc, files={})
        with self.assertRaises(InvalidInput):
            self.sign(doc=doc, files={"a.txt": b"not callable"})
        for method in (methods.detached, methods.enveloping):
            with self.assertRaises(InvalidInput):
                XMLSigner(method=method).sign(doc, key=self.key, cert=self.cert, attachment_openers=good)
        with self.assertRaises(InvalidSignature):
            self.verify(etree.tostring(self.sign(files=good)), good, self.new_dest(), x509_cert=None)
        with self.assertRaises(InvalidSignature):
            XMLVerifier().verify(
                etree.tostring(self.sign(files=good)), attachment_openers=good, output_dir=self.new_dest()
            )
        with self.assertRaises(InvalidSignature):
            XMLVerifier().verify(etree.tostring(self.sign(files=good)), x509_cert=self.cert, attachment_openers=good)
        with self.assertRaises(InvalidSignature):
            XMLVerifier().verify(etree.tostring(self.sign(files=good)), x509_cert=self.cert, output_dir=self.new_dest())

    def test_missing_parent_directory(self):
        files = self.make_openers({"a.txt": b"hello"})
        signed = etree.tostring(self.sign(files=files))
        parent = os.path.join(self.dest_root, "does-not-exist")
        with self.assertRaises(InvalidInput):
            self.verify(signed, files, os.path.join(parent, "out"))

    def test_attachments_none_behaves_as_before(self):
        signed = XMLSigner().sign(self.load_doc(), key=self.key, cert=self.cert)
        self.assertIsInstance(XMLVerifier().verify(etree.tostring(signed), x509_cert=self.cert), VerifyResult)


class NonSeekableStream:
    """A binary stream that supports ``with`` and bounded reads, but cannot seek."""

    def __init__(self, data, max_chunk=1024):
        self._data = data
        self._position = 0
        self._max_chunk = max_chunk
        self.read_sizes = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, n=-1):
        self.read_sizes.append(n)
        chunk_size = self._max_chunk if n is None or n < 0 else min(n, self._max_chunk)
        chunk = self._data[self._position : self._position + chunk_size]
        self._position += len(chunk)
        return chunk


class TestAttachmentsStreaming(unittest.TestCase, LoadExampleKeys):
    def setUp(self):
        self.cert, self.key = self.load_example_keys()
        self.dest_root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dest_root, ignore_errors=True)

    def test_bounded_reads_and_zero_byte_files(self):
        data = os.urandom(300_000)
        streams = {}

        def opener_for(name, payload):
            def opener():
                stream = NonSeekableStream(payload, max_chunk=10_000)
                streams[name] = stream
                return stream

            return opener

        files = {"big.bin": opener_for("big.bin", data), "empty.bin": opener_for("empty.bin", b"")}
        doc = etree.parse(os.path.join(os.path.dirname(__file__), "example.xml")).getroot()
        signed = etree.tostring(XMLSigner().sign(doc, key=self.key, cert=self.cert, attachment_openers=files))
        self.assertEqual(set(streams["big.bin"].read_sizes), {65536})
        dest = os.path.join(self.dest_root, "out")
        XMLVerifier().verify(signed, x509_cert=self.cert, attachment_openers=files, output_dir=dest)
        self.assertEqual(set(streams["big.bin"].read_sizes), {65536})
        with open(os.path.join(dest, "big.bin"), "rb") as fh:
            self.assertEqual(fh.read(), data)
        self.assertEqual(os.path.getsize(os.path.join(dest, "empty.bin")), 0)


class TestXAdES(unittest.TestCase, LoadExampleKeys):
    expect_references = {
        "factura_ejemplo2_32v1.xml": 3,
        "dss1770.xml": 3,
        "xades-fake-counter-signature.xml": 3,
        "Signature-X-SK_DIT-1.xml": 5,
        "Signature-X-HR_FIN-1.xml": 5,
        "TEST_S1a_C1a_InTL_VALID.xml": 3,
        "Signature-X-CZ_SEF-4.xml": 4,
        "Signature-X-FR_NOT-3.xml": 3,
        "Signature-X-CZ_SEF-5.xml": 4,
        "xades-counter-signature-injected.xml": 3,
        "11068_signed.xml": 3,
        "signature_property_signed.xml": 3,
        "nonconformant-Signature-X-ES-100.xml": 3,
        "nonconformant-Signature-X-ES-103.xml": 3,
        "nonconformant-dss1770.xml": 3,
    }
    signature_policy = XAdESSignaturePolicy(
        Identifier="urn:sbr:signature-policy:xml:2.0",
        Description="Test description",
        DigestMethod=DigestAlgorithm.SHA256,
        DigestValue="sVHhN1eqNH/PZ1B6h//ehyC1OwRQOrz/tJ3ZYaRrBgA=",
    )
    claimed_roles = ["signer"]
    data_object_format = XAdESDataObjectFormat(Description="Important Document", MimeType="text/xml")

    def test_xades_roundtrip(self):
        cert, key = self.load_example_keys()
        with open(os.path.join(os.path.dirname(__file__), "example.xml"), "rb") as fh:
            doc = etree.parse(fh)
        signer = XAdESSigner(
            signature_policy=self.signature_policy,
            claimed_roles=self.claimed_roles,
            data_object_format=self.data_object_format,
        )
        signed_doc = signer.sign(doc, key=key, cert=cert)

        for ref in signed_doc.findall(".//{http://www.w3.org/2000/09/xmldsig#}Reference"):
            if "SignedProperties" in ref.get("URI"):
                self.assertEqual(ref.get("Type"), "http://uri.etsi.org/01903#SignedProperties")

        verifier = XAdESVerifier()
        verify_results = verifier.verify(
            signed_doc, x509_cert=cert, expect_references=3, expect_signature_policy=self.signature_policy
        )
        self.assertIsInstance(verify_results[1], XAdESVerifyResult)
        self.assertTrue(hasattr(verify_results[1], "signed_properties"))

    def test_xades_interop_examples(self):
        error_conditions = {
            "altered": InvalidSignature,
            "newlines": InvalidSignature,
            "unsupported-signature-algorithm": InvalidInput,
            "corrupted-cert": etree.DocumentInvalid,  # FIXME - flaky validation
            "cert-v2-wrong-digest": InvalidDigest,
            "wrong-sign-cert-digest": InvalidDigest,
            "nonconformant-X_BE_CONN_10": InvalidDigest,
            "sigPolStore-noDigest": InvalidInput,
        }
        for sig_file in glob(os.path.join(os.path.dirname(__file__), "xades", "*.xml")):
            print("Verifying", sig_file)
            with open(sig_file, "rb") as fh:
                doc = etree.parse(fh)
            cert = doc.find(".//{http://www.w3.org/2000/09/xmldsig#}X509Certificate").text
            kwargs = dict(
                x509_cert=cert,
                expect_references=self.expect_references.get(os.path.basename(sig_file), 2),
                expect_config=xades_sha1_ok,
            )
            if "nonconformant" in sig_file:
                kwargs.update(validate_schema=False)
            if "sigPolStore" in sig_file:
                kwargs.update(expect_signature_policy=self.signature_policy)
            for condition, error in error_conditions.items():
                if condition in sig_file:
                    with self.assertRaises(error):
                        XAdESVerifier().verify(doc, **kwargs)
                    break
            else:
                XAdESVerifier().verify(doc, **kwargs)


if __name__ == "__main__":
    unittest.main()
