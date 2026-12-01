import os
import shutil
import tempfile
from base64 import b64decode
from dataclasses import dataclass, replace
from typing import IO, Callable, FrozenSet, List, Mapping, Optional, Tuple, Union
from warnings import warn

import cryptography.exceptions
from cryptography import x509
from cryptography.hazmat.primitives.asymmetric import dsa, ec, rsa, utils
from cryptography.hazmat.primitives.asymmetric.padding import MGF1, PSS, AsymmetricPadding, PKCS1v15
from cryptography.hazmat.primitives.hashes import Hash
from cryptography.hazmat.primitives.hmac import HMAC
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_der_public_key
from lxml import etree

from .algorithms import (
    CanonicalizationMethod,
    DigestAlgorithm,
    SignatureConstructionMethod,
    SignatureMethod,
    digest_algorithm_implementations,
)
from .attachments import (
    ATTACHMENTS_OBJECT_ID,
    ATTACHMENT_READ_CHUNK_SIZE,
    parse_attachment_catalog,
    validate_attachment_openers,
)
from .exceptions import InvalidCertificate, InvalidDigest, InvalidInput, InvalidSignature, SignXMLException
from .processor import XMLSignatureProcessor
from .util import (
    OMISSION_AUTHORIZATION_OBJECT_ID,
    X509CertChainVerifier,
    _remove_sig,
    add_pem_header,
    bits_to_bytes_unit,
    bytes_to_long,
    ds_tag,
    namespaces,
    om_tag,
)


@dataclass(frozen=True)
class SignatureConfiguration:
    """
    A container holding signature settings that will be used to assert properties of the signature.
    """

    require_x509: bool = True
    """
    If ``True``, a valid X.509 certificate-based signature with an established chain of trust is required to
    pass validation. If ``False``, other types of valid signatures (e.g. HMAC or RSA public key) are accepted.

    Ensure you establish trust: to specify an HMAC shared secret that will be required to be used by the signature, use
    the ``hmac_key`` parameter. If ``require_x509`` is ``False`` and no ``hmac_key`` is set, any valid XML signature
    satisfying the other SignatureConfiguration parameters will be accepted, regardless of the key used. You must then
    establish trust by examining the ``VerifyResult`` contents, in particular asserting on the value of ``signature_key``.
    """

    location: str = ".//"
    """
    XPath location where the signature tag will be expected. By default, the signature tag is expected to be a child of
    the top level element (i.e. enveloped at the top level). If your signature is enveloping (i.e. the ``ds:Signature``
    tag is itself the top level tag), it is recommended that you set this to ``./``. If your signature is nested
    elsewhere in the document, you can reference the full path as ``./{ns}Tag1/{ns}Tag2/{ns}Tag3/``. If you wish to
    search for the signature anywhere in the document, you can set this to ``.//``.
    """

    expect_references: Union[int, bool] = 1
    """
    Number of references to expect in the signature. If this is not 1, an array of VerifyResults is returned.
    If set to a non-integer, any number of references is accepted (otherwise a mismatch raises an error).
    """

    signature_methods: FrozenSet[SignatureMethod] = frozenset(sm for sm in SignatureMethod if "SHA1" not in sm.name)
    """
    Set of acceptable signature methods (signature algorithms). Any signature generated using an algorithm not listed
    here will fail verification. It is recommended that you restrict this set to only methods expected to be used in
    signatures handled by your application.
    """

    digest_algorithms: FrozenSet[DigestAlgorithm] = frozenset(da for da in DigestAlgorithm if "SHA1" not in da.name)
    """
    Set of acceptable digest algorithms. Any signature or reference transform generated using an algorithm not listed
    here will cause verification to fail. It is recommended that you restrict this set to only methods expected to be
    used in signatures handled by your application.
    """

    ignore_ambiguous_key_info: bool = False
    """
    Ignore the presence of a KeyValue element when X509Data is present in the signature and used for verifying.
    The presence of both elements is an ambiguity and a security hazard. The public key used to sign the
    document is already encoded in the certificate (which is in X509Data), so the verifier must either ignore
    KeyValue or make sure it matches what's in the certificate. SignXML does not implement the functionality
    necessary to match the keys, and throws an InvalidInput error instead. Set this to True to bypass the error
    and validate the signature using X509Data only.
    """

    default_reference_c14n_method: CanonicalizationMethod = CanonicalizationMethod.CANONICAL_XML_1_1
    """
    The default canonicalization method to use for referenced data structures, if there is no canonicalization
    algorithm specified in the Transforms element. In most cases, it should not be necessary to override this
    setting; SignedInfo should include every transformation that were applied to the reference before creating
    the digests and signature, but there are some uses of XML Signatures where the canonicalization method is
    fixed, and not added to the Transforms. This setting can be used to validate signatures in those use-cases.
    """


@dataclass(frozen=True)
class VerifyResult:
    """
    This is a dataclass representing structured data returned by :func:`signxml.XMLVerifier.verify`. The results of a
    verification contain the signed bytes, the parsed signed XML, the parsed signature XML, and the key that was used
    to verify the signature. Example usage:

        verified_data = signxml.XMLVerifier().verify(input_data).signed_xml
    """

    signed_data: bytes
    "The binary data as it was signed"

    signed_xml: Optional[etree._Element]
    "The signed data parsed as XML (or None if parsing failed)"

    signature_xml: etree._Element
    "The signature element parsed as XML"

    signature_key: bytes
    "The cryptographic key that was used to verify the signature, in PEM format (for asymmetric keys) or raw secret bytes (for HMAC keys)"


class XMLVerifier(XMLSignatureProcessor):
    """
    Create a new XML Signature Verifier object, which can be used to verify multiple pieces of data.
    """

    def _get_signature(self, root):
        if root.tag == ds_tag("Signature"):
            return root
        else:
            return self._find(root, "Signature", xpath=self.config.location)

    def _verify_signature_with_pubkey(
        self,
        *,
        signed_info_c14n: bytes,
        raw_signature: bytes,
        signature_alg: SignatureMethod,
        key_value: Optional[etree._Element] = None,
        der_encoded_key_value: Optional[etree._Element] = None,
        signing_certificate: Optional[x509.Certificate] = None,
    ) -> Tuple[bytes, Union[bytes, dsa.DSAPublicKey, rsa.RSAPublicKey, ec.EllipticCurvePublicKey]]:
        if der_encoded_key_value is not None:
            assert der_encoded_key_value.text is not None
            key = load_der_public_key(b64decode(der_encoded_key_value.text))
        elif signing_certificate is not None:
            key = signing_certificate.public_key()
        elif key_value is None:
            raise InvalidInput("Expected one of key_value, der_encoded_key_value, or signing_certificate to be set")

        digest_alg_impl = digest_algorithm_implementations[signature_alg]()
        if signature_alg.name.startswith("ECDSA_"):
            if key_value is not None:
                ec_key_value = self._find(key_value, "dsig11:ECKeyValue")
                named_curve = self._find(ec_key_value, "dsig11:NamedCurve")
                public_key = self._find(ec_key_value, "dsig11:PublicKey")
                key_data = b64decode(public_key.text)[1:]
                x = bytes_to_long(key_data[: len(key_data) // 2])
                y = bytes_to_long(key_data[len(key_data) // 2 :])
                curve_class = self.known_ecdsa_curves[named_curve.get("URI")]
                ecpn = ec.EllipticCurvePublicNumbers(x=x, y=y, curve=curve_class())  # type: ignore[abstract]
                key = ecpn.public_key()
            elif not isinstance(key, ec.EllipticCurvePublicKey):
                raise InvalidInput("DER encoded key value does not match specified signature algorithm")
            signature_for_ecdsa = self._encode_dss_signature(raw_signature, key.key_size)
            key.verify(signature_for_ecdsa, data=signed_info_c14n, signature_algorithm=ec.ECDSA(digest_alg_impl))
        elif signature_alg.name.startswith("DSA_"):
            if key_value is not None:
                dsa_key_value = self._find(key_value, "DSAKeyValue")
                p = self._get_long(dsa_key_value, "P")
                q = self._get_long(dsa_key_value, "Q")
                g = self._get_long(dsa_key_value, "G", require=False)
                y = self._get_long(dsa_key_value, "Y")
                dsapn = dsa.DSAPublicNumbers(y=y, parameter_numbers=dsa.DSAParameterNumbers(p=p, q=q, g=g))
                key = dsapn.public_key()
            elif not isinstance(key, dsa.DSAPublicKey):
                raise InvalidInput("DER encoded key value does not match specified signature algorithm")
            # TODO: supply meaningful key_size_bits for signature length assertion
            dss_signature = self._encode_dss_signature(raw_signature, len(raw_signature) * 8 // 2)
            key.verify(dss_signature, data=signed_info_c14n, algorithm=digest_alg_impl)
        elif signature_alg.name.startswith("RSA_") or signature_alg.name.startswith("SHA"):
            if key_value is not None:
                rsa_key_value = self._find(key_value, "RSAKeyValue")
                modulus = self._get_long(rsa_key_value, "Modulus")
                exponent = self._get_long(rsa_key_value, "Exponent")
                key = rsa.RSAPublicNumbers(e=exponent, n=modulus).public_key()
            elif not isinstance(key, rsa.RSAPublicKey):
                raise InvalidInput("DER encoded key value does not match specified signature algorithm")
            if signature_alg.name.startswith("RSA_"):
                padding: AsymmetricPadding = PKCS1v15()
            else:
                padding = PSS(mgf=MGF1(algorithm=digest_alg_impl), salt_length=digest_alg_impl.digest_size)
            key.verify(raw_signature, data=signed_info_c14n, padding=padding, algorithm=digest_alg_impl)
        else:
            raise InvalidInput(f"Unsupported signature algorithm {signature_alg}")
        return signed_info_c14n, key

    def _encode_dss_signature(self, raw_signature: bytes, key_size_bits: int) -> bytes:
        want_raw_signature_len = bits_to_bytes_unit(key_size_bits) * 2
        if len(raw_signature) != want_raw_signature_len:
            raise InvalidSignature(
                "Expected %d byte SignatureValue, got %d" % (want_raw_signature_len, len(raw_signature))
            )
        int_len = len(raw_signature) // 2
        r = bytes_to_long(raw_signature[:int_len])
        s = bytes_to_long(raw_signature[int_len:])
        return utils.encode_dss_signature(r, s)

    def _get_inclusive_ns_prefixes(self, transform_node):
        inclusive_namespaces = transform_node.find("./ec:InclusiveNamespaces[@PrefixList]", namespaces=namespaces)
        if inclusive_namespaces is None:
            return None
        else:
            return inclusive_namespaces.get("PrefixList").split(" ")

    def _apply_transforms(
        self,
        payload,
        *,
        transforms_node: etree._Element,
        signature: etree._Element,
    ):
        transforms, c14n_applied = [], False
        if transforms_node is not None:
            transforms = self._findall(transforms_node, "Transform")

        for transform in transforms:
            if transform.get("Algorithm") == SignatureConstructionMethod.enveloped.value:
                _remove_sig(signature, idempotent=True)

        for transform in transforms:
            if transform.get("Algorithm") == "http://www.w3.org/2000/09/xmldsig#base64":
                payload = b64decode(payload.text)

        for transform in transforms:
            algorithm = transform.get("Algorithm")
            try:
                c14n_algorithm_from_transform = CanonicalizationMethod(algorithm)
            except ValueError:
                continue
            inclusive_ns_prefixes = self._get_inclusive_ns_prefixes(transform)

            # Create a separate copy of the node so we can modify the tree and avoid any c14n inconsistencies from
            # namespaces propagating from parent nodes. The lxml docs recommend using copy.deepcopy for this, but it
            # doesn't seem to preserve namespaces. It would be nice to find a less heavy-handed way of doing this.
            payload = self._fromstring(self._tostring(payload))

            payload = self._c14n(
                payload, algorithm=c14n_algorithm_from_transform, inclusive_ns_prefixes=inclusive_ns_prefixes
            )
            c14n_applied = True

        if not c14n_applied and not isinstance(payload, (str, bytes)):
            # Create a separate copy of the node, see above
            payload = self._fromstring(self._tostring(payload))
            payload = self._c14n(payload, algorithm=self.config.default_reference_c14n_method)
        return payload

    def get_cert_chain_verifier(self, ca_pem_file):
        return X509CertChainVerifier(ca_pem_file=ca_pem_file)

    def _match_key_values(self, key_value, der_encoded_key_value, signing_cert, signature_alg):
        if self.config.ignore_ambiguous_key_info is False:
            return
        cert_pub_key = signing_cert.public_key()
        # If both X509Data and KeyValue are present, match one against the other and raise an error on mismatch
        if key_value is not None:
            match_result = self._check_key_value_matches_cert_public_key(key_value, cert_pub_key, signature_alg)
            if match_result is False:
                raise InvalidInput(
                    "Both X509Data and KeyValue found and they represent different public keys. "
                    "Use verify(ignore_ambiguous_key_info=True) to ignore KeyValue and validate "
                    "using X509Data only."
                )

        # If both X509Data and DEREncodedKeyValue are present, match one against the other and raise an error on
        # mismatch
        if der_encoded_key_value is not None:
            match_result = self._check_der_key_value_matches_cert_public_key(
                der_encoded_key_value, signing_cert.public_key(), signature_alg
            )
            if match_result is False:
                raise InvalidInput(
                    "Both X509Data and DEREncodedKeyValue found and they represent different "
                    "public keys. Use verify(ignore_ambiguous_key_info=True) to ignore "
                    "DEREncodedKeyValue and validate using X509Data only."
                )

    def check_digest_alg_expected(self, digest_alg):
        if digest_alg not in self.config.digest_algorithms:
            raise InvalidInput(f"Digest algorithm {digest_alg.name} forbidden by configuration")

    def check_signature_alg_expected(self, signature_alg):
        if signature_alg not in self.config.signature_methods:
            raise InvalidInput(f"Signature method {signature_alg.name} forbidden by configuration")

    def verify(
        self,
        data,
        *,
        x509_cert: Optional[Union[str, x509.Certificate]] = None,
        cert_subject_name: Optional[str] = None,
        cert_resolver: Optional[Callable] = None,
        ca_pem_file: Optional[Union[str, bytes]] = None,
        hmac_key: Optional[bytes] = None,
        validate_schema: bool = True,
        parser=None,
        uri_resolver: Optional[Callable] = None,
        id_attribute: Optional[str] = None,
        expect_config: SignatureConfiguration = SignatureConfiguration(),
        allow_omissions: bool = False,
        attachment_openers: Optional[Mapping[str, Callable[[], IO[bytes]]]] = None,
        output_dir: Optional[Union[str, "os.PathLike[str]"]] = None,
        **deprecated_kwargs,
    ) -> Union[VerifyResult, List[VerifyResult]]:
        """
        Verify the XML signature supplied in the data and return a list of :class:`VerifyResult` data structures
        representing the data signed by the signature, or raise an exception if the signature is not valid. By default,
        this requires the signature to be generated using a valid X.509 certificate. To enable other means of signature
        validation, set ``expect_config`` to a configuration with the **require_x509** parameter set to `False`.

        .. admonition:: See what is signed

         It is important to understand and follow the best practice rule of "See what is signed" when verifying XML
         signatures. The gist of this rule is: if your application neglects to verify that the information it trusts is
         what was actually signed, the attacker can supply a valid signature but point you to malicious data that wasn't
         signed by that signature.

         In SignXML, you can ensure that the information signed is what you expect to be signed by only trusting the
         data returned by ``XMLVerifier.verify()``. The ``signed_xml`` attribute of the return value is the XML node or string
         that was signed. We also recommend that you assert the expected location for the signature within the document:

         .. code-block:: python

             from signxml import XMLVerifier, SignatureConfiguration
             config = SignatureConfiguration(location="./")
             XMLVerifier(...).verify(..., expect_config=config)

         Depending on the canonicalization method used by the signature, comments in the XML data may not be subject to
         signing, so may need to be untrusted. If so, they are excised from the return value of ``verify()``.

         **Recommended reading:** http://www.w3.org/TR/xmldsig-bestpractices/#practices-applications

        .. admonition:: Establish trust

         If you do not supply any keyword arguments to ``verify()``, the default behavior is to trust **any** valid XML
         signature generated using a valid X.509 certificate trusted by your system's CA store. This means anyone can
         get an SSL certificate and generate a signature that you will trust. To establish trust in the signer, use the
         ``x509_cert`` argument to specify a certificate that was pre-shared out-of-band (e.g. via SAML metadata, as
         shown in :ref:`Verifying SAML assertions <verifying-saml-assertions>`), or ``cert_subject_name`` to specify a
         subject name that must be in the signing X.509 certificate given by the signature (verified as if it were a
         domain name), or ``ca_pem_file`` to give a custom CA.

        :param data: Signature data to verify
        :type data: String, file-like object, or XML ElementTree Element API compatible object
        :param x509_cert:
            A trusted external X.509 certificate, given as a PEM-formatted string or cryptography.x509.Certificate
            object, to use for verification. Overrides any X.509 certificate information supplied by the signature. If
            left set to ``None``, requires that the signature supply a valid X.509 certificate chain that validates
            against the known certificate authorities. Implies **require_x509=True**.
        :param cert_subject_name:
            Subject Common Name to check the signing X.509 certificate against. Implies **require_x509=True**.
        :param cert_resolver:
            Function to use to resolve trusted X.509 certificates when X509IssuerSerial and X509Digest references are
            found in the signature. The function is called with the keyword arguments ``x509_issuer_name``,
            ``x509_serial_number`` and ``x509_digest``, and is expected to return an iterable of one or more
            strings containing a PEM-formatted certificate and a chain of intermediate certificates, if needed.
            Implies **require_x509=True**.
        :param ca_pem_file:
            Filename of a PEM file containing certificate authority information to use when verifying certificate-based
            signatures.
        :param hmac_key: If using HMAC, a string containing the shared secret.
        :param validate_schema: Whether to validate **data** against the XML Signature schema.
        :param parser:
            Custom XML parser instance to use when parsing **data**. The default parser arguments used by SignXML are:
            ``resolve_entities=False``. See https://lxml.de/FAQ.html#how-do-i-use-lxml-safely-as-a-web-service-endpoint.
        :type parser: :class:`lxml.etree.XMLParser` compatible parser
        :param uri_resolver:
            Function to use to resolve reference URIs that are not empty and don't start with "#" (such references are
            only expected in detached signatures; if you don't expect such signatures, leave this unset to prevent them
            from validating). The function is called with a single string argument containing the URI to be resolved,
            and is expected to return a :class:`lxml.etree._Element` node or bytes.
        :param id_attribute:
            Name of the attribute whose value ``URI`` refers to. By default, SignXML will search for "Id", then "ID".
        :param expect_config:
            Expected signature configuration. Pass a :class:`SignatureConfiguration` object to describe expected
            properties of the verified signature. Signatures with unexpected configurations will fail validation.
        :param allow_omissions:
            If ``True``, accept documents from which authorized parts of the signed content have been omitted
            (partial delivery). The signature must carry an omission authorization created with the
            ``omittable_ids`` parameter of :func:`signxml.XMLSigner.sign`; the authorization is itself protected
            by the signature. Every reference that is present in the document must resolve to a unique element
            and pass digest validation. References that are missing must be authorized for omission, and each
            group of references whose targets are nested inside one another must be either delivered in full or
            omitted entirely. When ``expect_references`` is an integer, it is compared against the total number
            of business references in the signature (i.e. excluding the omission authorization reference). On
            success, a list of :class:`VerifyResult` objects is always returned, holding the verified content
            that is present, in the order the business references appear in the signature. Any failure (invalid
            signature, missing or invalid authorization, or violated group rules) raises
            :class:`signxml.exceptions.InvalidSignature` and no partial results are returned. If ``False`` (the
            default), verification behaves as before and all references must be present.
        :param attachment_openers:
            Verify a signature that covers the XML document together with separately stored attachment files. Pass a
            non-empty mapping of attachment names to zero-argument callables, using the same names as were used when
            signing. Each callable is called exactly once per verification and must return a binary file-like object
            that supports ``with`` (it may not be seekable). The supplied names must exactly match the attachment
            roster recorded in the signature, otherwise :class:`signxml.exceptions.InvalidSignature` is raised.
            Attachments are only read through this mapping; ``uri_resolver`` is not involved. When this parameter is
            set, **x509_cert**, **cert_subject_name**, **cert_resolver**, **ca_pem_file**, or **hmac_key** must be
            supplied so that the signer is trusted explicitly. ``output_dir`` must be set as well: verified
            attachments are published there under their original names (which are validated against the signature
            roster and cannot be absolute or contain path separators), and the returned value is the
            :class:`VerifyResult` for the XML document. If ``output_dir`` already exists, or if another call
            publishes a directory of the same name first, :class:`FileExistsError` is raised and the winning
            files are left untouched. Verification requires the signature to carry a reference to the document and a
            reference to the attachment catalog, and the default ``expect_references`` setting of 1 is interpreted as
            "any number" so that such signatures verify out of the box. If ``None`` (the default), verification behaves
            as before and no attachments are involved.
        :param output_dir:
            Directory in which to publish the verified attachments. Must be a path to a new directory whose parent
            already exists. The directory only becomes visible after every attachment has been verified; it is created
            atomically, so a concurrent call attempting to publish to the same path fails with
            :class:`FileExistsError`. Only used when ``attachment_openers`` is set. Streaming or filesystem I/O
            failures are raised as :class:`OSError`, and any temporary files created by the failed call are removed.
        :param deprecated_kwargs:
            Direct application of the parameters **require_x509**, **expect_references**, and
            **ignore_ambiguous_key_info** is deprecated. Use **expect_config** instead.

        :raises: :class:`signxml.exceptions.InvalidSignature`
        """
        if attachment_openers is not None or output_dir is not None:
            if attachment_openers is not None and output_dir is not None:
                return self._verify_with_attachments(
                    data,
                    attachment_openers=attachment_openers,
                    output_dir=output_dir,
                    x509_cert=x509_cert,
                    cert_subject_name=cert_subject_name,
                    cert_resolver=cert_resolver,
                    ca_pem_file=ca_pem_file,
                    hmac_key=hmac_key,
                    validate_schema=validate_schema,
                    parser=parser,
                    id_attribute=id_attribute,
                    expect_config=expect_config,
                    allow_omissions=allow_omissions,
                    **deprecated_kwargs,
                )
            elif attachment_openers is not None:
                raise InvalidSignature("output_dir is required when verifying with attachment_openers")
            else:
                raise InvalidSignature("attachment_openers is required when output_dir is set")

        self.hmac_key = hmac_key
        if hmac_key is not None:
            if expect_config.signature_methods == SignatureConfiguration().signature_methods:  # default value
                expect_config = replace(
                    expect_config,
                    signature_methods=frozenset(sm for sm in SignatureMethod if sm.name.startswith("HMAC")),
                )
            elif any(not sm.name.startswith("HMAC") for sm in expect_config.signature_methods):
                raise InvalidInput("When hmac_key is set, all expected signature methods must use HMAC")

        self.config = expect_config
        if deprecated_kwargs:
            self.config = replace(expect_config, **deprecated_kwargs)
        self._parser = parser

        if x509_cert or cert_resolver:
            self.config = replace(self.config, require_x509=True)

        if x509_cert and str(type(x509_cert)) == "<class 'OpenSSL.crypto.X509'>":
            warn(
                "SignXML received a PyOpenSSL object as x509_cert input. Please pass a Cryptography.X509 object instead.",
                DeprecationWarning,
            )
            x509_cert = x509_cert.to_cryptography()  # type: ignore[union-attr]

        self.x509_cert = x509_cert

        if id_attribute is not None:
            self.id_attributes = (id_attribute,)

        root = self.get_root(data)
        signature_ref = self._get_signature(root)

        # We could do a deep copy here, but it wouldn't preserve root level namespaces
        signature = self._fromstring(self._tostring(signature_ref))

        if validate_schema:
            self.validate_schema(signature)

        signed_info = self._find(signature, "SignedInfo")
        c14n_method = self._find(signed_info, "CanonicalizationMethod")
        c14n_algorithm = CanonicalizationMethod(c14n_method.get("Algorithm"))
        inclusive_ns_prefixes = self._get_inclusive_ns_prefixes(c14n_method)
        signature_method = self._find(signed_info, "SignatureMethod")
        signature_value = self._find(signature, "SignatureValue")
        signature_alg = SignatureMethod(signature_method.get("Algorithm"))
        self.check_signature_alg_expected(signature_alg)
        raw_signature = b64decode(signature_value.text)
        x509_data = signature.find("ds:KeyInfo/ds:X509Data", namespaces=namespaces)
        key_value = signature.find("ds:KeyInfo/ds:KeyValue", namespaces=namespaces)
        der_encoded_key_value = signature.find("ds:KeyInfo/dsig11:DEREncodedKeyValue", namespaces=namespaces)
        signed_info_c14n = self._c14n(
            signed_info, algorithm=c14n_algorithm, inclusive_ns_prefixes=inclusive_ns_prefixes
        )

        if x509_data is not None or self.config.require_x509:
            if self.x509_cert is None:
                if x509_data is None:
                    raise InvalidInput("Expected a X.509 certificate based signature")
                certs = [cert.text for cert in self._findall(x509_data, "X509Certificate")]
                if len(certs) == 0:
                    x509_iss = x509_data.find("ds:X509IssuerSerial/ds:X509IssuerName", namespaces=namespaces)
                    x509_sn = x509_data.find("ds:X509IssuerSerial/ds:X509SerialNumber", namespaces=namespaces)
                    x509_digest = x509_data.find("dsig11:X509Digest", namespaces=namespaces)
                    if cert_resolver and any(i is not None for i in (x509_iss, x509_sn, x509_digest)):
                        cert_chain = cert_resolver(
                            x509_issuer_name=x509_iss.text if x509_iss is not None else None,
                            x509_serial_number=x509_sn.text if x509_sn is not None else None,
                            x509_digest=x509_digest.text if x509_digest is not None else None,
                        )
                        if len(cert_chain) == 0:
                            raise InvalidCertificate("No certificate found for given X509 data")
                        if not all(isinstance(c, x509.Certificate) for c in cert_chain):
                            cert_chain = [x509.load_pem_x509_certificate(add_pem_header(cert)) for cert in cert_chain]
                    else:
                        msg = "Expected to find an X509Certificate element in the signature"
                        msg += " (X509SubjectName, X509SKI are not supported)"
                        raise InvalidInput(msg)
                else:
                    cert_chain = [x509.load_pem_x509_certificate(add_pem_header(cert)) for cert in certs]

                cert_verifier = self.get_cert_chain_verifier(ca_pem_file=ca_pem_file)

                signing_cert = cert_verifier.verify(cert_chain)
            elif isinstance(self.x509_cert, x509.Certificate):
                signing_cert = self.x509_cert
            else:
                signing_cert = x509.load_pem_x509_certificate(add_pem_header(self.x509_cert))

            if cert_subject_name is not None:
                cn_oid = x509.oid.NameOID.COMMON_NAME
                subject_cn_from_signing_cert = signing_cert.subject.get_attributes_for_oid(cn_oid)[0].value
                if subject_cn_from_signing_cert != cert_subject_name:
                    raise InvalidSignature("Certificate subject common name mismatch")

            try:
                verified_signed_info_c14n, key_used = self._verify_signature_with_pubkey(
                    signed_info_c14n=signed_info_c14n,
                    raw_signature=raw_signature,
                    signing_certificate=signing_cert,
                    signature_alg=signature_alg,
                )
            except cryptography.exceptions.InvalidSignature as e:
                raise InvalidSignature(f"Signature verification failed: {e}")

            self._match_key_values(
                key_value=key_value,
                der_encoded_key_value=der_encoded_key_value,
                signing_cert=signing_cert,
                signature_alg=signature_alg,
            )
        elif signature_alg.name.startswith("HMAC_"):
            if self.hmac_key is None:
                raise InvalidInput('Parameter "hmac_key" is required when verifying a HMAC signature')

            signer = HMAC(key=self.hmac_key, algorithm=digest_algorithm_implementations[signature_alg]())
            signer.update(signed_info_c14n)
            try:
                signer.verify(raw_signature)
                verified_signed_info_c14n = signed_info_c14n
            except cryptography.exceptions.InvalidSignature:
                raise InvalidSignature("Signature mismatch (HMAC)")
            key_used = self.hmac_key
        else:
            if key_value is None and der_encoded_key_value is None:
                raise InvalidInput("Expected to find either KeyValue or X509Data XML element in KeyInfo")

            verified_signed_info_c14n, key_used = self._verify_signature_with_pubkey(
                signed_info_c14n=signed_info_c14n,
                raw_signature=raw_signature,
                key_value=key_value,
                der_encoded_key_value=der_encoded_key_value,
                signature_alg=signature_alg,
            )

        verified_signed_info = self._fromstring(verified_signed_info_c14n)
        references = self._findall(verified_signed_info, "Reference")

        if allow_omissions:
            omission_results, reference_count = self._verify_references_with_omissions(
                references, root, uri_resolver, c14n_algorithm, signature, key_used
            )
            if type(self.config.expect_references) is int and reference_count != self.config.expect_references:
                msg = "Expected to find {} references, but found {}"
                raise InvalidSignature(msg.format(self.config.expect_references, reference_count))
            return omission_results

        verify_results: List[VerifyResult] = []
        for idx, reference in enumerate(references):
            verify_results.append(
                self._verify_reference(reference, idx, root, uri_resolver, c14n_algorithm, signature, key_used)
            )

        if type(self.config.expect_references) is int and len(verify_results) != self.config.expect_references:
            msg = "Expected to find {} references, but found {}"
            raise InvalidSignature(msg.format(self.config.expect_references, len(verify_results)))

        return (
            verify_results[0]
            if type(self.config.expect_references) is int and self.config.expect_references == 1
            else verify_results
        )

    def _verify_with_attachments(
        self,
        data,
        *,
        attachment_openers,
        output_dir,
        x509_cert,
        cert_subject_name,
        cert_resolver,
        ca_pem_file,
        hmac_key,
        validate_schema,
        parser,
        id_attribute,
        expect_config,
        allow_omissions,
        **deprecated_kwargs,
    ) -> VerifyResult:
        """
        Verify a signature that covers the document and its attachments, then publish the verified attachments to a
        new directory at **output_dir** using their original names.
        """
        try:
            output_dir = os.path.abspath(os.fspath(output_dir))
        except TypeError:
            raise InvalidInput("output_dir must be a path")
        parent_dir = os.path.dirname(output_dir)
        if not os.path.isdir(parent_dir):
            raise InvalidInput(f"Parent directory of output_dir does not exist: {parent_dir}")
        if os.path.lexists(output_dir):
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        if allow_omissions:
            raise InvalidInput("attachment_openers cannot be combined with allow_omissions")

        attachment_openers = validate_attachment_openers(attachment_openers)

        self.hmac_key = hmac_key
        self.config = expect_config
        if hmac_key is not None:
            if expect_config.signature_methods == SignatureConfiguration().signature_methods:  # default value
                self.config = replace(
                    self.config,
                    signature_methods=frozenset(sm for sm in SignatureMethod if sm.name.startswith("HMAC")),
                )
            elif any(not sm.name.startswith("HMAC") for sm in expect_config.signature_methods):
                raise InvalidInput("When hmac_key is set, all expected signature methods must use HMAC")
            if x509_cert is None:
                self.config = replace(self.config, require_x509=False)
        elif x509_cert is None and cert_subject_name is None and cert_resolver is None and ca_pem_file is None:
            raise InvalidSignature(
                "Verifying with attachments requires an explicit trust setting: pass x509_cert, "
                "cert_subject_name, cert_resolver, or ca_pem_file (or hmac_key with HMAC signatures)"
            )
        if deprecated_kwargs:
            self.config = replace(self.config, **deprecated_kwargs)
        self._parser = parser

        if x509_cert or cert_resolver:
            self.config = replace(self.config, require_x509=True)

        if x509_cert and str(type(x509_cert)) == "<class 'OpenSSL.crypto.X509'>":
            warn(
                "SignXML received a PyOpenSSL object as x509_cert input. Please pass a Cryptography.X509 object instead.",
                DeprecationWarning,
            )
            x509_cert = x509_cert.to_cryptography()  # type: ignore[union-attr]

        self.x509_cert = x509_cert

        if id_attribute is not None:
            self.id_attributes = (id_attribute,)

        # Verify the signature and the document, including the digest of the attachment catalog.
        if (
            type(self.config.expect_references) is int
            and self.config.expect_references == SignatureConfiguration().expect_references
        ):
            self.config = replace(self.config, expect_references=2)
        result = XMLVerifier.verify(
            self,
            data,
            x509_cert=x509_cert,
            cert_subject_name=cert_subject_name,
            cert_resolver=cert_resolver,
            ca_pem_file=ca_pem_file,
            hmac_key=hmac_key,
            validate_schema=validate_schema,
            parser=parser,
            uri_resolver=None,
            id_attribute=id_attribute,
            expect_config=self.config,
        )
        catalog_result, document_result = self._split_attachment_results(result)
        catalog_object = self._find_attachment_catalog_object(catalog_result)
        roster = parse_attachment_catalog(catalog_object)
        if set(roster) != set(attachment_openers):
            raise InvalidSignature(
                "The set of supplied attachments does not match the attachment roster in the signature"
            )
        self._publish_attachments(attachment_openers, roster, output_dir)
        return document_result

    @staticmethod
    def _split_attachment_results(result):
        """
        Split the verification results of an attachment-carrying signature into the catalog result and the document
        result. Results are ordered as the references in SignedInfo, so the mapping is established via
        ``signature_xml``, which is the same object for every result of the signature.
        """
        results = result if isinstance(result, list) else [result]
        signature = results[0].signature_xml
        references = signature.findall("ds:SignedInfo/ds:Reference", namespaces=namespaces)
        if len(references) != len(results):
            raise InvalidSignature("Attachment signatures must carry exactly one reference per verified result")
        catalog_result = document_result = None
        for reference, verify_result in zip(references, results):
            if reference.get("URI") == "#" + ATTACHMENTS_OBJECT_ID:
                if catalog_result is not None:
                    raise InvalidSignature("Signature carries more than one attachment catalog reference")
                catalog_result = verify_result
            elif document_result is None:
                document_result = verify_result
            else:
                raise InvalidSignature("Attachment signatures must carry exactly one reference to the document")
        if catalog_result is None:
            raise InvalidSignature("The signature carries no reference to the attachment catalog")
        if document_result is None:
            raise InvalidSignature("The signature carries no reference to the XML document")
        return catalog_result, document_result

    def _find_attachment_catalog_object(self, result):
        """
        Locate the attachment catalog object in the verified catalog result, or raise
        :class:`signxml.exceptions.InvalidSignature` if it is missing.
        """
        if result.signed_xml is None:
            raise InvalidSignature("The signature carries no attachment catalog")
        if result.signed_xml.tag == ds_tag("Object") and result.signed_xml.get("Id") == ATTACHMENTS_OBJECT_ID:
            return result.signed_xml
        if result.signed_xml.tag == "{urn:signxml:attachments}AttachmentCatalog":
            raise InvalidSignature("Attachment catalog must be covered by a reference to its ds:Object element")
        for obj in result.signed_xml.findall(".//ds:Object", namespaces=namespaces):
            if obj.get("Id") == ATTACHMENTS_OBJECT_ID:
                return obj
        raise InvalidSignature("The signature carries no attachment catalog")

    def _publish_attachments(self, attachment_openers, roster, output_dir):
        """
        Open every attachment exactly once, verifying its digest (and size, if recorded) while spooling its bytes into
        a private staging directory, then atomically publish the staging directory at **output_dir**. On success the
        published files are exactly the supplied attachments, under their original names. On any failure, including a
        verification failure or a concurrent call winning the race to publish the same path, the staging directory is
        removed and no output is published by this call.
        """
        staging_dir = tempfile.mkdtemp(dir=os.path.dirname(output_dir), prefix=".signxml-attachments-")
        try:
            for name in sorted(roster):
                digest_alg, expected_digest, expected_size = roster[name]
                staged_path = os.path.join(staging_dir, name)
                try:
                    with attachment_openers[name]() as stream, open(staged_path, "xb") as sink:
                        hasher = Hash(algorithm=digest_algorithm_implementations[digest_alg]())
                        size = 0
                        while True:
                            data = stream.read(ATTACHMENT_READ_CHUNK_SIZE)
                            if data == b"":
                                break
                            if not isinstance(data, (bytes, bytearray)):
                                raise OSError(f"Attachment stream for {name!r} did not return binary data")
                            size += len(data)
                            hasher.update(data)
                            sink.write(data)
                except OSError:
                    raise
                except Exception as e:
                    raise InvalidSignature(f"Unable to read attachment {name!r}: {e}") from e
                if expected_size is not None and size != expected_size:
                    raise InvalidSignature(f"Size mismatch for attachment {name!r}")
                if hasher.finalize() != expected_digest:
                    raise InvalidSignature(f"Digest mismatch for attachment {name!r}")
            try:
                # os.rename fails if the destination exists, which makes publication atomic: exactly one concurrent
                # caller can win, and the winner's directory is never modified by the losers.
                os.rename(staging_dir, output_dir)
            except FileExistsError:
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise
            except OSError as e:
                shutil.rmtree(staging_dir, ignore_errors=True)
                if os.path.lexists(output_dir):
                    raise FileExistsError(f"Output directory already exists: {output_dir}") from e
                raise
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def _verify_references_with_omissions(
        self,
        references,
        root,
        uri_resolver,
        c14n_algorithm,
        signature,
        signature_key_used,
    ):
        """
        Verify references for a partial delivery. Returns the list of VerifyResults for the business
        references that are present (in signature order), along with the total number of business
        references in the signature.
        """
        authorization_uri = "#" + OMISSION_AUTHORIZATION_OBJECT_ID
        indexed_references = list(enumerate(references))
        authorizations = [(i, r) for i, r in indexed_references if r.get("URI") == authorization_uri]
        business_references = [(i, r) for i, r in indexed_references if r.get("URI") != authorization_uri]
        if len(authorizations) == 0:
            raise InvalidSignature("allow_omissions is set, but the signature carries no omission authorization")
        if len(authorizations) > 1:
            raise InvalidSignature("Signature carries more than one omission authorization")

        # The authorization is protected by the signature: it is covered by a reference of its own, so
        # verifying that reference's digest authenticates the authorization as it was at signing time.
        authz_idx, authz_ref = authorizations[0]
        authz_result = self._verify_reference_for_omissions(
            authz_ref, authz_idx, root, uri_resolver, c14n_algorithm, signature, signature_key_used
        )
        omittable_groups = self._parse_omission_authorization(authz_result.signed_xml)

        business_reference_ids = set()
        for _, reference in business_references:
            uri = reference.get("URI")
            if uri is not None and uri.startswith("#") and not uri.startswith("#xpointer("):
                business_reference_ids.add(uri[1:])

        id_to_group = {}
        for group_idx, group in enumerate(omittable_groups):
            for reference_id in group:
                if reference_id not in business_reference_ids:
                    raise InvalidSignature(
                        f"Omission authorization names reference id {reference_id!r}, "
                        "which is not referenced by the signature"
                    )
                id_to_group[reference_id] = group_idx

        verify_results: List[VerifyResult] = []
        absent_ids = set()
        for idx, reference in business_references:
            uri = reference.get("URI")
            if (
                uri is not None
                and uri.startswith("#")
                and not uri.startswith("#xpointer(")
                and self._find_same_document_target(root, uri) is None
            ):
                absent_ids.add(uri[1:])
                continue
            verify_results.append(
                self._verify_reference_for_omissions(
                    reference, idx, root, uri_resolver, c14n_algorithm, signature, signature_key_used
                )
            )

        for reference_id in absent_ids:
            if reference_id not in id_to_group:
                raise InvalidSignature(
                    f"Reference {reference_id} is missing from the document, but is not authorized to be omitted"
                )
        for group in omittable_groups:
            missing = [reference_id for reference_id in group if reference_id in absent_ids]
            if 0 < len(missing) < len(group):
                raise InvalidSignature(
                    "References nested inside one another must be delivered together or omitted "
                    f"together; group {group} is only partially delivered"
                )
        return verify_results, len(business_references)

    def _verify_reference_for_omissions(
        self,
        reference,
        index,
        root,
        uri_resolver,
        c14n_algorithm,
        signature,
        signature_key_used,
    ):
        try:
            return self._verify_reference(
                reference, index, root, uri_resolver, c14n_algorithm, signature, signature_key_used
            )
        except InvalidSignature:
            raise
        except InvalidInput as e:
            raise InvalidSignature(str(e))

    def _find_same_document_target(self, root, uri):
        """
        Return the element a same-document ``#id`` reference URI resolves to, or None if no element
        matches. Raise if the match is not unique.
        """
        for id_attribute in self.id_attributes:
            xpath_query = f"//*[@*[local-name() = '{id_attribute}']=$uri]"
            results = root.xpath(xpath_query, uri=uri.lstrip("#"))
            if len(results) > 1:
                raise InvalidSignature(f"Ambiguous reference URI {uri} resolved to {len(results)} nodes")
            elif len(results) == 1:
                return results[0]
        return None

    def _parse_omission_authorization(self, authorization_object):
        """
        Parse a verified (digest-checked) omission authorization object into a list of omittable
        groups, each a list of reference ids.
        """
        if authorization_object is None or authorization_object.tag != ds_tag("Object"):
            raise InvalidSignature("Omission authorization is missing or not a ds:Object element")
        children = [child for child in authorization_object if isinstance(child.tag, str)]
        if len(children) != 1 or children[0].tag != om_tag("OmissionAuthorization"):
            raise InvalidSignature("Omission authorization object has unexpected content")
        groups, seen = [], set()
        for group_el in children[0]:
            if group_el.tag != om_tag("OmittableGroup"):
                raise InvalidSignature("Omission authorization has unexpected content")
            group = []
            for reference_el in group_el:
                reference_id = None
                if reference_el.tag == om_tag("Reference") and reference_el.text is not None:
                    reference_id = reference_el.text.strip()
                if not reference_id:
                    raise InvalidSignature("Omission authorization contains an invalid reference entry")
                if reference_id in seen:
                    raise InvalidSignature(f"Omission authorization lists reference id {reference_id!r} more than once")
                seen.add(reference_id)
                group.append(reference_id)
            if len(group) == 0:
                raise InvalidSignature("Omission authorization contains an empty group")
            groups.append(group)
        return groups

    def _verify_reference(
        self,
        reference,
        index,
        root,
        uri_resolver,
        c14n_algorithm,
        signature,
        signature_key_used,
    ):
        copied_root = self._fromstring(self._tostring(root))
        copied_signature_ref = self._get_signature(copied_root)
        transforms = self._find(reference, "Transforms", require=False)
        digest_method_alg_name = self._find(reference, "DigestMethod").get("Algorithm")
        digest_value = self._find(reference, "DigestValue")
        payload = self._resolve_reference(copied_root, reference, uri_resolver=uri_resolver)
        payload_c14n = self._apply_transforms(
            payload,
            transforms_node=transforms,
            signature=copied_signature_ref,
        )
        digest_alg = DigestAlgorithm(digest_method_alg_name)
        self.check_digest_alg_expected(digest_alg)

        if b64decode(digest_value.text) != self._get_digest(payload_c14n, digest_alg):
            raise InvalidDigest(f"Digest mismatch for reference {index} ({reference.get('URI')})")

        # We return the signed XML (and only that) to ensure no access to unsigned data happens.
        # Note it is essential to roundtrip the payload and render it from canonicalized XML, to avoid returning
        # untrusted comments, avoid text nodes being broken up even after comments are excised, etc.
        try:
            payload_c14n_xml = self._fromstring(payload_c14n)
        except etree.XMLSyntaxError:
            payload_c14n_xml = None

        if isinstance(signature_key_used, bytes):
            signature_key = signature_key_used
        else:
            signature_key = signature_key_used.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
        return VerifyResult(payload_c14n, payload_c14n_xml, signature, signature_key=signature_key)

    def validate_schema(self, signature):
        last_exception = None
        for schema in self.schemas():
            try:
                schema.assertValid(signature)
                return
            except Exception as e:
                last_exception = e
        if last_exception is not None:
            raise last_exception
        raise SignXMLException("Invalid state")

    def _check_key_value_matches_cert_public_key(self, key_value, public_key, signature_alg: SignatureMethod):
        if signature_alg.name.startswith("ECDSA_") and isinstance(public_key, ec.EllipticCurvePublicKey):
            ec_key_value = self._find(key_value, "dsig11:ECKeyValue")
            named_curve = self._find(ec_key_value, "dsig11:NamedCurve")
            pub_key = self._find(ec_key_value, "dsig11:PublicKey")
            key_data = b64decode(pub_key.text)[1:]
            x = bytes_to_long(key_data[: len(key_data) // 2])
            y = bytes_to_long(key_data[len(key_data) // 2 :])
            curve_class = self.known_ecdsa_curves[named_curve.get("URI")]

            pubk_curve = public_key.public_numbers().curve
            pubk_x = public_key.public_numbers().x
            pubk_y = public_key.public_numbers().y

            return curve_class == pubk_curve and x == pubk_x and y == pubk_y

        elif signature_alg.name.startswith("DSA_") and isinstance(public_key, dsa.DSAPublicKey):
            dsa_key_value = self._find(key_value, "DSAKeyValue")
            p = self._get_long(dsa_key_value, "P")
            q = self._get_long(dsa_key_value, "Q")
            g = self._get_long(dsa_key_value, "G", require=False)

            pubk_p = public_key.public_numbers().parameter_numbers.p
            pubk_q = public_key.public_numbers().parameter_numbers.q
            pubk_g = public_key.public_numbers().parameter_numbers.g

            return p == pubk_p and q == pubk_q and g == pubk_g

        elif signature_alg.name.startswith("RSA_") and isinstance(public_key, rsa.RSAPublicKey):
            rsa_key_value = self._find(key_value, "RSAKeyValue")
            n = self._get_long(rsa_key_value, "Modulus")
            e = self._get_long(rsa_key_value, "Exponent")

            pubk_n = public_key.public_numbers().n
            pubk_e = public_key.public_numbers().e

            return n == pubk_n and e == pubk_e

        raise NotImplementedError()

    def _check_der_key_value_matches_cert_public_key(self, der_encoded_key_value, public_key, signature_alg):
        # TODO: Add a test case for this functionality
        der_public_key = load_der_public_key(b64decode(der_encoded_key_value.text))

        if (
            signature_alg.name.startswith("ECDSA_")
            and isinstance(der_public_key, ec.EllipticCurvePublicKey)
            and isinstance(public_key, ec.EllipticCurvePublicKey)
        ):
            curve_class = der_public_key.public_numbers().curve
            x = der_public_key.public_numbers().x
            y = der_public_key.public_numbers().y

            pubk_curve = public_key.public_numbers().curve
            pubk_x = public_key.public_numbers().x
            pubk_y = public_key.public_numbers().y

            return curve_class == pubk_curve and x == pubk_x and y == pubk_y

        elif (
            signature_alg.name.startswith("DSA_")
            and isinstance(der_public_key, dsa.DSAPublicKey)
            and isinstance(public_key, dsa.DSAPublicKey)
        ):
            p = der_public_key.public_numbers().parameter_numbers.p
            q = der_public_key.public_numbers().parameter_numbers.q
            g = der_public_key.public_numbers().parameter_numbers.g

            pubk_p = public_key.public_numbers().parameter_numbers.p
            pubk_q = public_key.public_numbers().parameter_numbers.q
            pubk_g = public_key.public_numbers().parameter_numbers.g

            return p == pubk_p and q == pubk_q and g == pubk_g

        elif (
            signature_alg.name.startswith("RSA_")
            and isinstance(der_public_key, rsa.RSAPublicKey)
            and isinstance(public_key, rsa.RSAPublicKey)
        ):
            n = der_public_key.public_numbers().n
            e = der_public_key.public_numbers().e

            pubk_n = public_key.public_numbers().n
            pubk_e = public_key.public_numbers().e

            return n == pubk_n and e == pubk_e

        raise NotImplementedError()

    def _get_long(self, element, query, require=True):
        result = self._find(element, query, require=require)
        if result is not None:
            result = bytes_to_long(b64decode(result.text))
        return result
