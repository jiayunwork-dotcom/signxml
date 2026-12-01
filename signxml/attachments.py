"""
Internal helpers for signing and verifying XML documents that carry separately stored attachment files.

An attachment-carrying signature commits to the XML document and to the names and contents of the attachments. The
commitment to the attachments is recorded in an ``AttachmentCatalog`` element placed in a ``ds:Object`` inside the
signature-carrying document. The object carries a fixed ``Id`` so that it can be covered by a reference of its own,
and the whole document is covered by another reference. Both references are protected by the signature value.
"""

import re
from base64 import b64decode, b64encode
from binascii import Error as BinasciiError
from collections.abc import Mapping
from typing import Callable, Dict, IO, Optional, Tuple

from cryptography.hazmat.primitives.hashes import Hash
from lxml.etree import Element, QName, SubElement, _Element

from .algorithms import DigestAlgorithm, digest_algorithm_implementations
from .exceptions import InvalidInput, InvalidSignature
from .util import ds_tag, namespaces

ATTACHMENTS_NAMESPACE = "urn:signxml:attachments"
"""
Namespace of the XML vocabulary used to record, inside a signature-carrying document, the names and digests of the
attachment files covered by the signature.
"""

ATTACHMENTS_OBJECT_ID = "signxml-attachments"
"""
Value of the ``Id`` attribute of the ``ds:Object`` element that carries the attachment catalog.
"""

ATTACHMENT_READ_CHUNK_SIZE = 65536
"""
Maximum number of bytes requested from an attachment stream at a time.
"""

_ATTACHMENT_NS_PREFIX = "at"

_attachment_name_regexp = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def at_tag(tag):
    return QName(ATTACHMENTS_NAMESPACE, tag)


def is_valid_attachment_name(name) -> bool:
    return isinstance(name, str) and _attachment_name_regexp.fullmatch(name) is not None


def validate_attachment_openers(attachment_openers):
    """
    Validate an **attachment_openers** mapping and return it as a plain dict. Raises
    :class:`signxml.exceptions.InvalidInput` if the mapping is malformed. Openers are not called.
    """
    if not isinstance(attachment_openers, Mapping):
        raise InvalidInput("attachment_openers must be a mapping of attachment names to callables")
    if len(attachment_openers) == 0:
        raise InvalidInput("attachment_openers must not be empty")
    result = {}
    for name, opener in attachment_openers.items():
        if not is_valid_attachment_name(name):
            raise InvalidInput(
                "Invalid attachment name {!r}: names must be 1 to 64 characters long and consist of ASCII "
                "letters, digits, '.', '_' and '-', starting with a letter or digit".format(name)
            )
        if not callable(opener):
            raise InvalidInput(f"Attachment opener for {name!r} is not callable")
        result[name] = opener
    return result


def digest_attachment_stream(opener: Callable[[], IO[bytes]], digest_alg: DigestAlgorithm) -> Tuple[bytes, int]:
    """
    Call **opener** once, read the returned stream in bounded chunks until an empty byte string is returned, and
    return the digest of its contents along with the number of bytes read.
    """
    hasher = Hash(algorithm=digest_algorithm_implementations[digest_alg]())
    total = 0
    with opener() as stream:
        while True:
            data = stream.read(ATTACHMENT_READ_CHUNK_SIZE)
            if data == b"":
                break
            if not isinstance(data, (bytes, bytearray)):
                raise InvalidInput("Attachment openers must return binary streams")
            total += len(data)
            hasher.update(data)
    return hasher.finalize(), total


def build_attachment_catalog(
    attachment_openers: Dict[str, Callable[[], IO[bytes]]],
    digest_alg: DigestAlgorithm,
    nsmap: Optional[dict] = None,
) -> _Element:
    """
    Build the ``ds:Object`` element carrying the attachment catalog, opening and hashing each attachment exactly once.
    """
    obj = Element(ds_tag("Object"), attrib={"Id": ATTACHMENTS_OBJECT_ID}, nsmap=nsmap or {"ds": namespaces.ds})
    catalog = SubElement(obj, at_tag("AttachmentCatalog"), nsmap={_ATTACHMENT_NS_PREFIX: ATTACHMENTS_NAMESPACE})
    for name in sorted(attachment_openers):
        digest_value, _size = digest_attachment_stream(attachment_openers[name], digest_alg)
        attachment = SubElement(catalog, at_tag("Attachment"), Name=name)
        SubElement(attachment, ds_tag("DigestMethod"), Algorithm=digest_alg.value)
        digest_value_el = SubElement(attachment, ds_tag("DigestValue"))
        digest_value_el.text = b64encode(digest_value).decode()
    return obj


def parse_attachment_catalog(
    catalog_object: Optional[_Element],
) -> Dict[str, Tuple[DigestAlgorithm, bytes, Optional[int]]]:
    """
    Parse a digest-checked attachment catalog into a mapping of attachment names to (digest algorithm, digest value,
    declared size or None). Raises :class:`signxml.exceptions.InvalidSignature` if the catalog is structurally
    invalid.
    """
    if catalog_object is None or catalog_object.tag != ds_tag("Object"):
        raise InvalidSignature("Attachment catalog reference did not resolve to a ds:Object element")
    children = [child for child in catalog_object if isinstance(child.tag, str)]
    if len(children) != 1 or children[0].tag != at_tag("AttachmentCatalog"):
        raise InvalidSignature("Attachment catalog has unexpected content")

    roster: Dict[str, Tuple[DigestAlgorithm, bytes, Optional[int]]] = {}
    for attachment in children[0]:
        if not isinstance(attachment.tag, str) or attachment.tag != at_tag("Attachment"):
            raise InvalidSignature("Attachment catalog has unexpected content")
        name = attachment.get("Name")
        if name is None or not is_valid_attachment_name(name):
            raise InvalidSignature(f"Attachment catalog contains an invalid attachment name: {name!r}")
        if name in roster:
            raise InvalidSignature(f"Attachment catalog lists attachment {name!r} more than once")
        size_attr = attachment.get("Size")
        size: Optional[int] = None
        if size_attr is not None:
            try:
                size = int(size_attr)
            except ValueError:
                raise InvalidSignature(f"Attachment catalog entry {name!r} has an invalid size")
            if size < 0:
                raise InvalidSignature(f"Attachment catalog entry {name!r} has an invalid size")
        fields = [child for child in attachment if isinstance(child.tag, str)]
        if len(fields) != 2 or fields[0].tag != ds_tag("DigestMethod") or fields[1].tag != ds_tag("DigestValue"):
            raise InvalidSignature(f"Attachment catalog entry {name!r} has unexpected content")
        algorithm = fields[0].get("Algorithm")
        if algorithm is None:
            raise InvalidSignature(f"Attachment catalog entry {name!r} has no digest algorithm")
        try:
            digest_alg = DigestAlgorithm(algorithm)
        except InvalidInput:
            raise InvalidSignature(f"Attachment catalog entry {name!r} uses an unknown digest algorithm")
        digest_text = fields[1].text
        try:
            if digest_text is None:
                raise ValueError("missing digest value")
            digest_value = b64decode(digest_text, validate=True)
        except (BinasciiError, TypeError, ValueError):
            raise InvalidSignature(f"Attachment catalog entry {name!r} has an invalid digest value")
        roster[name] = (digest_alg, digest_value, size)
    if len(roster) == 0:
        raise InvalidSignature("Attachment catalog is empty")
    return roster
