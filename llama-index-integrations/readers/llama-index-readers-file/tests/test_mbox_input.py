from contextlib import closing
from pathlib import Path
import mailbox
from email.message import EmailMessage

import pytest

from llama_index.readers.file import MboxReader


def test_missing_mbox_is_not_created(tmp_path: Path) -> None:
    file = tmp_path / "missing.mbox"

    with pytest.raises(mailbox.NoSuchMailboxError):
        MboxReader().load_data(file)

    assert not file.exists()


def test_existing_empty_mbox(tmp_path: Path) -> None:
    file = tmp_path / "empty.mbox"
    file.touch()

    assert MboxReader().load_data(file) == []
    assert file.read_bytes() == b""


@pytest.mark.parametrize("max_count", [0, 1])
def test_existing_mbox_is_read_without_modification(
    tmp_path: Path, max_count: int
) -> None:
    file = tmp_path / "existing.mbox"
    with closing(mailbox.mbox(file)) as mbox:
        for subject in ("first", "second"):
            message = EmailMessage()
            message["Subject"] = subject
            message.set_content(f"{subject} body")
            mbox.add(message)
    original = file.read_bytes()

    documents = MboxReader(
        max_count=max_count, message_format="{_subject}: {_content}"
    ).load_data(file, extra_info={"source": "mail"})

    expected = ["first: first body", "second: second body"]
    if max_count:
        expected = expected[:max_count]
    assert [document.text for document in documents] == expected
    assert all(document.metadata == {"source": "mail"} for document in documents)
    assert file.read_bytes() == original
