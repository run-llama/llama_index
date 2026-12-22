from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from fsspec.implementations.local import LocalFileSystem
from llama_index.core.llms import ChatMessage
from llama_index.core.storage.chat_store import SimpleChatStore


def test_add_messages() -> None:
    """Test adding messages to a chat store."""
    chat_store = SimpleChatStore()

    chat_store.add_message("user1", ChatMessage(role="user", content="hello"))
    chat_store.add_message("user1", ChatMessage(role="user", content="world"))
    chat_store.add_message("user2", ChatMessage(role="user", content="hello"))
    chat_store.add_message("user2", ChatMessage(role="user", content="world"))

    assert chat_store.get_messages("user1") == [
        ChatMessage(role="user", content="hello"),
        ChatMessage(role="user", content="world"),
    ]
    assert chat_store.get_messages("user2") == [
        ChatMessage(role="user", content="hello"),
        ChatMessage(role="user", content="world"),
    ]

    assert chat_store.get_keys() == ["user1", "user2"]

    chat_store.add_message("user1", ChatMessage(role="user", content="hello"), idx=0)
    assert chat_store.get_messages("user1") == [
        ChatMessage(role="user", content="hello"),
        ChatMessage(role="user", content="hello"),
        ChatMessage(role="user", content="world"),
    ]


def test_delete_chat_messages() -> None:
    """Test deleting messages from a chat store."""
    chat_store = SimpleChatStore()

    chat_store.add_message("user1", ChatMessage(role="user", content="hello"))
    chat_store.add_message("user1", ChatMessage(role="user", content="world"))
    chat_store.add_message("user2", ChatMessage(role="user", content="hello"))
    chat_store.add_message("user2", ChatMessage(role="user", content="world"))

    chat_store.delete_messages("user1")

    assert chat_store.get_messages("user1") == []
    assert chat_store.get_messages("user2") == [
        ChatMessage(role="user", content="hello"),
        ChatMessage(role="user", content="world"),
    ]


def test_delete_chat_message() -> None:
    """Test undoing messages from a chat store."""
    chat_store = SimpleChatStore()

    chat_store.add_message("user1", ChatMessage(role="user", content="hello"))
    chat_store.add_message("user1", ChatMessage(role="user", content="world"))

    chat_store.delete_last_message("user1")

    assert chat_store.get_messages("user1") == [
        ChatMessage(role="user", content="hello"),
    ]


def test_delete_chat_message_idx() -> None:
    """Test undoing messages from a chat store at a specific idx."""
    chat_store = SimpleChatStore()

    chat_store.add_message("user1", ChatMessage(role="user", content="hello"))
    chat_store.add_message("user1", ChatMessage(role="user", content="world"))

    chat_store.delete_message("user1", 0)

    assert chat_store.get_messages("user1") == [
        ChatMessage(role="user", content="world"),
    ]


def test_persist_non_ascii_unescaped(tmp_path: Path) -> None:
    """Test that non-ascii content is persisted as-is, not as unicode escapes."""
    chat_store = SimpleChatStore()

    chat_store.add_message("user1", ChatMessage(role="user", content="ハロー héllo"))

    persist_path = str(tmp_path / "chat_store.json")
    chat_store.persist(persist_path)

    assert "ハロー héllo" in (tmp_path / "chat_store.json").read_text(encoding="utf-8")
    assert SimpleChatStore.from_persist_path(persist_path).get_messages("user1") == [
        ChatMessage(role="user", content="ハロー héllo"),
    ]


def test_persist_to_a_directory_created_by_a_concurrent_writer(tmp_path: Path) -> None:
    directory = tmp_path / "chat-stores"
    writers_ready = Barrier(2, timeout=5)

    class SynchronizedLocalFileSystem(LocalFileSystem):
        def exists(self, path: str) -> bool:
            exists = super().exists(path)
            if path == str(directory):
                writers_ready.wait()
            return exists

    fs = SynchronizedLocalFileSystem()
    messages = [
        ChatMessage(role="user", content="first"),
        ChatMessage(role="user", content="second"),
    ]
    paths = [str(directory / f"{index}.json") for index in range(len(messages))]

    with ThreadPoolExecutor(max_workers=2) as executor:
        writes = []
        for path, message in zip(paths, messages):
            chat_store = SimpleChatStore(store={"user1": [message]})
            writes.append(executor.submit(chat_store.persist, path, fs))
        for write in writes:
            write.result()

    for path, message in zip(paths, messages):
        restored = SimpleChatStore.from_persist_path(path, fs)
        assert restored.get_messages("user1") == [message]
