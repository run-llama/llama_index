import time
from typing import Dict, Generator, Union

import pytest
import docker
from docker.models.containers import Container
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base

from llama_index.core.llms import ChatMessage, TextBlock, ImageBlock
from llama_index.core.storage.chat_store.base import BaseChatStore
from llama_index.storage.chat_store.postgres import PostgresChatStore
from llama_index.storage.chat_store.postgres.base import get_data_model

try:
    import asyncpg  # noqa
    import psycopg  # noqa
    import sqlalchemy  # noqa

    no_packages = False
except ImportError:
    no_packages = True


def test_class():
    names_of_base_classes = [b.__name__ for b in PostgresChatStore.__mro__]
    assert BaseChatStore.__name__ in names_of_base_classes


@pytest.fixture(scope="session")
def postgres_container() -> Generator[Dict[str, Union[str, Container]], None, None]:
    # Define PostgreSQL settings
    postgres_image = "postgres:latest"
    postgres_env = {
        "POSTGRES_DB": "testdb",
        "POSTGRES_USER": "testuser",
        "POSTGRES_PASSWORD": "testpassword",
    }
    postgres_ports = {"5432/tcp": 5432}
    container = None
    try:
        # Initialize Docker client
        client = docker.from_env()

        # Run PostgreSQL container
        container = client.containers.run(
            postgres_image, environment=postgres_env, ports=postgres_ports, detach=True
        )

        # Retrieve the container's port
        container.reload()
        postgres_port = container.attrs["NetworkSettings"]["Ports"]["5432/tcp"][0][
            "HostPort"
        ]

        # Wait for PostgreSQL to start
        time.sleep(10)  # Adjust the sleep time if necessary

        # Return connection information
        yield {
            "container": container,
            "connection_string": f"postgresql+psycopg://testuser:testpassword@0.0.0.0:5432/testdb",
            "async_connection_string": f"postgresql+asyncpg://testuser:testpassword@0.0.0.0:5432/testdb",
        }
    finally:
        # Stop and remove the container
        if container:
            container.stop()
            container.remove()
            client.close()


@pytest.fixture()
def postgres_chat_store(
    postgres_container: Dict[str, Union[str, Container]],
) -> Generator[PostgresChatStore, None, None]:
    chat_store = None
    try:
        chat_store = PostgresChatStore.from_uri(
            uri=postgres_container["connection_string"],
            use_jsonb=True,
        )
        yield chat_store
    finally:
        if chat_store:
            keys = chat_store.get_keys()
            for key in keys:
                chat_store.delete_messages(key)


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
def test_postgres_add_message(postgres_chat_store: PostgresChatStore):
    key = "test_add_key"

    message = ChatMessage(content="add_message_test", role="user")
    postgres_chat_store.add_message(key, message=message)

    result = postgres_chat_store.get_messages(key)

    assert result[0].content == "add_message_test" and result[0].role == "user"


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
def test_set_and_retrieve_messages(postgres_chat_store: PostgresChatStore):
    messages = [
        ChatMessage(content="First message", role="user"),
        ChatMessage(content="Second message", role="user"),
    ]
    key = "test_set_key"
    postgres_chat_store.set_messages(key, messages)

    retrieved_messages = postgres_chat_store.get_messages(key)
    assert len(retrieved_messages) == 2
    assert retrieved_messages[0].content == "First message"
    assert retrieved_messages[1].content == "Second message"


def test_delete_messages(postgres_chat_store: PostgresChatStore):
    messages = [ChatMessage(content="Message to delete", role="user")]
    key = "test_delete_key"
    postgres_chat_store.set_messages(key, messages)

    postgres_chat_store.delete_messages(key)
    retrieved_messages = postgres_chat_store.get_messages(key)
    assert retrieved_messages == []


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
def test_delete_specific_message(postgres_chat_store: PostgresChatStore):
    messages = [
        ChatMessage(content="Keep me", role="user"),
        ChatMessage(content="Delete me", role="user"),
    ]
    key = "test_delete_message_key"
    postgres_chat_store.set_messages(key, messages)

    postgres_chat_store.delete_message(key, 1)
    retrieved_messages = postgres_chat_store.get_messages(key)
    assert len(retrieved_messages) == 1
    assert retrieved_messages[0].content == "Keep me"


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
@pytest.mark.asyncio
async def test_get_keys(postgres_chat_store: PostgresChatStore):
    # Add some test data
    postgres_chat_store.set_messages(
        "key1", [ChatMessage(content="Test1", role="user")]
    )
    postgres_chat_store.set_messages(
        "key2", [ChatMessage(content="Test2", role="user")]
    )

    keys = postgres_chat_store.get_keys()
    assert "key1" in keys
    assert "key2" in keys


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
@pytest.mark.asyncio
async def test_delete_last_message(postgres_chat_store: PostgresChatStore):
    key = "test_delete_last_message"
    messages = [
        ChatMessage(content="First message", role="user"),
        ChatMessage(content="Last message", role="user"),
    ]
    postgres_chat_store.set_messages(key, messages)

    deleted_message = postgres_chat_store.delete_last_message(key)

    assert deleted_message.content == "Last message"

    remaining_messages = postgres_chat_store.get_messages(key)

    assert len(remaining_messages) == 1
    assert remaining_messages[0].content == "First message"


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
@pytest.mark.asyncio
async def test_async_postgres_add_message(postgres_chat_store: PostgresChatStore):
    key = "test_async_add_key"

    message = ChatMessage(content="async_add_message_test", role="user")
    await postgres_chat_store.async_add_message(key, message=message)

    result = await postgres_chat_store.aget_messages(key)

    assert result[0].content == "async_add_message_test" and result[0].role == "user"


@pytest.mark.asyncio
async def test_async_set_and_retrieve_messages(postgres_chat_store: PostgresChatStore):
    messages = [
        ChatMessage(content="First async message", role="user"),
        ChatMessage(content="Second async message", role="user"),
    ]
    key = "test_async_set_key"
    await postgres_chat_store.aset_messages(key, messages)

    retrieved_messages = await postgres_chat_store.aget_messages(key)
    assert len(retrieved_messages) == 2
    assert retrieved_messages[0].content == "First async message"
    assert retrieved_messages[1].content == "Second async message"


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
@pytest.mark.asyncio
async def test_adelete_messages(postgres_chat_store: PostgresChatStore):
    messages = [ChatMessage(content="Async message to delete", role="user")]
    key = "test_async_delete_key"
    await postgres_chat_store.aset_messages(key, messages)

    await postgres_chat_store.adelete_messages(key)
    retrieved_messages = await postgres_chat_store.aget_messages(key)
    assert retrieved_messages == []


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
@pytest.mark.asyncio
async def test_async_delete_specific_message(postgres_chat_store: PostgresChatStore):
    messages = [
        ChatMessage(content="Async keep me", role="user"),
        ChatMessage(content="Async delete me", role="user"),
    ]
    key = "test_adelete_message_key"
    await postgres_chat_store.aset_messages(key, messages)

    await postgres_chat_store.adelete_message(key, 1)
    retrieved_messages = await postgres_chat_store.aget_messages(key)
    assert len(retrieved_messages) == 1
    assert retrieved_messages[0].content == "Async keep me"


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
@pytest.mark.asyncio
async def test_async_get_keys(postgres_chat_store: PostgresChatStore):
    # Add some test data
    await postgres_chat_store.aset_messages(
        "async_key1", [ChatMessage(content="Test1", role="user")]
    )
    await postgres_chat_store.aset_messages(
        "async_key2", [ChatMessage(content="Test2", role="user")]
    )

    keys = await postgres_chat_store.aget_keys()
    assert "async_key1" in keys
    assert "async_key2" in keys


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
@pytest.mark.asyncio
async def test_async_delete_last_message(postgres_chat_store: PostgresChatStore):
    key = "test_async_delete_last_message"
    messages = [
        ChatMessage(content="First async message", role="user"),
        ChatMessage(content="Last async message", role="user"),
    ]
    await postgres_chat_store.aset_messages(key, messages)

    deleted_message = await postgres_chat_store.adelete_last_message(key)

    assert deleted_message.content == "Last async message"

    remaining_messages = await postgres_chat_store.aget_messages(key)

    assert len(remaining_messages) == 1
    assert remaining_messages[0].content == "First async message"


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
@pytest.mark.asyncio
async def test_async_multimodal_messages(postgres_chat_store: PostgresChatStore):
    key = "test_async_multimodal"
    image_url = "https://images.unsplash.com/photo-1579546929518-9e396f3cc809"

    messages = [
        ChatMessage(
            role="user",
            blocks=[
                TextBlock(text="describe the image."),
                ImageBlock(url=image_url),
            ],
        )
    ]

    await postgres_chat_store.aset_messages(key, messages)

    retrieved_messages = await postgres_chat_store.aget_messages(key)

    assert len(retrieved_messages) == 1
    assert retrieved_messages[0].role == "user"
    assert len(retrieved_messages[0].blocks) == 2
    assert isinstance(retrieved_messages[0].blocks[0], TextBlock)
    assert retrieved_messages[0].blocks[0].text == "describe the image."
    assert isinstance(retrieved_messages[0].blocks[1], ImageBlock)
    assert str(retrieved_messages[0].blocks[1].url) == image_url


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
def test_delete_message_respects_schema_name(
    postgres_container: Dict[str, Union[str, Container]],
):
    shared = PostgresChatStore.from_uri(uri=postgres_container["connection_string"])
    tenant = PostgresChatStore.from_uri(
        uri=postgres_container["connection_string"], schema_name="tenant_a"
    )
    key = "schema_sync_key"
    try:
        for store in (shared, tenant):
            store.delete_messages(key)
            for content in ("one", "two", "three"):
                store.add_message(key, ChatMessage(role="user", content=content))

        removed = tenant.delete_last_message(key)
        assert removed.content == "three"
        removed = tenant.delete_message(key, 0)
        assert removed.content == "one"
        assert [m.content for m in tenant.get_messages(key)] == ["two"]
        assert [m.content for m in shared.get_messages(key)] == [
            "one",
            "two",
            "three",
        ]
    finally:
        shared.delete_messages(key)
        tenant.delete_messages(key)


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
@pytest.mark.asyncio
async def test_async_delete_message_respects_schema_name(
    postgres_container: Dict[str, Union[str, Container]],
):
    shared = PostgresChatStore.from_uri(uri=postgres_container["connection_string"])
    tenant = PostgresChatStore.from_uri(
        uri=postgres_container["connection_string"], schema_name="tenant_b"
    )
    key = "schema_async_key"
    try:
        for store in (shared, tenant):
            await store.aset_messages(
                key,
                [
                    ChatMessage(role="user", content=content)
                    for content in ("one", "two", "three")
                ],
            )

        removed = await tenant.adelete_last_message(key)
        assert removed.content == "three"
        removed = await tenant.adelete_message(key, 0)
        assert removed.content == "one"
        assert [m.content for m in await tenant.aget_messages(key)] == ["two"]
        assert [m.content for m in await shared.aget_messages(key)] == [
            "one",
            "two",
            "three",
        ]
    finally:
        await shared.adelete_messages(key)
        await tenant.adelete_messages(key)


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
def test_table_name_without_prefix(
    postgres_container: Dict[str, Union[str, Container]],
):
    table_name = "custom_chat_store"
    chat_store = PostgresChatStore.from_uri(
        uri=postgres_container["connection_string"],
        table_name=table_name,
    )

    try:
        assert chat_store._table_class.__tablename__ == table_name

        with chat_store._session() as session:
            inspector = inspect(session.connection())
            tables = inspector.get_table_names(schema=chat_store.schema_name)
            assert table_name in tables
            assert f"data_{table_name}" not in tables
    finally:
        with chat_store._session() as session, session.begin():
            session.execute(
                text(
                    f'DROP TABLE IF EXISTS "{chat_store.schema_name}"."{table_name}" CASCADE'
                )
            )


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
def test_legacy_table_name_detection(
    postgres_container: Dict[str, Union[str, Container]],
):
    table_name = "legacy_chat_store"

    # Pre-create the legacy table using the legacy naming convention
    base = declarative_base()
    get_data_model(
        base,
        table_name,
        "public",
        use_jsonb=False,
        use_legacy_table_name=True,
    )

    engine = create_engine(postgres_container["connection_string"])
    base.metadata.create_all(engine)

    chat_store = PostgresChatStore.from_uri(
        uri=postgres_container["connection_string"],
        table_name=table_name,
    )

    try:
        assert chat_store._table_class.__tablename__ == f"data_{table_name}"

        with chat_store._session() as session:
            inspector = inspect(session.connection())
            tables = inspector.get_table_names(schema=chat_store.schema_name)
            assert f"data_{table_name}" in tables
            assert table_name not in tables
    finally:
        with engine.begin() as conn:
            conn.execute(
                text(
                    f'DROP TABLE IF EXISTS "{chat_store.schema_name}"."data_{table_name}" CASCADE'
                )
            )
        engine.dispose()


@pytest.mark.skipif(no_packages, reason="asyncpg, psycopg and sqlalchemy not installed")
def test_empty_table_name_defaults_to_chatstore(
    postgres_container: Dict[str, Union[str, Container]],
):
    table_name = ""
    default_table_name = "chatstore"
    chat_store = PostgresChatStore.from_uri(
        uri=postgres_container["connection_string"],
        table_name=table_name,
    )

    try:
        assert chat_store._table_class.__tablename__ == default_table_name

        with chat_store._session() as session:
            inspector = inspect(session.connection())
            tables = inspector.get_table_names(schema=chat_store.schema_name)
            assert default_table_name in tables
            # Verify that the default table name was used (not an empty string table)
    finally:
        with chat_store._session() as session, session.begin():
            session.execute(
                text(
                    f'DROP TABLE IF EXISTS "{chat_store.schema_name}"."{default_table_name}" CASCADE'
                )
            )
