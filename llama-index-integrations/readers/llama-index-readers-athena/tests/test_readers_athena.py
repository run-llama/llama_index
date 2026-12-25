import pytest
from llama_index.readers.athena import AthenaReader


@pytest.mark.parametrize(
    "credentials", [{}, {"aws_access_key": "a", "aws_secret_key": "s"}]
)
@pytest.mark.parametrize("workgroup", ["analytics", None])
def test_workgroup_is_a_separate_connection_argument(credentials, workgroup):
    engine = AthenaReader().create_athena_engine(
        aws_region="eu-west-1",
        s3_staging_dir="s3://bucket/results/",
        database="db",
        workgroup=workgroup,
        **credentials,
    )

    assert engine.url.query["s3_staging_dir"] == "s3://bucket/results/"
    assert engine.url.query.get("work_group") == workgroup
