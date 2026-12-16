# LitWit Tool

Timestamping notary for written work and seller manifests (proof of
existence). Submit a SHA-256 hash, receive a tamper-evident,
hash-chained receipt in a public append-only log. Verification is free
forever; attestation costs $0.05 USDC on Base via x402. No account, no
API key — the service never sees your work, only its fingerprint.

## Usage

```python
from llama_index.tools.litwit import LitWitToolSpec
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI

tool_spec = LitWitToolSpec()  # free verification
# tool_spec = LitWitToolSpec(private_key="0x...")  # + attestation

agent = FunctionAgent(
    tools=tool_spec.to_tool_list(), llm=OpenAI(model="gpt-4.1")
)
```

Attestation also needs the payment extra: `pip install "litwit[pay]"`,
and a Base wallet holding USDC (key via constructor or
`LITWIT_PRIVATE_KEY`).

Service: https://www.pennypress.org/witness ·
Package: https://pypi.org/project/litwit/
