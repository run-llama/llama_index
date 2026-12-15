# LlamaIndex Postprocessor Integration: Presidio

Masks PII in retrieved nodes with [Microsoft Presidio](https://microsoft.github.io/presidio/)
before they reach the LLM.

```bash
pip install llama-index-postprocessor-presidio
```

```python
from llama_index.postprocessor.presidio import PresidioPIINodePostprocessor

processor = PresidioPIINodePostprocessor()
query_engine = index.as_query_engine(node_postprocessors=[processor])
```

Each detected entity is replaced with a numbered placeholder such as
`<PERSON_1>`. The placeholder to original value mapping is kept in
`processor.mapping`.

## Other languages and custom recognizers

By default an English `AnalyzerEngine` is created the first time the
postprocessor runs and is reused afterwards. To analyze another language, or to
add your own recognizers, pass a configured engine and the language code:

```python
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider

nlp_engine = NlpEngineProvider(
    nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "nl", "model_name": "nl_core_news_md"}],
    }
).create_engine()
analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["nl"])

processor = PresidioPIINodePostprocessor(analyzer=analyzer, language="nl")
```
