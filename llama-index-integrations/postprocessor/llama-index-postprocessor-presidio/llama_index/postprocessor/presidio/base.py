from typing import Any, Dict, List, Optional
from copy import deepcopy

from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from presidio_anonymizer.operators import Operator, OperatorType


class EntityTypeCountAnonymizer(Operator):
    """
    Anonymizer which replaces the entity value
    with an type counter per entity.
    """

    REPLACING_FORMAT = "<{entity_type}_{index}>"

    def operate(self, text: str, params: Dict[str, Any]) -> str:
        """Anonymize the input text."""
        entity_type: str = params["entity_type"]
        entity_mapping: Dict[str, Dict] = params["entity_mapping"]
        deanonymize_mapping: Dict[str, str] = params["deanonymize_mapping"]

        entity_mapping_for_type = entity_mapping.get(entity_type)
        if not entity_mapping_for_type:
            entity_mapping_for_type = entity_mapping[entity_type] = {}

        if text in entity_mapping_for_type:
            return entity_mapping_for_type[text]

        new_text = self.REPLACING_FORMAT.format(
            entity_type=entity_type, index=len(entity_mapping_for_type) + 1
        )
        entity_mapping[entity_type][text] = new_text
        deanonymize_mapping[new_text] = text
        return new_text

    def validate(self, params: Dict[str, Any]) -> None:
        """Validate operator parameters."""
        if "entity_mapping" not in params:
            raise ValueError("An input Dict called `entity_mapping` is required.")
        if "entity_type" not in params:
            raise ValueError("An entity_type param is required.")
        if "deanonymize_mapping" not in params:
            raise ValueError("A deanonymize_mapping param is required.")

    def operator_name(self) -> str:
        return self.__class__.__name__

    def operator_type(self) -> OperatorType:
        return OperatorType.Anonymize


class PresidioPIINodePostprocessor(BaseNodePostprocessor):
    """
    presidio PII Node processor.
    Uses a presidio to analyse PIIs.

    Args:
        presidio_entities: Entity types to detect. Empty means all supported.
        language: Language code passed to the Presidio analyzer. It must be one
            of the analyzer's ``supported_languages``.
        analyzer: Optional pre-configured ``AnalyzerEngine``, e.g. one with a
            non-English NLP engine or custom recognizers. If not given, a
            default engine is created on first use and reused afterwards.

    """

    pii_node_info_key: str = "__pii_node_info__"
    entity_mapping: Dict[str, Dict] = Field(default_factory=dict)
    mapping: Dict[str, str] = Field(default_factory=dict)
    presidio_entities: List = Field(default_factory=list)
    language: str = Field(
        default="en", description="Language code passed to the Presidio analyzer."
    )

    _analyzer: Optional[AnalyzerEngine] = PrivateAttr(default=None)
    _anonymizer: Optional[AnonymizerEngine] = PrivateAttr(default=None)

    def __init__(
        self, analyzer: Optional[AnalyzerEngine] = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self._analyzer = analyzer

    @classmethod
    def class_name(cls) -> str:
        return "PresidioPIINodePostprocessor"

    def _get_analyzer(self) -> AnalyzerEngine:
        # Building an AnalyzerEngine loads a spaCy model, so do it once.
        if self._analyzer is None:
            self._analyzer = AnalyzerEngine()
        return self._analyzer

    def _get_anonymizer(self) -> AnonymizerEngine:
        if self._anonymizer is None:
            engine = AnonymizerEngine()
            engine.add_anonymizer(EntityTypeCountAnonymizer)
            self._anonymizer = engine
        return self._anonymizer

    def mask_pii(self, text: str) -> str:
        results = self._get_analyzer().analyze(
            text=text, language=self.language, entities=self.presidio_entities
        )

        new_text = self._get_anonymizer().anonymize(
            text=text,
            analyzer_results=results,
            operators={
                "DEFAULT": OperatorConfig(
                    "EntityTypeCountAnonymizer",
                    {
                        "entity_mapping": self.entity_mapping,
                        "deanonymize_mapping": self.mapping,
                    },
                )
            },
        )

        return new_text.text

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        """Postprocess nodes."""
        # swap out text from nodes, with the original node mappings
        new_nodes = []
        for node_with_score in nodes:
            node = node_with_score.node
            new_text = self.mask_pii(node.get_content(metadata_mode=MetadataMode.LLM))
            new_node = deepcopy(node)
            new_node.excluded_embed_metadata_keys.append(self.pii_node_info_key)
            new_node.excluded_llm_metadata_keys.append(self.pii_node_info_key)
            new_node.metadata[self.pii_node_info_key] = self.mapping
            new_node.set_content(new_text)
            new_nodes.append(NodeWithScore(node=new_node, score=node_with_score.score))

        return new_nodes
