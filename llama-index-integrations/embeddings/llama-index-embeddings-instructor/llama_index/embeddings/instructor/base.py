from typing import Any, Dict, List, Optional

from llama_index.core.base.embeddings.base import (
    DEFAULT_EMBED_BATCH_SIZE,
    BaseEmbedding,
)
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.callbacks import CallbackManager
from llama_index.embeddings.instructor.utils import (
    DEFAULT_INSTRUCT_MODEL,
    get_query_instruct_for_model_name,
    get_text_instruct_for_model_name,
)
from sentence_transformers import SentenceTransformer


class InstructorEmbedding(BaseEmbedding):
    query_instruction: Optional[str] = Field(
        description="Instruction to prepend to query text."
    )
    text_instruction: Optional[str] = Field(
        description="Instruction to prepend to text."
    )
    cache_folder: Optional[str] = Field(
        description="Cache folder for huggingface files."
    )

    _model: Any = PrivateAttr()

    def __init__(
        self,
        model_name: str = DEFAULT_INSTRUCT_MODEL,
        query_instruction: Optional[str] = None,
        text_instruction: Optional[str] = None,
        embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        cache_folder: Optional[str] = None,
        device: Optional[str] = None,
        callback_manager: Optional[CallbackManager] = None,
    ):
        super().__init__(
            embed_batch_size=embed_batch_size,
            callback_manager=callback_manager,
            model_name=model_name,
            query_instruction=query_instruction,
            text_instruction=text_instruction,
            cache_folder=cache_folder,
        )
        self._model = SentenceTransformer(
            model_name, cache_folder=cache_folder, device=device
        )
        # Instructor models embed "<instruction><text>" but mean-pool over the
        # text tokens only, as the unmaintained InstructorEmbedding package did.
        self._model.set_pooling_include_prompt(include_prompt=False)

    @classmethod
    def class_name(cls) -> str:
        return "InstructorEmbedding"

    def _format_query_text(self, query_text: str) -> List[str]:
        """Format query text."""
        instruction = self.query_instruction

        if instruction is None:
            instruction = get_query_instruct_for_model_name(self.model_name)

        return [instruction, query_text]

    def _format_text(self, text: str) -> List[str]:
        """Format text."""
        instruction = self.text_instruction

        if instruction is None:
            instruction = get_text_instruct_for_model_name(self.model_name)

        return [instruction, text]

    def _embed(self, instruct_sentence_pairs: List[List[str]]) -> List[List[float]]:
        """Embed [instruction, sentence] pairs."""
        indices_by_instruction: Dict[str, List[int]] = {}
        for idx, (instruction, _) in enumerate(instruct_sentence_pairs):
            indices_by_instruction.setdefault(instruction, []).append(idx)

        embeddings: List[List[float]] = [[] for _ in instruct_sentence_pairs]
        for instruction, indices in indices_by_instruction.items():
            sentences = [instruct_sentence_pairs[i][1].strip() for i in indices]
            if self._instruction_is_pooled(instruction):
                # InstructorEmbedding pooled over instructions of at most one
                # token instead of masking them; keep that behavior.
                vectors = self._model.encode([instruction + s for s in sentences])
            else:
                vectors = self._model.encode(sentences, prompt=instruction)
            for idx, vector in zip(indices, vectors):
                embeddings[idx] = vector.tolist()
        return embeddings

    def _instruction_is_pooled(self, instruction: str) -> bool:
        """Whether InstructorEmbedding left this instruction in the pooling."""
        if not instruction:
            return True
        tokenizer = self._model.tokenizer
        if tokenizer is None:
            return False
        return len(tokenizer(instruction)["input_ids"]) - 1 <= 1

    def _get_query_embedding(self, query: str) -> List[float]:
        """Get query embedding."""
        query_pair = self._format_query_text(query)
        return self._embed([query_pair])[0]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        """Get query embedding async."""
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        """Get text embedding async."""
        return self._get_text_embedding(text)

    def _get_text_embedding(self, text: str) -> List[float]:
        """Get text embedding."""
        text_pair = self._format_text(text)
        return self._embed([text_pair])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get text embeddings."""
        text_pairs = [self._format_text(text) for text in texts]
        return self._embed(text_pairs)
