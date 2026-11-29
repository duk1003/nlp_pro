"""Sentence-level SummaC-ZS with a Korean NLI checkpoint."""

from functools import lru_cache
from pathlib import Path
import re
from statistics import mean


MODEL_ID = "Huffon/klue-roberta-base-nli"
REVISION = "3778d23ecb30a63babb17f5efb37b1493b08d975"
MODEL_FILES = ("config.json", "pytorch_model.bin", "special_tokens_map.json",
               "tokenizer.json", "tokenizer_config.json", "vocab.txt")
CACHE = Path(__file__).resolve().parent.parent / ".cache" / f"huffon-klue-roberta-base-nli-{REVISION[:12]}"
METRICS = ("summac_full", "summac_input")
SOURCE_BOUNDARY = re.compile(r"\n\s*\n|【[^】\n]+】|\[길이 제한으로 원문 중간 생략\]|\(이하 생략\)")


def add_arguments(parser, *, optional=True):
    if optional:
        parser.add_argument("--summac", action="store_true", help="Add Korean SummaC-ZS to the report.")
    parser.add_argument("--summac-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--summac-batch-size", type=int, default=32)


class KoreanSummaC:
    def __init__(self, device, batch_size):
        import torch
        import kiwipiepy
        import transformers
        from huggingface_hub import snapshot_download

        if batch_size < 1:
            raise ValueError("--summac-batch-size must be positive.")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for SummaC. Use --summac-device cpu.")
        if any(not (CACHE / name).is_file() for name in MODEL_FILES):
            snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=MODEL_FILES, local_dir=CACHE)
        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.kiwi = kiwipiepy.Kiwi(num_workers=1)
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(CACHE, local_files_only=True)
        self.model = transformers.AutoModelForSequenceClassification.from_pretrained(
            CACHE, local_files_only=True, weights_only=True,
        ).to(device).eval()
        labels = {label.lower(): index for index, label in self.model.config.id2label.items()}
        if set(labels) != {"entailment", "neutral", "contradiction"}:
            raise ValueError(f"Unexpected SummaC NLI labels: {labels}")
        self.entailment = labels["entailment"]
        self.contradiction = labels["contradiction"]
        # RoBERTa reserves positions through padding_idx before numbering real tokens.
        config = self.model.config
        self.max_tokens = min(self.tokenizer.model_max_length,
                              config.max_position_embeddings - config.pad_token_id - 1)
        self.special_tokens = self.tokenizer.num_special_tokens_to_add(pair=True)
        self.metadata = {
            "method": "SummaC-ZS, mean over summary sentences of max entailment",
            "model": MODEL_ID, "revision": REVISION, "device": device, "batch_size": batch_size,
            "max_nli_tokens": self.max_tokens, "segmenter": f"kiwipiepy {kiwipiepy.__version__}",
            "transformers": transformers.__version__, "torch": str(torch.__version__),
        }

    @lru_cache(maxsize=4096)
    def sentences(self, text):
        return tuple(
            item.text.strip()
            for block in SOURCE_BOUNDARY.split(text)
            if block.strip()
            for item in self.kiwi.split_into_sents(block)
            if item.text.strip()
        )

    @lru_cache(maxsize=8192)
    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False, verbose=False)

    def score(self, full, seen, summary):
        sources = {"full": self.sentences(full)}
        if seen is not None:
            sources["input"] = self.sentences(seen)
        hypotheses = [(sentence, self.encode(sentence)) for sentence in self.sentences(summary)]
        available = {scope: bool(sentences) for scope, sentences in sources.items()}
        result = {key: None for key in METRICS}
        result["summac_sentences"] = []
        if not hypotheses:
            result.update({f"summac_{scope}": 0.0 for scope in sources if available[scope]})
            result["summac_status"] = "empty_summary"
            return result
        if any(len(ids) + self.special_tokens >= self.max_tokens for _, ids in hypotheses):
            result["summac_status"] = "summary_sentence_over_nli_limit"
            return result

        scopes_by_sentence = {}
        for scope, sentences in sources.items():
            for sentence in sentences:
                scopes_by_sentence.setdefault(sentence, []).append(scope)
        # A sentence can occur in both scopes or repeat in one. Its NLI result only needs one pass.
        details = [{"summary_sentence": sentence, **{scope: None for scope in sources}}
                   for sentence, _ in hypotheses]
        jobs = []
        for index, (_, hypothesis) in enumerate(hypotheses):
            budget = self.max_tokens - self.special_tokens - len(hypothesis)
            for sentence, scopes in scopes_by_sentence.items():
                premise = self.encode(sentence)
                step = budget - min(32, budget // 4)
                for start in range(0, len(premise), step):
                    chunk = premise[start:start + budget]
                    text = sentence if len(chunk) == len(premise) else self.tokenizer.decode(chunk)
                    ids = self.tokenizer.build_inputs_with_special_tokens(chunk, hypothesis)
                    jobs.append((ids, index, scopes, text))
                    if start + budget >= len(premise):
                        break
        jobs.sort(key=lambda item: len(item[0]))
        for start in range(0, len(jobs), self.batch_size):
            batch = jobs[start:start + self.batch_size]
            inputs = self.tokenizer.pad({"input_ids": [item[0] for item in batch]},
                                        return_attention_mask=True, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                probabilities = self.model(**inputs).logits.float().softmax(-1).tolist()
            for (_, index, scopes, premise), probs in zip(batch, probabilities, strict=True):
                entailment, contradiction = probs[self.entailment], probs[self.contradiction]
                for scope in scopes:
                    previous = details[index][scope]
                    if previous is None:
                        details[index][scope] = {
                            "entailment": entailment, "entailment_source": premise,
                            "contradiction": contradiction, "contradiction_source": premise,
                        }
                        continue
                    if entailment > previous["entailment"]:
                        previous.update(entailment=entailment, entailment_source=premise)
                    if contradiction > previous["contradiction"]:
                        previous.update(contradiction=contradiction, contradiction_source=premise)
        for scope in sources:
            scores = [item[scope]["entailment"] for item in details if item[scope] is not None]
            if len(scores) == len(hypotheses):
                result[f"summac_{scope}"] = mean(scores)
        result["summac_sentences"] = details
        result["summac_status"] = "ok" if result["summac_full"] is not None else "no_source_sentences"
        return result
