"""The path-level scorer f_path of Sec. 2.2 and 3.2: a cross-encoder (Qwen/Qwen3-Reranker-0.6B) reads the query and a
path text together, with INSTRUCTION (for a model that takes an instruction), and gives its probability pi_p of
relevance, in [0, 1]."""
import hashlib

import numpy as np
import torch

MODEL = "Qwen/Qwen3-Reranker-0.6B"
INSTRUCTION = "Given a question, retrieve the knowledge graph facts that help answer it"


def best_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Cross:
    def __init__(self, model=MODEL, cache_dir=None, device=None, batch_size=32, max_length=512):
        from sentence_transformers import CrossEncoder
        device = device or best_device()
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.name, self.dtype = model, dtype
        self.model = CrossEncoder(model, cache_folder=cache_dir, device=device, max_length=max_length,
                                  model_kwargs={"dtype": dtype})
        self.batch_size = batch_size

    def key(self):
        """The name of the scores this scorer gives: its model, precision and instruction (each changes them)."""
        instruction = hashlib.sha256(INSTRUCTION.encode()).hexdigest()[:8]
        return f"{self.name}-{str(self.dtype).removeprefix('torch.')}-{instruction}"

    def describe(self):
        return {"scorer": "cross", "scorer_model": self.name, "scorer_dtype": str(self.dtype).removeprefix("torch.")}

    def score(self, question, texts):
        if not texts:
            return np.zeros(0)
        prompt = INSTRUCTION if self.model.prompts else None   # an instruction-aware model: its instruction
        p = self.model.predict([(question, t) for t in texts], prompt=prompt, batch_size=self.batch_size,
                               activation_fn=torch.nn.Sigmoid(), convert_to_numpy=True)
        return np.asarray(p, dtype=np.float64)
