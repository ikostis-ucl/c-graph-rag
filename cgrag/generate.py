"""The generator Lambda (Sec. 2.1): answers from the context c, through the Groq chat completions API (GROQ_API_KEY
in .env)."""
import os

from groq import Groq

DEFAULT_MODEL = "openai/gpt-oss-20b"

# the context is written as one tree per query entity node (cgrag.context.tree_context)
SYSTEM = (
    "Answer the question using only the facts in the context, which was retrieved from a knowledge graph."
    " The context is one tree per entity of the question. An indented line continues the line above it that is"
    ' one level less indented: under a line that ends at A, "relation: B" is the fact "A relation B" and'
    ' "<- relation: B" is the fact "B relation A". For example, under "J. K. Rowling", "<- author: Harry Potter"'
    ' is the fact "Harry Potter author J. K. Rowling", and under it "publisher: Bloomsbury" is the fact'
    ' "Harry Potter publisher Bloomsbury". Under A, "r1; r2: B" gives both facts "A r1 B" and "A r2 B".'
    ' A line "r1 & r2: B" goes through an entity without a name, X: under A,'
    ' it gives the facts "A r1 X" and "X r2 B", and "<-" before r1 or r2 turns its fact around as above.'
    " #1, #2, ... stand for entities of the question without a name."
    " Do not use your own knowledge: every answer must be an entity of the context that the facts give for the"
    " question."
    " The facts may be worded differently from the question, and may not state a detail it adds (a time, a"
    " preference, a role): answer with the entities the facts give."
    ' Return every answer the context gives, each on a separate line, starting with the prefix "ans:".'
    ' Return "ans: not available" only if no fact of the context answers the question, even if you know the'
    " answer."
)

USER = "Context:\n{context}\n\nQuestion:\n{question}"


class Generator:
    def __init__(self, model=DEFAULT_MODEL, temperature=0.0, max_tokens=4096, retries=8):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=retries, timeout=120)

    def answer(self, question, context, attempts=3, system=SYSTEM):
        """The reply. One without content (e.g. reasoning caught in a loop until the token limit) is asked again
        with twice the limit, sampled at temperature 1 with another seed, since a greedy decoding repeats the same
        loop; after the last attempt it raises, so it is never saved as an answer."""
        for i in range(attempts):
            reply = self.client.chat.completions.create(
                model=self.model, temperature=self.temperature if i == 0 else 1.0,
                max_completion_tokens=self.max_tokens * 2**i, seed=i,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": USER.format(context=context, question=question)}])
            text = (reply.choices[0].message.content or "").strip()
            if text:
                return text
        raise RuntimeError(f"no answer after {attempts} attempts "
                           f"(finish reason {reply.choices[0].finish_reason}): {question}")
