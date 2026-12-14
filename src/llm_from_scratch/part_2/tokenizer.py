import re


class SimpleTokenizerV1:
    demo_vocab_path = "llm_from_scratch/data/the_verdict.txt"
    demo_vocab: dict[str, int] | None = None

    def __init__(self, vocab: dict[str, int] | None, demo: bool = False):
        if demo:
            self.vocab = self.load_demo_vocab()
        else:
            if vocab is None:
                raise ValueError("Vocab must be provided if demo is False.")
            self.vocab = vocab
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}

    def load_demo_vocab(self) -> dict[str, int]:
        if self.demo_vocab is None:
            with open(self.demo_vocab_path, "r", encoding="utf-8") as f:
                raw_text = f.read()
            processed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
            processed = [item.strip() for item in processed if item.strip()]
            self.demo_vocab = {token: i for i, token in enumerate(sorted(set(processed)))}
        return self.demo_vocab

    def encode(self, text: str) -> list[int]:
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        return [self.vocab[token] for token in preprocessed]

    def decode(self, tokens: list[int]) -> str:
        text = " ".join([self.inverse_vocab[token] for token in tokens])
        text = re.sub(r'\s([,.:;?_!"()\'])', r'\1', text)
        return text


simple_tokenizer = SimpleTokenizerV1(vocab=None, demo=True)
text = """"It's the last he painted, you know,"
Mrs. Gisburn said with pardonable pride."""
tokens = simple_tokenizer.encode(text)
print(f"Encoded Tokens: {tokens}")
decoded_text = simple_tokenizer.decode(tokens)
print(f"Decoded Text: {decoded_text}")