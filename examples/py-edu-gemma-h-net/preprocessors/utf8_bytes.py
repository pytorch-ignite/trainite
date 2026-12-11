"""UTF-8 byte-level preprocessor for tokenizer-free H-Net experiments."""

from collections.abc import Sequence


class UTF8ByteTokenizer:
    """Lossless raw UTF-8 byte tokenizer matching the PreTrainedTokenizerFast interface used here.

    Token layout:
    - ``0..255``: raw UTF-8 byte values
    - ``256``: ``<eos>``
    - ``257``: ``<pad>``
    """

    eos_token: str = "<eos>"
    pad_token: str = "<pad>"
    eos_token_id: int = 256
    pad_token_id: int = 257
    vocab_size: int = 258
    name_or_path: str = "utf8_bytes_v1"

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raw_bytes: list[int] = []
        for token_id in token_ids:
            idx = int(token_id)
            if 0 <= idx < 256:
                raw_bytes.append(idx)
            elif not skip_special_tokens:
                if idx == self.eos_token_id:
                    raw_bytes.extend(self.eos_token.encode("utf-8"))
                elif idx == self.pad_token_id:
                    raw_bytes.extend(self.pad_token.encode("utf-8"))
        return bytes(raw_bytes).decode("utf-8", errors="replace")


def load_utf8_byte_tokenizer() -> UTF8ByteTokenizer:
    """Instantiate the lossless UTF-8 byte tokenizer."""
    return UTF8ByteTokenizer()
