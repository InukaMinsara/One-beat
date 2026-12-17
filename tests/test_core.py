import torch

from masterai.config import ModelConfig
from masterai.model import MasterAIModel
from masterai.tokenizer import BOS_ID, EOS_ID, ByteTokenizer


def test_tokenizer_round_trip_multilingual():
    tokenizer = ByteTokenizer()
    text = "Hello Sinhala සිංහල தமிழ் 中文 العربية हिन्दी"
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == BOS_ID
    assert ids[-1] == EOS_ID
    assert tokenizer.decode(ids) == text


def test_model_forward_and_loss():
    config = ModelConfig(
        vocab_size=259,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=32,
        dropout=0.0,
    )
    model = MasterAIModel(config)
    inputs = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))
    logits, loss = model(inputs, targets)
    assert logits.shape == (2, 16, 259)
    assert loss is not None
    assert torch.isfinite(loss)


def test_model_generation_shape():
    config = ModelConfig(
        vocab_size=259,
        d_model=64,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=16,
        dropout=0.0,
    )
    model = MasterAIModel(config)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    generated = model.generate(prompt, max_new_tokens=4, temperature=1.0, top_k=8)
    assert generated.shape == (1, 7)
