import pytest
import torch

from alignforge import data as D
from alignforge.model import CausalLM, LMConfig
from alignforge.tokenizer import CharTokenizer


@pytest.fixture(scope="session")
def tok():
    return CharTokenizer()


@pytest.fixture(scope="session", params=["gpt", "llama"])
def lm(request, tok):
    torch.manual_seed(0)
    return CausalLM(LMConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4, arch=request.param)).eval()


@pytest.fixture(scope="session")
def small(tok):
    torch.manual_seed(0)
    return CausalLM(LMConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4)).eval()


@pytest.fixture(scope="session")
def pairs():
    return D.make_preferences(200, seed=1)
