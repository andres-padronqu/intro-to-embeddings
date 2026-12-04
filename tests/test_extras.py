import pytest
import torch
import torch.nn.functional as F
from embeddings.losses import ArcFace, CosFace
from embeddings.models import EmbeddingModel


def test_cosface_formula_and_gradient():
    z = F.normalize(torch.randn(8, 16), dim=1).requires_grad_()
    y = torch.arange(8) % 5
    loss = CosFace(16, 5)
    cos = z @ F.normalize(loss.W, dim=1).T
    expected = F.cross_entropy(30 * (cos - .35 * F.one_hot(y, 5)), y)
    actual = loss(z, y)
    assert torch.allclose(actual, expected)
    actual.backward()
    assert torch.isfinite(z.grad).all()
    assert torch.isfinite(loss.W.grad).all() and loss.W.grad.abs().sum() > 0


def test_zero_margin_equivalence():
    a, c = ArcFace(16, 5, m=0), CosFace(16, 5, m=0)
    c.load_state_dict(a.state_dict())
    z = F.normalize(torch.randn(8, 16), dim=1)
    y = torch.arange(8) % 5
    assert torch.allclose(a(z, y), c(z, y), atol=1e-5)


@pytest.mark.parametrize('head,dim', [('mlp', 32), ('mlp', 64), ('mlp', 128), ('mlp', 256), ('linear', 64)])
def test_head_and_dimension(head, dim):
    model = EmbeddingModel('small_cnn', dim, in_channels=1, head=head)
    z = model(torch.randn(4, 1, 32, 32))
    assert z.shape == (4, dim)
    assert torch.allclose(z.norm(dim=1), torch.ones(4), atol=1e-5)
