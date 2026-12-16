import pytest
import torch

from skyrl.backends.skyrl_train.utils.numerics import selected_logprobs
from skyrl.backends.skyrl_train.utils.torch_utils import logprobs_from_logits

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("vocab", [3, 4097, 66000])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_selected_logprobs_preserve_confident_gradients(vocab, dtype):
    logits = torch.full((1, 3, vocab), -80.0, device="cuda", dtype=dtype)
    logits[..., 0] = 0.0
    logits.requires_grad_(True)
    labels = torch.zeros(1, 3, dtype=torch.long, device="cuda")
    weights = torch.tensor([[0.5, -2.0, 0.0]], device="cuda")
    actual = logprobs_from_logits(logits, labels, inplace_backward=False)
    (actual * weights).sum().backward()
    reference = logits.detach().double().requires_grad_(True)
    expected = selected_logprobs(reference, labels)
    (expected * weights).sum().backward()
    tolerance = 0.01 if dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(actual.double(), expected, rtol=tolerance, atol=0)
    torch.testing.assert_close(logits.grad.double(), reference.grad, rtol=tolerance, atol=0)


@pytest.mark.parametrize("inplace_backward", [False, True])
def test_cuda_selected_logprobs_ignored_labels(inplace_backward):
    # Exercise a partial second Triton tile and ignored rows at both ends of the batch.
    logits = torch.linspace(-2, 2, 4097, device="cuda").repeat(1, 4, 1)
    labels = torch.tensor([[-100, 0, 4096, -100]], device="cuda")
    weights = torch.tensor([[1.0, -2.0, 3.0, 4.0]], device="cuda")
    reference = logits.detach().double().requires_grad_()
    expected = -torch.nn.functional.cross_entropy(reference[0], labels[0], reduction="none")
    (expected * weights[0]).sum().backward()

    logits[0, 0].fill_(torch.nan)
    logits.requires_grad_()
    actual = logprobs_from_logits(logits, labels, inplace_backward=inplace_backward)
    (actual * weights).sum().backward()
    torch.testing.assert_close(actual[0].double(), expected, rtol=2e-6, atol=0)
    torch.testing.assert_close(logits.grad.double(), reference.grad, rtol=2e-6, atol=0)


def test_cuda_selected_logprobs_single_finite_logit():
    logits = torch.tensor([[[-torch.inf, 3.0, -torch.inf]]], device="cuda", requires_grad=True)
    output = logprobs_from_logits(logits, torch.tensor([[1]], device="cuda"), inplace_backward=False)
    output.sum().backward()
    assert output.item() == 0
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_cuda_selected_logprobs_inplace_gradient():
    logits = torch.tensor([[[0.0, -40.0, -40.0]]], device="cuda", requires_grad=True)
    reference = logits.detach().clone().double().requires_grad_(True)
    labels = torch.tensor([[0]], device="cuda")
    expected = selected_logprobs(reference, labels)
    expected.sum().backward()
    logprobs_from_logits(logits, labels, inplace_backward=True).sum().backward()
    torch.testing.assert_close(logits.grad.double(), reference.grad, rtol=2e-5, atol=0)
    torch.testing.assert_close(logits.detach(), logits.grad)


def test_cuda_selected_logprobs_beyond_int32_offsets():
    """Rows whose element offset exceeds 2^31 (N * V > 2^31) must not wrap."""
    vocab = 151936
    rows = 2**31 // vocab + 256
    if torch.cuda.mem_get_info()[0] < rows * vocab * 2 + 2**31:
        pytest.skip("needs ~6 GB free GPU memory")
    generator = torch.Generator(device="cuda").manual_seed(0)
    logits = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16, generator=generator)
    labels = torch.randint(0, vocab, (rows,), device="cuda", generator=generator)
    weights = torch.randn(rows, device="cuda", generator=generator)
    confident = torch.arange(rows - 64, rows, device="cuda")
    logits[confident, labels[confident]] = 30.0
    checked = torch.cat([torch.arange(128), torch.arange(rows - 512, rows)]).cuda()
    checked_logits = logits[checked].clone()
    logits.requires_grad_(True)
    actual = logprobs_from_logits(logits, labels, inplace_backward=True)
    (actual * weights).sum().backward()
    for chunk, chunk_logits in zip(checked.split(128), checked_logits.split(128)):
        reference = chunk_logits.double().requires_grad_(True)
        expected = selected_logprobs(reference, labels[chunk])
        (expected * weights[chunk]).sum().backward()
        torch.testing.assert_close(actual[chunk].detach().double(), expected, rtol=1e-4, atol=0)
        # The in-place gradient is stored in bf16.
        torch.testing.assert_close(logits.grad[chunk].double(), reference.grad, rtol=0.01, atol=0)
