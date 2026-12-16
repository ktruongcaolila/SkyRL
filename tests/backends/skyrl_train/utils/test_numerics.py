import pytest
import torch

from skyrl.backends.skyrl_train.utils.numerics import (
    LOGPROB_DTYPE,
    entropy,
    expm1_minus_x,
    log_softmax,
    selected_logprobs,
    soft_cross_entropy,
)
from skyrl.backends.skyrl_train.utils.ppo_utils import compute_approx_kl


@pytest.mark.parametrize("margin", [18.0, 40.0, 80.0])
@pytest.mark.parametrize("weight", [-2.0, 0.0, 3.0])
def test_selected_logprobs_preserve_confident_target_gradient(margin, weight):
    logits = torch.tensor([[0.0, -margin, -margin]], requires_grad=True)
    actual = selected_logprobs(logits, torch.tensor([0]))
    (actual * weight).sum().backward()
    tail = 2 * torch.exp(torch.tensor(-margin, dtype=torch.float64))
    expected_loss = -torch.log1p(tail)
    expected_grad = torch.tensor([tail, -tail / 2, -tail / 2], dtype=torch.float64) / (1 + tail) * weight
    torch.testing.assert_close(actual.double(), expected_loss.expand_as(actual), rtol=2e-6, atol=0)
    torch.testing.assert_close(logits.grad.double()[0], expected_grad, rtol=2e-6, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("label", [0, 1, 2])
def test_selected_logprobs_match_reference(dtype, label):
    logits = torch.tensor([[2.0, 2.0, -3.0]], dtype=dtype, requires_grad=True)
    reference = logits.detach().double().requires_grad_(True)
    actual = selected_logprobs(logits, torch.tensor([label]))
    expected = reference.log_softmax(-1)[:, label]
    actual.sum().backward()
    expected.sum().backward()
    tolerance = 0.01 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual.double(), expected, rtol=tolerance, atol=1e-7)
    torch.testing.assert_close(logits.grad.double(), reference.grad, rtol=tolerance, atol=1e-7)


def test_log_softmax_single_finite_logit_has_finite_zero_gradient():
    logits = torch.tensor([[-torch.inf, 3.0, -torch.inf]], requires_grad=True)
    loss = log_softmax(logits)[:, 1].sum()
    loss.backward()
    assert loss == 0
    assert torch.equal(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize("logits", [[0.0, -40.0, -40.0], [0.0, 0.0, -40.0], [3.0, 3.0, 3.0, -30.0]])
def test_entropy_gradient_keeps_small_offset_at_maxima(logits):
    logits = torch.tensor([logits], requires_grad=True)
    entropy(logits).sum().backward()
    # dH/dz = -p * (s - E_p[s]) with s = z - max; accurate in fp64 here, unlike log p + H.
    shifted = logits.detach().double()
    shifted -= shifted.amax(-1, keepdim=True)
    probs = shifted.softmax(-1)
    expected = -probs * (shifted - (probs * shifted).sum(-1, keepdim=True))
    torch.testing.assert_close(logits.grad.double(), expected, rtol=2e-6, atol=0)


@pytest.mark.parametrize("gap", [1e-4, 1e-7, 1e-10])
def test_soft_ce_near_agreement_matches_float64(gap):
    teacher = torch.tensor([[-1.0, 0.0, 1.0]])
    student = torch.tensor([[-1.0, gap, 1.0]], requires_grad=True)
    soft_cross_entropy(student, teacher).sum().backward()
    expected = student.detach().double().softmax(-1) - teacher.double().softmax(-1)
    torch.testing.assert_close(student.grad.double(), expected, rtol=2e-5, atol=1e-16)


@pytest.mark.parametrize("offset", [0.0, 4.0, -8.0])
@pytest.mark.parametrize("masked", [False, True])
def test_soft_ce_equal_distributions_have_exactly_zero_gradient(offset, masked):
    teacher = torch.tensor([[-1.0, 0.0, 1.0, -torch.inf]]) if masked else torch.tensor([[-1.0, 0.0, 1.0]])
    student = (teacher + offset).requires_grad_(True)
    soft_cross_entropy(student, teacher).sum().backward()
    assert torch.equal(student.grad, torch.zeros_like(student))


def test_soft_ce_extreme_disagreement_and_shared_mask():
    teacher = torch.tensor([[1000.0, -1000.0, -torch.inf]])
    student = torch.tensor([[-1000.0, 1000.0, -torch.inf]], requires_grad=True)
    loss = soft_cross_entropy(student, teacher).sum()
    loss.backward()
    assert loss == 2000
    torch.testing.assert_close(student.grad, torch.tensor([[-1.0, 1.0, 0.0]]))


def test_soft_ce_noisy_near_agreement_matches_float64():
    # Per-row accuracy at vocab scale, from near agreement to far.
    generator = torch.Generator().manual_seed(0)
    teacher = 2 * torch.randn(3, 4096, generator=generator)
    noise = torch.randn(3, 4096, generator=generator) * torch.tensor([[1e-6], [1e-3], [1.0]])
    student = (teacher + noise).requires_grad_(True)
    soft_cross_entropy(student, teacher).sum().backward()
    expected = student.detach().double().softmax(-1) - teacher.double().softmax(-1)
    error = (student.grad.double() - expected).norm(dim=-1) / expected.norm(dim=-1)
    assert error.max() < 1e-5


def test_soft_ce_keeps_student_mass_where_teacher_probabilities_underflow():
    # exp(-105) underflows float32; the student still holds ~1% of its mass there.
    teacher = torch.full((2, 4096), -105.0)
    student = torch.full((2, 4096), -12.4)
    student[1, 1:] = -14.0
    teacher[:, 0] = student[:, 0] = 0.0
    student.requires_grad_(True)
    soft_cross_entropy(student, teacher).sum().backward()
    expected = student.detach().double().softmax(-1) - teacher.double().softmax(-1)
    error = (student.grad.double() - expected).norm(dim=-1) / expected.norm(dim=-1)
    assert error.max() < 1e-5


def test_soft_ce_teacher_masked_token_falls_back_to_softmax_difference():
    teacher = torch.tensor([[0.0, 1.0, -torch.inf]])
    student = torch.tensor([[0.0, 1.0, 0.5]], requires_grad=True)
    soft_cross_entropy(student, teacher).sum().backward()
    expected = student.detach().double().softmax(-1) - teacher.double().softmax(-1)
    torch.testing.assert_close(student.grad.double(), expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("value", [0.0, -1e-10, 1e-10, -1e-7, 1e-7, -0.01, 0.01, 0.02, -0.29, 0.31, -5.0, 5.0])
def test_k3_value_and_derivative(value):
    x = torch.tensor(value, requires_grad=True)
    loss = expm1_minus_x(x)
    loss.backward()
    reference_x = x.detach().double()
    expected = reference_x.expm1() - reference_x
    if abs(value) < 1e-5:
        expected = reference_x.square() * (0.5 + reference_x / 6)
    torch.testing.assert_close(loss.double(), expected, rtol=1e-6, atol=0)
    torch.testing.assert_close(x.grad.double(), reference_x.expm1(), rtol=2e-6, atol=0)


def test_float64_gradcheck():
    logits = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    teacher = torch.randn_like(logits)
    assert torch.autograd.gradcheck(lambda x: selected_logprobs(x, torch.tensor([0, 3])), logits)
    assert torch.autograd.gradcheck(lambda x: soft_cross_entropy(x, teacher), logits)
    assert torch.autograd.gradcheck(entropy, logits)
    assert torch.autograd.gradcheck(expm1_minus_x, torch.tensor([1e-6, 0.1], dtype=torch.float64, requires_grad=True))


def test_compiled_k3_preserves_small_gradients():
    # Soft CE only runs eagerly; k3 must also survive inductor lowering expm1 to exp - 1.
    eager_ratio = torch.full((1, 3), 1e-10, requires_grad=True)
    eager = expm1_minus_x(eager_ratio).sum()
    eager.backward()
    ratio = eager_ratio.detach().clone().requires_grad_(True)
    compiled = torch.compile(lambda x: expm1_minus_x(x).sum(), fullgraph=True)(ratio)
    compiled.backward()
    torch.testing.assert_close(compiled, eager, rtol=2e-6, atol=0)
    torch.testing.assert_close(ratio.grad, eager_ratio.grad, rtol=2e-6, atol=0)


def test_selected_logprobs_keep_a_log_ratio_that_fp32_rounds_away():
    """arXiv 2611.18511, issue 1: separately rounded log-probs can erase their small difference.

    Here the change is in the sampled (non-argmax) logit, so it lives in ``z_a - max``, which fp64 keeps.
    """
    h = 2.0**-27  # moves the target logit by far less than half an fp32 ulp of its log-prob (~6)
    policy = torch.tensor([[6.0, h]])
    reference = torch.tensor([[6.0, 0.0]])
    target = torch.tensor([1])

    log_probs = selected_logprobs(policy, target)
    base_log_probs = selected_logprobs(reference, target)
    assert log_probs.dtype == base_log_probs.dtype == LOGPROB_DTYPE
    # Rounded to fp32, the two log-probs are one value and the log-ratio is lost.
    assert log_probs.float() == base_log_probs.float()

    exact = torch.log_softmax(policy.double(), dim=-1)[0, 1] - torch.log_softmax(reference.double(), dim=-1)[0, 1]
    log_ratio = log_probs - base_log_probs
    # The fp32 log-normalizers cannot resolve the p_a * h shift in log Z (p_a ~ 2.5e-3), as in the paper.
    torch.testing.assert_close(log_ratio[0], exact, rtol=5e-3, atol=0)

    for estimator, expected in (("k1", exact), ("k2", exact.square() / 2), ("k3", exact.square() / 2)):
        kl = compute_approx_kl(log_probs, base_log_probs, kl_estimator_type=estimator)
        assert kl.dtype == LOGPROB_DTYPE
        torch.testing.assert_close(kl[0], expected, rtol=1e-2, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_selected_logprobs_of_the_argmax_token_match_the_fp32_value_exactly(dtype):
    """For the argmax token z_a == max, so log p = -log1p(tail) and finishing in fp64 changes nothing."""
    logits = torch.tensor([[4.0, 1.5, -2.0, 0.25], [-1.0, 3.0, 2.875, -7.0]], dtype=dtype)
    argmax = logits.argmax(dim=-1)
    fp32 = log_softmax(logits).gather(-1, argmax.unsqueeze(-1)).squeeze(-1)
    actual = selected_logprobs(logits, argmax)
    assert fp32.dtype == torch.float32 and actual.dtype == LOGPROB_DTYPE
    assert torch.equal(actual, fp32.to(LOGPROB_DTYPE))


def test_a_log_ratio_below_the_fp32_log_normalizer_error_still_collapses():
    """The fix removes the rounding at |log p|, not the fp32 log-normalizer's own error.

    Moving a tail logit changes only log1p(tail). Here that change is far below half an fp32 ulp of
    log1p(tail), so both models get the same log-normalizer and the log-ratio is exactly 0.
    """
    target = torch.tensor([1])
    reference = torch.tensor([[6.0, 0.0, -3.0]])
    policy = torch.tensor([[6.0, 0.0, -3.0 + 2.0**-21]])

    exact = torch.log_softmax(policy.double(), dim=-1)[0, 1] - torch.log_softmax(reference.double(), dim=-1)[0, 1]
    assert exact != 0
    log_ratio = selected_logprobs(policy, target) - selected_logprobs(reference, target)
    assert log_ratio[0] == 0
