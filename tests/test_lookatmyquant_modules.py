from quantization.kl_guided import allocate_bits
from quantization.hadamard import fwht, normalize
from speculative.tree_verify import acceptance_rate, expected_accepted


def test_hadamard_basic():
    assert fwht([1.0, 0.0, 0.0, 0.0]) == [1.0, 1.0, 1.0, 1.0]


def test_hadamard_preserves_norm():
    x = [1.0, 2.0, 3.0, 4.0]
    y = normalize(x)
    assert abs(sum(v * v for v in x) - sum(v * v for v in y)) < 1e-9


def test_hadamard_rejects_bad_length():
    try:
        fwht([1.0, 2.0, 3.0])
        assert False
    except ValueError:
        assert True


def test_allocation_respects_budget_and_sensitivity():
    sens = [1.0, 10.0, 100.0, 1000.0]
    bits = allocate_bits(sens, budget_bits=16.0)
    assert sum(bits) <= 16.0 + 1e-9
    assert bits[-1] >= bits[0]  # most sensitive gets at least as many bits


def test_acceptance_rate():
    assert acceptance_rate([0.5, 0.5], [0.5, 0.5]) == 1.0
    assert acceptance_rate([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_expected_accepted():
    # 0.8 + 0.8*0.5 = 1.2 expected accepted tokens
    assert abs(expected_accepted([0.8, 0.5]) - 1.2) < 1e-9
