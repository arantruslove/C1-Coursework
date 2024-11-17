import pytest
import numpy as np
from dual_autodiff import Dual


def test_addition():
    x = Dual(2, 3)
    y = Dual(1, 4)
    result = x + y
    assert result.real == 3
    assert result.dual == 7


def test_subtraction():
    x = Dual(5, 2)
    y = Dual(3, 1)
    result = x - y
    assert result.real == 2
    assert result.dual == 1


def test_multiplication():
    x = Dual(3, 4)
    y = Dual(2, 1)
    result = x * y
    assert result.real == 6
    assert result.dual == 11


def test_division():
    x = Dual(6, 2)
    y = Dual(3, 1)
    result = x / y
    assert result.real == 2
    assert pytest.approx(result.dual) == 0


def test_power():
    x = Dual(2, 1)
    result = x.__pow__(3)
    assert result.real == 8
    assert result.dual == 12


def test_sine():
    x = Dual(np.pi / 2, 1)
    result = x.sin()
    assert pytest.approx(result.real) == 1
    assert pytest.approx(result.dual) == 0


def test_cosine():
    x = Dual(0, 1)
    result = x.cos()
    assert pytest.approx(result.real) == 1
    assert pytest.approx(result.dual) == 0


def test_tangent():
    x = Dual(np.pi / 4, 1)
    result = x.tan()
    assert pytest.approx(result.real) == 1
    assert pytest.approx(result.dual) == 2


def test_logarithm():
    x = Dual(2, 1)
    result = x.log()
    assert pytest.approx(result.real) == np.log(2)
    assert pytest.approx(result.dual) == 0.5


def test_exponential():
    x = Dual(1, 1)
    result = x.exp()
    assert pytest.approx(result.real) == np.e
    assert pytest.approx(result.dual) == np.e


def test_str():
    x = Dual(3, 4)
    assert str(x) == "Dual(real=3, dual=4)", "String representation is incorrect"
