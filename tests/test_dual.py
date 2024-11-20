import pytest
import math
from dual_autodiff import Dual


def test_invalid_real_part():
    """
    Test that a TypeError is thrown when Dual is initialsed with an invalid real part.
    """
    real = None
    dual = 5
    with pytest.raises(
        TypeError, match="Unsupported type for dual number: <class 'NoneType'>"
    ):
        Dual(real, dual)


def test_invalid_dual_part():
    """
    Test that a TypeError is thrown when Dual is initialsed with an invalid dual part.
    """
    real = 5
    dual = None
    with pytest.raises(
        TypeError, match="Unsupported type for dual number: <class 'NoneType'>"
    ):
        Dual(real, dual)


def test_non_scaler_dual_operation():
    """
    Test that a TypeError is thrown when a Dual method interacts with an invalid type.
    """
    dual = Dual(2, 3)
    invalid = None
    with pytest.raises(
        TypeError, match="Unsupported type for operation: <class 'NoneType'>"
    ):
        dual + invalid


def test_dual_plus_dual():
    """Test dual + dual."""
    x = Dual(2, 3)
    y = Dual(-10, 4)
    result = x + y
    assert result.real == -8
    assert result.dual == 7


def test_dual_plus_scalar():
    """Test dual + scalar."""
    dual = Dual(2, 3)
    scalar = -10
    result = dual + scalar
    assert result.real == -8
    assert result.dual == 3


def test_scalar_plus_dual():
    """Test scalar + dual."""
    dual = Dual(2, 3)
    scalar = -10
    result = scalar + dual
    assert result.real == -8
    assert result.dual == 3


def test_dual_minus_dual():
    """Test dual - dual."""
    x = Dual(2, 3)
    y = Dual(-10, 4)
    result = x - y
    assert result.real == 12
    assert result.dual == -1


def test_dual_minus_scalar():
    """Test dual - scalar."""
    dual = Dual(2, 3)
    scalar = -10
    result = dual - scalar
    assert result.real == 12
    assert result.dual == 3


def test_scalar_minus_dual():
    """Test scalar - dual."""
    dual = Dual(2, 3)
    scalar = -10
    result = scalar - dual
    assert result.real == -12
    assert result.dual == -3


def test_dual_times_dual():
    """Test multiplication between two dual numbers."""
    x = Dual(2, 3)
    y = Dual(-10, 4)
    result = x * y
    assert result.real == -20
    assert result.dual == -22


def test_dual_times_scalar():
    """Test multiplication between a dual number and scalar."""
    dual = Dual(2, 3)
    scalar = -10
    result = dual * scalar
    assert result.real == -20
    assert result.dual == -30


def test_scalar_times_dual():
    """Test multiplication between a scalar and dual number."""
    dual = Dual(2, 3)
    scalar = -10
    result = scalar * dual
    assert result.real == -20
    assert result.dual == -30


def test_dual_divide_by_dual():
    """Test division of a dual number by a dual number."""
    x = Dual(2, 3)
    y = Dual(-10, 4)
    result = x / y
    assert pytest.approx(result.real) == -1 / 5
    assert pytest.approx(result.dual) == -19 / 50


def test_dual_divide_by_scalar():
    """Test division of a dual number by a scalar."""
    dual = Dual(2, 3)
    scalar = -10
    result = dual / scalar
    assert pytest.approx(result.real) == -1 / 5
    assert pytest.approx(result.dual) == -3 / 10


def test_scalar_divide_by_dual():
    """Test division of a scalar number by a dual."""
    dual = Dual(2, 3)
    scalar = -10
    result = scalar / dual
    assert pytest.approx(result.real) == -5
    assert pytest.approx(result.dual) == 15 / 2


def test_dual_power_dual():
    """Test raising a dual number to the power of a dual."""
    x = Dual(2, 3)
    y = Dual(-1, 2)
    result = x**y
    assert result.real == 1 / 2
    assert result.dual == math.log(2) - 3 / 4


def test_dual_power_scalar():
    """Test raising a dual number to the power of a scalar."""
    dual = Dual(2, 1)
    scalar = 3
    result = dual**scalar
    assert result.real == 8
    assert result.dual == 12


def test_scalar_power_dual():
    """Test raising a scalar number to the power of a dual."""
    dual = Dual(2, 1)
    scalar = 3
    result = scalar**dual
    assert result.real == 9
    assert result.dual == 9 * math.log(3)


def test_sine():
    """Test the sine function of a dual number."""
    x = Dual(math.pi / 2, 1)
    result = x.sin()
    assert pytest.approx(result.real) == 1
    assert pytest.approx(result.dual) == 0


def test_cosine():
    """Test the cosine function of a dual number."""
    x = Dual(0, 1)
    result = x.cos()
    assert pytest.approx(result.real) == 1
    assert pytest.approx(result.dual) == 0


def test_tangent():
    """Test the tangent function of a dual number."""
    x = Dual(math.pi / 4, 1)
    result = x.tan()
    assert pytest.approx(result.real) == 1
    assert pytest.approx(result.dual) == 2


def test_logarithm():
    """Test the natural logarithm function of a dual number."""
    x = Dual(2, 1)
    result = x.log()
    assert pytest.approx(result.real) == math.log(2)
    assert pytest.approx(result.dual) == 0.5


def test_exponential():
    """Test the exponential function of a dual number."""
    x = Dual(1, 1)
    result = x.exp()
    assert pytest.approx(result.real) == math.e
    assert pytest.approx(result.dual) == math.e


def test_str():
    """Test the string representation of a dual number."""
    x = Dual(3, 4)
    assert str(x) == "Dual(real=3, dual=4)"
