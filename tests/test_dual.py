import pytest
import math
from utils import df


def test_invalid_real_part(df):
    """
    Test that a TypeError is thrown when Dual is initialsed with an invalid real part.
    """
    real = None
    dual = 5
    with pytest.raises(
        TypeError, match="Unsupported type for dual number: <class 'NoneType'>"
    ):
        df.Dual(real, dual)


def test_invalid_dual_part(df):
    """
    Test that a TypeError is thrown when Dual is initialsed with an invalid dual part.
    """
    real = 5
    dual = None
    with pytest.raises(
        TypeError, match="Unsupported type for dual number: <class 'NoneType'>"
    ):
        df.Dual(real, dual)


def test_non_scaler_dual_operation(df):
    """
    Test that a TypeError is thrown when a Dual method interacts with an invalid type.
    """
    dual = df.Dual(2, 3)
    invalid = None
    with pytest.raises(
        TypeError, match="Unsupported type for operation: <class 'NoneType'>"
    ):
        dual + invalid


def test_dual_plus_dual(df):
    """Test dual + dual."""
    x = df.Dual(2, 3)
    y = df.Dual(-10, 4)
    result = x + y
    assert result.real == -8
    assert result.dual == 7


def test_dual_plus_scalar(df):
    """Test dual + scalar."""
    dual = df.Dual(2, 3)
    scalar = -10
    result = dual + scalar
    assert result.real == -8
    assert result.dual == 3


def test_scalar_plus_dual(df):
    """Test scalar + dual."""
    dual = df.Dual(2, 3)
    scalar = -10
    result = scalar + dual
    assert result.real == -8
    assert result.dual == 3


def test_dual_minus_dual(df):
    """Test dual - dual."""
    x = df.Dual(2, 3)
    y = df.Dual(-10, 4)
    result = x - y
    assert result.real == 12
    assert result.dual == -1


def test_dual_minus_scalar(df):
    """Test dual - scalar."""
    dual = df.Dual(2, 3)
    scalar = -10
    result = dual - scalar
    assert result.real == 12
    assert result.dual == 3


def test_scalar_minus_dual(df):
    """Test scalar - dual."""
    dual = df.Dual(2, 3)
    scalar = -10
    result = scalar - dual
    assert result.real == -12
    assert result.dual == -3


def test_negation(df):
    """Test negating a dual number."""
    dual = df.Dual(2, 3)
    result = -dual

    assert result.real == -2
    assert result.dual == -3


def test_dual_times_dual(df):
    """Test multiplication between two dual numbers."""
    x = df.Dual(2, 3)
    y = df.Dual(-10, 4)
    result = x * y
    assert result.real == -20
    assert result.dual == -22


def test_dual_times_scalar(df):
    """Test multiplication between a dual number and scalar."""
    dual = df.Dual(2, 3)
    scalar = -10
    result = dual * scalar
    assert result.real == -20
    assert result.dual == -30


def test_scalar_times_dual(df):
    """Test multiplication between a scalar and dual number."""
    dual = df.Dual(2, 3)
    scalar = -10
    result = scalar * dual
    assert result.real == -20
    assert result.dual == -30


def test_dual_divide_by_dual(df):
    """Test division of a dual number by a dual number."""
    x = df.Dual(2, 3)
    y = df.Dual(-10, 4)
    result = x / y
    assert pytest.approx(result.real) == -1 / 5
    assert pytest.approx(result.dual) == -19 / 50


def test_dual_divide_by_scalar(df):
    """Test division of a dual number by a scalar."""
    dual = df.Dual(2, 3)
    scalar = -10
    result = dual / scalar
    assert pytest.approx(result.real) == -1 / 5
    assert pytest.approx(result.dual) == -3 / 10


def test_scalar_divide_by_dual(df):
    """Test division of a scalar number by a dual."""
    dual = df.Dual(2, 3)
    scalar = -10
    result = scalar / dual
    assert pytest.approx(result.real) == -5
    assert pytest.approx(result.dual) == 15 / 2


def test_dual_power_dual(df):
    """Test raising a dual number to the power of a dual."""
    x = df.Dual(2, 3)
    y = df.Dual(-1, 2)
    result = x**y
    assert result.real == 1 / 2
    assert result.dual == math.log(2) - 3 / 4


def test_dual_power_scalar(df):
    """Test raising a dual number to the power of a scalar."""
    dual = df.Dual(2, 1)
    scalar = 3
    result = dual**scalar
    assert result.real == 8
    assert result.dual == 12


def test_scalar_power_dual(df):
    """Test raising a scalar number to the power of a dual."""
    dual = df.Dual(2, 1)
    scalar = 3
    result = scalar**dual
    assert result.real == 9
    assert result.dual == 9 * math.log(3)


def test_sine(df):
    """Test the sine function of a dual number."""
    x = df.Dual(math.pi / 2, 1)
    result = x.sin()
    assert pytest.approx(result.real) == 1
    assert pytest.approx(result.dual) == 0


def test_cosine(df):
    """Test the cosine function of a dual number."""
    x = df.Dual(0, 1)
    result = x.cos()
    assert pytest.approx(result.real) == 1
    assert pytest.approx(result.dual) == 0


def test_tangent(df):
    """Test the tangent function of a dual number."""
    x = df.Dual(math.pi / 4, 1)
    result = x.tan()
    assert pytest.approx(result.real) == 1
    assert pytest.approx(result.dual) == 2


def test_arcsin(df):
    """Test the inverse sine function of a dual number."""
    x = df.Dual(1 / 2, 1 / 4)
    result = x.arcsin()
    assert pytest.approx(result.real) == math.asin(1 / 2)
    assert pytest.approx(result.dual) == 1 / (2 * math.sqrt(3))


def test_arccos(df):
    """Test the inverse cosine function of a dual number."""
    x = df.Dual(1 / 2, 1 / 4)
    result = x.arccos()
    assert pytest.approx(result.real) == math.acos(1 / 2)
    assert pytest.approx(result.dual) == -1 / (2 * math.sqrt(3))


def test_arctan(df):
    """Test the inverse tangent function of a dual number."""
    x = df.Dual(1 / 2, 1 / 4)
    result = x.arctan()
    assert pytest.approx(result.real) == math.atan(1 / 2)
    assert pytest.approx(result.dual) == 1 / 5


def test_logarithm(df):
    """Test the natural logarithm function of a dual number."""
    x = df.Dual(2, 1)
    result = x.log()
    assert pytest.approx(result.real) == math.log(2)
    assert pytest.approx(result.dual) == 0.5


def test_exponential(df):
    """Test the exponential function of a dual number."""
    x = df.Dual(1, 1)
    result = x.exp()
    assert pytest.approx(result.real) == math.e
    assert pytest.approx(result.dual) == math.e


def test_sinh(df):
    """Test the hyperbolic sine of a dual number."""
    x = df.Dual(2, 1)
    result = x.sinh()
    assert pytest.approx(result.real) == math.sinh(2)
    assert pytest.approx(result.dual) == math.cosh(2)


def test_cosh(df):
    """Test the hyperbolic cosine of a dual number."""
    x = df.Dual(2, 1)
    result = x.cosh()
    assert pytest.approx(result.real) == math.cosh(2)
    assert pytest.approx(result.dual) == math.sinh(2)


def test_tanh(df):
    """Test the hyperbolic tangent of a dual number."""
    x = df.Dual(2, 1)
    result = x.tanh()
    assert pytest.approx(result.real) == math.tanh(2)
    assert pytest.approx(result.dual) == 1 / (math.cosh(2) ** 2)


def test_str(df):
    """Test the string representation of a dual number."""
    x = df.Dual(3, 4)
    assert str(x) == "Dual(real=3, dual=4)"
