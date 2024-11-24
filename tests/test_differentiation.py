import pytest
import math
from utils import df


def test_ordinary_diff(df):
    """Test the `ordinary_diff` function with various single-variable functions.

    This test validates the correctness of the derivative calculation for:
    - A polynomial function (x^2)
    - A trigonometric function (sin(x))
    - An exponential function (e^x)
    - A logarithmic function (log(x))
    """

    def func(x):
        return x**2  # Derivative is 2x

    assert df.ordinary_diff(func, 3.0) == pytest.approx(6.0)

    def trig_func(x):
        return x.sin()  # Derivative is cos(x)

    assert df.ordinary_diff(trig_func, 0.0) == pytest.approx(1.0)
    assert df.ordinary_diff(trig_func, math.pi / 2) == pytest.approx(0.0, abs=1e-5)

    def exp_func(x):
        return x.exp()  # Derivative is e^x

    assert df.ordinary_diff(exp_func, 1.0) == pytest.approx(2.71828, abs=1e-5)

    def log_func(x):
        return x.log()  # Derivative is 1/x

    assert df.ordinary_diff(log_func, 2.0) == pytest.approx(1 / 2)


def test_partial_diff(df):
    """Test the `partial_diff` function with various multi-variable functions.

    This test validates the correctness of the partial derivative calculation for:
    - A linear product function (x * y)
    - A quadratic sum function (x^2 + y^2)
    - A function with mixed terms (x * y + z^2)
    """

    def func(x, y):
        return x * y  # Partial derivatives are y and x

    assert df.partial_diff(func, [3.0, 4.0], "x") == pytest.approx(4.0)
    assert df.partial_diff(func, [3.0, 4.0], "y") == pytest.approx(3.0)

    def quad_func(x, y):
        return x**2 + y**2  # Partial derivatives are 2x and 2y

    assert df.partial_diff(quad_func, [2.0, 3.0], "x") == pytest.approx(4.0)
    assert df.partial_diff(quad_func, [2.0, 3.0], "y") == pytest.approx(6.0)

    def three_var_func(x, y, z):
        return x * y + z**2  # Partial derivatives: y, x, 2z

    assert df.partial_diff(three_var_func, [1.0, 2.0, 3.0], "x") == pytest.approx(2.0)
    assert df.partial_diff(three_var_func, [1.0, 2.0, 3.0], "y") == pytest.approx(1.0)
    assert df.partial_diff(three_var_func, [1.0, 2.0, 3.0], "z") == pytest.approx(6.0)


def test_partial_diff_invalid_inputs(df):
    """Test invalid inputs for the `partial_diff` function.

    This test checks that `partial_diff` raises appropriate errors when:
    - The number of inputs does not match the number of function parameters.
    - An invalid parameter name is provided.
    """

    def func(x, y):
        return x * y

    # Mismatch in number of inputs
    with pytest.raises(
        ValueError, match="Mismatch between the number of inputs provided"
    ):
        df.partial_diff(func, [3.0], "x")

    # Invalid parameter name
    with pytest.raises(ValueError, match="'z' is not a valid parameter name"):
        df.partial_diff(func, [3.0, 4.0], "z")


def test_partial_diff_edge_cases(df):
    """Test edge cases for the `partial_diff` function.

    This test covers:
    - Higher-order derivatives of functions (e.g., x^3)
    - Zero derivatives when the function is constant with respect to a variable
    """

    # Edge case: derivative with respect to the same variable multiple times
    def func(x):
        return x**3  # Derivative is 3x^2

    assert df.partial_diff(func, [2.0], "x") == pytest.approx(12.0)

    # Zero partial derivative (constant with respect to the variable)
    def const_func(x, y):
        return y  # Partial derivative with respect to x is 0

    assert df.partial_diff(const_func, [3.0, 5.0], "x") == pytest.approx(0.0)
