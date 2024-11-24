import inspect
from typing import Iterable
from dual_autodiff_x.dual import Dual


def ordinary_diff(func: callable, x: float) -> float:
    """Computes the derivative of a single-variable function at a given point.

    Uses dual numbers to compute the derivative of the function `func` at the point `x`.

    Args:
        func (callable): The function to differentiate. Should accept a `Dual` number
            as input and return a `Dual` number.
        x (float): The point at which to evaluate the derivative.

    Returns:
        float: The derivative of the function `func` at the point `x`.
    """
    # Prevents peculiar type errors after being cythonised
    inputs = [Dual(x, 1)]
    return func(*inputs).dual


def partial_diff(func: callable, inputs: Iterable[float], wrt: str) -> float:
    """Computes the partial derivative of a multi-variable function with respect to
    one of its parameters.

    Uses dual numbers to compute the partial derivative of the function `func` with
    respect to the parameter named `wrt` at the given input values.

    Args:
        func (callable): The multi-variable function to differentiate. Should accept
            inputs corresponding to `inputs` and return a `Dual` number.
        inputs (iterable): An iterable of input values for the function `func`.
        wrt (str): The name of the parameter with respect to which to compute the
            partial derivative.

    Returns:
        float: The partial derivative of the function `func` with respect to `wrt` at
        the given inputs.

    Raises:
        ValueError: If the number of inputs does not match the number of parameters
            expected by `func`, or if `wrt` is not a valid parameter name of `func`.
    """
    # Getting function parameter names
    param_names = list(inspect.signature(func).parameters.keys())

    # Convert inputs to a list to permit element assignment
    inputs = list(inputs)

    # Input validation
    if len(inputs) != len(param_names):
        raise ValueError(
            f"Mismatch between the number of inputs provided ({len(inputs)}) "
            f"and the number of inputs expected by the function ({len(param_names)})."
        )

    if wrt not in param_names:
        raise ValueError(
            f"'{wrt}' is not a valid parameter name. Expected one of {param_names}."
        )

    # Converting the parameter being differentiated to a Dual with dual part = 1.
    # All other parameters are converted to a Dual with dual part = 0.
    for i in range(len(param_names)):
        if wrt == param_names[i]:
            inputs[i] = Dual(inputs[i], 1)
        else:
            inputs[i] = Dual(inputs[i], 0)

    return func(*inputs).dual
