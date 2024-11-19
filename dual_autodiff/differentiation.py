from collections.abc import Iterable
import inspect
from dual_autodiff.dual import Dual


def _validate_args(func, x, wrt):
    """
    Validate x and return them as a list. Ensures `wrt` is valid.
    """
    # Scalar x
    if not isinstance(x, Iterable) or isinstance(x, str):
        if wrt is not None and wrt != 0:
            raise ValueError("For scalar x, wrt must be 0 or not specified.")
        x = [x]
        wrt = 0

    func_params = list(inspect.signature(func).parameters.keys())
    n_func_params = len(func_params)
    if len(x) != n_func_params:
        raise ValueError(
            f"Mismatch between the number of arguments expected by the function "
            f"({n_func_params}) and the number of inputs provided ({len(x)})."
        )

    # Checking if
    if isinstance(wrt, str):
        if wrt not in func_params:
            raise ValueError(
                f"'{wrt}' is not a valid parameter name. Expected one of {func_params}."
            )
        wrt = func_params.index(wrt)

    # Multi-argument x
    x_list = list(x)
    if len(x_list) > 1 and wrt is None:
        raise ValueError("wrt must be specified when x contains multiple elements.")
    if len(x_list) > 1 and not (0 <= wrt < len(x_list)):
        raise IndexError("wrt is out of bounds for the given x.")

    return x_list, wrt


def differentiate(func, x, wrt=None):
    """
    Differentiate a function using forward-mode automatic differentation. Can handle
    both ordinary differentiation and partial differentation.
    """
    # Validate and process x
    x_list, wrt = _validate_args(func, x, wrt)

    # Convert the argument being differentiated to a Dual object with dual part of 1
    # and all the rest to a Dual object with dual part of 0
    for i in range(0, len(x_list)):
        if i == wrt:
            x_list[i] = Dual(x_list[i], 1)
        else:
            x_list[i] = Dual(x_list[i], 0)
    return func(*x_list).dual
