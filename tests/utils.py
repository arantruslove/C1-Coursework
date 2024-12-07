import pytest


@pytest.fixture(params=["dual_autodiff", "dual_autodiff_x"])
def df(request):
    """Provides a dynamically imported module for testing purposes.

    Dynamically imports one of the two modules (`dual_autodiff` or `dual_autodiff_x`) 
    based on the parameter provided by pytest. This allows tests to run 
    with both modules without duplicating code.

    Args:
        request: Pytest's built-in request fixture. Contains
            the `param` attribute, which determines which module to import.

    Returns:
        module: The imported module (`dual_autodiff` or `dual_autodiff_x`).
"""
    if request.param == "dual_autodiff":
        import dual_autodiff as df
    else:
        import dual_autodiff_x as df
    return df
