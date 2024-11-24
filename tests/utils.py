import pytest


@pytest.fixture(params=["dual_autodiff", "dual_autodiff_x"])
def df(request):
    # Used ChatGPT for this implementation
    if request.param == "dual_autodiff":
        import dual_autodiff as df
    else:
        import dual_autodiff_x as df
    return df
