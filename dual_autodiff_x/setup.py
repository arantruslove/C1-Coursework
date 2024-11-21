from setuptools import setup
from Cython.Build import cythonize

setup(
    ext_modules=cythonize(
        [
            "dual_autodiff_x/dual.py",
            "dual_autodiff_x/differentiation.py",
        ]
    )
)
