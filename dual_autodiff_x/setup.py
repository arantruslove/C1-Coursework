from setuptools import setup
from Cython.Build import cythonize

setup(
    ext_modules=cythonize(
        [
            "dual_autodiff_x/__init__.pyx",
            "dual_autodiff_x/dual.pyx",
            "dual_autodiff_x/differentiation.pyx",
        ]
    )
)
