About
=====

The `dual_autodiff` package is a Python library that performs forward-mode automatic differentiation using dual numbers. This approach calculates derivatives efficiently and exactly.

Automatic differentiation is widely used in machine learning, particulary Neural Networks. Dual numbers are similar to complex numbers but differ in that their dual part follows the property `ε² = 0` rather than `ε² = -1`.

Key Features
------------
- **Dual Number Implementation**: The package provides a `Dual` class that implements the dual number arithmetic, enabling efficient derivative computations for mathematical functions.
- **Support for Mathematical Operations**: Includes basic arithmetic operations like addition, subtraction, multiplication, and division, as well as standard mathematical functions like `sin`, `cos`, `tan`, `log`, and `exp`.
- **Cythonized Performance**: A separate Cythonized version (`dual_autodiff_x`) is included, offering significant performance improvements for computationally intensive tasks.
