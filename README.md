
# dual_autodiff

The dual_autodiff package is a Python library that performs forward-mode automatic differentiation using dual numbers. This approach calculates derivatives efficiently and exactly.

The development environment installation process (using Docker) should be followed to see the answer to task 5 of the assignment and to run the tutorial notebook.

## Features
- **Dual Number Implementation**: The package provides a `Dual` class that implements the dual number arithmetic, enabling efficient derivative computations for mathematical functions.
- **Support for Mathematical Operations**: Includes basic arithmetic operations like addition, subtraction, multiplication, and division, as well as standard mathematical functions like `sin`, `cos`, `tan`, `log`, and `exp`.
- **Cythonized Performance**: A separate cythonized version (`dual_autodiff_x`) is included, offering significant performance improvements for computationally intensive tasks.

## Installation
### dual_autodiff
pip install the package from the root of the repository:
```bash
pip install .
```

### dual_autodiff_x (Cython)
Navigate to the src directory:
```bash
cd src
```

Install the package:
```bash
pip install .
```

### dual_autodiff_x From Wheels
Navigate to the wheelhouse directory:
```bash
cd wheelhouse
```

Install the package from the desired wheel:
```bash
pip install <wheel filename>
```

### Development Environment With Docker
Build the Docker image from the root of the repository:
```bash
docker build -t c1 .
```

Start the Docker container and expose port 8888 to access the task 5 and example notebooks:
```bash
docker run -p 8888:8888 c1
```

- Access localhost:8888 on a web browser to view the Jupyter server containing the notebooks.
- Execute unit tests by running 'pytest' in the root of the container.

## Documentation
- Setup the development environment.
- Start a bash terminal in the Docker container.
- Navigate to the correct directory:
```bash
cd /c1/docs
```
- Clean the build by executing:
```bash
make clean
```
- Build the docs by executing:
```bash
make html
```

## License
This project is licensed under the [MIT License](LICENSE).

## Autogeneration Tools Declaration
ChatGPT was used to assist in the development of this project in the following ways:
1. Generation of Google-style docstrings for the source code and tests.
2. Creating all unit test cases in `test_differentiation.py`.
3. Generation of all plots in the `task_5.ipynb` and `dual_autodiff.ipynb` notebooks.
4. Content of the 'About' page in the documentation.