
# dual_autodiff

- The dual_autodiff package is a Python library that performs forward-mode automatic differentiation using dual numbers. This approach calculates derivatives efficiently and exactly.

- To run the tutorial notebook and task 5 of the coursework the development environment installation process (using Docker) should be followed.

## Features
- **Dual Number Implementation**: The package provides a `Dual` class that implements the dual number arithmetic, enabling efficient derivative computations for mathematical functions.
- **Support for Mathematical Operations**: Includes basic arithmetic operations like addition, subtraction, multiplication, and division, as well as standard mathematical functions like `sin`, `cos`, `tan`, `log`, and `exp`.
- **Cythonized Performance**: A separate cythonized version (`dual_autodiff_x`) is included, offering significant performance improvements.

## Installation
### dual_autodiff
pip install the package from the root of the repository:
```bash
pip install .
```

### dual_autodiff_x (Cython)
First, ensure that a C compiler is available, then navigate to the src directory:
```bash
cd src
```

And install the package:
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
pip install <wheel_filename>
```

### Development Environment With Docker
Build the Docker image from the root of the repository:
```bash
docker build -t c1 .
```

Start the Docker container and expose port 8888 to access the task 5 and tutorial notebooks:
```bash
docker run -p 8888:8888 -v ${PWD}:/c1 c1
```

- Access localhost:8888 on a web browser to access the Jupyter server containing the notebooks.

To start a bash shell in the container:
```bash
docker exec -it <container_id> bash
```

To execute the unit tests:
```bash
pytest /c1
```

## Documentation
- Setup the development environment.
- Start a bash shell in the Docker container.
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

The docs HTML can now be found in the `docs/build/html` directory.

## License
This project is licensed under the [MIT License](LICENSE).

## Autogeneration Tools Declaration
ChatGPT was used to assist in the development of this project in the following ways:
1. Generation of Google-style docstrings for the source code and tests.
2. Creating all unit test cases in `test_differentiation.py`.
3. Generation of all plots in the `task_5.ipynb` and `dual_autodiff.ipynb` notebooks.
4. Content of the 'About' page in the documentation.