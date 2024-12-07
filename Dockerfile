FROM python:3.11-slim

# Copying project files to the image
WORKDIR /dual_autodiff
COPY . .

# Installing dependencies and dual_autodiff
RUN pip install -r requirements.txt && \
    pip install -e .

# Installing C/C++ compilers
RUN apt update && \
    apt install gcc -y

# Installing dual_autodiff_x (Cython version) from the platform specific wheel
WORKDIR /dual_autodiff/wheelhouse
RUN pip install dual_autodiff_x-1.0.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

# Installing make and pandoc for Sphinx documentation
RUN apt install make -y && \
    apt install pandoc -y

# Start the Jupyter notebooks on port 8888
WORKDIR /dual_autodiff/notebooks
CMD ["jupyter", "notebook", "--port=8888", "--no-browser", "--ip=0.0.0.0", \
    "--allow-root", "--NotebookApp.token=''"]
