FROM python:3.13.0-slim

# Copying project files to the image
WORKDIR /dual_autodiff
COPY . .

# Installing dependencies and dual_autodiff
RUN pip install -r requirements.txt && \
    pip install -e .

# Installing C/C++ compilers
RUN apt update && \
    apt install gcc -y

# Installing dual_autodiff_x (Cython version)
WORKDIR /dual_autodiff/dual_autodiff_x
RUN pip install .

# Start the Jupyter notebooks on port 8888
WORKDIR /dual_autodiff/notebooks
CMD ["jupyter", "notebook", "--port=8888", "--no-browser", "--ip=0.0.0.0", \
    "--allow-root", "--NotebookApp.token=''"]
