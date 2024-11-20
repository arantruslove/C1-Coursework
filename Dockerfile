FROM python:3.13.0-slim

WORKDIR /dual_autodiff

COPY . .

RUN pip install -r requirements.txt && \
    pip install -e .

WORKDIR /dual_autodiff/notebooks

# Start the Jupyter notebook on port 8000
CMD ["jupyter", "notebook", "--port=8000", "--no-browser", "--ip=0.0.0.0", \
    "--allow-root", "--NotebookApp.token=''"]
