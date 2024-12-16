Installation
============

Follow these steps to install the package in your preferred format.

CPython
-------
1. Clone the project repository from GitLab:

   .. code-block:: bash

      $ git clone https://gitlab.developers.cam.ac.uk/phy/data-intensive-science-mphil/assessments/c1_coursework1/at2128.git

2. Install the package using pip:

   .. code-block:: bash

      $ pip install .

Cython
------
C/C++ compilers must be installed for this installation.

1. Navigate to the dual_autodiff_x directory:

   .. code-block:: bash

      $ cd dual_autodiff_x

2. Install the Cythonized package:

   .. code-block:: bash

      $ pip install .

Wheels
------
Precompiled Cython wheels are available for Linux (Python 3.10 and Python 3.11) and can be installed as follows:

1. Navigate to the wheelhouse directory:

   .. code-block:: bash

      $ cd wheelhouse

2. Install the wheel of the desired Python version:

   .. code-block:: bash

      $ pip install dual_autodiff_x-1.0.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

   or

   .. code-block:: bash

      $ pip install dual_autodiff_x-1.0.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
