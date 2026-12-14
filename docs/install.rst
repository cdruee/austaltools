.. -* -**coding**: utf-8 -*-

*************
Installation
*************

Generic installation:
~~~~~~~~~~~~~~~~~~~~~

Users can install Austaltools from the Python Package Index (PyPI) by:

::

   pip install austaltools

Installing Austaltools using ``pip`` also installs
all the necessary dependencies.

**Note:**

The Geospatial Data Abstraction Library (GDAL), which is used
by AustalTools for geospatial data handling, may not have its
full functionality if it was installed prior to AustalTools as
a system package (Linux) or a binary distribution (Windows).
In such cases, it is necessary to additionally install 'libgdal'
and its development headers
(see the `GDAL download page <https://gdal.org/en/stable/download.html>`_
for instructions matching your system).

Ubuntu / Debian Linux:
~~~~~~~~~~~~~~~~~~~~~~

Add needed components of the Python Installation

::

   sudo apt install python3-pip python-is-python3 python3-setuptools

Install required dependencies (note ``libgdal-dev`` that is required for
the austaltools installation process):

::

   sudo apt install python3-numpy python3-pandas
   sudo apt install gdal-bin gdal-data python3-gdal libgdal-dev

Install recommended dependencies as you wish:

::

   sudo apt install python3-tqdm python3-matplotlib python3-venv

Then install austaltools from Pypi:

1. Variant: install for user

   ::

       pip3 install --user --break-system-packages --no-build-isolation austaltools

   This may probably produce a warning message
   ``...installed in '/home/benutzer/.local/bin' which is not on PATH.``
   meaning that you cannot yet use AustalTools like normal commands.

   Fix this by eiter adding the following code to your ``.profile``
   file:

   ::

       # set PATH so it includes user's private bin if it exists
       if [ -d "$HOME/.local/bin" ] ; then
           PATH="$HOME/.local/bin:$PATH"
       fi

   or  - **if you do not already have a ``bin`` directory in your home directory** - by issuing the command:

   ::

       ln -s ~/.local/bin ~/bin

   and logging out and in again.

2. Variant: install in a virtual environment

   Create a new virtual environment by:

   ::

       python3 -m venv my_venv

   and ‘change into’ it by issuing the command

   ::

       . my_venv/bin/activate

   Then install austaltools inside the virtual environment:

   ::

       pip3 install --no-build-isolation austaltools

   Note that although in a virtual environment, ``--no-build-isolation``
   is needed because without this option, ``pip3`` updates the python gdal
   bindings to its newest version that does not match the gdal version
   installed on your system!

   Remember that everytime you want to use AustalTools, you need to
   activate the virtual environment. You can leave it anytime issuing
   the command ``deactivate``.


Windows with Miniconda:
~~~~~~~~~~~~~~~~~~~~~~~

This is the easiest way on Windows, also if austaltools is the only
Python program you use. (``pip`` alone does not work on Windows,
because GDAL cannot be installed with ``pip`` there.)

1. Download the Miniconda installer for Windows from
   https://www.anaconda.com/download (scroll down to
   *Miniconda Installers*) and run it.

   Choose **"Just Me"** and do **not** run the installer as
   administrator. Otherwise you cannot install anything
   afterwards without administrator rights.

2. Open **Anaconda Prompt** from the start menu
   (type "Anaconda Prompt" into the Windows search bar).

3. Type the following two commands (each on one line) and
   confirm with ``y`` if asked:

   ::

       conda create -n austaltools -c conda-forge --override-channels python=3.12 gdal pip
       conda config --set default_activation_env austaltools

   The first command creates a separate Python installation
   called ``austaltools`` that contains GDAL. The second one makes
   the Anaconda Prompt use it automatically from now on.

4. **Close the Anaconda Prompt and open it again.**
   The line should now start with ``(austaltools)``
   instead of ``(base)``.

5. Install austaltools:

   ::

       pip install austaltools

That's it. To use austaltools, open the Anaconda Prompt
and type ``austaltools ...``.
To update austaltools later, type ``pip install --upgrade austaltools``.

**If something goes wrong:**

- If the line still starts with ``(base)`` after reopening
  the prompt (older conda), type ``conda activate austaltools``
  each time you open the prompt.
- Do not install austaltools into ``(base)``. Recent Miniconda
  versions refuse it anyway ("frozen" or "protected" base
  environment), and if Miniconda was installed as administrator,
  ``(base)`` is not writable at all. This is what the separate
  ``austaltools`` environment from step 3 is for.
- If conda asks you to accept Anaconda's Terms of Service,
  the ``-c conda-forge --override-channels`` part was missing.
  Repeat the command exactly as given; it does not use
  Anaconda's own package channel, so no acceptance is needed.


Requirements:
~~~~~~~~~~~~~

Austaltools uses the following python packages:

- **ecmwf-datastores-client**:
  The `ECMWF Data Stores Service (DSS) API Python client.
  <https://ecmwf.github.io/ecmwf-datastores-client/>`_
  is new API package with advanced features:
  metadata retrieval, synchronous or asynchronous job submission,
  REST API. It is Incubating and subject to ECMWF's guidelines
  on `Software Maturity
  <https://github.com/ecmwf/codex/raw/refs/heads/main/Project%20Maturity>`_.
- **GDAL**:
  The
  `Geospatial Data Abstraction Library <https://gdal.org/en/stable/>`_
  is a library for translation and processing of raster and vector
  geospatial data.
- **matplotlib**:
  `Matplotlib <https://matplotlib.org/>`_ is a comprehensive
  library for creating visualizations in Python.
- **meteolib**:
  `Meteolib <https://github.com/cdruee/meteolib>`_ is a Python
  that standard equations, constants and conversions fully backed by
  citable refrences and/or recommendations of the
  World meteorological Organization (WMO), for general use in meteorology.
- **netCDF4**:
  The `package netCDF4 <https://unidata.github.io/netcdf4-python/>`_
  is a Python interface to the library that implements
  access to files in the `NetCDF (Network Common Data Form)
  <https://www.unidata.ucar.edu/software/netcdf/>`_ format that
  is a community standard for sharing scientific data.
- **numpy**:
  `NumPy <https://numpy.org/>`_ is a widely-used Python libary
  offering comprehensive mathematical functions, etc.
- **pandas**:
  `Pandas <https://pandas.pydata.org/>`_ is a widely-used
  Python tool for data analysis and manipulation.
- **PyYAML**:
  `PyYAML <https://pyyaml.org/>`_ is a parser and emitter
  for Python. `YAML (yet another markup language) <https://yaml.org/>`_
  a data description and serialization language that is easy to read
  for humans.
- **readmet**:
  `readmet <https://github.com/cdruee/readmet>`_ is a open-source Python
  library for reading and writing a selection of data formats used
  in atmospheric sciences.
- **requests**:
  `Requests <https://requests.readthedocs.io/en/latest/>`_
  is a simple-to-use Python library for making web-requests.
- **setuptools**:
  `library <https://setuptools.pypa.io>`_
  designed to facilitate packaging Python projects.
- **urllib3**:
  Is is a requirement of *requests*, but it needs to be imported
  separately for better control of the excessive warnings emitted
  by *requests*.

To generate the documentation, AustalTools uses:

- **sphinx**:
  `Sphinx <https://www.sphinx-doc.org/>`_
  is a documentation generator written and used by the Python community.
- **sphinx-argparse**:
  `Sphinx extension <https://github.com/sphinx-doc/sphinx-argparse/>`_
  to automatically document argparse commands and options.
