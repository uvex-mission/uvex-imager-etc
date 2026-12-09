Installation
============

First, clone the uvex-imager-etc repository to your local machine.

.. code-block:: bash

   git clone https://github.com/uvex-mission/uvex-imager-etc.git 

...which will download the files into the uvex-imager-etc directory.

.. code-block:: bash

   cd uvex-imager-etc

Once this is complete, install the UVEX ETC:

.. code-block:: bash

   pip install .

This should make uvex_imager_etc importable anywhere. 

This UVEX ETC comes pre-installed with publicly-released UVEX response curves (managed in a separate internal repository). To install a different CALDB version as a UVEX team member, download the version you need from uvex_response and install the CALDB using:

.. code-block:: bash

   install_uvex_etc_caldb path/to/caldb/folder

The ETC will automatically use the most recent dated and versioned CALDB folder it can find in response_files, though a specific release can be referenced by its folder name should you need to reproduce past results. A list of publicly-available CALDBs can be found on the the `UVEX website <https://uvex.caltech.edu/page/uvex-etc>`_. You can also get a list of CALDBs that have been installed using:

.. code-block:: bash

   list_installed_uvex_etc_caldbs

