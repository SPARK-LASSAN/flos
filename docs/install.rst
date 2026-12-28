.. _install:

Installation and usage
======================


Editable installation
---------------------

When you `develop` (as opposed to `use`) a package, you want to install it
in `editable` mode.

.. code-block:: shell

    pip install -e .

Invoking ``pip`` with the ``-e`` command-line switch will place a special
link in the proper folder pointing back to you local version of the source
files (instead of copying the source tree) so that you will always see the
last version of the code as you modify it, e.g., in the local copy of your
git repository. Needless to say, it is still the ``pyproject.toml`` file that
makes all the magic.
