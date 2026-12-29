{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :members:
{%- if objname in ("GaussianBlockWarp", "LaplaceBlockWarp") %}
   :inherited-members: Warp
{%- endif %}
