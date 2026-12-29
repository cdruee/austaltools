:orphan:

---------------
austaltools eap
---------------

Notes on the embedded wind profile
----------------------------------

Austaltools could import `DiabaticWind` profile from `meteolib.wind`.
But it doesn't because the profile in `meteolib.wind` is not identical
to the profile described in VDI 3783 Part 8:2017-04 ([VDI3783p8]_).

The main difference is that `meteolib.wind` provides a surface-layer
wind profile based



DiabaticWind describes only the surface layer, while eap describes the whole
boundary layer. Near the ground both use the same theory (Monin-Obukhov
similarity). The main difference is what happens above that.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * -
     - ``DiabaticWind`` (``meteolib``)
     - ``eap`` (VDI 3783 Part 8:2017-04, Annex A2)
   * - **Valid range**
     - Surface layer; nothing in the code limits the height
     - Two layers: surface layer up to h₁, Ekman layer above
   * - **Turbulent exchange** :math:`K_m`
     - Keeps increasing with height
     - Held constant above h₁
   * - **Coriolis force, pressure gradient**
     - Ignored
     - Included in the upper layer
   * - **Wind far above the ground**
     - Increases without limit
     - Approaches the geostrophic wind
   * - **Wind direction**
     - Constant
     - Turns with height
   * - **Inputs**
     - :math:`u` or :math:`u_*`, :math:`z_0`, :math:`L`
     - Also needs mixing layer height :math:`h_m` and Coriolis parameter
   * - **Constants (stable / unstable)**
     - 6.0 / 19.3, [Hog1988]_
     - 5 / 15, VDI
   * - :math:`\psi(z_0/L)` **term**
     - Left out
     - Included
   * - **Displacement height**
     - Optional (``d``, default 0)
     - Not included

What this means in numbers
^^^^^^^^^^^^^^^^^^^^^^^^^^

Wind speed in m/s, both set to 2 m/s at 10 m, with :math:`z_0 = 0.1` m:

.. list-table::
   :header-rows: 1
   :widths: 15 15 25 25 20

   * - Class
     - :math:`h_1`
     - 50 m: ``DiabaticWind`` / ``eap``
     - 200 m: ``DiabaticWind`` / ``eap``
     - Turning in ``eap``, 10 to 200 m
   * - I
     - 9 m
     - 6.4 / 4.5
     - 21.7 / 4.5
     - 31°
   * - II
     - 18 m
     - 4.0 / 3.8
     - 9.9 / 5.2
     - 28°
   * - III/1
     - 101 m
     - 2.8 / 2.8
     - 3.9 / 3.7
     - 9°
   * - III/2 to V
     - 222–306 m
     - within 1%
     - within about 1%
     - 2–3°

- **Neutral and unstable air (III/1 to V):** the speeds are practically
  the same. The different constants hardly matter here; the main
  difference is the turning.

- **Stable air (I and II):** the surface layer is only 9 to 18 m deep.
  Above it, ``DiabaticWind`` is being used outside its range, and its
  speeds become unrealistic.

Where the simplification comes from
^^^^^^^^^^^^^^^^

The full integration gives

u(z) = (u*/κ) · [ln(z/z₀) − ψ_m(z/L) + ψ_m(z₀/L)]

The usual integrated form for unstable air goes back to [Pau1970]_.
There, the lower-limit term is dropped on the assumption that z₀ is much
smaller than |L|. meteolib makes the same simplification and combines
it with Högström’s constants.
So the missing term isn’t an error, but a common approximation.

Which one to use
^^^^^^^^^^^^^^^^

- ``DiabaticWind``: for converting wind speeds within the surface layer,
  for example between two measuring heights near the ground. In stable
  air, that means roughly the lowest 10 to 20 m.

- ``eap``: for reference profiles over the whole boundary layer, and
  wherever wind direction matters. That is why the EAP search needs it:
  it scores both direction and speed.

Neither replaces a measurement: both assume flat, uniform terrain and
steady conditions.