"""PAZe Stem Shader — audio-reactive data baking pipeline.

Stem separation -> per-stem spectral analysis (bass/mid/treble = R/G/B) ->
lossless PNG "data texture" + lossless FFV1 blocks video -> WebGL2 shader player.
"""

__version__ = "1.0.0"
