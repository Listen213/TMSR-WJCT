# DeepShip PaperSuite V2 finite-cache fix

V1 used `profile.cache_dtype: float16` for raw Mel power (`power=2.0`).
For z-scored DeepShip waveforms, some Mel-power values exceed the float16 finite range,
producing `inf`; `log1p_z` then produced NaN and every training loss became NaN.

V2 changes the cache to float32 and adds fail-fast finite checks at cache-build and frontend stages.
All V1 DeepShip checkpoints/results are invalid and must not be reused.
