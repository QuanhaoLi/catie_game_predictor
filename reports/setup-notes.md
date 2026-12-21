# Setup notes

- The project owner asked to continue without a public contact address. PubAPI
  requests therefore identify as `BlitzWDL/1.0` and remain serial.
- `nvidia-smi` lists the GTX 750 at physical index 0 and four V100s at indices
  1–4. This host's CUDA ordinal order differs. An initial numeric visibility
  check exposed the GTX 750 to PyTorch device enumeration; the name assertion
  stopped before any tensor operation. GPU checks and launch scripts now select
  only the four V100 UUIDs and verify their names.
