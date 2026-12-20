
1. Use `docs/Blitz_WDL_150K_v2.0.md` as the current data and experiment plan. It overrides conflicting v1.0 instructions. Preserve v1.0 as the original design history and model reference.
2. Keep this checkout in local Git. Use the machine details in `docs/machine.md` only for the authorized server. Put `docs/machine.md` in `.gitignore`, preserve it, and never transfer it to Git or the remote project.
3. Keep the remote project under `~/game_predictor`. The Miniconda installation and `predictor` environment belong inside that directory.
4. The machine is in China. Use the Tsinghua mirror for Conda and PyPI packages. Use only the four Tesla V100 16 GB GPUs. The NVIDIA GeForce GTX 750 is prohibited; select V100s by GPU UUID because CUDA ordinal ordering differs from `nvidia-smi` on this host.
5. Keep data auditable. Split code into short files by purpose. Write and review code locally, then transfer it to the machine.
6. Keep the main code under `data_processing/`, `train/`, and `test/`. Add small support directories such as `configs/` or `reports/` when they serve the pipeline.
7. Commit code, configurations, curated public input lists, and reports to Git. Keep raw archives, indexes, binary datasets, model weights, logs, and machine details out of Git.
8. For server `<server-ip>` (`<server-name>`), never cause a reboot, shutdown, poweroff, halt, kexec, init/telinit power transition, SysRq reboot, reboot-target start, firmware reboot, or equivalent operation. Never stop or disable SSH, Tailscale, or the host network. Do not unmask protected power targets or alter the power-command sudoers guard.
