## Serving LLM Deploy with Udocker or Docker

ENGINE defaults to udocker. The Makefile also:

Includes .env so the same variables drive both engines.

Passes --env-file udocker/.env to docker compose so you don’t need a second .env.

Honors optional UDOCKER_BIN from .env to prepend that path to PATH.

```Makefile
# Print help
make help

# Udocker flow
make pull ENGINE=udocker
make grant ENGINE=udocker
make serve ENGINE=udocker   # foreground; Ctrl+C to stop or use the stop target

# Docker flow
make pull ENGINE=docker
make serve ENGINE=docker    # detached container
make logs ENGINE=docker     # tail logs
make stop ENGINE=docker     # stop and remove container(s)
```

You can set ENGINE once in your shell:

```
export ENGINE=docker
make serve
```

If you want a separate .env for docker under .env, I can add a small sync or detection step—right now we intentionally reuse .env to keep config in one place.

### Version

The judge server image and the `fastllm[judge]` client are both pinned to SGLang
**0.5.10.post1** (`sglang < 0.5.10` has published security advisories). Newer SGLang images
need a recent NVIDIA driver. On hosts limited to CUDA 12.4/12.5 drivers, the previous image
`lmsysorg/sglang:v0.4.7.post1-cu124` still runs the judge (set `IMAGE=` in `.env`), but it
carries those advisories, so keep it on a trusted network only.

