# Vendored components

The source is the `sdk/_core/v0` subtree and `sdk/_dependencies.py` from the SimScale generator playground archive recorded in [NOTICE.md](NOTICE.md). Keep [the Apache 2.0 license](asset_loop/_articraft/LICENSE) with every distribution. The plugin itself retains the original SimScale MIT notice.

When updating, compare the archive digest and review the SDK license first. Sync only the SDK files listed above under `asset_loop/_articraft`. Preserve the private package initializers, package-relative dependency imports, CAD install hint and the compatibility branch in `_mesh/booleans.py`. Run the SDK tests with both optional extras and compare collision errors before changing any default route.

The benchmark accepts an external reference directory. Reference implementations, browser stubs, credentials, and research images are excluded from the distribution.
