# Attribution and licensing

Asset-Loop-Plugin is a standalone CLI and coding agent skill derived from
[ARISE-Initiative/simscale](https://github.com/ARISE-Initiative/simscale).
[LICENSE](LICENSE) retains the upstream MIT license and copyright notice.

Parts of the design of `asset_loop/mj_test.py` and `asset_loop/scene_io.py`
come from simscale's MuJoCo adapter and tests. The example generators have
been adapted to remove the fixed hanging-rod constraint.

The plugin retrieves reference images at runtime. The repository does not
include them. When using or redistributing an image, follow the license and
attribution requirements in its reference record.

## Articraft geometry SDK

`asset_loop/_articraft/` includes the SDK v0 core and selected support files from the [SimScale
generator playground](https://simscale-agentic.github.io/), distributed
under [Apache License 2.0](asset_loop/_articraft/LICENSE). The source
archive `webgen.zip` has SHA-256
`fa9f4aaaf4f71a093fe1aafa55dd46b80129f5d679313745fe8bd4b9af98ebf4`.
The SDK retains its own license. This project supplies private package
initializers, uses relative dependency imports in mesh and loft modules, updates the CAD installation hint, and preserves
native triangles in `booleans.py` on manifold3d versions without
`get_tolerance`. The adapters in `asset_loop/sdk/` are local code.

The original third-party license ships with the package. The SDK source
subset includes geometry, placement, collision, validation, and supporting
internal modules. The website's separate assetengine and generators folders
are not bundled. The parameter implementation is local.
