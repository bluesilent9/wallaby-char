# Release builds

Before building a new release, update `VERSION` to the new release number.
The application displays this value and `package.sh` uses it in the Debian
package metadata. Use the same version in the DEB and source archive filenames.

After changing the anatomy or standing-pose physics, regenerate
`assets/distribution-female.npz` and `assets/distribution-male.npz` with
`OPENBLAS_NUM_THREADS=1 python3 preview_tissue.py` before packaging. These
standing meshes and sizing responses are derived from full anatomy builds.

# GitHub branches

Use only the `Stable` and `Development` branches in the Wallaby Char repository.
Publish development builds on `Development`; publish on `Stable` only when
the user designates a stable release.
