#!/bin/sh
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
version=$(cat "$src/VERSION")
out=$(realpath "$1")
pkg=$(mktemp -d)
trap 'rm -rf -- "$pkg"' EXIT
install -d "$pkg/DEBIAN" "$pkg/usr/bin" "$pkg/usr/lib/wallaby-char/assets" \
    "$pkg/usr/share/applications" "$pkg/usr/share/doc/wallaby-char" \
    "$pkg/usr/share/icons/hicolor/scalable/apps"
cat > "$pkg/DEBIAN/control" <<CONTROL
Package: wallaby-char
Version: $version
Architecture: all
Replaces: wallaby-character-builder
Conflicts: wallaby-character-builder
Provides: wallaby-character-builder
Maintainer: Wallaby Char contributors
Section: graphics
Priority: optional
Depends: python3, python3-gi, python3-gi-cairo, gir1.2-gtk-3.0, python3-numpy, python3-scipy, python3-skimage, libgl1
Suggests: blender
Description: Standalone anatomy-based 3D character builder
 Configure a character, inspect provisional anatomical layers in OpenGL,
 and export a rigged Blender scene. Blender provides optional Cycles previews
 and native .blend export.
CONTROL
install -m 755 "$src/wallaby-char" "$pkg/usr/bin/"
install -m 644 "$src/VERSION" "$src/app.py" "$src/engine.py" "$src/distribution.py" "$src/tissue_widget.py" "$src/chest_mesh.py" "$src/chest_physics.py" "$src/anatomy_join.py" "$src/viewport.py" "$src/motion.py" "$src/skin.py" "$src/eyes.py" "$src/hair.py" "$src/hair_format.py" "$src/blender_worker.py" "$pkg/usr/lib/wallaby-char/"
install -m 644 "$src/assets/female.npz" "$src/assets/male.npz" "$src/assets/studio.hdr" "$src/assets/chest_phantom.npz" "$pkg/usr/lib/wallaby-char/assets/"
install -m 644 "$src"/assets/distribution-*.npz "$pkg/usr/lib/wallaby-char/assets/"
install -m 644 "$src"/assets/menu-*.png "$pkg/usr/lib/wallaby-char/assets/"
install -d "$pkg/usr/lib/wallaby-char/hairstyles"
install -m 644 "$src"/hairstyles/*.hair "$pkg/usr/lib/wallaby-char/hairstyles/"
install -m 644 "$src/wallaby-char.desktop" "$pkg/usr/share/applications/"
install -m 644 "$src/wallaby-char.svg" "$pkg/usr/share/icons/hicolor/scalable/apps/"
install -m 644 "$src/README.md" "$pkg/usr/share/doc/wallaby-char/"
install -m 644 "$src/solver-research/VICTRE-CC0.txt" "$pkg/usr/share/doc/wallaby-char/victre-license"
install -m 644 "$src/COPYING" "$pkg/usr/share/doc/wallaby-char/copyright"
dpkg-deb --root-owner-group --build "$pkg" "$out"
