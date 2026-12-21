#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

VERSION="${APP_VERSION:-1.0.1}"
ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ]; then
    ARCH_LABEL="arm64"
else
    ARCH_LABEL="x86_64"
fi

echo "==> Construyendo InverseMusic v${VERSION} para macOS (${ARCH_LABEL})..."

rm -rf build dist pkg_root pkg_scripts dmg_root
mkdir -p pkg_root/Applications pkg_scripts dmg_root

pyinstaller --noconfirm --clean --windowed \
    --name "InverseMusic" \
    --osx-bundle-identifier "com.fromanproduccion.inversemusic" \
    --hidden-import "inversemusic.workers.process_worker" \
    --hidden-import "inversemusic.workers.protocol" \
    --collect-submodules "inversemusic" \
    inversemusic/main.py

# Firma ad-hoc para evitar error de app dañada en Apple Silicon
codesign --force --deep --sign - "dist/InverseMusic.app"

# 1. Instalador nativo .pkg
cp -R "dist/InverseMusic.app" "pkg_root/Applications/InverseMusic.app"
cp "$SCRIPT_DIR/postinstall" "pkg_scripts/postinstall"
chmod +x "pkg_scripts/postinstall"

COMPONENT_PKG="dist/InverseMusic-component.pkg"
FINAL_PKG="dist/InverseMusic-macOS-${ARCH_LABEL}.pkg"

pkgbuild \
    --root pkg_root \
    --scripts pkg_scripts \
    --identifier "com.fromanproduccion.inversemusic" \
    --version "$VERSION" \
    --install-location "/" \
    "$COMPONENT_PKG"

productbuild --package "$COMPONENT_PKG" "$FINAL_PKG"
rm -f "$COMPONENT_PKG"

# 2. Imagen .dmg (arrastrar a Aplicaciones)
cp -R "dist/InverseMusic.app" "dmg_root/InverseMusic.app"
ln -s /Applications "dmg_root/Applications"

FINAL_DMG="dist/InverseMusic-macOS-${ARCH_LABEL}.dmg"
hdiutil create \
    -volname "InverseMusic" \
    -srcfolder dmg_root \
    -ov \
    -format UDZO \
    "$FINAL_DMG"

rm -rf pkg_root pkg_scripts dmg_root

echo "==> Instaladores macOS listos:"
ls -lh "$FINAL_PKG" "$FINAL_DMG"
